// Standalone GET_ROWS -> GDN -> CPY regression. Run with --hip to exercise the ROCm fusions.
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool check(ggml_backend_t backend, bool control, bool short_step, bool swap, bool replay) {
    // Enough heads to put the two sequences in different waves of thread blocks.
    constexpr int S = 64, H = 1024, D = S*S*H, width = S*H, row = 2*width + 2*H;
    const int T = short_step ? 1 : 2;
    const bool defer = replay && short_step; // one-token replay window
    ggml_context * ctx = ggml_init({2u << 20, nullptr, true});
    auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 2);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    auto * gathered = ggml_get_rows(ctx, cache, ids);
    auto * state = ggml_reshape_4d(ctx, gathered, S, S, H, 2);
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 2);
    auto * k = ggml_dup_tensor(ctx, q);
    auto * v = ggml_dup_tensor(ctx, q);
    auto * gate = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 2);
    auto * beta = ggml_dup_tensor(ctx, gate);
    auto * stash = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, row, 2, 2);
    auto * ctl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
    auto * gdn = ggml_gated_delta_net(ctx, q, k, v, gate, beta, state, 1);
    if (replay) {
        ggml_gated_delta_net_set_replay(gdn, stash, ctl);
    }
    if (control) {
        // Force the state tail to be materialized before any cache write.
        ggml_set_output(gdn);
    }
    auto * tail = ggml_view_2d(ctx, gdn, D, 2, cache->nb[1], 2*T*width*sizeof(float));
    auto * dst = ggml_view_2d(ctx, cache, D, 2, cache->nb[1], 0);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, dst));
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        GGML_ASSERT(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), ggml_graph_node(gf, i)));
    }
    ggml_backend_buffer_clear(buffer, 0);
    const int32_t indices[] = {swap ? 1 : 0, 0};
    const int32_t controls[] = {defer, 0, defer, defer, 3, defer};
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    ggml_backend_tensor_set(ctl, controls, 0, sizeof(controls));

    // Exactly one committed update, from the prefix or the first live token.
    // k = e0, gate = 0, beta = 1/2 makes x[0] <- (x[0] + v)/2 in every column.
    std::vector<float> keys(width), values(width), rates(H, 0.5f);
    for (int h = 0; h < H; ++h) {
        keys[h*S] = 1;
    }
    for (int s = 0; s < 2; ++s) {
        std::fill(values.begin(), values.end(), s ? -2.f : 2.f);
        if (defer) {
            const size_t start = s*3*row*sizeof(float);
            ggml_backend_tensor_set(stash, keys.data(), start, width*sizeof(float));
            ggml_backend_tensor_set(stash, values.data(), start + width*sizeof(float), width*sizeof(float));
            ggml_backend_tensor_set(stash, rates.data(), start + (row-H)*sizeof(float), H*sizeof(float));
        } else {
            ggml_backend_tensor_set(k, keys.data(), s*k->nb[3], width*sizeof(float));
            ggml_backend_tensor_set(v, values.data(), s*v->nb[3], width*sizeof(float));
            ggml_backend_tensor_set(beta, rates.data(), s*beta->nb[3], H*sizeof(float));
        }
    }
    std::vector<float> data(2*D);
    int errors = 0;
    for (int repeat = 0; repeat < 3; ++repeat) {
        std::fill_n(data.begin(), D, 0.f);
        std::fill(data.begin()+D, data.end(), 4.f);
        ggml_backend_tensor_set(cache, data.data(), 0, ggml_nbytes(cache));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(cache, data.data(), 0, ggml_nbytes(cache));
        for (int i = 0; i < 2*D; ++i) {
            const int s = i/D;
            const float x = 4.f*indices[s];
            const float expected = i%S ? x : 0.5f*x + (s ? -1.f : 1.f);
            if (data[i] != expected && errors++ == 0) {
                fprintf(stderr, "repeat=%d seq=%d index=%d got=%g expected=%g\n", repeat, s, i%D, data[i], expected);
            }
        }
    }
    printf("%s ids=[%d,0] T=%d defer=%d mismatches=%d\n", control ? "separate-copy" : "default", indices[0], T, defer, errors);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return errors == 0;
}

int main(int argc, char ** argv) {
    bool hip = false, replay = true;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--hip")) {
            hip = true;
        } else if (!std::strcmp(argv[i], "--plain")) {
            replay = false;
        } else {
            fprintf(stderr, "usage: %s [--hip] [--plain]\n", argv[0]);
            return 2;
        }
    }
    ggml_cpu_init();
    ggml_backend_t backend = nullptr;
    if (hip) {
        const char * disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (disabled && std::atoi(disabled)) {
            fprintf(stderr, "unset GGML_CUDA_DISABLE_FUSION for the alias regression\n");
            return 2;
        }
        ggml_backend_load_all();
        auto dev = ggml_backend_dev_by_name("ROCm0");
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                !(backend = ggml_backend_dev_init(dev, nullptr))) {
            fprintf(stderr, "--hip requires ROCm0\n");
            return 1;
        }
    } else {
        backend = ggml_backend_cpu_init();
        GGML_ASSERT(backend);
    }
    printf("GDN cache alias test on %s, replay=%d\n", ggml_backend_name(backend), replay);
    bool ok = true;
    for (bool control : {true, false}) {
        for (bool short_step : {false, true}) {
            for (bool swap : {false, true}) {
                ok &= check(backend, control, short_step, swap, replay);
            }
        }
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
