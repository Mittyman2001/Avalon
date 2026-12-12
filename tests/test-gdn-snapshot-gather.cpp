// Standalone K=4 GDN snapshot check. Use --hip to exercise ROCm graph fusions.
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

static bool check(ggml_backend_t backend, int tokens, int cells) {
    constexpr int S = 128, H = 32, D = S*S*H, width = S*H, K = 4, seqs = 2;
    const int head = cells == seqs ? 0 : 1;
    const int written = std::min(tokens, K);
    const int scores = width*tokens*seqs;
    const int32_t cases[][seqs] = {
        {head, head},
        {head + 1, head},
        {head + 3*cells + 1, head + cells},
        {head + 2*cells, head},
        {head, head + 1},
    };

    std::vector<float> initial(D*cells*K);
    for (int r = 0; r < cells*K; ++r) {
        std::fill_n(initial.data() + r*D, D, float(r - head));
    }

    // With k=e0, gate=0 and beta=1/2, each column's first element becomes (x + v)/2.
    std::vector<float> keys(scores), values(scores), rates(H*tokens*seqs, 0.5f);
    for (int i = 0; i < scores; i += S) {
        keys[i] = 1.0f;
        std::fill_n(values.data() + i, S, i < scores/2 ? 32.0f : -32.0f);
    }

    std::vector<std::vector<float>> references;
    bool ok = true;
    for (bool control : {true, false}) {
        ggml_context * ctx = ggml_init({2u << 20, nullptr, true});
        GGML_ASSERT(ctx);
        auto * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, cells*K);
        auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seqs);
        ggml_set_input(ids);
        auto * state = ggml_reshape_4d(ctx, ggml_get_rows(ctx, cache, ids), S, S, H, seqs);
        auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, tokens, seqs);
        auto * k = ggml_dup_tensor(ctx, q);
        auto * v = ggml_dup_tensor(ctx, q);
        auto * gate = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, tokens, seqs);
        auto * beta = ggml_dup_tensor(ctx, gate);
        auto * gdn = ggml_gated_delta_net(ctx, q, k, v, gate, beta, state, K);
        if (control) {
            ggml_set_output(gdn);
        }
        const size_t row = D*sizeof(float);
        auto * tail = ggml_view_3d(ctx, gdn, D, seqs, written, row, seqs*row, scores*sizeof(float));
        auto * dst = ggml_view_3d(ctx, cache, D, seqs, written, row, cells*row, head*row);
        GGML_ASSERT(ggml_is_contiguous(tail));
        auto * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, dst));
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buffer);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            GGML_ASSERT(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), ggml_graph_node(gf, i)));
        }
        ggml_backend_buffer_clear(buffer, 0);
        ggml_backend_tensor_set(q, keys.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, keys.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(beta, rates.data(), 0, ggml_nbytes(beta));

        size_t index = 0;
        for (const auto & indices : cases) {
            ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
            ggml_backend_tensor_set(cache, initial.data(), 0, ggml_nbytes(cache));
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> result(initial.size() + scores);
            ggml_backend_tensor_get(cache, result.data(), 0, ggml_nbytes(cache));
            ggml_backend_tensor_get(gdn, result.data() + initial.size(), 0, scores*sizeof(float));

            if (control) {
                // Check snapshot order, untouched planes and padding independently of the fused path.
                for (int r = 0; r < cells*K; ++r) {
                    const int slot = r/cells;
                    const int s = r%cells - head;
                    const bool updated = slot < written && s >= 0 && s < seqs;
                    const float x = initial[(updated ? indices[s] : r)*D];
                    float y = x;
                    if (updated) {
                        for (int t = 0; t < tokens - slot; ++t) {
                            y = (y + values[s*tokens*width + t*width])*0.5f;
                        }
                    }
                    for (int i = 0; i < D; ++i) {
                        const float expected = i%S ? x : y;
                        if (result[r*D + i] != expected) {
                            fprintf(stderr, "control T=%d cells=%d ids=[%d,%d] row=%d i=%d got=%g expected=%g\n",
                                    tokens, cells, indices[0], indices[1], r, i, result[r*D + i], expected);
                            ok = false;
                            break;
                        }
                    }
                }
                references.push_back(std::move(result));
            } else {
                const auto & ref = references[index];
                for (size_t i = 0; i < result.size(); ++i) {
                    if (result[i] != ref[i]) {
                        fprintf(stderr, "T=%d cells=%d ids=[%d,%d] index=%zu got=%g control=%g\n",
                                tokens, cells, indices[0], indices[1], i, result[i], ref[i]);
                        ok = false;
                        break;
                    }
                }
            }
            ++index;
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    printf("K=%d T=%d cells=%d %s\n", K, tokens, cells, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    const bool hip = argc == 2 && !std::strcmp(argv[1], "--hip");
    if (argc != 1 && !hip) {
        fprintf(stderr, "usage: %s [--hip]\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    ggml_backend_t backend = nullptr;
    if (hip) {
        const char * disabled = std::getenv("GGML_CUDA_DISABLE_FUSION");
        if (disabled && std::atoi(disabled)) {
            fprintf(stderr, "unset GGML_CUDA_DISABLE_FUSION for the snapshot test\n");
            return 2;
        }
        const char * gather = std::getenv("GGML_CUDA_GDN_GATHER_FIRST");
        printf("GGML_CUDA_GDN_GATHER_FIRST=%s\n", gather ? gather : "unset");
        ggml_backend_load_all();
        auto dev = ggml_backend_dev_by_name("ROCm0");
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                !(backend = ggml_backend_dev_init(dev, nullptr))) {
            fprintf(stderr, "--hip requires ROCm0\n");
            return 1;
        }
    } else {
        backend = ggml_backend_cpu_init();
    }
    GGML_ASSERT(backend);
    bool ok = true;
    for (int cells : {2, 4}) {
        for (int tokens : {1, 2, 4, 6}) {
            ok &= check(backend, tokens, cells);
        }
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
