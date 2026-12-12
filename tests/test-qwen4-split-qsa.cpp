// Standalone CPU or ROCm0 check of the split QSA gather against dense masked attention.
#include "models/qwen4exp-qsa.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

static void check_case(ggml_type kt, ggml_type vt, int streams, int per_seq, ggml_backend_t hip, float & max_error) {
    ggml_context * ctx = ggml_init({32u << 20, nullptr, false});
    constexpr int d = 64, heads = 2, width = d*heads, n_kv = 512, capacity = 768, n_sel = 256;
    const int nq = streams*per_seq;
    auto cache = [&](ggml_type type, int seed, ggml_tensor *& reference) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, d, heads, capacity, streams);
        std::vector<float> values(width*capacity*streams);
        for (int s = 0; s < streams; ++s) {
            for (int c = 0; c < capacity; ++c) {
                for (int i = 0; i < width; ++i) {
                    // Opposite slot signs, and poison rows in the gap between live length and capacity.
                    const float x = 0.25f + ((i*7 + c*seed) % 61)/128.0f;
                    values[(s*capacity + c)*width + i] = c >= n_kv ? 12.0f : (s == 0 ? x : -x);
                }
            }
        }
        ggml_quantize_chunk(type, values.data(), t->data, 0, capacity*streams, width, nullptr);
        ggml_get_type_traits(type)->to_float(t->data, values.data(), values.size());
        reference = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, heads, n_kv, streams);
        for (int s = 0; s < streams; ++s) {
            ggml_fp32_to_fp16_row(values.data() + s*capacity*width,
                    (ggml_fp16_t *) reference->data + s*n_kv*width, n_kv*width);
        }
        return t;
    };

    ggml_tensor * kr;
    ggml_tensor * vr;
    ggml_tensor * k = cache(kt, 11, kr);
    ggml_tensor * v = cache(vt, 17, vr);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, nq);
    ggml_tensor * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, nq);
    ggml_tensor * vis = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, per_seq, 1, streams);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, heads*2, per_seq, streams);
    for (int i = 0; i < ggml_nelements(q); ++i) {
        ((float *) q->data)[i] = ((i % 29) - 14) * 0.025f;
    }
    for (int t = 0; t < nq; ++t) {
        int32_t * row = (int32_t *) ids->data + t*n_sel;
        std::fill_n(row, n_sel, n_kv);
        const int last = (t < per_seq ? 490 : 90) + t;
        for (int i = 0; i < 8; ++i) {
            row[i] = 5 + i + t;
        }
        row[8] = last;
        row[9] = last + 1;
        ((float *) scores->data)[2*t] = 1.0f;
        ((float *) scores->data)[2*t + 1] = t % 2 == 0 ? -INFINITY : 1.0f;
        for (int c = 0; c < n_kv; ++c) {
            ((ggml_fp16_t *) vis->data)[t*n_kv + c] = ggml_fp32_to_fp16(c <= last ? 0.0f : -INFINITY);
        }
    }
    ggml_context * target = hip ? ggml_init({2u << 20, nullptr, true}) : ctx;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> uploads;
    auto input = [&](ggml_tensor * src) {
        if (!hip) {
            return src;
        }
        ggml_tensor * dst = ggml_dup_tensor(target, src);
        uploads.emplace_back(src, dst);
        return dst;
    };
    auto live = [&](ggml_tensor * t) {
        return ggml_view_4d(target, t, d, heads, n_kv, streams, t->nb[1], t->nb[2], t->nb[3], 0);
    };
    ggml_tensor * indices = input(ids);
    ggml_tensor * top = input(scores);
    ggml_tensor * visible = input(vis);
    ggml_tensor * rows = ggml_qsa_select(target, indices, top, visible, nullptr, 4, GGML_QSA_SELECT_ROWS);
    ggml_tensor * mask = ggml_qsa_select(target, indices, top, visible, nullptr, 4, GGML_QSA_SELECT_MASK);
    ggml_tensor * ks;
    ggml_tensor * vs;
    qwen4_qsa_gather(target, rows, streams, live(input(k)), live(input(v)), ks, vs);
    for (auto * t : {ks, vs}) {
        GGML_ASSERT(t->ne[0] == d && t->ne[1] == heads && t->ne[2] == n_sel && t->ne[3] == nq);
        GGML_ASSERT(t->nb[3] == n_sel*width*sizeof(ggml_fp16_t) && ggml_is_contiguous(t));
    }
    auto attn = [](ggml_context * c, ggml_tensor * qt, ggml_tensor * key, ggml_tensor * val, ggml_tensor * m) {
        return ggml_flash_attn_ext(c, ggml_permute(c, qt, 0, 2, 1, 3), ggml_permute(c, key, 0, 2, 1, 3),
                ggml_permute(c, val, 0, 2, 1, 3), m, 0.125f, 0, 0);
    };
    ggml_tensor * dense_mask = ggml_qsa_select(ctx, ids, scores, vis, nullptr, 4, GGML_QSA_SELECT_DENSE);
    ggml_tensor * dense = attn(ctx, q, kr, vr, ggml_reshape_4d(ctx, dense_mask, n_kv, per_seq, 1, streams));
    ggml_tensor * sparse = attn(target, ggml_reshape_4d(target, input(q), d, heads*2, 1, nq), ks, vs,
            ggml_reshape_4d(target, mask, n_sel, 1, 1, nq));
    ggml_cgraph * ref_graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(ref_graph, dense);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, ref_graph, 2) == GGML_STATUS_SUCCESS);

    ggml_cgraph * gf = ggml_new_graph(target);
    ggml_build_forward_expand(gf, sparse);
    ggml_backend_buffer_t buffer = nullptr;
    if (hip) {
        buffer = ggml_backend_alloc_ctx_tensors(target, hip);
        GGML_ASSERT(buffer && !ggml_backend_buffer_is_host(buffer));
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (!ggml_backend_dev_supports_op(ggml_backend_get_device(hip), node)) {
                GGML_ABORT("ROCm0 does not support %s (K=%s V=%s streams=%d per_seq=%d)",
                        ggml_op_desc(node), ggml_type_name(kt), ggml_type_name(vt), streams, per_seq);
            }
        }
        // Poison unwritten outputs. Submit directly to ROCm0 without a scheduler or fallback.
        ggml_backend_buffer_clear(buffer, 0xff);
        for (const auto & upload : uploads) {
            ggml_backend_tensor_set(upload.second, upload.first->data, 0, ggml_nbytes(upload.first));
        }
        GGML_ASSERT(ggml_backend_graph_compute(hip, gf) == GGML_STATUS_SUCCESS);
    } else {
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);
    }
    auto read = [&](ggml_tensor * t, void * data) {
        if (hip) {
            ggml_backend_tensor_get(t, data, 0, ggml_nbytes(t));
        } else {
            std::memcpy(data, t->data, ggml_nbytes(t));
        }
    };
    auto check = [&](const char * name, int i, float got, float ref, float tolerance) {
        const float error = std::abs(got - ref);
        if (!std::isfinite(error) || error >= tolerance) {
            GGML_ABORT("%s %s[%d] got %g expected %g (tolerance %g K=%s V=%s streams=%d per_seq=%d)",
                    hip ? "ROCm0" : "CPU", name, i, got, ref, tolerance, ggml_type_name(kt), ggml_type_name(vt), streams, per_seq);
        }
        max_error = std::max(max_error, error);
    };
    auto check_gather = [&](const char * name, ggml_tensor * gathered, ggml_tensor * reference) {
        std::vector<ggml_fp16_t> values(ggml_nelements(gathered));
        read(gathered, values.data());
        for (int j = 0; j < nq*n_sel; ++j) {
            const int cell = ((const int32_t *) ids->data)[j];
            const int stream = j/(n_sel*per_seq);
            const int offset = (stream*n_kv + (cell < n_kv ? cell : 0))*width;
            for (int i = 0; i < width; ++i) {
                const float ref = ggml_fp16_to_fp32(((const ggml_fp16_t *) reference->data)[offset + i]);
                check(name, j*width + i, ggml_fp16_to_fp32(values[j*width + i]), ref, 0.0005f);
            }
        }
    };
    check_gather("K", ks, kr);
    check_gather("V", vs, vr);
    GGML_ASSERT(ggml_nelements(dense) == ggml_nelements(sparse));
    std::vector<float> output(ggml_nelements(sparse));
    read(sparse, output.data());
    for (int i = 0; i < ggml_nelements(dense); ++i) {
        check("attention", i, output[i], ((const float *) dense->data)[i], 0.002f);
        GGML_ASSERT(i < width*2*per_seq ? output[i] > 0 : output[i] < 0);
    }
    if (hip) {
        ggml_backend_buffer_free(buffer);
        ggml_free(target);
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--hip") != 0)) {
        fprintf(stderr, "usage: %s [--hip]\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    ggml_backend_t hip = nullptr;
    if (argc == 2) {
        ggml_backend_load_all();
        ggml_backend_dev_t dev = ggml_backend_dev_by_name("ROCm0");
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                !(hip = ggml_backend_dev_init(dev, nullptr))) {
            fprintf(stderr, "Qwen4 QSA: --hip requires ROCm0\n");
            return 1;
        }
        printf("Qwen4 QSA: ROCm0 (%s) against dense CPU reference\n", ggml_backend_dev_description(dev));
    }
    float max_error = 0;
    for (const auto kt : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (const auto vt : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
            for (int streams : {1, 2}) {
                for (int n : {1, 2, 3, 4}) {
                    check_case(kt, vt, streams, n, hip, max_error);
                }
            }
        }
    }
    printf("Qwen4 QSA: 32 %s gather and dense attention comparisons passed (max abs error %g)\n",
            hip ? "ROCm0" : "CPU", max_error);
    if (hip) {
        ggml_backend_free(hip);
    }
}
