// Standalone CPU check of the split QSA gather against dense masked attention.
#include "models/qwen4exp-qsa.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static void check_case(ggml_type kt, ggml_type vt, int streams, int per_seq) {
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
        return ggml_view_4d(ctx, t, d, heads, n_kv, streams, t->nb[1], t->nb[2], t->nb[3], 0);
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
    auto select = [&](ggml_qsa_select_mode mode) { return ggml_qsa_select(ctx, ids, scores, vis, nullptr, 4, mode); };
    ggml_tensor * rows = select(GGML_QSA_SELECT_ROWS);
    ggml_tensor * mask = select(GGML_QSA_SELECT_MASK);
    ggml_tensor * ks;
    ggml_tensor * vs;
    qwen4_qsa_gather(ctx, rows, streams, k, v, ks, vs);
    for (auto * t : {ks, vs}) {
        GGML_ASSERT(t->ne[0] == d && t->ne[1] == heads && t->ne[2] == n_sel && t->ne[3] == nq);
        GGML_ASSERT(t->nb[3] == n_sel*width*sizeof(ggml_fp16_t) && ggml_is_contiguous(t));
    }
    auto attn = [&](ggml_tensor * qt, ggml_tensor * key, ggml_tensor * val, ggml_tensor * m) {
        return ggml_flash_attn_ext(ctx, ggml_permute(ctx, qt, 0, 2, 1, 3), ggml_permute(ctx, key, 0, 2, 1, 3),
                ggml_permute(ctx, val, 0, 2, 1, 3), m, 0.125f, 0, 0);
    };
    ggml_tensor * dense = attn(q, kr, vr, ggml_reshape_4d(ctx, select(GGML_QSA_SELECT_DENSE), n_kv, per_seq, 1, streams));
    ggml_tensor * sparse = attn(ggml_reshape_4d(ctx, q, d, heads*2, 1, nq), ks, vs, ggml_reshape_4d(ctx, mask, n_sel, 1, 1, nq));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dense);
    ggml_build_forward_expand(gf, sparse);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, gf, 2) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_nelements(dense) == ggml_nelements(sparse));
    for (int i = 0; i < ggml_nelements(dense); ++i) {
        const float ref = ((const float *) dense->data)[i];
        const float got = ((const float *) sparse->data)[i];
        GGML_ASSERT(std::abs(got - ref) < 0.002f);
        GGML_ASSERT(i < width*2*per_seq ? got > 0 : got < 0);
    }
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();
    for (const auto kt : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (const auto vt : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
            for (int streams : {1, 2}) {
                for (int n : {1, 2, 3, 4}) {
                    check_case(kt, vt, streams, n);
                }
            }
        }
    }
    puts("Qwen4 QSA: 32 CPU gather and dense attention comparisons passed");
}
