#pragma once

#include "ggml.h"

// QSA row numbers are local to each stream. The physical stride spans the full cache, even at partial context.
static inline void qwen4_qsa_gather(
        ggml_context * ctx, ggml_tensor * rows, int streams, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor *& k_sel, ggml_tensor *& v_sel) {
    const int64_t n_sel = rows->ne[0];
    const int64_t n_q   = rows->ne[1];
    GGML_ASSERT(streams == 1 || (streams == 2 && n_q % 2 == 0 && k->ne[3] == 2 && v->ne[3] == 2));
    ggml_tensor * idx = streams == 1 ? ggml_reshape_1d(ctx, rows, n_sel*n_q)
                                    : ggml_reshape_2d(ctx, rows, n_sel*(n_q/streams), streams);

    const auto gather = [&](ggml_tensor * kv) {
        const int64_t width = kv->ne[0]*kv->ne[1];
        ggml_tensor * cells = streams == 1 ? ggml_view_2d(ctx, kv, width, kv->ne[2], kv->nb[2], 0)
                                           : ggml_view_3d(ctx, kv, width, kv->ne[2], streams, kv->nb[2], kv->nb[3], 0);
        // The GPU can fuse GET_ROWS and the cast, writing f16 directly.
        return ggml_cast(ctx, ggml_get_rows(ctx, cells, idx), GGML_TYPE_F16);
    };
    k_sel = gather(k);
    v_sel = gather(v);
    k_sel = ggml_reshape_4d(ctx, k_sel, k->ne[0], k->ne[1], n_sel, n_q);
    v_sel = ggml_reshape_4d(ctx, v_sel, v->ne[0], v->ne[1], n_sel, n_q);
}
