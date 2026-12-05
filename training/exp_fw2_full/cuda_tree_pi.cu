// cuda_tree_pi.cu: LightGBM 数値決定木に対する機械イプシロン精度 (~1e-16) 厳密等価 CUDA Differential Tree Permutation Importance エンジン
// コンパイル: nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC cuda_tree_pi.cu -o libcuda_tree_pi.so
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err));                                  \
            return (int)err;                                                   \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_CLEANUP(call, ctx_ptr)                                      \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err));                                  \
            ctp_destroy((void*)(ctx_ptr));                                     \
            return (int)err;                                                   \
        }                                                                      \
    } while (0)

struct TreeCtx {
    int64_t N;
    int32_t n_cols;
    int32_t n_trees;
    int32_t n_nodes;
    int32_t n_leaves;

    float* d_X_colmajor;    // [n_cols * N] (列優先: feat * N + row)
    double* d_base_sc;      // [N]
    double* d_out_sc;       // [N]
    float* d_col_perm;      // [N]

    int32_t* d_tree_root;   // [n_trees]
    int32_t* d_feat;        // [n_nodes]
    double* d_thresh;       // [n_nodes]
    int32_t* d_left;        // [n_nodes] (>=0: node, <0: ~leaf_idx)
    int32_t* d_right;       // [n_nodes]
    uint8_t* d_def_left;    // [n_nodes]
    double* d_leaf_val;     // [n_leaves]
    int32_t* d_tree_list;   // [n_trees] (一時リスト用)
};

__device__ __forceinline__ double eval_one_tree(
    int32_t root,
    int64_t row,
    int64_t N,
    const float* __restrict__ X_cm,
    const int32_t* __restrict__ feat,
    const double* __restrict__ thresh,
    const int32_t* __restrict__ left,
    const int32_t* __restrict__ right,
    const uint8_t* __restrict__ def_left,
    const double* __restrict__ leaf_val,
    int32_t override_col,
    float override_val
) {
    int32_t node = root;
    while (node >= 0) {
        int32_t f = feat[node];
        float vf = (f == override_col) ? override_val : X_cm[(int64_t)f * N + row];
        double v = (double)vf;
        if (isnan(v)) {
            node = def_left[node] ? left[node] : right[node];
        } else {
            node = (v <= thresh[node]) ? left[node] : right[node];
        }
    }
    return leaf_val[~node];
}

__global__ void eval_all_trees_kernel(
    int64_t N,
    int32_t n_trees,
    const float* __restrict__ X_cm,
    const int32_t* __restrict__ tree_root,
    const int32_t* __restrict__ feat,
    const double* __restrict__ thresh,
    const int32_t* __restrict__ left,
    const int32_t* __restrict__ right,
    const uint8_t* __restrict__ def_left,
    const double* __restrict__ leaf_val,
    double* __restrict__ out_sc
) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    double acc = 0.0;
    for (int32_t t = 0; t < n_trees; ++t) {
        acc += eval_one_tree(tree_root[t], row, N, X_cm, feat, thresh, left, right, def_left, leaf_val, -1, 0.0f);
    }
    out_sc[row] = acc;
}

__global__ void eval_col_diff_kernel(
    int64_t N,
    int32_t col_j,
    int32_t n_used_trees,
    const int32_t* __restrict__ tree_list,
    const float* __restrict__ X_cm,
    const float* __restrict__ col_perm,
    const double* __restrict__ base_sc,
    const int32_t* __restrict__ tree_root,
    const int32_t* __restrict__ feat,
    const double* __restrict__ thresh,
    const int32_t* __restrict__ left,
    const int32_t* __restrict__ right,
    const uint8_t* __restrict__ def_left,
    const double* __restrict__ leaf_val,
    double* __restrict__ out_sc
) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float orig_v = X_cm[(int64_t)col_j * N + row];
    float perm_v = col_perm[row];
    // 値が完全一致 (または両方 NaN) なら差分 0 で即リターン
    bool same = (orig_v == perm_v) || (isnan(orig_v) && isnan(perm_v));
    if (same) {
        out_sc[row] = base_sc[row];
        return;
    }
    double diff = 0.0;
    for (int32_t i = 0; i < n_used_trees; ++i) {
        int32_t root = tree_root[tree_list[i]];
        double old_v = eval_one_tree(root, row, N, X_cm, feat, thresh, left, right, def_left, leaf_val, -1, 0.0f);
        double new_v = eval_one_tree(root, row, N, X_cm, feat, thresh, left, right, def_left, leaf_val, col_j, perm_v);
        diff += (new_v - old_v);
    }
    out_sc[row] = base_sc[row] + diff;
}

extern "C" {

int ctp_destroy(void* vctx);

int ctp_create(
    int64_t N,
    int32_t n_cols,
    const float* h_X_colmajor,
    int32_t n_trees,
    int32_t n_nodes,
    int32_t n_leaves,
    const int32_t* h_tree_root,
    const int32_t* h_feat,
    const double* h_thresh,
    const int32_t* h_left,
    const int32_t* h_right,
    const uint8_t* h_def_left,
    const double* h_leaf_val,
    double* h_base_sc_out,
    void** ctx_out
) {
    if (!ctx_out || N <= 0 || n_cols <= 0 || n_trees <= 0 || n_leaves <= 0 || n_nodes < 0) {
        return (int)cudaErrorInvalidValue;
    }
    *ctx_out = nullptr;
    TreeCtx* ctx = new TreeCtx();
    ctx->N = N;
    ctx->n_cols = n_cols;
    ctx->n_trees = n_trees;
    ctx->n_nodes = n_nodes;
    ctx->n_leaves = n_leaves;

    size_t x_bytes = (size_t)N * (size_t)n_cols * sizeof(float);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_X_colmajor, x_bytes), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_base_sc, (size_t)N * sizeof(double)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_out_sc, (size_t)N * sizeof(double)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_col_perm, (size_t)N * sizeof(float)), ctx);

    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_tree_root, (size_t)n_trees * sizeof(int32_t)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_feat, (size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(int32_t)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_thresh, (size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(double)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_left, (size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(int32_t)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_right, (size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(int32_t)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_def_left, (size_t)(n_nodes > 0 ? n_nodes : 1) * sizeof(uint8_t)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_leaf_val, (size_t)n_leaves * sizeof(double)), ctx);
    CUDA_CHECK_CLEANUP(cudaMalloc(&ctx->d_tree_list, (size_t)n_trees * sizeof(int32_t)), ctx);

    CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_X_colmajor, h_X_colmajor, x_bytes, cudaMemcpyHostToDevice), ctx);
    CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_tree_root, h_tree_root, (size_t)n_trees * sizeof(int32_t), cudaMemcpyHostToDevice), ctx);
    if (n_nodes > 0) {
        CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_feat, h_feat, (size_t)n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice), ctx);
        CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_thresh, h_thresh, (size_t)n_nodes * sizeof(double), cudaMemcpyHostToDevice), ctx);
        CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_left, h_left, (size_t)n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice), ctx);
        CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_right, h_right, (size_t)n_nodes * sizeof(int32_t), cudaMemcpyHostToDevice), ctx);
        CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_def_left, h_def_left, (size_t)n_nodes * sizeof(uint8_t), cudaMemcpyHostToDevice), ctx);
    }
    CUDA_CHECK_CLEANUP(cudaMemcpy(ctx->d_leaf_val, h_leaf_val, (size_t)n_leaves * sizeof(double), cudaMemcpyHostToDevice), ctx);

    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    eval_all_trees_kernel<<<blocks, threads>>>(
        N, n_trees, ctx->d_X_colmajor, ctx->d_tree_root,
        ctx->d_feat, ctx->d_thresh, ctx->d_left, ctx->d_right, ctx->d_def_left, ctx->d_leaf_val,
        ctx->d_base_sc
    );
    CUDA_CHECK_CLEANUP(cudaGetLastError(), ctx);
    CUDA_CHECK_CLEANUP(cudaMemcpy(h_base_sc_out, ctx->d_base_sc, (size_t)N * sizeof(double), cudaMemcpyDeviceToHost), ctx);
    *ctx_out = (void*)ctx;
    return 0;
}

int ctp_eval_col(
    void* vctx,
    int32_t col_j,
    int32_t n_used_trees,
    const int32_t* h_tree_list,
    const float* h_col_perm,
    double* h_out_sc
) {
    TreeCtx* ctx = (TreeCtx*)vctx;
    if (!ctx || col_j < 0 || col_j >= ctx->n_cols || n_used_trees < 0 || n_used_trees > ctx->n_trees) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_used_trees == 0) {
        CUDA_CHECK(cudaMemcpy(h_out_sc, ctx->d_base_sc, (size_t)ctx->N * sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    }
    CUDA_CHECK(cudaMemcpy(ctx->d_tree_list, h_tree_list, (size_t)n_used_trees * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_col_perm, h_col_perm, (size_t)ctx->N * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (int)((ctx->N + threads - 1) / threads);
    eval_col_diff_kernel<<<blocks, threads>>>(
        ctx->N, col_j, n_used_trees, ctx->d_tree_list,
        ctx->d_X_colmajor, ctx->d_col_perm, ctx->d_base_sc,
        ctx->d_tree_root, ctx->d_feat, ctx->d_thresh, ctx->d_left, ctx->d_right, ctx->d_def_left, ctx->d_leaf_val,
        ctx->d_out_sc
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out_sc, ctx->d_out_sc, (size_t)ctx->N * sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

int ctp_destroy(void* vctx) {
    if (!vctx) return 0;
    TreeCtx* ctx = (TreeCtx*)vctx;
    cudaFree(ctx->d_X_colmajor);
    cudaFree(ctx->d_base_sc);
    cudaFree(ctx->d_out_sc);
    cudaFree(ctx->d_col_perm);
    cudaFree(ctx->d_tree_root);
    cudaFree(ctx->d_feat);
    cudaFree(ctx->d_thresh);
    cudaFree(ctx->d_left);
    cudaFree(ctx->d_right);
    cudaFree(ctx->d_def_left);
    cudaFree(ctx->d_leaf_val);
    cudaFree(ctx->d_tree_list);
    delete ctx;
    return 0;
}

}  // extern "C"
