#include "near-far.cuh"

#define CUDA_NEAR_FAR_BLOCK_SIZE 256

// one thread per cell and query: the cell at distance d < n_near takes slot d, the highest cell of a distance wins
static __global__ void near_cells_kernel(
        const float * cell_pos, const float * q_pos, int32_t * dst, const int64_t n_kv, const int64_t n_near, const int64_t n_tps,
        const int64_t sc0, const int64_t sc3, const int64_t sq0, const int64_t sq3) {
    const int64_t j  = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    const int64_t is = blockIdx.z;
    if (j >= n_kv) {
        return;
    }

    const float p = cell_pos[j*sc0 + is*sc3];
    const float q = q_pos[it*sq0 + is*sq3];
    if (p < 0.0f || p > q) {
        return;
    }
    const int64_t d = (int64_t) (q - p);
    if (d < n_near) {
        atomicMax(dst + (is*n_tps + it)*n_near + d, (int32_t) j);
    }
}

// 0 for the visible cells that are not near, -inf elsewhere; two cells per thread
static __global__ void far_mask_kernel(
        const float * cell_pos, const float * q_pos, const int32_t * near, half * dst, const int64_t n_kv, const int64_t n_near,
        const int64_t n_tps, const int64_t sc0, const int64_t sc3, const int64_t sq0, const int64_t sq3) {
    const int64_t j0 = 2*(int64_t(blockIdx.x)*blockDim.x + threadIdx.x);
    const int64_t it = blockIdx.y;
    const int64_t is = blockIdx.z;
    if (j0 >= n_kv) {
        return;
    }

    const int64_t   row  = is*n_tps + it;
    const float     q    = q_pos[it*sq0 + is*sq3];
    const int32_t * nrow = near + row*n_near;
    half          * mrow = dst  + row*n_kv;

    half m[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int64_t j = j0 + i;
        bool far = false;
        if (j < n_kv) {
            const float p = cell_pos[j*sc0 + is*sc3];
            far = p >= 0.0f && p <= q;
            if (far) {
                const int64_t d = (int64_t) (q - p);
                far = d >= n_near || nrow[d] != j;
            }
        }
        m[i] = __float2half(far ? 0.0f : -INFINITY);
    }
    if (j0 + 1 < n_kv && n_kv % 2 == 0) {
        *(half2 *) (mrow + j0) = make_half2(m[0], m[1]);
    } else {
        mrow[j0] = m[0];
        if (j0 + 1 < n_kv) {
            mrow[j0 + 1] = m[1];
        }
    }
}

static bool near_far_srcs_ok(const ggml_tensor * op) {
    const ggml_tensor * cell_pos = op->src[0];
    const ggml_tensor * q_pos    = op->src[1];
    return cell_pos != nullptr && q_pos != nullptr && cell_pos->type == GGML_TYPE_F32 && q_pos->type == GGML_TYPE_F32 &&
        cell_pos->ne[1] == 1 && cell_pos->ne[2] == 1 && q_pos->ne[1] == 1 && q_pos->ne[2] == 1 &&
        cell_pos->nb[0] % sizeof(float) == 0 && cell_pos->nb[3] % sizeof(float) == 0 &&
        q_pos->nb[0] % sizeof(float) == 0 && q_pos->nb[3] % sizeof(float) == 0 &&
        op->ne[1] == q_pos->ne[0] && op->ne[2] == 1 && op->ne[3] == q_pos->ne[3] && op->ne[3] == cell_pos->ne[3] &&
        ggml_is_contiguous(op);
}

bool ggml_cuda_op_near_cells_supported(const ggml_tensor * op) {
    return near_far_srcs_ok(op) && op->type == GGML_TYPE_I32;
}

bool ggml_cuda_op_far_mask_supported(const ggml_tensor * op) {
    const ggml_tensor * near = op->src[2];
    return near_far_srcs_ok(op) && op->type == GGML_TYPE_F16 && op->ne[0] == op->src[0]->ne[0] &&
        near != nullptr && near->type == GGML_TYPE_I32 && ggml_is_contiguous(near) &&
        near->ne[1] == op->ne[1] && near->ne[2] == 1 && near->ne[3] == op->ne[3];
}

void ggml_cuda_op_near_cells(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cell_pos = dst->src[0];
    const ggml_tensor * q_pos    = dst->src[1];
    GGML_ASSERT(ggml_cuda_op_near_cells_supported(dst));

    const int64_t n_kv  = cell_pos->ne[0];
    const int64_t n_tps = dst->ne[1];
    const size_t  sf    = sizeof(float);

    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0xFF, ggml_nbytes(dst), stream)); // -1
    if (n_kv == 0) {
        return;
    }

    const dim3 grid((n_kv + CUDA_NEAR_FAR_BLOCK_SIZE - 1)/CUDA_NEAR_FAR_BLOCK_SIZE, n_tps, dst->ne[3]);
    near_cells_kernel<<<grid, CUDA_NEAR_FAR_BLOCK_SIZE, 0, stream>>>(
        (const float *) cell_pos->data, (const float *) q_pos->data, (int32_t *) dst->data, n_kv, dst->ne[0], n_tps,
        cell_pos->nb[0]/sf, cell_pos->nb[3]/sf, q_pos->nb[0]/sf, q_pos->nb[3]/sf);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_far_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cell_pos = dst->src[0];
    const ggml_tensor * q_pos    = dst->src[1];
    const ggml_tensor * near     = dst->src[2];
    GGML_ASSERT(ggml_cuda_op_far_mask_supported(dst));

    const int64_t n_kv  = dst->ne[0];
    const int64_t n_tps = dst->ne[1];
    const size_t  sf    = sizeof(float);
    if (n_kv == 0 || ggml_nelements(dst) == 0) {
        return;
    }

    const int64_t n_pairs = (n_kv + 1)/2;
    const dim3 grid((n_pairs + CUDA_NEAR_FAR_BLOCK_SIZE - 1)/CUDA_NEAR_FAR_BLOCK_SIZE, n_tps, dst->ne[3]);
    far_mask_kernel<<<grid, CUDA_NEAR_FAR_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) cell_pos->data, (const float *) q_pos->data, (const int32_t *) near->data, (half *) dst->data,
        n_kv, near->ne[0], n_tps, cell_pos->nb[0]/sf, cell_pos->nb[3]/sf, q_pos->nb[0]/sf, q_pos->nb[3]/sf);
    CUDA_CHECK(cudaGetLastError());
}
