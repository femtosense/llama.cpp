#include "common.cuh"

// sparse attention with a near window (inkling2), see ggml_compute_forward_near_cells and ggml_compute_forward_far_mask
bool ggml_cuda_op_near_cells_supported(const ggml_tensor * op);
void ggml_cuda_op_near_cells(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_op_far_mask_supported(const ggml_tensor * op);
void ggml_cuda_op_far_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
