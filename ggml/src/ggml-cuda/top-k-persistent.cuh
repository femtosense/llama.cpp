#pragma once

#include "common.cuh"

// exact top-k of each row of a contiguous f32 matrix with one cooperative group of CTAs per row, for long rows
// dst gets the k columns of each row in ascending order, ties at the threshold are taken from the lowest columns
// returns false (and does nothing) if the device or the shape is not supported
bool ggml_cuda_top_k_persistent(ggml_cuda_pool & pool, const float * src, int32_t * dst, int64_t ncols, int64_t nrows, int64_t k,
        cudaStream_t stream);
