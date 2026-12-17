// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Exact top-k of long rows with one cooperative group of CTAs per row, derived from vLLM's persistent top-k
// (csrc/persistent_topk.cuh, itself adapted from https://github.com/flashinfer-ai/flashinfer/pull/2215): each CTA keeps
// its chunk of the row in shared memory as ordered keys, the group finds the k-th largest key in 4 radix rounds of
// 8 bits over global histograms with inter-CTA barriers. Changes: the selected columns are written in ascending
// order and ties at the threshold are taken from the lowest columns, so the result is deterministic; warp-aggregated
// histogram atomics, fused first round, warp scans; ggml types and launch.

#include "top-k-persistent.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#define TOP_K_PERSISTENT_THREADS 512
#define TOP_K_PERSISTENT_RADIX   256
#define TOP_K_PERSISTENT_MAX_CTAS 128

// below this chunk size per CTA more CTAs only add barrier traffic
#define TOP_K_PERSISTENT_MIN_CHUNK 8192

struct top_k_persistent_state {
    uint32_t histogram[3][TOP_K_PERSISTENT_RADIX]; // one per round, triple buffered
    int      arrival;                              // barrier counter, monotonic within a launch
    int      pad[31];
    uint32_t n_gt[TOP_K_PERSISTENT_MAX_CTAS];      // per CTA: keys above the threshold
    uint32_t n_eq[TOP_K_PERSISTENT_MAX_CTAS];      // per CTA: keys at the threshold
};

static __device__ __forceinline__ uint32_t top_k_persistent_key(const float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

static __device__ __forceinline__ void top_k_persistent_barrier(int * arrival, const int target) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(arrival), "r"(1) : "memory");
        int value;
        do {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(value) : "l"(arrival) : "memory");
        } while (value < target);
    }
    __syncthreads();
#else
    GGML_UNUSED_VARS(arrival, target);
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
}

// adds the radix bins of a warp's keys to the shared histogram, lanes with the same bin add once
static __device__ __forceinline__ void top_k_persistent_hist_add(uint32_t * histogram, const bool active, const uint32_t bin) {
    const uint32_t peers = __match_any_sync(0xFFFFFFFF, active ? bin : TOP_K_PERSISTENT_RADIX);
    if (active && (threadIdx.x % WARP_SIZE) == __ffs(peers) - 1) {
        atomicAdd(&histogram[bin], __popc(peers));
    }
}

// grid: n_groups*ctas CTAs; group g handles rows g, g + n_groups, ...; CTA c of a group owns columns [c*chunk, (c+1)*chunk)
// and warp w of a CTA the contiguous part [w*warp_cols, (w+1)*warp_cols) of them for the ordered output
template <int nthreads>
__launch_bounds__(nthreads)
static __global__ void top_k_persistent_kernel(
        const float * __restrict__ src, int32_t * __restrict__ dst, top_k_persistent_state * __restrict__ states,
        const int ncols, const int64_t nrows, const int k, const int chunk, const int ctas, const bool vec) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    constexpr int nwarps = nthreads / WARP_SIZE;
    static_assert(TOP_K_PERSISTENT_RADIX % WARP_SIZE == 0 && TOP_K_PERSISTENT_RADIX <= nthreads, "bad radix");

    extern __shared__ uint32_t keys[];
    __shared__ uint32_t histogram[TOP_K_PERSISTENT_RADIX];
    __shared__ uint32_t warp_tot[nwarps];
    __shared__ uint32_t warp_gt[nwarps];
    __shared__ uint32_t warp_eq[nwarps];
    __shared__ uint32_t sel_bin;
    __shared__ uint32_t sel_rank;

    const int tid      = threadIdx.x;
    const int lane     = tid % WARP_SIZE;
    const int warp     = tid / WARP_SIZE;
    const int group    = blockIdx.x / ctas;
    const int cta      = blockIdx.x % ctas;
    const int n_groups = gridDim.x / ctas;

    top_k_persistent_state * state = states + group;

    const int col0      = cta*chunk;
    const int ncols_cta = max(0, min(chunk, ncols - col0));
    const int warp_cols = (ncols_cta + nwarps - 1) / nwarps;
    const int wcol0     = min(warp*warp_cols, ncols_cta);
    const int wcol1     = min(wcol0 + warp_cols, ncols_cta);

    int phase = 0; // barriers passed
    int round = 0; // radix rounds passed, selects the histogram buffer

    for (int64_t row = group; row < nrows; row += n_groups) {
        const float * row_src = src + row*ncols + col0;
        int32_t     * row_dst = dst + row*k;

        for (int i = tid; i < TOP_K_PERSISTENT_RADIX; i += nthreads) {
            histogram[i] = 0;
        }
        __syncthreads();

        // the chunk as ordered keys, with the histogram of the first round
        if (vec) {
            for (int i0 = 0; i0 < ncols_cta; i0 += 4*nthreads) {
                const int i = i0 + 4*tid;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < ncols_cta) {
                    v = *(const float4 *) (row_src + i);
                }
                const uint32_t kv[4] = { top_k_persistent_key(v.x), top_k_persistent_key(v.y), top_k_persistent_key(v.z), top_k_persistent_key(v.w) };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (i < ncols_cta) {
                        keys[i + j] = kv[j];
                    }
                    top_k_persistent_hist_add(histogram, i < ncols_cta, kv[j] >> 24);
                }
            }
        } else {
            for (int i0 = 0; i0 < ncols_cta; i0 += nthreads) {
                const int i = i0 + tid;
                const uint32_t key = i < ncols_cta ? top_k_persistent_key(row_src[i]) : 0;
                if (i < ncols_cta) {
                    keys[i] = key;
                }
                top_k_persistent_hist_add(histogram, i < ncols_cta, key >> 24);
            }
        }
        __syncthreads();

        // the threshold key: prefix of the k-th largest key, rank = how many keys with that prefix are taken
        uint32_t prefix = 0;
        uint32_t rank   = k;
        for (int r = 0; r < 4; ++r, ++round) {
            const int      shift = 24 - 8*r;
            const uint32_t pmask = r == 0 ? 0u : ~0u << (32 - 8*r);

            uint32_t * cur  = state->histogram[round % 3];
            uint32_t * next = state->histogram[(round + 1) % 3];

            if (r > 0) {
                for (int i = tid; i < TOP_K_PERSISTENT_RADIX; i += nthreads) {
                    histogram[i] = 0;
                }
                __syncthreads();
                for (int i0 = 0; i0 < ncols_cta; i0 += nthreads) {
                    const int      i   = i0 + tid;
                    const uint32_t key = i < ncols_cta ? keys[i] : 0;
                    top_k_persistent_hist_add(histogram, i < ncols_cta && (key & pmask) == prefix, (key >> shift) & 0xFF);
                }
                __syncthreads();
            }

            // a single CTA owns the whole row: its own histogram is the row's
            if (ctas > 1) {
                for (int i = tid; i < TOP_K_PERSISTENT_RADIX; i += nthreads) {
                    if (histogram[i] > 0) {
                        atomicAdd(&cur[i], histogram[i]);
                    }
                    // the next round's buffer was last read before the previous barrier
                    if (cta == 0) {
                        next[i] = 0;
                    }
                }
                top_k_persistent_barrier(&state->arrival, ++phase*ctas);
            }

            // ge = keys in bins >= tid: a suffix sum within each warp of 32 bins, then over the warps above
            uint32_t ge = 0;
            if (tid < TOP_K_PERSISTENT_RADIX) {
                ge = ctas > 1 ? __ldcg(&cur[tid]) : histogram[tid];
#pragma unroll
                for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
                    const uint32_t v = __shfl_down_sync(0xFFFFFFFF, ge, offset, WARP_SIZE);
                    if (lane + offset < WARP_SIZE) {
                        ge += v;
                    }
                }
                if (lane == 0) {
                    warp_tot[warp] = ge;
                }
            }
            __syncthreads();
            if (tid < TOP_K_PERSISTENT_RADIX) {
                uint32_t above = 0;
                for (int w = warp + 1; w < TOP_K_PERSISTENT_RADIX/WARP_SIZE; ++w) {
                    above += warp_tot[w];
                }
                ge += above;
                const uint32_t next_ge = __shfl_down_sync(0xFFFFFFFF, ge, 1, WARP_SIZE);
                const uint32_t gt = lane + 1 < WARP_SIZE ? next_ge : above;
                if (ge >= rank && gt < rank) {
                    sel_bin  = tid;
                    sel_rank = rank - gt;
                }
            }
            __syncthreads();
            prefix |= sel_bin << shift;
            rank    = sel_rank;
        }

        // prefix is the k-th largest key, rank of the keys equal to it are taken: the lowest columns of the row
        uint32_t n_gt = 0;
        uint32_t n_eq = 0;
        for (int i = wcol0 + lane; i < wcol1; i += WARP_SIZE) {
            n_gt += keys[i] >  prefix;
            n_eq += keys[i] == prefix;
        }
        n_gt = warp_reduce_sum<WARP_SIZE>((int) n_gt);
        n_eq = warp_reduce_sum<WARP_SIZE>((int) n_eq);
        if (lane == 0) {
            warp_gt[warp] = n_gt;
            warp_eq[warp] = n_eq;
        }
        __syncthreads();
        if (ctas > 1) {
            if (tid == 0) {
                uint32_t cta_gt = 0;
                uint32_t cta_eq = 0;
                for (int w = 0; w < nwarps; ++w) {
                    cta_gt += warp_gt[w];
                    cta_eq += warp_eq[w];
                }
                __stcg(&state->n_gt[cta], cta_gt);
                __stcg(&state->n_eq[cta], cta_eq);
            }
            top_k_persistent_barrier(&state->arrival, ++phase*ctas);
        }

        // keys taken before this warp's columns, and the ties at the threshold before them
        uint32_t out = 0;
        uint32_t eq  = 0;
        for (int c = 0; c < cta; ++c) {
            const uint32_t c_eq = __ldcg(&state->n_eq[c]);
            out += __ldcg(&state->n_gt[c]) + min(c_eq, rank - min(rank, eq));
            eq  += c_eq;
        }
        for (int w = 0; w < warp; ++w) {
            out += warp_gt[w] + min(warp_eq[w], rank - min(rank, eq));
            eq  += warp_eq[w];
        }

        // ordered compaction of the warp's taken columns, 32 at a time
        if (n_gt > 0 || (n_eq > 0 && eq < rank)) {
            for (int i0 = wcol0; i0 < wcol1; i0 += WARP_SIZE) {
                const int      i     = i0 + lane;
                const uint32_t key   = i < wcol1 ? keys[i] : 0;
                const bool     is_gt = i < wcol1 && key >  prefix;
                const bool     is_eq = i < wcol1 && key == prefix;

                const uint32_t below   = (1u << lane) - 1;
                const uint32_t eq_mask = __ballot_sync(0xFFFFFFFF, is_eq);
                const bool     take    = is_gt || (is_eq && eq + __popc(eq_mask & below) < rank);
                const uint32_t tk_mask = __ballot_sync(0xFFFFFFFF, take);
                if (take) {
                    row_dst[out + __popc(tk_mask & below)] = col0 + i;
                }
                out += __popc(tk_mask);
                eq  += __popc(eq_mask);
            }
        }
        // the shared histogram and warp counts are reused by the next row
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(src, dst, states, ncols, nrows, k, chunk, ctas, vec);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
}

struct top_k_persistent_config {
    int ctas;
    int chunk;
    int n_groups;
    size_t smem;
};

static int top_k_persistent_max_chunk(const int device) {
    const size_t smem_max = ggml_cuda_info().devices[device].smpbo;
    const size_t smem_static = 2*TOP_K_PERSISTENT_RADIX*sizeof(uint32_t) + 1024;
    return (int) ((smem_max - smem_static)/sizeof(uint32_t)) & ~3;
}

static bool top_k_persistent_plan(const int device, const int ncols, const int64_t nrows, top_k_persistent_config & cfg) {
    const int nsm       = ggml_cuda_info().devices[device].nsm;
    const int max_chunk = top_k_persistent_max_chunk(device);

    // enough CTAs to fit the row in shared memory, more for long rows down to the minimum chunk
    const int ctas_min = (ncols + max_chunk - 1) / max_chunk;
    int ctas = (ncols + TOP_K_PERSISTENT_MIN_CHUNK - 1) / TOP_K_PERSISTENT_MIN_CHUNK;
    ctas = std::min(ctas, TOP_K_PERSISTENT_MAX_CTAS);
    // all CTAs of all groups must be resident at the same time: with many rows, fewer CTAs per row
    const int64_t rows_per_wave = std::min<int64_t>(nrows, std::max(1, nsm / std::max(1, ctas_min)));
    ctas = std::max(ctas_min, std::min<int>(ctas, (int) std::max<int64_t>(1, 2*nsm / rows_per_wave)));
    if (ctas > TOP_K_PERSISTENT_MAX_CTAS) {
        return false;
    }

    int chunk = (ncols + ctas - 1) / ctas;
    chunk = (chunk + 3) & ~3;
    if (chunk > max_chunk) {
        return false;
    }

    const size_t smem = chunk*sizeof(uint32_t);
    auto kernel = top_k_persistent_kernel<TOP_K_PERSISTENT_THREADS>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem));
    int occupancy = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, TOP_K_PERSISTENT_THREADS, smem));
    const int resident = occupancy*nsm;
    if (resident < ctas) {
        return false;
    }

    cfg.ctas     = ctas;
    cfg.chunk    = chunk;
    cfg.n_groups = (int) std::min<int64_t>(nrows, resident / ctas);
    cfg.smem     = smem;
    return true;
}

bool ggml_cuda_top_k_persistent(ggml_cuda_pool & pool, const float * src, int32_t * dst, const int64_t ncols, const int64_t nrows,
        const int64_t k, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA ||
            ncols > INT_MAX || k > ncols || k <= 0 || nrows <= 0) {
        return false;
    }

    top_k_persistent_config cfg;
    if (!top_k_persistent_plan(device, (int) ncols, nrows, cfg)) {
        return false;
    }

    // the group state (barrier counter, histograms) starts at zero; a single CTA per row does not use it
    ggml_cuda_pool_alloc<top_k_persistent_state> states(pool, cfg.n_groups);
    if (cfg.ctas > 1) {
        CUDA_CHECK(cudaMemsetAsync(states.get(), 0, cfg.n_groups*sizeof(top_k_persistent_state), stream));
    }

    const bool vec = ncols % 4 == 0 && (uintptr_t) src % 16 == 0;

    // plain launch: the CTAs of a group wait for each other, no programmatic dependent launch
    top_k_persistent_kernel<TOP_K_PERSISTENT_THREADS><<<cfg.n_groups*cfg.ctas, TOP_K_PERSISTENT_THREADS, cfg.smem, stream>>>(
        src, dst, states.get(), (int) ncols, nrows, (int) k, cfg.chunk, cfg.ctas, vec);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_top_k_persistent(ggml_cuda_pool & pool, const float * src, int32_t * dst, const int64_t ncols, const int64_t nrows,
        const int64_t k, cudaStream_t stream) {
    GGML_UNUSED_VARS(pool, src, dst, ncols, nrows, k, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
