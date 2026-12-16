// Timing of the inkling2 sparse attention decode step of one full-attention layer, op by op as llama.cpp runs it:
//   near window + far mask from the cell positions -> lightning indexer (4 x 64) -> top-k -> cell lists
//   -> flash attention over the cell lists (24 q heads, 8 KV heads, D 128, indexed relative bias, sinks)
// and the dense flash attention over the whole cache (same bias) for comparison.
//
//   test-sparse-decode-bench [-b CUDA0] [-kv f16,q3_0,q8_0] [-n 8192,...] [-k 512,...] [-B 1,8] [-r 50] [--no-flush]
//
// Every step reads a cold cache: a buffer larger than L2 is overwritten before each timed run (--no-flush to skip).
// Times are the median wall time of ggml_backend_graph_compute (CUDA graphs included), in us. The stage columns are
// the differences between graphs that end after each stage.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> res;
    size_t p = 0;
    while (p <= s.size()) {
        const size_t q = s.find(',', p);
        res.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) {
            break;
        }
        p = q + 1;
    }
    return res;
}

static ggml_type parse_type(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && s == name) {
            return (ggml_type) t;
        }
    }
    fprintf(stderr, "unknown type %s\n", s.c_str());
    exit(1);
}

// fills a tensor of rows of ne0 values with a repeated block of random rows, quantized to its type
static void fill_rows(ggml_tensor * t, std::mt19937 & gen, float lo, float hi) {
    const int64_t ne0    = t->ne[0];
    const int64_t n_rows = ggml_nelements(t)/ne0;
    const int64_t n_blk  = std::min<int64_t>(n_rows, 4096);

    std::uniform_real_distribution<float> dis(lo, hi);
    std::vector<float> f(n_blk*ne0);
    for (float & v : f) {
        v = dis(gen);
    }
    std::vector<uint8_t> q(ggml_row_size(t->type, ne0)*n_blk);
    if (t->type == GGML_TYPE_F32) {
        memcpy(q.data(), f.data(), q.size());
    } else {
        ggml_quantize_chunk(t->type, f.data(), q.data(), 0, n_blk, ne0, nullptr);
    }
    GGML_ASSERT(ggml_is_contiguous(t));
    for (int64_t r = 0; r < n_rows; r += n_blk) {
        const int64_t n = std::min(n_blk, n_rows - r);
        ggml_backend_tensor_set(t, q.data(), r*ggml_row_size(t->type, ne0), n*ggml_row_size(t->type, ne0));
    }
}

struct config {
    ggml_type type_kv;
    int64_t   n_kv;
    int64_t   top_k;
    int64_t   n_batch;
};

static constexpr int64_t D       = 128;
static constexpr int64_t N_HEAD  = 24;
static constexpr int64_t N_KV_H  = 8;
static constexpr int64_t D_IDX   = 64;
static constexpr int64_t N_IDX_H = 4;
static constexpr int64_t N_NEAR  = 1024;

// stage: 1 near+far, 2 +indexer, 3 +top-k, 4 +cell lists, 5 +attention; 0 the dense attention
static ggml_tensor * build(ggml_context * ctx, const config & c, int stage) {
    const int64_t B    = c.n_batch;
    const int64_t size = c.n_kv;

    // the attention inputs, the cache views as llama.cpp attends to them
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * bias = nullptr, * sinks = nullptr;
    auto attn_inputs = [&]() {
        ggml_tensor * k_all = ggml_new_tensor_3d(ctx, c.type_kv, D*N_KV_H, size, B);
        ggml_tensor * v_all = ggml_new_tensor_3d(ctx, c.type_kv, D*N_KV_H, size, B);
        ggml_set_name(k_all, "k_all");
        ggml_set_name(v_all, "v_all");
        ggml_set_input(k_all);
        ggml_set_input(v_all);

        k = ggml_view_4d(ctx, k_all, D, N_KV_H, c.n_kv, B, ggml_row_size(c.type_kv, D), k_all->nb[1], k_all->nb[2], 0);
        v = ggml_view_4d(ctx, v_all, D, N_KV_H, c.n_kv, B, ggml_row_size(c.type_kv, D), v_all->nb[1], v_all->nb[2], 0);
        k = ggml_permute(ctx, k, 0, 2, 1, 3);
        v = ggml_permute(ctx, v, 0, 2, 1, 3);

        q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, N_HEAD, B);
        ggml_set_name(q, "q");
        ggml_set_input(q);

        bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N_NEAR + 1, N_HEAD, B);
        ggml_set_name(bias, "bias");
        ggml_set_input(bias);

        sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_HEAD);
        ggml_set_name(sinks, "sinks");
        ggml_set_input(sinks);
    };

    if (stage == 0) {
        attn_inputs();
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_kv, 1, 1, B);
        ggml_set_name(mask, "mask");
        ggml_set_input(mask);

        ggml_tensor * bins = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_kv, B);
        ggml_set_name(bins, "bins_dense");
        ggml_set_input(bins);

        ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(out, bias, bins);
        ggml_flash_attn_ext_set_sinks(out, sinks);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        return out;
    }

    ggml_tensor * pos_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, size, B);
    ggml_set_name(pos_all, "pos_all");
    ggml_set_input(pos_all);

    ggml_tensor * q_pos = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, B);
    ggml_set_name(q_pos, "q_pos");
    ggml_set_input(q_pos);

    ggml_tensor * cell_pos = ggml_view_4d(ctx, pos_all, c.n_kv, 1, 1, B, c.n_kv*sizeof(float), c.n_kv*sizeof(float), pos_all->nb[1], 0);

    ggml_tensor * args[4] = { cell_pos, q_pos, nullptr, nullptr };
    ggml_tensor * near = ggml_custom_4d(ctx, GGML_TYPE_I32, N_NEAR, 1, 1, B, args, 2, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_near_cells"));
    args[2] = near;
    ggml_tensor * far = ggml_custom_4d(ctx, GGML_TYPE_F16, c.n_kv, 1, 1, B, args, 3, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_far_mask"));
    if (stage == 1) {
        return far;
    }

    ggml_tensor * keys_all = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D_IDX, size, B);
    ggml_set_name(keys_all, "keys_all");
    ggml_set_input(keys_all);
    ggml_tensor * keys = ggml_view_4d(ctx, keys_all, D_IDX, 1, c.n_kv, B, keys_all->nb[1], keys_all->nb[1], keys_all->nb[2], 0);

    ggml_tensor * idx_q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D_IDX, N_IDX_H, 1, B);
    ggml_tensor * idx_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, N_IDX_H, 1, 1, B);
    ggml_set_name(idx_q, "idx_q");
    ggml_set_name(idx_w, "idx_w");
    ggml_set_input(idx_q);
    ggml_set_input(idx_w);

    ggml_tensor * score = ggml_lightning_indexer(ctx, idx_q, keys, idx_w, far);
    if (stage == 2) {
        return score;
    }

    ggml_tensor * top_k = ggml_top_k(ctx, score, (int) c.top_k);
    if (stage == 3) {
        return top_k;
    }

    // see llm_graph_context::build_top_k_cells
    ggml_tensor * rows_args[] = { top_k, score, nullptr, near };
    ggml_tensor * cells = ggml_custom_4d(ctx, GGML_TYPE_I32, c.top_k + N_NEAR, 1, 1, B, rows_args, 4, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) c.n_kv, 1 };
    memcpy(&cells->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    if (stage == 4) {
        return cells;
    }

    attn_inputs();

    ggml_tensor * bins = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.top_k + N_NEAR, B);
    ggml_set_name(bins, "bins_cells");
    ggml_set_input(bins);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f/sqrtf((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_cells(out, cells);
    ggml_flash_attn_ext_set_bias(out, bias, bins);
    ggml_flash_attn_ext_set_sinks(out, sinks);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

static void init_inputs(ggml_context * ctx, const config & c) {
    std::mt19937 gen(42);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!(t->flags & GGML_TENSOR_FLAG_INPUT) || !t->buffer) {
            continue;
        }
        const std::string name = t->name;
        if (name == "pos_all") {
            // cell j holds position j, the query is the last token
            std::vector<float> p(ggml_nelements(t));
            for (int64_t i = 0; i < (int64_t) p.size(); ++i) {
                p[i] = (float) (i % t->ne[0]);
            }
            ggml_backend_tensor_set(t, p.data(), 0, ggml_nbytes(t));
        } else if (name == "q_pos") {
            std::vector<float> p(ggml_nelements(t), (float) (c.n_kv - 1));
            ggml_backend_tensor_set(t, p.data(), 0, ggml_nbytes(t));
        } else if (name == "mask") {
            std::vector<ggml_fp16_t> m(ggml_nelements(t), ggml_fp32_to_fp16(0.0f));
            ggml_backend_tensor_set(t, m.data(), 0, ggml_nbytes(t));
        } else if (name == "bins_dense") {
            std::vector<int32_t> b(ggml_nelements(t));
            for (int64_t i = 0; i < (int64_t) b.size(); ++i) {
                b[i] = (int32_t) std::min<int64_t>(c.n_kv - 1 - i % c.n_kv, N_NEAR);
            }
            ggml_backend_tensor_set(t, b.data(), 0, ggml_nbytes(t));
        } else if (name == "bins_cells") {
            std::vector<int32_t> b(ggml_nelements(t));
            for (int64_t i = 0; i < (int64_t) b.size(); ++i) {
                const int64_t e = i % t->ne[0];
                b[i] = (int32_t) (e < c.top_k ? N_NEAR : e - c.top_k);
            }
            ggml_backend_tensor_set(t, b.data(), 0, ggml_nbytes(t));
        } else {
            fill_rows(t, gen, -1.0f, 1.0f);
        }
    }
}

// median us of a graph ending at the given stage
static double time_graph(ggml_backend_t backend, const config & c, int stage, int reps, ggml_tensor * flush) {
    ggml_init_params params = {
        /*.mem_size   =*/ 64*ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * out = build(ctx.get(), c, stage);

    for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, t)) {
            fprintf(stderr, "%s: %s not supported by %s\n", __func__, ggml_op_desc(t), ggml_backend_name(backend));
            return NAN;
        }
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        fprintf(stderr, "%s: allocation failed\n", __func__);
        return NAN;
    }
    init_inputs(ctx.get(), c);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    std::vector<double> t_us;
    for (int r = -3; r < reps; ++r) {
        if (flush) {
            ggml_backend_tensor_memset(flush, (uint8_t) r, 0, ggml_nbytes(flush));
        }
        const int64_t t0 = ggml_time_us();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: compute failed\n", __func__);
            return NAN;
        }
        const int64_t t1 = ggml_time_us();
        if (r >= 0) {
            t_us.push_back(double(t1 - t0));
        }
    }
    std::sort(t_us.begin(), t_us.end());
    return t_us[t_us.size()/2];
}

int main(int argc, char ** argv) {
    std::string backend_name = "CUDA0";
    std::vector<std::string> kv_types = { "f16", "q3_0", "q8_0" };
    std::vector<std::string> n_kvs    = { "8192", "16384", "32768", "65536", "131072", "262144" };
    std::vector<std::string> top_ks   = { "512", "1024", "2048", "4096" };
    std::vector<std::string> batches  = { "1", "8" };
    int  reps  = 50;
    bool flush = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (a == "-b") {
            backend_name = next();
        } else if (a == "-kv") {
            kv_types = split(next());
        } else if (a == "-n") {
            n_kvs = split(next());
        } else if (a == "-k") {
            top_ks = split(next());
        } else if (a == "-B") {
            batches = split(next());
        } else if (a == "-r") {
            reps = std::max(1, atoi(next().c_str()));
        } else if (a == "--no-flush") {
            flush = false;
        } else {
            fprintf(stderr, "usage: %s [-b CUDA0] [-kv f16,q3_0,q8_0] [-n 8192,...] [-k 512,...] [-B 1,8] [-r 50] [--no-flush]\n", argv[0]);
            return 1;
        }
    }

    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(backend_name.c_str(), nullptr));
    if (!backend) {
        fprintf(stderr, "backend %s not found\n", backend_name.c_str());
        return 1;
    }

    // a buffer larger than the L2 cache of current GPUs, overwritten before each timed run
    ggml_context_ptr ctx_flush;
    ggml_backend_buffer_ptr buf_flush;
    ggml_tensor * t_flush = nullptr;
    if (flush) {
        ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
        ctx_flush.reset(ggml_init(params));
        t_flush = ggml_new_tensor_1d(ctx_flush.get(), GGML_TYPE_I8, 512ll*1024*1024);
        buf_flush.reset(ggml_backend_alloc_ctx_tensors(ctx_flush.get(), backend.get()));
        if (!buf_flush) {
            t_flush = nullptr;
        }
    }

    printf("| kv | n_kv | k | B | near+far | indexer | top-k | lists | attention | sparse total | dense |\n");
    printf("|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (const auto & tkv : kv_types) {
        for (const auto & sb : batches) {
            for (const auto & sn : n_kvs) {
                double t_dense = NAN;
                for (const auto & sk : top_ks) {
                    const config c = { parse_type(tkv), atoll(sn.c_str()), atoll(sk.c_str()), atoll(sb.c_str()) };
                    if (c.top_k + N_NEAR >= c.n_kv) {
                        continue;
                    }
                    if (std::isnan(t_dense)) {
                        t_dense = time_graph(backend.get(), c, 0, reps, t_flush);
                    }
                    double t[6] = { 0.0 };
                    for (int stage = 1; stage <= 5; ++stage) {
                        t[stage] = time_graph(backend.get(), c, stage, reps, t_flush);
                    }
                    printf("| %s | %lld | %lld | %lld | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |\n",
                        tkv.c_str(), (long long) c.n_kv, (long long) c.top_k, (long long) c.n_batch,
                        t[1], t[2] - t[1], t[3] - t[2], t[4] - t[3], t[5] - t[4], t[5], t_dense);
                    fflush(stdout);
                }
            }
        }
    }

    return 0;
}
