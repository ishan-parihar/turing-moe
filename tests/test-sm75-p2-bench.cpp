// test-sm75-p2-bench.cpp -- standalone sm_75 microbench for the P2 kernel audit.
// Measures ggml mul_mat on CUDA for the Qwen4 router/shared-expert weight
// shapes ([K,N] = ne0 x ne1) at decode/prefill batch sizes, for BF16 (cuBLAS
// dispatch, default vs GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16) and quantized
// sources (Q4_0, IQ4_XS, Q4_K via mmvq/mmq). VRAM footprint stays far below
// 150 MiB: the largest tensor is 2048x2048 BF16 (~8 MiB).
//
// Exit 0 on success, 77 when no CUDA GPU is present.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int env_set(const char * name, const char * value, int overwrite) {
#ifdef _WIN32
    (void) overwrite;
    return _putenv_s(name, value);
#else
    return setenv(name, value, overwrite);
#endif
}

static int env_unset(const char * name) {
#ifdef _WIN32
    return _putenv_s(name, "");
#else
    return unsetenv(name);
#endif
}

namespace {

struct bench_ctx {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t      backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;

    bool init() {
        ggml_backend_load_all();
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                dev = d;
                break;
            }
        }
        if (!dev) {
            return false;
        }
        backend = ggml_backend_dev_init(dev, nullptr);
        buft = ggml_backend_dev_buffer_type(dev);
        return backend && buft;
    }
};

// fill a float buffer with uniform random values in [-1, 1]
void fill_f32(std::vector<float> & v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto & x : v) {
        x = dist(rng);
    }
}

// convert f32 -> bf16 (round to nearest even on the dropped bits)
void to_bf16(const std::vector<float> & src, std::vector<uint16_t> & dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &src[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (uint16_t) (u >> 16);
    }
}

struct bench_result {
    double ms = 0.0;
    double gbs = 0.0;
    double bytes = 0.0;
};

// time `iters` evaluations of y = mul_mat(w, x) on the CUDA backend.
// w: [K, N] of `wtype`, x: [K, ncols] F32, y: [N, ncols] F32.
bench_result bench_mul_mat(bench_ctx & bc, ggml_type wtype, int64_t K, int64_t N, int64_t ncols,
        uint32_t seed, std::vector<float> * y_out = nullptr) {
    ggml_init_params ip = { 64*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, ncols);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx, bc.buft));
    if (!buf) {
        ggml_free(ctx);
        return {};
    }

    // fill weights
    const int64_t n_w = K*N;
    std::vector<float> wf(n_w);
    fill_f32(wf, seed);

    std::vector<uint8_t> wbytes;
    const void * wptr = nullptr;
    size_t wsize = 0;
    if (ggml_is_quantized(wtype)) {
        wsize = (size_t) ggml_row_size(wtype, K) * (size_t) N;
        wbytes.resize(wsize);
        std::vector<float> imatrix((size_t) K, 1.0f);
        const float * im = ggml_quantize_requires_imatrix(wtype) ? imatrix.data() : nullptr;
        ggml_quantize_chunk(wtype, wf.data(), wbytes.data(), 0, N, K, im);
        wptr = wbytes.data();
    } else if (wtype == GGML_TYPE_BF16) {
        std::vector<uint16_t> b;
        to_bf16(wf, b);
        wbytes.resize(b.size()*2);
        std::memcpy(wbytes.data(), b.data(), wbytes.size());
        wptr = wbytes.data();
        wsize = wbytes.size();
    } else {
        wptr = wf.data();
        wsize = wf.size()*sizeof(float);
    }
    ggml_backend_tensor_set(w, wptr, 0, wsize);

    std::vector<float> xf((size_t) K*ncols);
    fill_f32(xf, seed + 1);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size()*sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    // warmup
    for (int i = 0; i < 3; ++i) {
        if (ggml_backend_graph_compute(bc.backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            return {};
        }
    }
    ggml_backend_synchronize(bc.backend);

    // time-boxed: run until ~150 ms of GPU work so launch overhead and clock
    // ramp do not dominate; report the average per call
    const auto t0 = std::chrono::steady_clock::now();
    int64_t it = 0;
    while (true) {
        for (int b = 0; b < 64; ++b) {
            if (ggml_backend_graph_compute(bc.backend, gf) != GGML_STATUS_SUCCESS) {
                ggml_free(ctx);
                return {};
            }
        }
        it += 64;
        ggml_backend_synchronize(bc.backend);
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >= 150.0) {
            break;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    bench_result r;
    r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double) it;
    r.bytes = (double) (wsize + xf.size()*sizeof(float) + (size_t) N*ncols*sizeof(float));
    r.gbs = r.bytes / (r.ms * 1e6);

    if (y_out) {
        y_out->resize((size_t) N*ncols);
        ggml_backend_tensor_get(y, y_out->data(), 0, y_out->size()*sizeof(float));
    }

    ggml_free(ctx);
    return r;
}

void print_row(const char * tag, const char * type_name, int64_t K, int64_t N, int64_t ncols,
        const bench_result & r) {
    std::printf("%-28s type=%-5s K=%-5lld N=%-5lld ncols=%-3lld  %9.3f ms  %8.1f GB/s\n",
            tag, type_name, (long long) K, (long long) N, (long long) ncols, r.ms, r.gbs);
}

} // namespace

int main() {
    bench_ctx bc;
    if (!bc.init()) {
        std::fprintf(stderr, "skipping test-sm75-p2-bench: no CUDA GPU\n");
        return 77;
    }

    // report free VRAM up front so the <150 MiB envelope is auditable
    size_t vram_free = 0, vram_total = 0;
    ggml_backend_dev_memory(bc.dev, &vram_free, &vram_total);
    std::printf("device: %s, VRAM free %.0f MiB / %.0f MiB\n",
            ggml_backend_dev_name(bc.dev), vram_free/1048576.0, vram_total/1048576.0);

    const int64_t shapes[][2] = {
        {2048,  256}, {2048,  512}, {2048, 2048}, { 512, 2048},
    };
    const int64_t ncols_list[] = {1, 4, 8, 16};
    const ggml_type qtypes[] = {GGML_TYPE_Q4_0, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K};
    const char * qnames[] = {"Q4_0", "IQ4_XS", "Q4_K"};

    // ---- quantized sources: mmvq/mmq GEMV/GEMM paths ----
    for (int s = 0; s < 4; ++s) {
        for (int t = 0; t < 3; ++t) {
            for (int c = 0; c < 4; ++c) {
                const int64_t K = shapes[s][0], N = shapes[s][1], nc = ncols_list[c];
                bench_result r = bench_mul_mat(bc, qtypes[t], K, N, nc, 1000 + s*97 + t*13 + c);
                if (r.ms <= 0.0) {
                    std::printf("%-28s type=%-5s K=%-5lld N=%-5lld ncols=%-3lld  FAILED\n",
                            "quant", qnames[t], (long long) K, (long long) N, (long long) nc);
                    continue;
                }
                print_row("quant", qnames[t], K, N, nc, r);
            }
        }
    }

    // ---- BF16 sources: cuBLAS dispatch, default vs forced FP16 compute ----
    double max_abs_diff = 0.0;
    double max_rel_l2 = 0.0;
    for (int s = 0; s < 4; ++s) {
        for (int c = 0; c < 4; ++c) {
            const int64_t K = shapes[s][0], N = shapes[s][1], nc = ncols_list[c];

            std::vector<float> y_ref, y_f16;
            env_unset("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
            bench_result r_def = bench_mul_mat(bc, GGML_TYPE_BF16, K, N, nc, 2000 + s*31 + c, &y_ref);
            print_row("bf16-default", "BF16", K, N, nc, r_def);

            env_set("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f16", 1);
            bench_result r_f16 = bench_mul_mat(bc, GGML_TYPE_BF16, K, N, nc, 2000 + s*31 + c, &y_f16);
            print_row("bf16-f16tc", "BF16", K, N, nc, r_f16);
            env_unset("GGML_CUDA_CUBLAS_COMPUTE_TYPE");

            if (y_ref.size() == y_f16.size() && !y_ref.empty()) {
                double sq = 0.0, ref_sq = 0.0;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    const double d = (double) y_ref[i] - (double) y_f16[i];
                    max_abs_diff = std::max(max_abs_diff, std::fabs(d));
                    sq += d*d;
                    ref_sq += (double) y_ref[i]*y_ref[i];
                }
                max_rel_l2 = std::max(max_rel_l2, std::sqrt(sq / std::max(1e-30, ref_sq)));
            }
        }
    }
    std::printf("bf16 f32-vs-f16tc parity: max|diff|=%.6g rel-L2=%.6g\n", max_abs_diff, max_rel_l2);

    // ---- BEL_BF16_F16_TC env gate: should select the same FP16-TC path ----
    for (int s = 0; s < 4; ++s) {
        const int64_t K = shapes[s][0], N = shapes[s][1];
        env_unset("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        env_set("BEL_BF16_F16_TC", "1", 1);
        bench_result r_bel = bench_mul_mat(bc, GGML_TYPE_BF16, K, N, 8, 3000 + s);
        print_row("bf16-bel-env", "BF16", K, N, 8, r_bel);
    }
    env_unset("BEL_BF16_F16_TC");

    ggml_backend_free(bc.backend);
    return 0;
}
