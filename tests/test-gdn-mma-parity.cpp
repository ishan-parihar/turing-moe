// Parity + microbench test for the Turing FP16 hi/lo GDN MMA path
// (BEL_GDN_MMA_SM75=1) vs the AR fallback and the CPU backend.
//
// Geometry mirrors the eligible slice32 schedule: S_v=S_k=128, H_k=16, H=16,
// scalar gate (g->ne[0]==1), K=1 snapshot param, n_tokens >= 64.
//
// Scenarios:
//   unit      - N(0,1) inputs, moderate decay
//   large     - magnitudes ~1e4 probing the FP16 hi/lo exponent range (parity asserted)
//   edge      - |v| ~ 6e4 near the FP16 max; informational only (range-limit probe)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static const int S_K = 128;
static const int S_V = 128;
static const int H_K = 16;
static const int H   = 16;
static const int K_SNAP = 1;

struct gdn_case {
    int n_tokens;
    float qk_scale;
    float v_scale;
    float state_scale;
    float g_lo;   // gate ~ -U(g_lo, g_hi): log-space decay, more negative = faster decay
    float g_hi;
    bool assert_parity;
};

struct host_data {
    std::vector<float> q, k, v, g, beta, state;
};

static host_data make_data(int n_tokens, const gdn_case & c, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ug(c.g_lo, c.g_hi);
    std::uniform_real_distribution<float> ub(0.05f, 0.95f);
    host_data d;
    d.q.resize(size_t(S_K)*H_K*n_tokens);
    d.k.resize(size_t(S_K)*H_K*n_tokens);
    d.v.resize(size_t(S_V)*H  *n_tokens);
    d.g.resize(size_t(1)*H*n_tokens);
    d.beta.resize(size_t(1)*H*n_tokens);
    d.state.resize(size_t(S_V)*S_V*H);
    for (auto & x : d.q)     x = nd(rng) * c.qk_scale;
    for (auto & x : d.k)     x = nd(rng) * c.qk_scale;
    // the model applies L2 normalization to q and k per (head, token); raw N(0,1)
    // keys make KK^T ~ 128 on the diagonal and can overflow the FP16 inverse path
    for (int b = 0; b < n_tokens; ++b) {
        for (int h = 0; h < H_K; ++h) {
            for (int which = 0; which < 2; ++which) {
                float * row = which == 0 ? &d.q[(size_t(b*H_K + h)*S_K)] : &d.k[(size_t(b*H_K + h)*S_K)];
                float nrm = 0.f;
                for (int i = 0; i < S_K; ++i) nrm += row[i]*row[i];
                nrm = nrm > 0.f ? 1.0f/std::sqrt(nrm) : 0.f;
                for (int i = 0; i < S_K; ++i) row[i] *= nrm;
            }
        }
    }
    for (auto & x : d.v)     x = nd(rng) * c.v_scale;
    for (auto & x : d.g)     x = -ug(rng);
    for (auto & x : d.beta)  x = ub(rng);
    for (auto & x : d.state) x = nd(rng) * c.state_scale;
    return d;
}

// Build graph, upload, compute once; returns dst and elapsed ms.
static bool run_gdn(ggml_backend_dev_t dev, const host_data & d, int n_tokens,
                    std::vector<float> & dst_out, double & ms, int iters) {
    ggml_init_params ip = { 512u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_K, H_K, n_tokens, 1);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_K, H_K, n_tokens, 1);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_V, H,   n_tokens, 1);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H,   n_tokens, 1);
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H,   n_tokens, 1);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_V, S_V, H,         1);
    ggml_tensor * op    = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K_SNAP);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { ggml_free(ctx); return false; }
    if (!ggml_backend_dev_supports_op(dev, op)) {
        std::fprintf(stderr, "  device %s does not support GATED_DELTA_NET\n",
                     ggml_backend_dev_name(dev));
        ggml_backend_free(backend); ggml_free(ctx); return false;
    }
    ggml_backend_alloc_ctx_tensors(ctx, backend);

    ggml_backend_tensor_set(q,     d.q.data(),     0, d.q.size()*sizeof(float));
    ggml_backend_tensor_set(k,     d.k.data(),     0, d.k.size()*sizeof(float));
    ggml_backend_tensor_set(v,     d.v.data(),     0, d.v.size()*sizeof(float));
    ggml_backend_tensor_set(g,     d.g.data(),     0, d.g.size()*sizeof(float));
    ggml_backend_tensor_set(beta,  d.beta.data(),  0, d.beta.size()*sizeof(float));
    ggml_backend_tensor_set(state, d.state.data(), 0, d.state.size()*sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);

    // warmup
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_free(backend); ggml_free(ctx); return false;
    }
    ggml_backend_synchronize(backend);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_free(backend); ggml_free(ctx); return false;
        }
    }
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();
    ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    dst_out.resize(ggml_nelements(op));
    ggml_backend_tensor_get(op, dst_out.data(), 0, dst_out.size()*sizeof(float));

    ggml_backend_free(backend);
    ggml_free(ctx);
    return true;
}

static void compare(const char * tag, const std::vector<float> & ref,
                    const std::vector<float> & got, int64_t n_tokens,
                    double & max_abs, double & rel_l2,
                    size_t & n_nan, size_t & n_nan_state) {
    max_abs = 0.0; rel_l2 = 0.0; n_nan = 0; n_nan_state = 0;
    const int64_t stride = S_V * H;                    // dst ne[0]
    const int64_t state_off = stride * n_tokens;       // state snapshots start here
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i], b = got[i];
        if (!std::isfinite(b)) {
            ++n_nan;
            if ((int64_t) i >= state_off) ++n_nan_state;
            continue;
        }
        const double d = std::fabs((double) a - b);
        if (d > max_abs) max_abs = d;
        num += d*d;
        den += (double) a * a;
    }
    rel_l2 = den > 0 ? std::sqrt(num/den) : std::sqrt(num);
    std::printf("    %s: max-abs=%.3e rel-L2=%.3e nan/inf=%zu (state-tail=%zu)/%zu\n",
                tag, max_abs, rel_l2, n_nan, n_nan_state, ref.size());
}

int main(int argc, char ** argv) {
    const char * dev_filter = argc > 1 ? argv[1] : nullptr;
    const int bench_iters = argc > 2 ? std::atoi(argv[2]) : 10;

    ggml_backend_load_all();

    ggml_backend_dev_t cpu = nullptr, gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_CPU && !cpu) cpu = d;
        if (!gpu && t == GGML_BACKEND_DEVICE_TYPE_GPU &&
            (!dev_filter || std::strstr(ggml_backend_dev_name(d), dev_filter))) { gpu = d; }
    }
    if (!cpu) { std::fprintf(stderr, "no CPU backend\n"); return 77; }
    if (!gpu) { std::fprintf(stderr, "no CUDA GPU backend found\n"); return 77; }
    std::printf("cpu: %s\ngpu: %s (%s)\n", ggml_backend_dev_name(cpu),
                ggml_backend_dev_name(gpu), ggml_backend_dev_description(gpu));

    const std::vector<gdn_case> cases = {
        // n_tokens, qk_scale, v_scale, state_scale, g_lo, g_hi, assert
        {  64, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        {  80, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        {  96, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        { 112, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        { 128, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        { 512, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        {2048, 1.f,      1.f,      0.3f, 0.5f, 2.0f, true  },
        { 128, 1.f,    200.f,     50.f, 1.0f, 4.0f, true  },   // ~1e4 magnitudes
        { 512, 1.f,    200.f,     50.f, 1.0f, 4.0f, true  },
        {2048, 1.f,    200.f,     50.f, 1.0f, 4.0f, true  },
        { 512, 1.f,  20000.f,  10000.f, 2.0f, 5.0f, false },   // FP16 range probe (~6e4)
    };

    std::mt19937 rng(20251225);
    int failures = 0;

    for (const gdn_case & c : cases) {
        std::printf("\n=== n_tokens=%d qk=%.3g v=%.3g st=%.3g g=[-%.3g,-%.3g] ===\n",
                    c.n_tokens, c.qk_scale, c.v_scale, c.state_scale, c.g_lo, c.g_hi);
        host_data d = make_data(c.n_tokens, c, rng);

        std::vector<float> ref, ar, mma;
        double ms_cpu = 0, ms_ar = 0, ms_mma = 0;
        if (!run_gdn(cpu, d, c.n_tokens, ref, ms_cpu, 1)) { ++failures; continue; }
        const char * saved = std::getenv("BEL_GDN_MMA_SM75");
        char saved_buf[8] = {};
        if (saved) { std::strncpy(saved_buf, saved, 7); }

        unsetenv("BEL_GDN_MMA_SM75");
        if (!run_gdn(gpu, d, c.n_tokens, ar, ms_ar, std::max(3, bench_iters/2))) { ++failures; }
        else {
            double ma, rl; size_t nn, nns;
            compare("ar  vs cpu", ref, ar, c.n_tokens, ma, rl, nn, nns);
            if (nn || ma > 2e-3 || rl > 1e-3) {
                std::printf("    WARN: AR path deviates from CPU beyond tolerance\n");
            }
        }
        setenv("BEL_GDN_MMA_SM75", "1", 1);
        if (!run_gdn(gpu, d, c.n_tokens, mma, ms_mma, std::max(3, bench_iters/2))) { ++failures; }
        else {
            double ma, rl; size_t nn, nns;
            compare("mma vs cpu", ref, mma, c.n_tokens, ma, rl, nn, nns);
            // did the MMA path actually run? identical-to-AR output suggests it did not
            size_t same = 0;
            for (size_t i = 0; i < ar.size() && i < mma.size(); ++i) same += (ar[i] == mma[i]);
            const double same_frac = ar.empty() ? 0.0 : double(same)/ar.size();
            std::printf("    mma==ar fraction: %.4f (1.0 => MMA path likely did not run)\n", same_frac);
            double ma2, rl2; size_t nn2, nns2;
            compare("mma vs ar ", ar, mma, c.n_tokens, ma2, rl2, nn2, nns2);
            // Absolute tolerance is meaningless on ~1e9 state values; gate on rel-L2
            // and zero NaN/inf (fp16 range overflow shows up here first).
            if (c.assert_parity && (nn || rl > 1e-3)) {
                std::printf("    FAIL: parity tolerance violated (rel-L2<=1e-3, no NaN/inf)\n");
                ++failures;
            }
            if (!c.assert_parity) {
                std::printf("    (edge probe: parity not asserted; NaN/inf=%zu indicates FP16 range limit)\n", nn);
            }
        }
        if (saved) setenv("BEL_GDN_MMA_SM75", saved_buf, 1); else unsetenv("BEL_GDN_MMA_SM75");

        std::printf("    ms: cpu=%.3f ar=%.3f mma=%.3f  speedup(ar/mma)=%.2fx\n",
                    ms_cpu, ms_ar, ms_mma, ms_mma > 0 ? ms_ar/ms_mma : 0.0);
    }

    std::printf("\n%s\n", failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return failures == 0 ? 0 : 1;
}
