// Standalone parity test for the compact QSA selector (GGML_OP_LIGHTNING_INDEXER, I32 out)
// on Qwen4 geometry: head_size=128, n_head=4, kpool=4, top_k=2048 (n_pick=512 pools).
//
// Runs ggml_lightning_indexer_qsa on the CUDA backend and compares the I32 top-k
// cell rows against a CPU reference that reproduces the kernel math:
//   score(q,p) = sum_h relu(dot(q_h, fp16(dequant_q4_0(k_map[p])))) * w[h,q]
//   masked to -inf outside visible[q], top-512 pools by (score desc, pool asc),
//   expanded to 4 members each + 3 tail cells, sorted, deduplicated, -1 padded.
//
// Requires BEL_QSA_SM75=1 on sm_75 (env-gated path under test).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static const int N_EMBD = 128;
static const int N_HEAD = 4;
static const int KPOOL  = 4;
static const int QSA_TOP = 512;

static int ggml_pad(int n, int m) { return (n + m - 1) / m * m; }

struct qsa_case {
    int n_tokens;
    int n_pool;
    int n_cell;
    bool zero_keys;  // all-zero Q4_0 keys -> every pool ties at score 0
};

// CPU reference for one query row. Fills exp[0..stride) with the expected I32 row.
static void qsa_ref_row(
        int q, int n_pool, int n_pick, int n_cell, int stride,
        const std::vector<float> & q_f32,   // [128*4*n_tokens] layout d + 128*h + 512*b
        const std::vector<float> & k_f16,   // [n_pool*128] fp16-rounded dequantized keys
        const std::vector<float> & w,       // [4*n_tokens]
        const std::vector<int>   & visible, // [2*n_tokens]
        const std::vector<int>   & members, // [4*n_pool]
        const std::vector<int>   & tail,    // [3*n_tokens]
        std::vector<int> & exp) {
    const int xs = visible[2*q + 0], xe = std::min(visible[2*q + 1], n_pool);
    const int vis = xe - xs;

    // scores over pools in the visible span; out-of-span pools are -inf and can only
    // be picked when vis < n_pick, in which case they are filtered later anyway.
    std::vector<float> score(n_pool, -INFINITY);
    std::vector<int>   ord(n_pool);
    for (int p = xs; p < xe && p < n_pool; ++p) {
        float s = 0.0f;
        for (int h = 0; h < N_HEAD; ++h) {
            const float * qp = &q_f32[size_t(q)*N_EMBD*N_HEAD + size_t(h)*N_EMBD];
            const float * kp = &k_f16[size_t(p)*N_EMBD];
            float dot = 0.0f;
            for (int d = 0; d < N_EMBD; ++d) {
                dot = fmaf(kp[d], qp[d], dot);
            }
            s += fmaxf(dot, 0.0f) * w[h + N_HEAD*q];
        }
        score[p] = s;
        ord[p]   = p;
    }

    // top-n_pick pools by (score desc, pool asc); only in-span pools can contribute
    const int npick_eff = std::min(n_pick, std::max(vis, 0));
    if (npick_eff > 0) {
        std::partial_sort(ord.begin() + xs, ord.begin() + xs + npick_eff, ord.begin() + xe,
            [&](int a, int b) {
                if (score[a] != score[b]) return score[a] > score[b];
                return a < b;
            });
    }

    std::vector<int> rows;
    rows.reserve(4*n_pick + 3);
    for (int i = 0; i < npick_eff; ++i) {
        const int p = ord[xs + i];
        for (int j = 0; j < KPOOL; ++j) {
            const int cell = members[4*p + j];
            if (cell >= 0 && cell < n_cell) rows.push_back(cell);
        }
    }
    for (int j = 0; j < KPOOL - 1; ++j) {
        const int cell = tail[3*q + j];
        if (cell >= 0 && cell < n_cell) rows.push_back(cell);
    }
    // The kernel sorts all candidate rows and writes -1 at duplicate positions
    // (sorted[slot-1] == row) rather than compacting them away.
    std::sort(rows.begin(), rows.end());

    std::fill(exp.begin(), exp.end(), -1);
    for (size_t i = 0; i < rows.size() && i < (size_t) stride; ++i) {
        exp[i] = (i > 0 && rows[i] == rows[i - 1]) ? -1 : rows[i];
    }
}

int main(int argc, char ** argv) {
    const char * dev_filter = argc > 1 ? argv[1] : nullptr;

    ggml_backend_load_all();

    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            (!dev_filter || std::strstr(ggml_backend_dev_name(d), dev_filter))) {
            gpu = d;
            break;
        }
    }
    if (!gpu) {
        std::fprintf(stderr, "no CUDA GPU backend found\n");
        return 77;
    }
    std::printf("device: %s (%s)\n", ggml_backend_dev_name(gpu), ggml_backend_dev_description(gpu));

    // env gate check: without BEL_QSA_SM75 the I32 op must be rejected on sm_75
    {
        const bool had = std::getenv("BEL_QSA_SM75") != nullptr;
        char saved[8] = {};
        if (had) { std::strncpy(saved, std::getenv("BEL_QSA_SM75"), 7); }
        unsetenv("BEL_QSA_SM75");

        ggml_init_params ip = { 64u*1024u*1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, N_EMBD, N_HEAD, 64, 1);
        ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, N_EMBD, 16);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_HEAD, 64);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 64);
        ggml_tensor * mc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16);
        ggml_tensor * mb = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, 16);
        ggml_tensor * tl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL - 1, 64);
        ggml_tensor * op = ggml_lightning_indexer_qsa(ctx, q, k, w, v, mc, mb, tl, 64);
        const bool sup_off = ggml_backend_dev_supports_op(gpu, op);
        setenv("BEL_QSA_SM75", "1", 1);
        const bool sup_on  = ggml_backend_dev_supports_op(gpu, op);
        unsetenv("BEL_QSA_SM75");
        if (had) setenv("BEL_QSA_SM75", saved, 1);
        std::printf("supports_op: env-off=%d env-on=%d\n", (int) sup_off, (int) sup_on);
        ggml_free(ctx);
        if (!sup_on) {
            std::fprintf(stderr, "FAIL: QSA selector not enabled on this device even with BEL_QSA_SM75=1\n");
            return 1;
        }
    }

    const std::vector<qsa_case> cases = {
        {64,    16,   64,   false},
        {512,   128,  512,  false},
        {4096,  1024, 4096, false},
        {16383, 4096, 16383,false},
        // mass-tie probe: 600 pools > 512 picks, all scores identical. The selector's
        // documented tie-break is (score desc, pool asc) -> pools 0..511 must win.
        {64,    600,  2400, true },
    };

    std::mt19937 rng(20251225);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float w_val = 1.0f / std::sqrt((float) N_EMBD);

    const auto traits = ggml_get_type_traits(GGML_TYPE_Q4_0);

    int failures = 0;

    for (const qsa_case & cs : cases) {
        const int n_tokens = cs.n_tokens;
        const int n_pool   = cs.n_pool;
        const int n_cell   = cs.n_cell;
        const int n_pick   = std::min(n_pool, QSA_TOP);
        const int stride   = ggml_pad(4*n_pick + 3, 256);

        std::printf("\n=== n_tokens=%d n_pool=%d n_cell=%d stride=%d ===\n", n_tokens, n_pool, n_cell, stride);

        // ---- host inputs ----
        std::vector<float> q_h(size_t(N_EMBD)*N_HEAD*n_tokens);
        for (auto & x : q_h) x = nd(rng);

        std::vector<float> k_f32(size_t(n_pool)*N_EMBD);
        for (auto & x : k_f32) x = cs.zero_keys ? 0.0f : nd(rng) * 0.5f;

        // quantize to Q4_0, then dequantize back for the CPU reference (fp16-rounded like the kernel)
        const size_t k_q_size = size_t(n_pool) * ggml_row_size(GGML_TYPE_Q4_0, N_EMBD);
        std::vector<uint8_t> k_q(k_q_size);
        traits->from_float_ref(k_f32.data(), k_q.data(), int64_t(n_pool)*N_EMBD);
        std::vector<float> k_deq(size_t(n_pool)*N_EMBD);
        traits->to_float(k_q.data(), k_deq.data(), int64_t(n_pool)*N_EMBD);
        std::vector<float> k_f16(k_deq.size());
        for (size_t i = 0; i < k_deq.size(); ++i) {
            k_f16[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(k_deq[i]));
        }

        std::vector<float> w_h(size_t(N_HEAD)*n_tokens, w_val);

        std::vector<int> vis_h(size_t(2)*n_tokens);
        for (int q = 0; q < n_tokens; ++q) {
            vis_h[2*q + 0] = 0;
            vis_h[2*q + 1] = cs.zero_keys ? n_pool : std::min(n_pool, q/KPOOL + 1);
        }

        std::vector<int> map_h(n_pool);
        for (int p = 0; p < n_pool; ++p) map_h[p] = p;

        std::vector<int> memb_h(size_t(KPOOL)*n_pool);
        for (int p = 0; p < n_pool; ++p) {
            for (int j = 0; j < KPOOL; ++j) {
                int cell = KPOOL*p + j;
                // inject a few invalid entries to exercise the range filter
                if ((p*7 + j*13) % 211 == 0) cell = -1;
                else if ((p*5 + j*11) % 197 == 0) cell = n_cell + 3;
                memb_h[KPOOL*p + j] = cell < n_cell ? cell : ((p + j) % 3 == 0 ? -1 : cell);
            }
        }

        std::vector<int> tail_h(size_t(KPOOL - 1)*n_tokens);
        for (int q = 0; q < n_tokens; ++q) {
            for (int j = 0; j < KPOOL - 1; ++j) {
                tail_h[(KPOOL - 1)*q + j] = (q*31 + j*17) % n_cell;
            }
        }

        // ---- build graph on CUDA backend ----
        ggml_init_params ip = { 256u*1024u*1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, N_EMBD, N_HEAD, n_tokens, 1);
        ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, N_EMBD, n_pool);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_HEAD, n_tokens);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n_tokens);
        ggml_tensor * mc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * mb = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL, n_pool);
        ggml_tensor * tl = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KPOOL - 1, n_tokens);
        ggml_tensor * op = ggml_lightning_indexer_qsa(ctx, q, k, w, v, mc, mb, tl, n_cell);

        ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
        if (!backend) { std::fprintf(stderr, "backend init failed\n"); return 2; }
        ggml_backend_alloc_ctx_tensors(ctx, backend);

        ggml_backend_tensor_set(q,  q_h.data(),  0, q_h.size()*sizeof(float));
        ggml_backend_tensor_set(k,  k_q.data(),  0, k_q.size());
        ggml_backend_tensor_set(w,  w_h.data(),  0, w_h.size()*sizeof(float));
        ggml_backend_tensor_set(v,  vis_h.data(),0, vis_h.size()*sizeof(int));
        ggml_backend_tensor_set(mc, map_h.data(),0, map_h.size()*sizeof(int));
        ggml_backend_tensor_set(mb, memb_h.data(),0, memb_h.size()*sizeof(int));
        ggml_backend_tensor_set(tl, tail_h.data(),0, tail_h.size()*sizeof(int));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, op);

        setenv("BEL_QSA_SM75", "1", 1);
        const auto status = ggml_backend_graph_compute(backend, gf);
        unsetenv("BEL_QSA_SM75");
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "graph compute failed: %d\n", (int) status);
            return 1;
        }

        std::vector<int32_t> dst_h(size_t(stride)*n_tokens);
        ggml_backend_tensor_get(op, dst_h.data(), 0, dst_h.size()*sizeof(int32_t));

        // ---- CPU reference, row by row ----
        std::vector<int> exp(stride);
        size_t mismatches = 0, first_bad = SIZE_MAX;
        for (int b = 0; b < n_tokens; ++b) {
            qsa_ref_row(b, n_pool, n_pick, n_cell, stride, q_h, k_f16, w_h, vis_h, memb_h, tail_h, exp);
            const int32_t * got = &dst_h[size_t(b)*stride];
            for (int s = 0; s < stride; ++s) {
                if (got[s] != exp[s]) {
                    ++mismatches;
                    if (first_bad == SIZE_MAX) first_bad = size_t(b)*stride + s;
                }
            }
            if ((b & 1023) == 0) std::printf("  ref row %d/%d\r", b, n_tokens);
        }
        std::printf("\n  mismatched I32 cells: %zu / %zu (%.4f%%)\n",
            mismatches, dst_h.size(), 100.0*mismatches/dst_h.size());
        if (first_bad != SIZE_MAX) {
            const int b = int(first_bad/stride), s = int(first_bad%stride);
            std::printf("  first mismatch at query %d slot %d: got=%d exp=%d\n",
                b, s, dst_h[first_bad], exp[s]);
            if (n_tokens <= 64) {
                const int32_t * got = &dst_h[size_t(b)*stride];
                qsa_ref_row(b, n_pool, n_pick, n_cell, stride, q_h, k_f16, w_h, vis_h, memb_h, tail_h, exp);
                std::printf("  query %d span=[%d,%d):\n  got:", b, vis_h[2*b], vis_h[2*b+1]);
                for (int i = 0; i < 32; ++i) std::printf(" %d", got[i]);
                std::printf("\n  exp:");
                for (int i = 0; i < 32; ++i) std::printf(" %d", exp[i]);
                std::printf("\n");
            }
        }

        // tc path (n_batch>=256 && n_pool>=4096 && Q4_0) uses an FP16 cuBLAS GEMM for
        // scores: FP16 rounding of Q and pooled keys can flip near-tie selections
        // relative to the FP32 legacy path (documented upstream behavior).
        const bool tc_path = n_tokens >= 256 && n_pool >= 4096;
        if (tc_path) {
            // Re-run the reference with FP16-rounded Q as well: the GEMM sees
            // fp16(Q) . fp16(dequant(K)), so this isolates pure accumulation-order noise.
            std::vector<float> q16(q_h.size());
            for (size_t i = 0; i < q_h.size(); ++i) {
                q16[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(q_h[i]));
            }
            std::vector<int> exp16(stride);
            size_t mismatches16 = 0;
            for (int b = 0; b < n_tokens; ++b) {
                qsa_ref_row(b, n_pool, n_pick, n_cell, stride, q16, k_f16, w_h, vis_h, memb_h, tail_h, exp16);
                const int32_t * got = &dst_h[size_t(b)*stride];
                for (int s = 0; s < stride; ++s) mismatches16 += (got[s] != exp16[s]);
            }
            std::printf("  fp16-input ref mismatches: %zu / %zu (%.4f%%)\n",
                mismatches16, dst_h.size(), 100.0*mismatches16/dst_h.size());
        }
        // Selection flips only happen at near-tied score boundaries; allow a small
        // fraction of cell diffs on the tc path, exact match on legacy paths.
        const double tol = tc_path ? 0.05 : 0.0;
        const bool ok = mismatches <= tol*dst_h.size();
        std::printf("  %s (%s path)\n", ok ? "PASS" : "FAIL", tc_path ? "tensor-core" : "legacy");
        if (!ok) ++failures;

        ggml_backend_free(backend);
        ggml_free(ctx);
    }

    std::printf("\n%s\n", failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return failures == 0 ? 0 : 1;
}
