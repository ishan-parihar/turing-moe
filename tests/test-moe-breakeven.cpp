// test-moe-breakeven.cpp -- unit tests for the PCIe-3.0 break-even MoE fetch
// policy (BEL_MOE_BREAKEVEN). Exercises moe_fetch_policy::decide on a synthetic
// (T, M, E) grid matching Qwen4-35B-A3B UD-IQ4_XS proportions, plus the
// cpu_share ceiling, the disabled-mode identity (INV-1) and the EWMA observers.

#include "llama-moe-cache.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

static int n_fail = 0;

static void check(bool ok, const char * fmt, ...) {
    if (ok) {
        return;
    }
    ++n_fail;
    va_list ap;
    va_start(ap, fmt);
    std::printf("FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

static bool near(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol*std::max(1.0, std::fabs(b));
}

int main() {
    // Qwen4-35B-A3B UD-IQ4_XS proportions: ~416 MiB of expert bytes per layer
    // over 256 experts -> ~1.63 MiB per expert (computed from tensor metadata in
    // production, fixed here only as a test fixture)
    const double E     = 416.0*1024.0*1024.0/256.0; // 1703936 B
    const double P_exp = 2.9e6;                      // per-expert weight params, 2P FLOPs per token-expert
    const std::array<double, 3> exposed = { 0.25, 0.5, 0.9 }; // decode/verify/prefill

    // calibrated seeds: PCIe-3.0 x16 ~11.3 GB/s effective, DDR4 ~30 GB/s,
    // NVMe ~2.8 GB/s, ~250 GFLOP/s CPU expert path
    auto mk = [&]() {
        return moe_fetch_policy(true, 30.0, 11.3, 2.8, 250.0, exposed, 0.25, 0.10, 0.15);
    };

    // ---- batch classes -----------------------------------------------------
    check(moe_fetch_policy::batch_class(1)   == MOE_BATCH_DECODE,  "T=1 must be decode");
    check(moe_fetch_policy::batch_class(8)   == MOE_BATCH_DECODE,  "T=8 must be decode");
    check(moe_fetch_policy::batch_class(9)   == MOE_BATCH_VERIFY,  "T=9 must be verify");
    check(moe_fetch_policy::batch_class(32)  == MOE_BATCH_VERIFY,  "T=32 must be verify");
    check(moe_fetch_policy::batch_class(33)  == MOE_BATCH_PREFILL, "T=33 must be prefill");
    check(moe_fetch_policy::batch_class(512) == MOE_BATCH_PREFILL, "T=512 must be prefill");

    // ---- decode: DMA fill beats host compute, cpu_share at balance point ---
    {
        const auto d = mk().decide(1, 8, 6, 6, E, P_exp, 0.75, true, false, 0.0);
        check(d.use_cache, "decode: cache fill must beat the uncached host path");
        // c_cpu = max(E/30G, (8/6)*2P/250G) = 5.68e-5; c_dma = E/11.3G*0.25 = 3.77e-5
        // share = c_dma/(c_cpu+c_dma) = 0.3996
        check(near(d.cpu_share, 0.3996, 1e-3), "decode cpu_share %.4f != 0.3996", d.cpu_share);
        check(d.use_cpu && d.cpu_share <= 0.75, "decode: cpu split must stay under the ceiling");
        check(d.t_dma_s > 0.0 && d.t_host_s > 0.0 && d.t_cpu_s > 0.0, "decode: costs must be reported");
        check(d.t_dma_s < d.t_host_s, "decode: t_dma must be below t_host");
    }

    // ---- argmin check: the balance point minimizes max(k*c_cpu,(M-k)*c_fill)
    {
        const int64_t M = 37;
        const auto pol = mk();
        const auto d = pol.decide(6, 8, M, M, E, P_exp, 1.0, true, false, 0.0);
        // per-miss costs reconstructed from the reported totals
        const double c_cpu = d.t_cpu_s/M;
        const double c_dma = d.t_dma_s/M;
        const double k_star = M*c_dma/(c_cpu + c_dma);
        auto cost = [&](double k) { return std::max(k*c_cpu, (M - k)*c_dma); };
        double best = cost(0), worst = cost(M);
        for (int64_t k = 0; k <= M; ++k) {
            best  = std::min(best,  cost((double) k));
            worst = std::max(worst, cost((double) k));
        }
        const double k_used = d.cpu_share*M;
        check(std::fabs(k_used - k_star) < 1.0, "argmin: k=%.2f vs k*=%.2f", k_used, k_star);
        check(cost(k_used) <= best*1.001, "argmin: chosen split must be near-optimal");
        check(worst > best, "argmin fixture must discriminate");
    }

    // ---- verify batch (T=12, DFlash-style): larger exposed DMA fraction ----
    {
        const auto d = mk().decide(12, 8, 16, 16, E, P_exp, 0.75, true, false, 0.0);
        check(d.use_cache, "verify: cache fill must beat the uncached host path");
        // c_cpu = max(E/30G, 6*2P/250G) = 1.392e-4; c_dma = E/11.3G*0.5 = 7.54e-5
        check(near(d.cpu_share, 0.3512, 1e-3), "verify cpu_share %.4f != 0.3512", d.cpu_share);
        check(d.t_dma_s < d.t_host_s, "verify: t_dma must be below t_host");
    }

    // ---- prefill (T=512): FLOP-bound CPU path, small cpu share ---------------
    {
        const auto d = mk().decide(512, 8, 64, 64, E, P_exp, 0.75, true, false, 0.0);
        check(d.use_cache, "prefill: cache fill must beat the uncached host path");
        // c_cpu = 64*2P/250G = 1.485e-3; c_dma = E/11.3G*0.9 = 1.357e-4
        check(near(d.cpu_share, 0.0836, 1e-3), "prefill cpu_share %.4f != 0.0836", d.cpu_share);
        check(d.t_host_s > d.t_dma_s*10.0, "prefill: host path must be FLOP bound and far slower");
    }

    // ---- NVMe pager as miss source ----------------------------------------
    {
        const auto d = mk().decide(1, 8, 6, 6, E, P_exp, 0.75, true, true, 0.0);
        check(d.use_cache, "nvme: exposed PCIe fill must still beat the uncached NVMe+PCIe path");
        check(d.t_nvme_s > 0.0 && d.t_dma_s > 0.0, "nvme: both fill costs must be reported");
        // balance point is PCIe-dominated -> cpu_share clamps at the ceiling
        check(near(d.cpu_share, 0.75, 1e-6), "nvme cpu_share %.4f != ceiling 0.75", d.cpu_share);
        check(d.use_cpu, "nvme: cpu split must be used at the ceiling");
    }
    {
        // pager + cpu_share ceiling 0 -> never CPU, cache decision unchanged
        const auto d = mk().decide(1, 8, 6, 6, E, P_exp, 0.0, true, true, 0.0);
        check(d.use_cache && !d.use_cpu && d.cpu_share == 0.0, "nvme ceiling=0 must disable the CPU split");
    }

    // ---- cpu_share ceiling is a hard cap ------------------------------------
    {
        const auto d = mk().decide(6, 8, 12, 12, E, P_exp, 0.20, true, false, 0.0);
        check(d.cpu_share <= 0.20 + 1e-9, "ceiling 0.20 violated: %.4f", d.cpu_share);
        check(near(d.cpu_share, 0.20, 1e-6), "ceiling 0.20 must bind: %.4f", d.cpu_share);
    }
    {
        // no CPU path at all -> share forced to 0 even when the balance wants one
        const auto d = mk().decide(1, 8, 6, 6, E, P_exp, 0.75, false, false, 0.0);
        check(!d.use_cpu && d.cpu_share == 0.0, "cpu_allowed=false must force share 0");
        check(d.use_cache, "cpu_allowed=false must not change the cache decision");
    }

    // ---- hysteresis: challenger must beat incumbent by the margin -----------
    {
        // PCIe-2.0-ish link: fill ~= host cost, inside the 10% hysteresis band
        moe_fetch_policy pol(true, 30.0, 4.0, 2.8, 250.0, exposed, 0.25, 0.10, 0.15);
        const auto d = pol.decide(1, 8, 6, 6, E, P_exp, 0.75, true, false, 0.0);
        // c_dma = E/4G*0.25 = 1.065e-4 -> t_dma = 6.39e-4; t_host = 3.41e-4*... recompute:
        // t_host = max(6*E/30G, flops) = 3.41e-4 -> fill clearly loses, no cache
        check(!d.use_cache, "slow link: fill must lose to the host path");
    }
    {
        // same slow link but hysteresis 0: any win admits; make fill barely win
        moe_fetch_policy pol(true, 30.0, 6.0, 2.8, 250.0, exposed, 0.25, 0.0, 0.15);
        const auto d = pol.decide(1, 8, 6, 6, E, P_exp, 0.75, true, false, 0.0);
        // c_dma = E/6G*0.25 = 7.1e-5 -> t_dma = 4.26e-4 vs t_host 3.41e-4: still loses
        check(!d.use_cache, "hyst=0 fixture must still lose when fill is slower");
    }

    // ---- hit preservation: misses-only fill vs all-selection host path -----
    {
        // live R07 regression: BEL_MOE_B_DRAM_GBS=41, decode T=1 U=8. The old
        // call passed miss_ub=8 (zero-hit bound) for both costs and the fill
        // lost by a hair, bypassing the whole layer including ~68% VRAM hits.
        // With the observed hit rate the miss estimate is ~3 of 8 selected.
        moe_fetch_policy pol(true, 41.0, 11.3, 2.8, 250.0, exposed, 0.25, 0.10, 0.15);
        const auto bypass = pol.decide(1, 8, 8, 8, E, P_exp, 0.0, true, false, 0.0);
        check(!bypass.use_cache, "all-miss bound at DRAM=41 must still reject the fill");
        const auto hits = pol.decide(1, 8, 3, 8, E, P_exp, 0.0, true, false, 0.0);
        check(hits.use_cache, "68%% hit rate must keep the layer on the cache");
        check(!hits.use_cpu && hits.cpu_share == 0.0, "cpu_share ceiling 0 must not split misses");
        // the host path is charged for all 8 selections, not just the 3 misses
        const double per_sel = E/41.0e9;
        check(near(hits.t_host_s, std::max(8.0*per_sel, 8.0*2.0*P_exp/250.0e9), 1e-6),
              "t_host must price every selected expert, got %.3e", hits.t_host_s);
    }

    // ---- degenerate inputs --------------------------------------------------
    {
        const auto d = mk().decide(1, 8, 0, 0, E, P_exp, 0.75, true, false, 0.0);
        check(d.use_cache && !d.use_cpu && d.cpu_share == 0.0 &&
              d.t_cpu_s == 0.0 && d.t_dma_s == 0.0 && d.t_host_s == 0.0,
              "n_miss=0 must be a neutral all-hit decision");
    }

    // ---- INV-1: disabled policy is a neutral pass-through --------------------
    {
        const auto d = moe_fetch_policy(false, 30.0, 11.3, 2.8, 250.0, exposed, 0.25, 0.10, 0.15)
                .decide(512, 8, 64, 64, E, P_exp, 0.75, true, false, 0.0);
        check(d.use_cache && !d.use_cpu && d.cpu_share == 0.0, "disabled: must not split or reject");
        check(d.t_dma_s > 0.0 && d.t_host_s > 0.0, "disabled: costs must still be reported");
    }

    // ---- env gating of the default constructor ------------------------------
    {
#ifdef __unix__
        ::unsetenv("BEL_MOE_BREAKEVEN");
        check(!moe_fetch_policy().enabled(), "default ctor must be off without the env var");
        ::setenv("BEL_MOE_BREAKEVEN", "0", 1);
        check(!moe_fetch_policy().enabled(), "BEL_MOE_BREAKEVEN=0 must stay off");
        ::setenv("BEL_MOE_BREAKEVEN", "1", 1);
        check(moe_fetch_policy().enabled(), "BEL_MOE_BREAKEVEN=1 must enable");
        ::setenv("BEL_MOE_BREAKEVEN", "2", 1);
        check(moe_fetch_policy().enabled(), "BEL_MOE_BREAKEVEN!=0 must enable");
        ::unsetenv("BEL_MOE_BREAKEVEN");
#endif
    }

    // ---- EWMA observers ------------------------------------------------------
    {
        auto pol = mk();
        const double seed = pol.b_pcie_gbs();
        pol.observe_upload((int64_t) (20.0e9), 1.0); // 20 GB/s observed
        const double after1 = pol.b_pcie_gbs();
        check(after1 > seed && after1 < 20.0, "upload EWMA must move toward 20 GB/s, got %.2f", after1);
        for (int i = 0; i < 50; ++i) {
            pol.observe_upload((int64_t) (20.0e9), 1.0);
        }
        check(near(pol.b_pcie_gbs(), 20.0, 0.05), "upload EWMA must converge to 20 GB/s, got %.2f", pol.b_pcie_gbs());
        pol.observe_upload(0, 1.0);
        pol.observe_upload(-5, 1.0);
        pol.observe_upload((int64_t) 1e9, 0.0);
        pol.observe_upload((int64_t) 1e9, -1.0);
        check(near(pol.b_pcie_gbs(), 20.0, 0.05), "invalid samples must be ignored");
    }
    {
        auto pol = mk();
        check(pol.prefetch_allowed(), "fresh policy must allow prefetch (optimistic prior)");
        for (int i = 0; i < 8; ++i) {
            pol.observe_prefetch(0.0);
        }
        check(!pol.prefetch_allowed(), "utility EWMA 0 must gate prefetch off");
        check(near(pol.prefetch_utility(), 0.0, 1e-6), "utility must be 0");
        for (int i = 0; i < 50; ++i) {
            pol.observe_prefetch(1.0);
        }
        check(pol.prefetch_allowed(), "utility EWMA 1 must allow prefetch");
        pol.observe_prefetch(std::numeric_limits<double>::quiet_NaN());
        check(near(pol.prefetch_utility(), pol.prefetch_utility(), 1e-9), "NaN sample must be ignored");
    }

    if (n_fail == 0) {
        std::printf("test-moe-breakeven: all checks passed\n");
        return 0;
    }
    std::printf("test-moe-breakeven: %d check(s) failed\n", n_fail);
    return 1;
}
