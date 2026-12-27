// test-e8m0-scale.cpp -- E8M0 scale validation for the MoE fetch path.
//
// ggml/ is frozen, so the device-side references cannot be called from a CPU
// test. This file carries verbatim CPU ports of the three references:
//   - ggml_e8m0_to_fp32            (ggml/src/ggml-impl.h:494)
//   - ggml_cuda_e8m0_to_fp32       (ggml/src/ggml-cuda/common.cuh:933, CUDART<12080
//                                   fallback branch; >=12080 uses __nv_cvt_e8m0_to_bf16raw)
//   - compute_e8m0_scale           (ggml/src/ggml-cuda/quantize.cu:155)
// and validates their edge-case behaviour over logspace(1e-30, 1e30), denormal
// boundaries, zero, NaN and Inf. Any discrepancy found is reported, not fixed.

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

// ---- verbatim port: ggml-impl.h ggml_e8m0_to_fp32 -------------------------
static float ref_e8m0_to_fp32(uint8_t x) {
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000; // 2^-127 as a fp32 subnormal
    } else {
        bits = (uint32_t) x << 23;
    }
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// ---- verbatim port: common.cuh ggml_cuda_e8m0_to_fp32 fallback ------------
static float ref_cuda_e8m0_to_fp32(uint8_t x) {
    uint32_t bits;
    if (x == 0) {
        bits = 0x00400000;
    } else {
        bits = (uint32_t) x << 23;
    }
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// ---- port: quantize.cu compute_e8m0_scale ----------------------------------
// __float2int_rn -> nearbyintf (round to nearest, ties to even)
static uint8_t ref_compute_e8m0_scale(float amax) {
    if (!(amax > 0.0f)) {
        return 0;
    }
    constexpr int FP4_E2M1_EMAX = 2;
    const float e = std::log2f(amax);
    const int e_int = (int) std::nearbyintf(e);
    const int shared_exp = e_int - FP4_E2M1_EMAX;
    int biased = shared_exp + 127;
    biased = std::max(biased, 0);
    biased = std::min(biased, 254);
    return (uint8_t) biased;
}

static int n_fail = 0;
static void check(bool ok, const char * fmt, ...) {
    if (ok) return;
    ++n_fail;
    va_list ap;
    va_start(ap, fmt);
    std::printf("FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

int main() {
    // ---- e8m0 -> fp32: all 256 codes ---------------------------------------
    for (int x = 0; x < 256; ++x) {
        const float a = ref_e8m0_to_fp32((uint8_t) x);
        const float b = ref_cuda_e8m0_to_fp32((uint8_t) x);
        uint32_t ba, bb;
        std::memcpy(&ba, &a, 4);
        std::memcpy(&bb, &b, 4);
        check(ba == bb, "cpu/cuda-fallback disagree at code %d", x);
        if (x == 0) {
            check(ba == 0x00400000u, "code 0 must be the 2^-127 subnormal, got 0x%08x", ba);
            check(a > 0.0f && a < std::numeric_limits<float>::min(), "code 0 must be a positive subnormal");
        } else if (x == 255) {
            // the NaN branch is commented out upstream: 0xFF -> exponent all-ones,
            // mantissa 0 -> +inf, NOT NaN
            check(std::isinf(a) && a > 0.0f, "code 255 must be +inf, got %g", a);
        } else {
            const double expect = std::ldexp(1.0, x - 127);
            check(a == (float) expect, "code %d: %g != 2^%d", x, a, x - 127);
        }
    }
    check(ref_e8m0_to_fp32(127) == 1.0f, "code 127 must be exactly 1.0");
    check(ref_e8m0_to_fp32(1) == std::numeric_limits<float>::min(), "code 1 must be FLT_MIN");
    check(ref_e8m0_to_fp32(254) == std::ldexp(1.0f, 127), "code 254 must be 2^127");

    // ---- compute_e8m0_scale: hand-picked anchors -----------------------------
    struct { float amax; uint8_t want; const char * note; } anchors[] = {
        { 0.0f,        0,   "zero" },
        { -1.0f,       0,   "negative" },
        { std::numeric_limits<float>::quiet_NaN(), 0, "NaN: !(amax>0) -> 0" },
        { -0.0f,       0,   "negative zero" },
        { 1.0f,        125, "log2=0 -> shared=-2 -> biased=125" },
        { 0.5f,        124, "log2=-1 -> biased=124" },
        { 2.0f,        126, "log2=1 -> biased=126" },
        { 4.0f,        127, "log2=2 -> biased=127" },
        { 0.75f,       125, "log2=-0.415 rounds to 0 -> biased=125" },
        { 0.6f,        124, "log2=-0.737 rounds to -1 -> biased=124" },
        { 0.4f,        124, "log2=-1.32 rounds to -1 -> biased=124" },
        { 1e30f,       225, "log2~99.66 -> e_int=100 -> biased=225" },
        { 1e-30f,      25,  "log2~-99.66 -> e_int=-100 -> biased=25" },
        { 3.0e38f,     253, "near FLT_MAX -> biased=253" },
        // biased=254 needs e_int>=130 i.e. amax > 2^128.5, above FLT_MAX: the
        // upper clamp is unreachable for finite inputs (only the +inf edge)
        { 1e-37f,      2,   "log2~-122.9 -> biased=2" },
        { 1e-38f,      0,   "log2~-126.23 -> e_int=-126 -> biased<0 -> clamp 0" },
        { 1e-40f,      0,   "denormal-range amax clamps to 0" },
        { std::numeric_limits<float>::denorm_min(), 0, "smallest denormal -> 0" },
        { std::numeric_limits<float>::min(), 0,     "FLT_MIN log2=-126 -> biased=-1 -> 0" },
        { std::numeric_limits<float>::max(), 253,   "FLT_MAX log2~127.99999 -> e_int=128 -> biased=253" },
    };
    for (const auto & a : anchors) {
        const uint8_t got = ref_compute_e8m0_scale(a.amax);
        check(got == a.want, "amax=%g (%s): scale byte %u != %u", a.amax, a.note, got, a.want);
    }

    // ---- logspace sweep 1e-45..1e30 (covers the clamp-to-0 region) -----------
    {
        uint8_t prev = 0;
        int n_zero = 0, n_clamped = 0, n_mid = 0;
        for (int i = 0; i <= 1500; ++i) {
            const double e = -45.0 + 75.0*i/1500.0;
            const float amax = (float) std::pow(10.0, e);
            const uint8_t s = ref_compute_e8m0_scale(amax);
            check(s <= 254, "scale byte out of range: %u", s);
            if (s == 0) { n_zero++; }
            else if (s == 254) { n_clamped++; }
            else { n_mid++; }
            check(s >= prev, "scale must be monotone non-decreasing: %u after %u at 1e%.2f", s, prev, e);
            prev = s;
            // round-trip: decoded scale must bracket amax within the E2M1 range
            if (s > 0 && s < 254 && std::isfinite(amax) && amax > 0.0f) {
                const float scale = ref_e8m0_to_fp32(s);
                const double ratio = (double) amax/scale;
                // log2(amax) in [e_int-0.5, e_int+0.5] -> ratio in ~[2.83, 5.66]
                check(ratio > 2.0 && ratio < 8.0,
                      "amax=%g scale byte %u -> ratio %.3f outside E2M1 bracket", amax, s, ratio);
            }
        }
        check(n_zero > 0 && n_mid > 0 && n_clamped == 0, "sweep coverage: zero=%d mid=%d clamp=%d", n_zero, n_mid, n_clamped);
        std::printf("logspace sweep: %d mid-range, %d clamped-to-0, %d at-254\n", n_mid, n_zero, n_clamped);
    }

    // ---- denormal boundary sweep --------------------------------------------
    {
        // floats just above/below FLT_MIN and the smallest denormals
        const float pts[] = {
            std::numeric_limits<float>::denorm_min(),
            std::numeric_limits<float>::denorm_min()*3.0f,
            std::numeric_limits<float>::denorm_min()*64.0f,
            std::numeric_limits<float>::denorm_min()*128.0f, // == FLT_MIN
            std::numeric_limits<float>::min(),
            std::numeric_limits<float>::min()*1.5f,
            std::numeric_limits<float>::min()*2.0f,
            1e-37f, 1e-36f,
        };
        for (float a : pts) {
            const uint8_t s = ref_compute_e8m0_scale(a);
            std::printf("denormal probe amax=%.9g -> scale byte %u\n", a, s);
            check(s <= 254, "denormal probe out of range");
        }
    }

    // ---- Inf edge case (reported, not fixed: ggml/ is frozen) -----------------
    {
        const uint8_t s = ref_compute_e8m0_scale(std::numeric_limits<float>::infinity());
        // amax=+inf passes the amax>0 guard; log2(inf)=inf and the float->int
        // conversion is out of range (UB on device, cvttss2si indefinite on
        // host). Whatever the host produces must still land in [0,254].
        check(s <= 254, "+inf amax produced out-of-range byte %u", s);
        std::printf("EDGE +inf amax -> scale byte %u (float2int out-of-range; see artifact)\n", s);
    }

    if (n_fail == 0) {
        std::printf("test-e8m0-scale: all checks passed\n");
        return 0;
    }
    std::printf("test-e8m0-scale: %d check(s) failed\n", n_fail);
    return 1;
}
