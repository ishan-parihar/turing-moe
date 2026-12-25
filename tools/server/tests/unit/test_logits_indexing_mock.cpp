// Mock regression test for the get_logits_ith "invalid logits id" abort.
//
// Mirrors the indexing arithmetic of tools/server/server-context.cpp:
//   - server_batch.tokens holds up to the effective logical batch size
//   - slot.i_batch = batch.size() - 1 when the prompt completes
//   - tok_idx = slot.i_batch - off is passed to llama_get_logits_ith()
//   - llama_context::output_ids is sized ONCE from cparams.n_batch at context
//     init (src/llama-context.cpp output_reserve(): "init, never resized")
//
// The fork's prefill phase raises cparams.n_batch at runtime
// (enter_prefill_phase(): cparams.n_batch = max(orig_n_batch, chosen_ub)),
// so llama_n_batch() can return e.g. 1024 while output_ids still has 128
// entries. A prompt that completes inside one oversized logical batch then
// produces tok_idx >= 128 -> "out of range [0, 128)" -> GGML_ABORT.
//
// The fix caps the submitted logical batch at the init-time n_batch
// (server_context::impl::n_batch_submit()).
//
// Build & run:
//   g++ -std=c++17 -O2 -o /tmp/test_logits_idx tools/server/tests/unit/test_logits_indexing_mock.cpp
//   /tmp/test_logits_idx

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

struct ctx_state {
    int32_t n_batch_init; // cparams.n_batch at context init (-b 128)
    int32_t n_batch_live; // llama_n_batch() right now, may be inflated by prefill phase
};

// pre-fix behaviour: the server used llama_n_batch() directly
static int32_t n_batch_submit_buggy(const ctx_state & st) {
    return st.n_batch_live;
}

// post-fix: server_context::impl::n_batch_submit()
static int32_t n_batch_submit_fixed(const ctx_state & st) {
    return st.n_batch_init > 0 ? std::min(st.n_batch_init, st.n_batch_live) : st.n_batch_live;
}

// simulate the prompt fill loop of pre_decode(): each update_slots iteration
// appends up to eff_n_batch prompt tokens; returns the tok_idx that
// post_decode() would pass to llama_get_logits_ith() for the last prompt
// token, or -1 if the prompt did not complete in this simulation.
static int32_t last_prompt_tok_idx(int32_t prompt_tokens, int32_t eff_n_batch) {
    int32_t remaining = prompt_tokens;
    while (remaining > 0) {
        const int32_t n_cur = std::min(eff_n_batch, remaining);
        remaining -= n_cur;
        if (remaining == 0) {
            // batch.size() == n_cur, slot.i_batch = n_cur - 1, off = 0 for the
            // single chunk since n_cur <= eff_n_batch <= live n_batch
            return n_cur - 1;
        }
    }
    return -1;
}

static int failures = 0;

static void check(bool ok, const char * what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) {
        ++failures;
    }
}

} // namespace

int main() {
    // EXEC-02 configuration: -b 128 -ub 64, prompt ~311 tokens
    const ctx_state prefill_inflated{128, 1024};
    const ctx_state normal{128, 128};

    // --- reproduces the abort on the buggy path -------------------------
    {
        const int32_t eff = n_batch_submit_buggy(prefill_inflated);
        const int32_t idx = last_prompt_tok_idx(311, eff);
        std::printf("buggy path: eff_n_batch=%d -> tok_idx=%d (output_ids size=%d)\n",
                    eff, idx, prefill_inflated.n_batch_init);
        check(idx == 310, "buggy path reproduces id=310");
        check(idx >= prefill_inflated.n_batch_init,
              "buggy path index exceeds output_ids capacity (the abort)");
    }

    // --- the fix keeps every submitted logical batch inside output_ids ---
    for (const ctx_state st : {prefill_inflated, normal}) {
        const int32_t eff = n_batch_submit_fixed(st);
        check(eff <= st.n_batch_init, "clamped n_batch <= init n_batch");

        // worst case over a range of prompt sizes and live n_batch values
        bool all_ok = true;
        int32_t worst = -1;
        for (int32_t live : {128, 256, 512, 1024, 2048}) {
            const ctx_state cur{st.n_batch_init, live};
            const int32_t eff_live = n_batch_submit_fixed(cur);
            for (int32_t prompt = 1; prompt <= 5000; prompt += 1) {
                const int32_t idx = last_prompt_tok_idx(prompt, eff_live);
                if (idx >= st.n_batch_init) {
                    all_ok = false;
                    worst = idx;
                }
            }
        }
        check(all_ok, "all prompt sizes stay inside output_ids capacity");
        if (!all_ok) {
            std::printf("  worst offending idx = %d\n", worst);
        }
    }

    // sanity: with the clamp, a 311-token prompt still completes, in 3 chunks
    {
        const int32_t idx = last_prompt_tok_idx(311, n_batch_submit_fixed(prefill_inflated));
        check(idx == 54, "311-token prompt -> tok_idx=54 after clamp");
    }

    if (failures == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }
    std::printf("%d TEST(S) FAILED\n", failures);
    return 1;
}
