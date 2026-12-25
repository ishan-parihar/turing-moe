// test-output-ids-resize.cpp -- regression test for the dynamic output_ids
// resize needed when enter_prefill_phase() raises cparams.n_batch after the
// first output_reserve() (upstream issue #66). Decodes a prompt larger than the
// initial n_batch on a generated MoE model with a GPU backend present and
// verifies that logits for a late batch token resolve cleanly.

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

int decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks,
        llama_pos pos0, bool last_logits) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    batch.n_tokens = (int32_t) toks.size();
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]      = toks[i];
        batch.pos[i]        = pos0 + (llama_pos) i;
        batch.n_seq_id[i]   = 1;
        batch.seq_id[i][0]  = 0;
        batch.logits[i]     = last_logits && (i + 1 == toks.size());
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model_dir>\n", argv[0]);
        return 77;
    }
    if (!llama_supports_gpu_offload()) {
        std::fprintf(stderr, "skipping test-output-ids-resize: no GPU backend\n");
        return 77;
    }

    // pick a generated MoE model (enter_prefill_phase requires experts);
    // prefer archs exercised by other tests, fall back to the first match
    static const char * preferred[] = {
        "qwen3moe-moe.gguf", "qwen35moe-moe.gguf", "cohere2moe-moe.gguf",
        "lfm2moe-moe.gguf", "gemma4moe-moe.gguf",
    };
    std::string model_path;
    for (const char * p : preferred) {
        const std::string cand = std::string(argv[1]) + "/" + p;
        if (std::filesystem::exists(cand)) {
            model_path = cand;
            break;
        }
    }
    if (model_path.empty()) {
        for (const auto & de : std::filesystem::directory_iterator(argv[1])) {
            const std::string name = de.path().filename().string();
            if (name.size() > 9 && name.substr(name.size() - 9) == "-moe.gguf") {
                model_path = de.path().string();
                break;
            }
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "skipping test-output-ids-resize: no *-moe.gguf in %s\n", argv[1]);
        return 77;
    }

    // force the prefill phase to engage on a small prompt and to probe the
    // largest ubatch first; the VRAM probe still has the final say
    set_env("BEL_PREFILL_MIN_TOKENS", "64");
    set_env("BEL_PREFILL_UBATCH", "2048");

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 1;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = 8192;
    cparams.n_batch    = 128;
    cparams.n_ubatch   = 64;
    cparams.n_seq_max  = 1;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const uint32_t n_batch0 = llama_n_batch(ctx);
    if (n_batch0 != 128) {
        std::fprintf(stderr, "unexpected initial n_batch %u\n", n_batch0);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // probe decode: >= BEL_PREFILL_MIN_TOKENS but < n_batch so it is safe even
    // if the prefill phase cannot activate on this machine
    std::vector<llama_token> probe(96);
    for (size_t i = 0; i < probe.size(); ++i) {
        probe[i] = (llama_token) ((i * 37 + 11) % (size_t) n_vocab);
    }
    if (decode_tokens(ctx, probe, 0, false) != 0) {
        std::fprintf(stderr, "probe decode failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const uint32_t n_batch1 = llama_n_batch(ctx);
    if (n_batch1 <= 160) {
        std::fprintf(stderr, "skipping test-output-ids-resize: prefill phase did not raise n_batch (%u -> %u)\n",
                n_batch0, n_batch1);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 77;
    }

    // main check: a batch larger than the original n_batch with the last token
    // producing logits; the output row index (255) exceeds the original
    // output_ids capacity of 128
    const size_t n_test = std::min<size_t>(n_batch1, 256);
    std::vector<llama_token> toks(n_test);
    for (size_t i = 0; i < toks.size(); ++i) {
        toks[i] = (llama_token) ((i * 53 + 7) % (size_t) n_vocab);
    }
    if (decode_tokens(ctx, toks, (llama_pos) probe.size(), true) != 0) {
        std::fprintf(stderr, "main decode failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const float * logits = llama_get_logits_ith(ctx, (int32_t) (n_test - 1));
    if (logits == nullptr) {
        std::fprintf(stderr, "FAIL: logits for batch index %zu are unavailable (output_ids did not grow)\n", n_test - 1);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    bool finite = true;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            finite = false;
            break;
        }
    }
    if (!finite) {
        std::fprintf(stderr, "FAIL: non-finite logits\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::printf("PASS: n_batch %u -> %u, decode of %zu tokens, logits row OK\n",
            n_batch0, n_batch1, n_test);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
