#include "server-connect.h"
#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-cors-proxy.h"
#include "server-stream.h"
#include "server-tools.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "betelgeuse-splash.h"
#include "speculative.h"
#include "betelgeuse-profile.h"
#include "betelgeuse-endpoints.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <signal.h>
#include <sstream>
#include <thread> // for std::thread::hardware_concurrency
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

// how the server is run; everything is on when it is the llama-server binary
struct server_run_opts {
    bool install_signal_handlers = true; // off when embedded in llama-cli, which handles them itself
    bool resolve_model           = true; // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

//
// shared by every role
//

static server_role_type server_role_detect(const common_params & params, server_role & role) {
    if (role.is_managed_by_router()) {
        return role.get_role();
    }
    // a server given no model is a router
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty();
    return has_model ? SERVER_ROLE_INSTANCE : SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool server_prepare_params(common_params & params, server_role_type role_type) {
    size_t speculative_method_count = 0;
    for (const auto type : params.speculative.types) {
        if (type != COMMON_SPECULATIVE_TYPE_NONE) {
            ++speculative_method_count;
        }
    }
    if (speculative_method_count > 1) {
        // ngram-mod + draft-dflash2 is the one supported pairing: the
        // impl priority order drafts ngram-mod first, DFlash2 fills misses
        const bool has_ngram_mod = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                             COMMON_SPECULATIVE_TYPE_NGRAM_MOD) != params.speculative.types.end();
        const bool has_dflash2 = std::find(params.speculative.types.begin(), params.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) != params.speculative.types.end();
        if (!(speculative_method_count == 2 && has_ngram_mod && has_dflash2)) {
            SRV_ERR("%s", "only one speculative decoding method can be active at a time (ngram-mod + draft-dflash2 allowed)\n");
            return false;
        }
    }

    if (role_type != SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        if (params.n_parallel < 0) {
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized = params.kv_unified_per_slot > 0 &&
                                     params.n_ctx == 0 &&
                                     (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n", params.n_parallel,
                params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing llama-connect fails-fast
    if (params.server_connect) {
        const std::string reason = server_connect::unavailable_reason(params);
        if (!reason.empty()) {
            SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.server_connect_code = server_connect::resolve_code(params.server_connect_code);
    } else if (!params.server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.server_connect_code.clear();
    }

    return true;
}

// the API of every server; a router points the handlers in routes at its proxies before calling this
static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/betelgeuse/telemetry",     ex_wrapper(routes.get_betelgeuse_telemetry));
    ctx_http.get ("/v1/betelgeuse/telemetry",  ex_wrapper(routes.get_betelgeuse_telemetry));
    ctx_http.post("/betelgeuse/telemetry/profile",    ex_wrapper(routes.post_betelgeuse_profile));
    ctx_http.post("/v1/betelgeuse/telemetry/profile", ex_wrapper(routes.post_betelgeuse_profile));
    ctx_http.get ("/betelgeuse",               ex_wrapper(routes.get_betelgeuse_dashboard));
    ctx_http.get ("/betelgeuse/",              ex_wrapper(routes.get_betelgeuse_dashboard));
    ctx_http.get ("/dashboard",                 ex_wrapper(routes.get_betelgeuse_dashboard));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
    ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions",         ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions",      ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts",                      ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech",          ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",             ex_wrapper(routes.post_speech_oai));
    ctx_http.ws  ("/v1/realtime",              routes.ws_realtime);
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone",             ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void server_register_stream_routes(
        server_http_context & ctx_http,
        const server_http_context::handler_t & stream_get,
        const server_http_context::handler_t & streams_lookup,
        const server_http_context::handler_t & stream_delete) {
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool server_setup_features(
        server_http_context & ctx_http,
        const common_params & params,
        server_mcp & mcp_mgr,
        server_tools & tools,
        server_role_type role_type) {
    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.server_tools.empty() || !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty() || params.ui_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" || string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without an API key\n");
        SRV_ERR("%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.server_connect) {
        warn_names.push_back("peer-to-peer tunnel (llama-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Llama Chat for MCP)
    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_make_handler("GET",  params.ui_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_make_handler("POST", params.ui_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.ui_mcp_proxy_allow_private_urls
            ? "MCP proxy (experimental, local and private addresses allowed)"
            : "MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr, params.server_tools_runtime);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(tools.handle_tasks_events));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(tools.handle_tasks_output));
        ctx_http.post("/tools/tasks",        ex_wrapper(tools.handle_tasks_create));
        ctx_http.del ("/tools/tasks",        ex_wrapper(tools.handle_tasks_stop));
        if (!params.server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(res_403));
        ctx_http.post("/tools/tasks",        ex_wrapper(res_403));
        ctx_http.del ("/tools/tasks",        ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty()) features += ", ";
            features += name;
        }
        SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

static void server_install_signal_handlers() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
}

// once the HTTP server listens: log the addresses and spawn llama-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool server_on_listening(server_http_context & ctx_http, const common_params & params, server_connect & connect_proc) {
    for (const auto & address : ctx_http.listening_addresses) {
        SRV_INF("listening on %s\n", address.c_str());
    }

    if (params.server_connect && !connect_proc.start(params, ctx_http.port)) {
        SRV_ERR("%s", "exiting due to llama-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and single-model mode
struct server_download_progress : public common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const common_download_progress &)> on_progress;
    std::function<bool()> should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const common_download_progress & p) override {
        notify(p);
    }
    void on_update(const common_download_progress & p) override {
        int64_t now = ggml_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const common_download_progress & p, bool) override {
        notify(p);
    }
    bool is_cancelled() const override {
        return should_stop ? should_stop() : false;
    }
};

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int server_run_download(common_params & params, server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread = role.setup([cancelled](int) {
        cancelled->store(true, std::memory_order_relaxed);
    });

    server_download_progress dl;
    dl.on_progress = [&role](const common_download_progress & p) {
        role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
            {"url", p.url},
            {"downloaded", p.downloaded},
            {"total", p.total},
        });
    };
    dl.should_stop = [cancelled]() {
        return cancelled->load(std::memory_order_relaxed);
    };

    bool ok = true;
    try {
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"result", ok ? "download_finished" : "download_failed"},
    });

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int server_run_measure(common_params & params, server_role & role, common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // TODO: mmproj is not in llama_get_memory_breakdown, a multimodal model is underestimated
    json payload;
    try {
        common_memory_reports m = common_measure_memory(params);
        payload = {
            {"result",      "measured"},
            {"n_ctx_train", m.n_ctx_train},
            {"min",         server_model_memory(m.n_ctx_min, m.info_min).to_json()},
            {"max",         server_model_memory(m.n_ctx_max, m.info_max).to_json()},
        };
        SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n",
            model_name.c_str(), m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            {"result", "failed"},
            {"error",  e.what()},
        };
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_MEASURING), payload);
    return 0;
}

//
// Ollama-compatible discovery API (/api/*)
//
// served by both the router and single-model mode so harnesses that speak the
// Ollama API can auto-discover the local models on the same port
//

struct ollama_model_entry {
    std::string name;
    std::vector<std::string> files;   // GGUF files, for the size and modified_at fields
    std::string shard1;               // first shard, for the GGUF metadata
    std::string status;               // server_model_status_to_string(), empty when unknown
    uint64_t size_vram = 0;           // VRAM bytes of the running instance, when known
    bool size_vram_known = false;
    common_preset preset;             // router mode only, for /api/show
    bool has_preset = false;
};

static uint64_t ollama_files_size(const std::vector<std::string> & files, int64_t * modified_ms = nullptr) {
    uint64_t total = 0;
    int64_t latest = 0;
    for (const auto & p : files) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(p, ec);
        if (ec) {
            continue;
        }
        total += (uint64_t) sz;
        const auto wt = std::filesystem::last_write_time(p, ec);
        if (!ec) {
            // file_clock epoch is unspecified; measure the delta against now()
            const auto sys_now = std::chrono::system_clock::now();
            const auto ft_now = std::filesystem::file_time_type::clock::now();
            const auto sys_wt = sys_now - (ft_now - wt);
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                sys_wt.time_since_epoch()).count();
            latest = std::max(latest, ms);
        }
    }
    if (modified_ms) {
        *modified_ms = latest;
    }
    return total;
}

// deterministic placeholder digest in the sha256:<64 hex> shape; the GGUF files
// are too large to hash per request and harnesses do not verify it
static std::string ollama_digest(const ollama_model_entry & e) {
    std::string seed = e.name;
    for (const auto & f : e.files) {
        seed += "|" + f;
    }
    uint64_t h1 = 1469598103934665603ULL, h2 = 1099511628211ULL;
    for (unsigned char c : seed) {
        h1 = (h1 ^ c) * 1099511628211ULL;
        h2 = (h2 + c) * 1469598103934665603ULL;
    }
    std::ostringstream ss;
    ss << "sha256:" << std::hex << std::setfill('0')
       << std::setw(16) << h1 << std::setw(16) << h2
       << std::setw(16) << (h1 ^ h2) << std::setw(16) << (h1 + h2);
    return ss.str();
}

// derive family / parameter_size / quantization_level from the GGUF file name,
// e.g. Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -> qwen4 / 35B-A3B / IQ4_XS
static json ollama_details(const ollama_model_entry & e) {
    std::string base;
    if (!e.files.empty()) {
        base = std::filesystem::path(e.files.front()).filename().string();
    } else {
        base = e.name;
    }
    if (base.size() > 5 && base.compare(base.size() - 5, 5, ".gguf") == 0) {
        base.resize(base.size() - 5);
    }
    // strip the "-0000X-of-0000Y" shard suffix
    const size_t of_pos = base.rfind("-of-");
    if (of_pos != std::string::npos && of_pos > 0) {
        const size_t dash = base.rfind('-', of_pos - 1);
        if (dash != std::string::npos) {
            base = base.substr(0, dash);
        }
    }

    std::vector<std::string> tokens;
    std::stringstream ss(base);
    std::string tok;
    while (std::getline(ss, tok, '-')) {
        if (!tok.empty()) {
            tokens.push_back(tok);
        }
    }

    auto is_param_token = [](const std::string & t) {
        // "35B", "A3B", "1.5B", ...
        if (t.empty() || t.back() != 'B') {
            return false;
        }
        size_t i = 0;
        if (t[0] == 'A') {
            i = 1;
        }
        bool digit = false;
        for (; i < t.size() - 1; ++i) {
            if (std::isdigit((unsigned char) t[i])) {
                digit = true;
            } else if (t[i] != '.') {
                return false;
            }
        }
        return digit;
    };

    size_t param_begin = tokens.size(), param_end = tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (is_param_token(tokens[i])) {
            param_begin = i;
            param_end = i + 1;
            while (param_end < tokens.size() && is_param_token(tokens[param_end])) {
                ++param_end;
            }
            break;
        }
    }

    std::string family, parameter_size, quantization_level;
    if (param_begin < tokens.size()) {
        for (size_t i = 0; i < param_begin; ++i) {
            if (!family.empty()) family += "-";
            family += tokens[i];
        }
        for (size_t i = param_begin; i < param_end; ++i) {
            if (!parameter_size.empty()) parameter_size += "-";
            parameter_size += tokens[i];
        }
        for (size_t i = param_end; i < tokens.size(); ++i) {
            // drop the common unsloth dynamic-quant marker
            if (tokens[i] == "UD") {
                continue;
            }
            if (!quantization_level.empty()) quantization_level += "-";
            quantization_level += tokens[i];
        }
    }
    for (auto & c : family) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (family.empty()) {
        family = "unknown";
    }

    return json {
        {"format",             "gguf"},
        {"family",             family},
        {"parameter_size",     parameter_size},
        {"quantization_level", quantization_level},
    };
}

static json ollama_entry_json(const ollama_model_entry & e, bool include_status) {
    int64_t modified_ms = 0;
    const uint64_t size = ollama_files_size(e.files, &modified_ms);
    std::string modified_at;
    if (modified_ms > 0) {
        const auto modified_tp = std::chrono::system_clock::time_point(
            std::chrono::milliseconds(modified_ms));
        const std::time_t tt = std::chrono::system_clock::to_time_t(modified_tp);
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&tt));
        modified_at = buf;
    }
    json entry = json {
        {"name",       e.name},
        {"model",      e.name},
        {"modified_at", modified_at},
        {"size",       size},
        {"digest",     ollama_digest(e)},
        {"details",    ollama_details(e)},
    };
    if (include_status) {
        entry["status"] = e.status;
    }
    return entry;
}

// scalar GGUF metadata as an Ollama "model_info" object, plus the chat template
static json ollama_gguf_metadata(const std::string & path, std::string * chat_template, std::string * arch) {
    json info = json::object();
    if (chat_template) {
        chat_template->clear();
    }
    if (arch) {
        arch->clear();
    }
    if (path.empty()) {
        return info;
    }
    struct gguf_init_params gp { true, nullptr };
    struct gguf_context * ctx = gguf_init_from_file(path.c_str(), gp);
    if (!ctx) {
        return info;
    }
    const int64_t n_kv = gguf_get_n_kv(ctx);
    for (int64_t i = 0; i < n_kv; ++i) {
        const char * key = gguf_get_key(ctx, i);
        if (!key) {
            continue;
        }
        const std::string k = key;
        if (k == "tokenizer.chat_template") {
            if (chat_template && gguf_get_kv_type(ctx, i) == GGUF_TYPE_STRING) {
                *chat_template = gguf_get_val_str(ctx, i);
            }
            continue; // kept out of model_info, it is reported as "template"
        }
        if (k == "general.architecture" && gguf_get_kv_type(ctx, i) == GGUF_TYPE_STRING) {
            if (arch) {
                *arch = gguf_get_val_str(ctx, i);
            }
        }
        json v;
        switch (gguf_get_kv_type(ctx, i)) {
            case GGUF_TYPE_UINT8:    v = (uint64_t) gguf_get_val_u8(ctx, i); break;
            case GGUF_TYPE_UINT16:   v = (uint64_t) gguf_get_val_u16(ctx, i); break;
            case GGUF_TYPE_UINT32:   v = (uint64_t) gguf_get_val_u32(ctx, i); break;
            case GGUF_TYPE_UINT64:   v = (uint64_t) gguf_get_val_u64(ctx, i); break;
            case GGUF_TYPE_INT8:     v = (int64_t) gguf_get_val_i8(ctx, i); break;
            case GGUF_TYPE_INT16:    v = (int64_t) gguf_get_val_i16(ctx, i); break;
            case GGUF_TYPE_INT32:    v = (int64_t) gguf_get_val_i32(ctx, i); break;
            case GGUF_TYPE_INT64:    v = (int64_t) gguf_get_val_i64(ctx, i); break;
            case GGUF_TYPE_FLOAT32:  v = (double) gguf_get_val_f32(ctx, i); break;
            case GGUF_TYPE_FLOAT64:  v = gguf_get_val_f64(ctx, i); break;
            case GGUF_TYPE_BOOL:     v = gguf_get_val_bool(ctx, i); break;
            case GGUF_TYPE_STRING:   v = gguf_get_val_str(ctx, i); break;
            default:                 continue; // arrays are skipped
        }
        info[k] = std::move(v);
    }
    gguf_free(ctx);
    return info;
}

// router mode: build an entry from the model registry metadata
static ollama_model_entry ollama_entry_from_meta(const server_model_meta & meta) {
    ollama_model_entry e;
    e.name   = meta.name;
    e.status = server_model_status_to_string(meta.status);

    std::string model;
    if (meta.preset.get_option("LLAMA_ARG_MODEL", model) && !model.empty()) {
        e.files.push_back(model);
        e.shard1 = model;
    }
    std::string shards;
    if (meta.preset.get_option("LLAMA_ARG_SHARD", shards) && !shards.empty()) {
        for (auto & s : string_split<std::string>(shards, ',')) {
            s = string_strip(s);
            if (!s.empty()) {
                e.files.push_back(s);
            }
        }
    }

    if (meta.memory.effective.has_value()) {
        uint64_t vram = 0;
        for (const auto & d : meta.memory.effective->devices) {
            if (d.kind == "device" && d.name != "Host") {
                vram += d.self();
            }
        }
        e.size_vram = vram;
        e.size_vram_known = true;
    }
    e.preset = meta.preset;
    e.has_preset = true;
    return e;
}

// single-model mode: build an entry from the server params
static ollama_model_entry ollama_entry_from_params(const common_params & params, const std::string & status) {
    ollama_model_entry e;
    e.name   = params.model.get_name();
    e.status = status;
    e.files  = params.model.get_paths();
    if (!e.files.empty()) {
        e.shard1 = e.files.front();
    }
    return e;
}

// preset options that describe the model files or routing, not generation parameters
static bool ollama_is_model_option(const common_arg & opt) {
    static const std::set<std::string> skip_env = {
        "LLAMA_ARG_MODEL", "LLAMA_ARG_SHARD", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO",
        "LLAMA_ARG_HF_FILE", "LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL", "LLAMA_ARG_MMPROJ_AUTO",
        "LLAMA_ARG_ALIAS", "LLAMA_ARG_TAGS", "LLAMA_ARG_HOST", "LLAMA_ARG_PORT",
        "LLAMA_ARG_NO_MMPROJ", "LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO",
        "LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_JINJA",
    };
    for (const auto & env : opt.get_env()) {
        if (skip_env.count(env)) {
            return true;
        }
    }
    return false;
}

// Ollama /api/show response for one discovered model
static json ollama_show_json(const ollama_model_entry & e) {
    std::string chat_template, arch;
    const json model_info = ollama_gguf_metadata(e.shard1, &chat_template, &arch);

    std::string modelfile = "FROM " + (e.shard1.empty() ? e.name : e.shard1) + "\n";
    std::string parameters;
    if (e.has_preset) {
        for (const auto & [opt, value] : e.preset.options) {
            if (opt.is_preset_only || opt.args.empty() || ollama_is_model_option(opt)) {
                continue;
            }
            std::string key = opt.args.back();
            while (!key.empty() && key.front() == '-') {
                key.erase(key.begin());
            }
            modelfile += "PARAMETER " + key + " " + value + "\n";
            parameters += key + " " + value + "\n";
        }
    }

    json details = ollama_details(e);
    details["parent_model"] = "";
    details["family"] = arch.empty() ? details.value("family", "") : arch;

    return json {
        {"modelfile",   modelfile},
        {"parameters",  parameters},
        {"template",    chat_template},
        {"details",     details},
        {"model_info",  model_info},
        {"capabilities", json::array({"completion", "tools", "thinking"})},
    };
}

// register the /api/* routes; list_fn returns the model entries, show_fn resolves one by name
static void server_register_ollama_routes(
        server_http_context & ctx_http,
        const std::function<std::vector<ollama_model_entry>()> & list_fn,
        const std::function<std::optional<ollama_model_entry>(const std::string &)> & get_fn,
        const std::function<json(const ollama_model_entry &)> & show_fn) {
    ctx_http.get("/api/version", ex_wrapper([](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str({{"version", "0.12.0-betelgeuse"}});
        return res;
    }));

    ctx_http.get("/api/tags", ex_wrapper([list_fn](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json models = json::array();
        for (const auto & e : list_fn()) {
            models.push_back(ollama_entry_json(e, false));
        }
        res->status = 200;
        res->data = safe_json_to_str({{"models", models}});
        return res;
    }));

    ctx_http.get("/api/models", ex_wrapper([list_fn](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json models = json::array();
        for (const auto & e : list_fn()) {
            models.push_back(ollama_entry_json(e, true));
        }
        res->status = 200;
        res->data = safe_json_to_str({{"models", models}});
        return res;
    }));

    ctx_http.get("/api/ps", ex_wrapper([list_fn](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json models = json::array();
        for (const auto & e : list_fn()) {
            if (e.status != "loaded" && e.status != "sleeping") {
                continue;
            }
            json entry = ollama_entry_json(e, false);
            entry["expires_at"] = "";
            if (e.size_vram_known) {
                entry["size_vram"] = e.size_vram;
            }
            models.push_back(std::move(entry));
        }
        res->status = 200;
        res->data = safe_json_to_str({{"models", models}});
        return res;
    }));

    ctx_http.post("/api/show", ex_wrapper([get_fn, show_fn](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);
        std::string name = json_value(body, "name", json_value(body, "model", std::string()));
        if (name.empty()) {
            res->status = 400;
            res->data = safe_json_to_str({{"error", "missing model name"}});
            return res;
        }
        auto entry = get_fn(name);
        if (!entry.has_value()) {
            res->status = 404;
            res->data = safe_json_to_str({{"error", "model not found: " + name}});
            return res;
        }
        res->status = 200;
        res->data = safe_json_to_str(show_fn(*entry));
        return res;
    }));
}

//
// router
//

static int server_run_router(common_params & params, int argc, char ** argv, const server_run_opts & opts) {
    SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv);
    } catch (const std::exception & e) {
        SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics                 = models_routes->proxy_get;
    routes.get_betelgeuse_telemetry    = models_routes->proxy_get;
    routes.post_props                  = models_routes->proxy_post;
    routes.post_completions            = models_routes->proxy_post;
    routes.post_completions_oai        = models_routes->proxy_post;
    routes.post_chat_completions       = models_routes->proxy_post;
    routes.post_control                = models_routes->proxy_post;
    routes.post_responses_oai          = models_routes->proxy_post;
    routes.post_transcriptions_oai     = models_routes->proxy_post;
    routes.post_tts                    = models_routes->proxy_post;
    routes.post_speech_oai             = models_routes->proxy_post;
    routes.ws_realtime                 = models_routes->proxy_ws;
    routes.post_anthropic_messages     = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_infill                 = models_routes->proxy_post;
    routes.post_embeddings             = models_routes->proxy_post;
    routes.post_embeddings_oai         = models_routes->proxy_post;
    routes.post_rerank                 = models_routes->proxy_post;
    routes.post_systemone              = models_routes->proxy_post;
    routes.post_tokenize               = models_routes->proxy_post;
    routes.post_detokenize             = models_routes->proxy_post;
    routes.post_apply_template         = models_routes->proxy_post;
    routes.post_chat_completions_tok   = models_routes->proxy_post;
    routes.post_responses_tok_oai      = models_routes->proxy_post;
    routes.get_lora_adapters           = models_routes->proxy_get;
    routes.post_lora_adapters          = models_routes->proxy_post;
    routes.get_slots                   = models_routes->proxy_get;
    routes.post_slots                  = models_routes->proxy_post;

    // custom routes for router
    routes.get_props                   = models_routes->get_router_props;
    routes.get_models                  = models_routes->get_router_models;

    ctx_http.post("/models",               ex_wrapper(models_routes->post_router_models));
    ctx_http.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
    ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
    ctx_http.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
    ctx_http.del ("/models",               ex_wrapper(models_routes->del_router_models));

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        models_routes->router_stream_get,
        models_routes->router_streams_lookup,
        models_routes->router_stream_delete);

    // Ollama-compatible discovery API backed by the model registry
    server_register_ollama_routes(ctx_http,
        [&models_routes]() {
            std::vector<ollama_model_entry> out;
            for (const auto & meta : models_routes->models.get_all_meta()) {
                if (meta.hidden || meta.status == SERVER_MODEL_STATUS_INCOMPLETE) {
                    continue;
                }
                out.push_back(ollama_entry_from_meta(meta));
            }
            return out;
        },
        [&models_routes](const std::string & name) -> std::optional<ollama_model_entry> {
            auto meta = models_routes->models.get_meta(name);
            if (!meta.has_value() || meta->hidden || meta->status == SERVER_MODEL_STATUS_INCOMPLETE) {
                return std::nullopt;
            }
            return ollama_entry_from_meta(*meta);
        },
        [](const ollama_model_entry & e) { return ollama_show_json(e); });

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_ROUTER)) {
        return 1;
    }

    auto clean_up = [&models_routes, &mcp_mgr]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->stopping.store(true); // maybe redundant, but just to be safe
            models_routes->models.unload_all();
        }
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    ctx_http.is_ready.store(true);
    betelgeuse_endpoints::registration monitor_endpoint(ctx_http.port);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        ctx_http.stop();
    };

    try {
        models_routes->models.load_startup_models();
    } catch (const std::exception & e) {
        SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (opts.install_signal_handlers) {
        server_install_signal_handlers();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    ctx_http.join(); // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int server_run_instance(common_params & params, server_role & role, common_models_handler & models_handler, const server_run_opts & opts) {
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.is_managed_by_router();
    const std::string model_name = server_get_model_name(params);
    server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](server_model_status status, json data = json::object()) {
        data["status"] = server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // struct that contains llama context and inference
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    server_register_routes(ctx_http, routes);
    server_register_stream_routes(ctx_http,
        server_stream_make_get_handler(),
        server_stream_make_lookup_handler(),
        server_stream_make_delete_handler());

    // Ollama-compatible discovery API for the single loaded model
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty();
    if (has_model) {
        server_register_ollama_routes(ctx_http,
            [&params, &ctx_server]() {
                std::vector<ollama_model_entry> out;
                const std::string status = ctx_server.get_llama_context() ? "loaded" : "loading";
                out.push_back(ollama_entry_from_params(params, status));
                return out;
            },
            [&params, &ctx_server](const std::string & name) -> std::optional<ollama_model_entry> {
                const std::string model_name = params.model.get_name();
                const bool match = name.empty() || name == model_name || params.model_alias.count(name) > 0;
                if (!match) {
                    return std::nullopt;
                }
                const std::string status = ctx_server.get_llama_context() ? "loaded" : "loading";
                return ollama_entry_from_params(params, status);
            },
            [](const ollama_model_entry & e) { return ollama_show_json(e); });
    }

    if (!managed) {
        ctx_http.get("/models/sse", ex_wrapper(sse.make_handler([&sse_stopping]() {
            return sse_stopping.load(std::memory_order_relaxed);
        })));
    }

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_INSTANCE)) {
        return 1;
    }

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        sse_stopping.store(true); // disconnect the SSE clients
        ctx_http.stop();
        ctx_server.terminate();
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // -hf / docker: download if needed and resolve the local path. a child resolves what the router downloaded
    if (opts.resolve_model) {
        json progress = json::object(); // url -> {done, total}, the same shape as the router sends
        server_download_progress dl;
        dl.on_progress = [&](const common_download_progress & p) {
            if (p.total == 0) {
                return; // not started yet, or found in the cache
            }
            progress[p.url] = {
                {"done",  p.downloaded},
                {"total", p.total},
            };
            notify("download_progress", {{"progress", progress}});
        };
        try {
            common_models_handler_apply(models_handler, params, managed ? nullptr : &dl);
            if (!progress.empty()) {
                notify("download_finished");
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            notify("download_failed");
            notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.set_state_callback([&](server_state state, json payload) {
        if (managed) {
            role.notify_to_router(server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case SERVER_STATE_LOADING:  notify_status(SERVER_MODEL_STATUS_LOADING, {{"progress", payload}}); break;
            case SERVER_STATE_READY:    notify_status(SERVER_MODEL_STATUS_LOADED);                           break; // wakeup from sleeping
            case SERVER_STATE_SLEEPING: notify_status(SERVER_MODEL_STATUS_SLEEPING);                         break;
            default:                                                                                         break;
        }
    });

    notify_status(SERVER_MODEL_STATUS_LOADING);

    if (!ctx_server.load_model(params)) {
        notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);
    betelgeuse_endpoints::registration monitor_endpoint(ctx_http.port);

    SRV_INF("%s", "model loaded\n");

    json info = routes.get_model_info();
    json memory;
    if (const auto * ll_ctx = ctx_server.get_llama_context()) {
        memory = server_model_memory(llama_n_ctx(ll_ctx), common_memory_breakdown_rows(ll_ctx)).to_json();
    }

    {
        json data = {{"info", info}};
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(SERVER_MODEL_STATUS_LOADED, data);
    }

    shutdown_handler = [&](int) {
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    if (opts.install_signal_handlers) {
        server_install_signal_handlers();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    ctx_server.start_loop();

    clean_up();
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}

//
// entry points
//

static int server_run(common_params & params, int argc, char ** argv, server_role & role, const server_run_opts & opts) {
    common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    const server_role_type role_type = server_role_detect(params, role);

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    common_params_print_info(params, role_type == SERVER_ROLE_INSTANCE);

    if (!server_prepare_params(params, role_type)) {
        return 1;
    }

    switch (role_type) {
        case SERVER_ROLE_DOWNLOAD: return server_run_download(params, role);
        case SERVER_ROLE_MEASURE:  return server_run_measure(params, role, models_handler);
        case SERVER_ROLE_ROUTER:   return server_run_router(params, argc, argv, opts);
        case SERVER_ROLE_INSTANCE: return server_run_instance(params, role, models_handler, opts);
    }

    GGML_ABORT("invalid server role");
}

int llama_server(int argc, char ** argv) {
    server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    bool explicit_spec_type = false;
    for (int i = 1; i < argc; ++i) {
        explicit_spec_type = explicit_spec_type || std::string(argv[i]) == "--spec-type";
    }
    if (!explicit_spec_type && !params.speculative.has_dft()) {
        const auto profile_method = betelgeuse_profile::read_method(params.model.path);
        if (profile_method) {
            try {
                params.speculative.types = common_speculative_types_from_names({*profile_method});
                SRV_INF("using Betelgeuse startup profile: speculative method %s\n", profile_method->c_str());
            } catch (const std::exception & e) {
                SRV_WRN("ignoring invalid Betelgeuse startup profile: %s\n", e.what());
            }
        }
    }
    betelgeuse_show_splash(params.use_color);

    SRV_INF("%s", "initializing ...\n");

    llama_backend_init();
    llama_numa_init(params.numa);

    const int result = server_run(params, argc, argv, role, server_run_opts{});
    common_log_flush(common_log_main());
    return result;
}

int llama_server(common_params & params, int argc, char ** argv) {
    // embedded in llama-cli: it handles the signals, and the model is resolved already
    server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model           = false;

    bool explicit_spec_type = false;
    for (int i = 1; i < argc; ++i) {
        explicit_spec_type = explicit_spec_type || std::string(argv[i]) == "--spec-type";
    }
    if (!explicit_spec_type && !params.speculative.has_dft()) {
        const auto profile_method = betelgeuse_profile::read_method(params.model.path);
        if (profile_method) {
            try {
                params.speculative.types = common_speculative_types_from_names({*profile_method});
                SRV_INF("using Betelgeuse startup profile: speculative method %s\n", profile_method->c_str());
            } catch (const std::exception & e) {
                SRV_WRN("ignoring invalid Betelgeuse startup profile: %s\n", e.what());
            }
        }
    }

    server_role role;
    return server_run(params, argc, argv, role, opts);
}
