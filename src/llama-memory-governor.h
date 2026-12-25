#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

struct llama_model;
class llama_memory_i;
class llama_moe_cache;

struct bel_memory_ledger {
    uint64_t    step_id               = 0;
    std::string reason                = "init";
    std::string kv_mode               = "standard";
    size_t      vram_total_bytes      = 0;
    size_t      vram_free_bytes       = 0;
    size_t      model_bytes           = 0;
    size_t      perm_bank_bytes       = 0;
    size_t      dyn_bank_bytes        = 0;
    size_t      idx_recr_bytes        = 0;
    size_t      sched_compute_bytes   = 0;
    size_t      kv_gpu_mapped_bytes   = 0;
    size_t      kv_gpu_reserved_bytes = 0;
    size_t      safety_reserve_bytes  = 0;
    int32_t     perm_slots            = 0;
    int32_t     dyn_slots             = 0;
    int32_t     dyn_floor_slots       = 0;
    uint32_t    kv_mapped_cells       = 0;
    uint32_t    kv_logical_cells      = 0;
    bool        overflowed            = false;

    // P4 admission ledger: guaranteed vs evictable/overflow placement, all additive
    size_t      vram_guaranteed_bytes = 0; // model weights + permanent expert bank on GPU
    size_t      vram_overflow_bytes   = 0; // dynamic expert bank, evictable under pressure
    size_t      ram_guaranteed_bytes  = 0; // host expert weights needed by the CPU path
    size_t      ram_overflow_bytes    = 0; // pager victim/Tier-1/staging host caches
    size_t      kv_gpu_bytes          = 0; // KV mapped + reserved on GPU
    size_t      kv_host_bytes         = 0; // KV history + metadata on host RAM/NVMe
    size_t      ple_bytes             = 0; // PLE n-gram embedding table, host-resident
    size_t      vmm_reserved_bytes    = 0; // VMM expert-bank reserved address space
    size_t      vmm_committed_bytes   = 0; // VMM expert-bank committed (mapped) bytes
    uint64_t    prefetch_useful_bytes = 0; // prefetch bytes later consumed by a plan/commit
    uint64_t    prefetch_total_bytes  = 0; // prefetch bytes issued (oracle + pager)
    double      prefetch_utility      = 0.0; // useful/total, 0 when nothing was prefetched
};

struct bel_governor_action {
    bool     need_re_reserve    = false;
    bool     grew_kv            = false;
    bool     shrunk_dyn_bank    = false;
    bool     restored_dyn_bank  = false;
    bool     overflowed_to_host = false;
    uint32_t cap_ubatch         = UINT32_MAX;
};

class bel_memory_governor {
public:
    void init(size_t safety_reserve_bytes, uint32_t step_cells);

    bool is_enabled() const { return enabled; }
    size_t safety_reserve() const { return safety_reserve_bytes; }

    bel_memory_ledger snapshot(
            const llama_model & model,
            llama_memory_i * memory,
            llama_moe_cache * moe_cache,
            ggml_backend_dev_t gpu_dev,
            size_t sched_compute_bytes,
            const char * reason);

    void log_ledger(const bel_memory_ledger & ledger) const;

    bel_governor_action ensure_for_batch(
            const llama_model & model,
            llama_memory_i * memory,
            llama_moe_cache * moe_cache,
            ggml_backend_dev_t gpu_dev,
            size_t sched_compute_bytes,
            uint32_t needed_cells,
            uint32_t populated_hint,
            uint32_t n_batch_tokens,
            const std::function<void()> & sync_fn);

    const bel_memory_ledger & last_ledger() const { return last; }

private:
    bool     enabled              = false;
    size_t   safety_reserve_bytes = size_t(256) << 20;
    uint32_t step_cells           = 8192;
    uint64_t step_counter         = 0;
    bel_memory_ledger last;
};
