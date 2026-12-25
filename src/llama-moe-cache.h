#pragma once

#include "ggml-backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

struct llama_moe_cache_snapshot {
    struct group_state {
        int32_t              n_slots  = 0;
        int32_t              n_filled = 0;
        std::vector<int32_t> key_of;
        std::vector<int32_t> prev;
        std::vector<int32_t> next;
        std::array<int32_t, 8> head{};
        std::array<int32_t, 8> tail{};
        std::vector<int8_t>  list_of;
        std::vector<float>   crf;
        std::vector<int64_t> last_use;
        std::vector<int64_t> seed_until;
        std::vector<int32_t> pf_count;
        std::vector<int64_t> clock;
        std::vector<std::vector<int32_t>> canonical_slots;
    };
    std::vector<group_state> groups;
    std::vector<uint32_t>    cpu_acc;
};

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    ggml_tensor * cur = nullptr;     // expert input [n_embd, n_tokens] for optional oracle prefetch
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il         = -1;
    ggml_tensor * slots      = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * perm_slots = nullptr; // [n_expert_used, n_tokens] permanent-bank slots when split banks are enabled, nullptr otherwise
    ggml_tensor * fill_slots = nullptr; // [n_expert_used, n_tokens] fill slots when hit/transfer overlap splits hits and fills
    ggml_tensor * cpu_ids    = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

enum llama_moe_cache_bank {
    LLAMA_MOE_CACHE_BANK_OFF     = 0, // read host experts directly
    LLAMA_MOE_CACHE_BANK_DEFAULT = 1, // single unified bank
    LLAMA_MOE_CACHE_BANK_PERM    = 2, // split permanent bank
    LLAMA_MOE_CACHE_BANK_DYN     = 3, // split dynamic bank
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, llama_moe_cache_bank bank, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// PCIe-3.0 break-even MoE fetch classes (BEL_MOE_BREAKEVEN=1)
enum moe_batch_class {
    MOE_BATCH_DECODE  = 0, // n_tokens <= 8
    MOE_BATCH_VERIFY  = 1, // 8 < n_tokens <= 32, speculative verify batches (e.g. DFlash-2)
    MOE_BATCH_PREFILL = 2, // n_tokens > 32
};

struct moe_fetch_decision {
    bool   use_cache    = true;  // admit the layer to the slot-map cache for this ubatch
    bool   use_cpu      = false; // split misses between the cache fill and the CPU expert path
    double cpu_share    = 0.0;   // fraction of misses sent to the CPU, <= the cpu_share ceiling
    double t_cpu_s      = 0.0;   // all misses computed on the CPU
    double t_dma_s      = 0.0;   // all misses uploaded through the cache (H2D)
    double t_nvme_s     = 0.0;   // all misses fetched through the pager, only when it is the miss source
    double t_host_s     = 0.0;   // misses computed from host weights with no cache
};

// Cost model for the MoE cache miss path: per unique missed expert the CPU pays
// max(E/B_dram, pairs*2P/FLOPS_cpu) and the DMA path pays E/B_pcie*exposed +
// evict_share. The CPU share is the balance point k* = M*c_dma/(c_cpu + c_dma).
// All rates are calibrated seeds (GB/s, GFLOP/s) refined by EWMA of observed
// upload bandwidth; env seeds: BEL_MOE_B_DRAM_GBS, BEL_MOE_B_PCIE_GBS,
// BEL_MOE_B_NVME_GBS, BEL_MOE_FLOPS_CPU_G, BEL_MOE_DMA_EXPOSED,
// BEL_MOE_PF_UTILITY_MIN, BEL_MOE_BREAKEVEN_HYST, BEL_MOE_BREAKEVEN_EWMA.
class moe_fetch_policy {
public:
    moe_fetch_policy(); // enabled iff BEL_MOE_BREAKEVEN=1

    // explicit parameters, for tests; dma_exposed is per batch class
    moe_fetch_policy(bool enabled, double b_dram_gbs, double b_pcie_gbs, double b_nvme_gbs,
            double flops_cpu_gflops, const std::array<double, 3> & dma_exposed,
            double pf_utility_min, double hysteresis, double ewma_alpha);

    bool enabled() const { return enabled_; }

    static moe_batch_class batch_class(int64_t n_tokens);

    // decide() is const: the hysteresis is stateless, a challenger must beat the
    // incumbent cost by `hysteresis` to flip the admission decision.
    // n_miss is the estimated number of unique missed experts, n_selected the
    // estimated number of unique selected experts: the uncached host path pays
    // for every selection, resident hits included, while the cache fill path
    // only pays for misses. expert_bytes is the per-expert bytes incl. scales,
    // expert_params the per-expert weights.
    moe_fetch_decision decide(int64_t n_tokens, int64_t n_expert_used, int64_t n_miss,
            int64_t n_selected, double expert_bytes, double expert_params, double cpu_ceiling,
            bool cpu_allowed, bool pager_miss_source, double evict_cost_s) const;

    // realized upload bandwidth EWMA (bytes issued per second)
    void observe_upload(int64_t bytes, double seconds);

    // oracle/prefetch utility EWMA: fraction of issued prefetches later consumed
    void observe_prefetch(double utility_sample);
    double prefetch_utility() const { return pf_utility_; }
    bool   prefetch_allowed() const;

    double b_dram_gbs() const { return b_dram_; }
    double b_pcie_gbs() const { return b_pcie_ewma_ > 0.0 ? b_pcie_ewma_ : b_pcie_seed_; }
    double b_nvme_gbs() const { return b_nvme_; }

private:
    bool   enabled_;
    double b_dram_;
    double b_pcie_seed_;
    double b_nvme_;
    double flops_cpu_;      // FLOP/s
    std::array<double, 3> dma_exposed_;
    double pf_utility_min_;
    double hysteresis_;
    double ewma_alpha_;
    double b_pcie_ewma_     = 0.0;
    uint64_t b_pcie_samples_ = 0;
    double pf_utility_      = 1.0;
    uint64_t pf_samples_    = 0;
};

// additive memory-ledger export for bel_memory_governor (P4); all fields are
// best-effort and zero when the corresponding subsystem is absent
struct llama_moe_cache_ledger {
    uint64_t prefetch_useful_bytes = 0; // oracle-prefetched bytes later consumed by a plan
    uint64_t prefetch_total_bytes  = 0; // bytes uploaded by oracle prefetches
    double   prefetch_utility      = 0.0; // useful/total, 0 when nothing was prefetched
    size_t   host_expert_bytes     = 0; // host-resident expert weights (RAM guaranteed)
    size_t   host_cache_bytes      = 0; // pager victim + staging + Tier-1 host caches (RAM overflow)
    size_t   vmm_reserved_bytes    = 0; // VMM expert-bank reserved address space
    size_t   vmm_committed_bytes   = 0; // VMM expert-bank committed bytes
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    // extra_overlap (optional) is expanded alongside hits so independent work overlaps fill transfers
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
            ggml_tensor * extra_overlap = nullptr) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    int copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    bool has_fixed_layout() const;
    bool has_split_banks() const;
    int32_t perm_slots_per_group() const;
    int32_t dyn_slots_per_group() const;
    int32_t min_prefill_dyn_slots() const;
    int32_t min_decode_dyn_slots() const;
    size_t perm_bytes() const;
    size_t dyn_bytes() const;
    size_t estimate_dyn_bytes(int32_t dyn_slots_per_group) const;
    uint32_t max_safe_prefill_ubatch() const;
    bool resize_dynamic(int32_t target_dyn_slots_per_group);
    llama_moe_cache_snapshot export_snapshot() const;
    void restore_snapshot(const llama_moe_cache_snapshot & snap);
    llama_moe_cache_ledger export_ledger() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
