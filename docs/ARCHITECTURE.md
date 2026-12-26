# ARCHITECTURE.md — how TuringMoE fits together

## Components

| Component | Path / surface | Role |
|---|---|---|
| `bel-server` | `build/bin/bel-server` (CMake target `llama-server`) | single-model server: OpenAI, Anthropic, Ollama APIs |
| `bel-router` | `bel-router.service` + `bel-router-idle-unload.timer` | multi-model front door on :8080 — lazy load, LRU swap, idle unload |
| QSA + BasinKV | `src/` CUDA/ggml paths behind `BEL_QSA_SM75=1` | sparse attention + host-backed NVFP4 KV for long context |
| MoE expert cache | `--moe-cache-mib`, `BEL_EXPERT_*` env | bounded VRAM expert cache over host GGUF shards |
| Presets/harness sync | `scripts/sync-bel-presets.sh` | generates `models.ini` + Codex/Jcode/OpenCode configs |
| Launchers | `scripts/run-agent-*.sh`, `run-headless-peak.sh` | validated env recipes (C1, 4-slot, headless) |
| Bench harness | `scripts/turing-bench.sh` | reproducible arm-by-arm benchmarking |
| Upstream sync | `scripts/upstream-sync.sh`, `.github/workflows/upstream-sync.yml` | Betelgeuse merge probes + llama.cpp model radar |

## Memory tiers

```mermaid
flowchart TB
    subgraph G["VRAM — RTX 2060 SUPER, 8 GiB"]
        direction LR
        A["Dense weights + lm_head<br/>~3.9-4.0 GiB resident"]
        B["MoE expert cache<br/>--moe-cache-mib 1536"]
        C["KV hot tier<br/>direct-vmm, kv_gpu ~126 MB"]
        D["CUDA graphs / buffers<br/>~1-2 GiB headroom for desktop"]
    end
    subgraph H["Host DDR4 — Ryzen 9 5900X"]
        direction LR
        E["Expert GGUF shards<br/>~20 GiB, O_DIRECT pread"]
        F["Tier-1 expert cache<br/>FILE_PREAD pin2048"]
        I["BasinKV host pool<br/>NVFP4 paged KV"]
    end
    B <-->|"expert fetch on miss (PCIe, bounded)"| F
    F <-->|"sequential pread"| E
    C <-->|"page spill/fill"| I
```

The problem being solved: Qwen4-35B-A3B is ~20 GiB of UD-IQ4_XS weights —
2.5x the VRAM of an 8 GiB card — and the workload demands 128K context
plus agentic tool-calling. On sm_75 there are no FP8/FP4 tensor cores,
no TMA, and no thread-block clusters, and host DDR4 gives ~41.7 GB/s.
The design question is where every byte lives and how it moves.

## Invariants

- **Expert residency is bounded and explicit.** `--moe-cache-mib` caps
  the VRAM expert cache; 1536 MiB is the validated ceiling with a
  desktop open (2048 drops decode ~27% and breaches the 400 MiB free
  floor — see `evidence/benchmarks.tsv`). Host experts stream through
  tier-1 (`BEL_TIER1` FILE_PREAD pin2048), which cut page-ins ~3.7x vs
  the C0 baseline.
- **KV is hybrid.** BasinKV keeps KV in host NVFP4 pages with a small
  GPU hot tier (`kv_mode=direct-vmm`, `kv_gpu` ~126 MB,
  `mapped_cells=8192`). Attention reads go through QSA direct NVFP4 on
  sm_75 (`BEL_QSA_SM75=1`). This is what makes 128K fit.
- **Context admission is honest.** KV-pool accounting no longer
  double-counts the selected slot (`23b69e66e`); oversized prompts get
  HTTP 400 `exceed_context_size_error`, KV-pool exhaustion gets 429.
- **Prefill batch growth is safe.** `output_ids` resizes when
  `enter_prefill_phase()` raises `n_batch` (`8a4e7ed4c`, upstream #66);
  `BEL_PREFILL_RESIZE_OUTPUT_IDS=1` bypasses the clamp where needed.
- **Per-model isolation.** Each router child gets its own shard-1
  `BEL_EXPERT_GGUF_PATH`; a router-wide value would make one model read
  another's experts (`c608dcfa9`).
- **Sync never mutates the working branch.** Upstream checks fetch
  into `refs/upstream-sync/*`; merge probes run on throwaway
  `sync/betelgeuse-YYYYMMDD` branches.

## Request lifecycle

```mermaid
flowchart LR
    subgraph Client["Agent harnesses"]
        C1["Codex 0.180.0<br/>wire_api=responses"]
        C2["Jcode v1.11.7<br/>model_catalog"]
        C3["OpenCode v2.6.7<br/>openai-compatible"]
        C4["curl / any OpenAI client"]
    end
    subgraph Router["bel-router.service :8080"]
        R1["Ollama-compatible discovery<br/>/api/tags /api/ps /api/show"]
        R2["Model registry<br/>lazy load - LRU swap - idle unload"]
        R3["Per-model env isolation<br/>BEL_EXPERT_GGUF_PATH per child"]
    end
    subgraph APIs["HTTP surfaces"]
        P1["/v1/responses (SSE, sequence_number)"]
        P2["/v1/chat/completions"]
        P3["/v1/messages (Anthropic)"]
        P4["/api/* (Ollama)"]
    end
    subgraph Engine["bel-server (child per model)"]
        S1["llama context<br/>QSA + BasinKV + MoE cache"]
    end
    Client --> Router --> APIs --> Engine
```

1. Client hits `bel-router` on :8080 with an OpenAI/Anthropic/Ollama
   request naming a preset model.
2. Router resolves the preset from `models.ini`; if no child is live it
   spawns `bel-server` with the preset flags + per-model env
   (~37-73 s cold depending on page cache).
3. Request is proxied to the child; SSE streams pass through with
   `sequence_number` intact.
4. Under `models-max` pressure the LRU child is evicted; after the idle
   timeout `bel-router-idle-unload.timer` frees VRAM entirely.

API compatibility notes (verified EXEC-13/15): `/v1/responses` emits
monotonic `sequence_number`, maps `reasoning.effort:"medium"` to
`high`, and reports truncation as `status:"incomplete"` with
`incomplete_details`. `/v1/messages` supports Anthropic thinking blocks.
`/api/*` serves Ollama discovery (`/api/tags`, `/api/ps`, `/api/show`,
`/api/version`). Known gaps: `previous_response_id` unsupported;
`reasoning.summary` always empty (TODO.md T07/T08).

## Command surface

| Surface | Command / endpoint |
|---|---|
| build | `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 ... && cmake --build build --target bel-server` |
| serve (production) | `sudo systemctl enable --now bel-router.service` |
| serve (manual recipes) | `scripts/run-agent-desktop.sh`, `scripts/run-agent-4slot.sh`, `scripts/run-headless-peak.sh` |
| presets + harnesses | `scripts/sync-bel-presets.sh --sync-harnesses` |
| bench | `PROMPT_BASE=<file> scripts/turing-bench.sh` (`--dry-run` prints plan) |
| upstream check | `scripts/upstream-sync.sh --mode check` |
| upstream merge probe | `scripts/upstream-sync.sh --mode sync-betelgeuse` |
| llama.cpp radar | `scripts/upstream-sync.sh --mode radar-llamacpp` |
| health | `curl -s http://127.0.0.1:8080/api/version` |

Build notes: `-DCMAKE_CUDA_ARCHITECTURES=75` is required (the default
arch list produced sm_86-only cubins for the QSA/MoE TUs — `2e60a1577`);
CUDA 13.5 + CUB 300500 headers are the validated toolchain; ccache via
`-DGGML_CCACHE=ON` and the three `*_COMPILER_LAUNCHER` flags.

## Failure domains

| Domain | Failure mode | Mitigation / observed behavior |
|---|---|---|
| VRAM exhaustion | moe-cache too large for free VRAM | runtime clamps cache (`exit_prefill_phase` log); keep <=1536 MiB desktop-open; launcher `MIN_FREE_MIB` refuses unsafe starts |
| Host bandwidth | expert fetch stalls on DDR4 | tier-1 pin2048 + bounded cache; decode degrades gracefully, never OOMs the box |
| Context overflow | prompt exceeds KV pool | HTTP 400 `exceed_context_size_error` (correct, not a bug); 429 only on KV-pool reserve exhaustion |
| Child crash | bad preset / OOM in child | router respawns on next request; `/api/ps` shows empty model list |
| Upstream drift | Betelgeuse main moves ahead | weekly workflow + `upstream-sync.sh` report drift; merges only via reviewed Draft PR |
| llama.cpp model gaps | new arch unsupported | radar mode lists model-support commits for manual cherry-pick |

## Verification map

| AC | Invariant | Check (evidence) |
|---|---|---|
| AC-1 | sm_75 build is the supported target | `docs/RUNBOOK.md` build section; `scripts/turing-bench.sh` gate; commits `2e60a1577`, `a7f3934f4`, `377ad194c` |
| AC-2 | router owns lifecycle | `bel-router.service` + `bel-router-idle-unload.timer`; `docs/RUNBOOK.md`; `evidence/harnesses.tsv` T6 unload row |
| AC-3 | numbers trace to artifacts | `evidence/benchmarks.tsv`, `evidence/harnesses.tsv`, `evidence/rejected_experiments.md`, `evidence/README.md` |
| AC-4 | sync is non-destructive | `scripts/upstream-sync.sh`, `.github/workflows/upstream-sync.yml`; `docs/RUNBOOK.md` upstream sync section |
| AC-5 | harnesses verified | `evidence/harnesses.tsv` (Codex 0.180.0, Jcode v1.11.7, OpenCode v2.6.7, T1-T6) |
| AC-6 | hygiene for publication | `genome doctor --strict`, `docs/INTENT.md` decision boundaries, `NOTICE.md` |

Memory budget (desktop-open): VRAM 8192 MiB total; desktop baseline
~3000 to 3300 MiB; free at bench start ~4565 to 4641 MiB (EXEC-13);
dense+KV-hot ~4000 MiB (`size_vram` ~3.99 GB via `/api/ps`);
moe-cache 1536 MiB ceiling; >=400 MiB free floor enforced by launchers.
