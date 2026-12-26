# TuringMoE

**A 35B-parameter mixture-of-experts model — uncensored, 128K context,
running at up to 30.7 tok/s decode and 1,058 tok/s prefill — on an
8 GB RTX 2060 SUPER (`sm_75`) + DDR4 desktop that stays open while you
work.**

TuringMoE is a portfolio fork of [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse)
(itself a llama.cpp derivative) retargeted and tuned for Turing-architecture
GPUs. It serves Qwen4-35B-A3B (and Heretic/Swift-Heretic abliterated
variants) through an Ollama-style lazy-loading router with native
OpenAI `/v1/responses`, Anthropic `/v1/messages`, and Ollama `/api/*`
compatibility — so Codex, Jcode, and OpenCode drive it directly.

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-success" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/GPU-sm_75%20Turing%20%C2%B7%208%20GiB-981E32" alt="sm_75 Turing 8 GiB">
  <img src="https://img.shields.io/badge/Context-128K%20verified-4C9AFF" alt="128K context verified">
  <img src="https://img.shields.io/badge/Harnesses-Codex%20%C2%B7%20Jcode%20%C2%B7%20OpenCode-3FB950" alt="Harness verified">
  <img src="https://img.shields.io/badge/Upstream-synced%20weekly-orange" alt="Upstream synced weekly">
</p>

---

## Verified results

All numbers measured on the target machine (RTX 2060 SUPER 8 GiB +
Ryzen 9 5900X + DDR4), Qwen4-35B-A3B UD-IQ4_XS, temperature 0.
Full conditions in [`evidence/benchmarks.tsv`](evidence/benchmarks.tsv).

| Configuration | Decode (tok/s) | Prefill (tok/s) | Notes |
|---|---:|---:|---|
| CPU-only baseline (t6 threads) | 2.46 | - | no GPU |
| Championship C1 recipe, full p2k prompt, 256 gen | 16.3 | 741-760 | QSA direct NVFP4 + tier1 pin2048 + moe-cache 1536 |
| Same recipe, short prompt, desktop open | **22.62** | 895.8 | moe-cache 1536, min free VRAM 480 MiB |
| `qwen4-heretic-v3` via router, thinking off | **30.1** | **1057.9** | 482 gen tokens, p2k prompt |
| `qwen4-swift-heretic` via router, thinking off | **30.7** | - | 544 gen tokens, same conditions |
| BasinKV long context, 16K / 32K / 64K / 128K | 13.5 / 12.9 / 9.1 / **7.5** | 705.9 / 605.1 / 478.0 / 373.3 | needle recall PASS at every length |
| 4 concurrent slots (`-np 4`) | 4.4-5.7 per slot | - | S1 NVFP4 unified KV c32768; S3 q4_0 c16384 cumulative 5.43 |

The 30+ tok/s rows use the heretic fine-tunes (same UD-IQ4_XS
quantization, abliterated refusals); the 16-22 tok/s rows are the base
Qwen4 checkpoint on longer prompts. Conditions differ — see the
evidence file before comparing rows.

## Architecture

```mermaid
flowchart LR
    subgraph Host["Host: Ryzen 9 5900X + DDR4 (~41.7 GB/s)"]
        W["Model weights ~20 GiB<br/>UD-IQ4_XS GGUF shards"]
        T1["Tier-1 expert cache<br/>O_DIRECT FILE_PREAD pin2048"]
        H["Host KV pool<br/>BasinKV NVFP4"]
    end
    subgraph GPU["GPU: RTX 2060 SUPER sm_75 8 GiB"]
        M["Dense layers + attention<br/>QSA direct NVFP4"]
        E["MoE expert cache<br/>VMM fetch, moe-cache 1536 MiB"]
        K["KV hot tier<br/>direct-vmm"]
    end
    subgraph Serve["Serving"]
        R["bel-router.service<br/>Ollama lazy load + 15-min idle unload"]
        API["OpenAI /v1/responses + /v1/chat/completions<br/>Anthropic /v1/messages<br/>Ollama /api/*"]
    end
    Clients["Codex · Jcode · OpenCode · curl"] --> API
    API --> R --> M
    M --> E
    E <-->|"PCIe fetch on miss"| T1
    M <--> K
    K <-->|"paged spill"| H
    W --> T1
```

Key invariants:

- **Experts live on host DDR4**, fetched on demand into a bounded VRAM
  cache (`--moe-cache-mib`). Dense weights and hot KV stay resident.
- **BasinKV** keeps a host-backed NVFP4 KV pool with a small GPU hot
  tier — this is what makes 128K context fit in 8 GiB.
- **`bel-router`** owns the port, lazy-loads models on first request,
  swaps them LRU-style, and unloads after an idle timeout — the same
  UX as `ollama serve`, no manual lifecycle.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the component
map and memory-budget math.

## 7 real systems bugs found & fixed

Each of these was a genuine defect — not a tuning issue — found by
running the real workload on real hardware:

| Commit | Bug | Effect |
|---|---|---|
| `2e60a1577` | QSA/MoE CUDA TUs hardcoded `CUDA_ARCHITECTURES 86` | produced sm_86-only cubins that cannot launch on sm_75 |
| toolchain pin | CUDA 13.5 `CUB 300500` headers vs sm_75 | build/runtime mismatch on the Turing path |
| `a7f3934f4` | fattn-mma-f16 dynamic smem 67,584 B > 65,536 B sm_75 opt-in max | `cudaFuncSetAttribute` abort on ncols=16 prefill batches |
| `377ad194c` | custom-op dispatch, short MMVQ, NVFP4 KV store gated to GA10X (`cc 8.6`) | all sm_75 kernels silently unavailable without env gates |
| `8a4e7ed4c` | `output_ids` sized once from initial `n_batch`; prefill phase growth wrote OOB (upstream #66) | heap corruption on long prefills; fix enables safe batch growth |
| `23b69e66e` | KV admission double-counted the selected slot's old prompt | every multi-turn request got HTTP 429 past half context |
| `c608dcfa9` | Codex `/v1/responses` gaps + no Ollama discovery + router-wide `BEL_EXPERT_GGUF_PATH` leaking across models | Codex medium-effort 400s, `status:"completed"` on truncation, wrong-model expert reads |

## Harness compatibility — verified end to end

`bel-router` on `127.0.0.1:8080` was driven by real agent harnesses
([`evidence/harnesses.tsv`](evidence/harnesses.tsv)):

- **Codex CLI 0.180.0** — `wire_api = "responses"`; medium reasoning
  effort, streaming, and 6-call tool sequences all pass.
- **Jcode v1.11.7** — `model_catalog = true`, auth-free provider; tool
  calls plus auto-commit verified.
- **OpenCode v2.6.7** — `@ai-sdk/openai-compatible` provider; passes
  with a lean config. Caveat: a global env injecting ~157k tokens of
  skills/plugins/MCP per prompt exceeds local context — mask skills or
  scope `opencode.json` per repo (see evidence file).

Cold autoload works for all three (62-125 s); model swap
(heretic-v3 -> swift-heretic) is LRU-automatic and verified via
`/api/ps`.

## Quickstart

```sh
# 1. Build for sm_75 (Turing). ccache strongly recommended.
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DGGML_CCACHE=ON \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build --target bel-server -j

# 2. Model layout: shard-2 GGUFs are shared/symlinked across model
#    variants, saving 11.5-23 GB of disk per additional model.

# 3. Generate router presets + harness configs.
scripts/sync-bel-presets.sh --sync-harnesses

# 4. Run under systemd (lazy load + idle unload are built in).
sudo systemctl enable --now bel-router.service

# 5. Point your harness at http://127.0.0.1:8080 (OpenAI-compatible).
#    See docs/RUNBOOK.md for exact Codex/Jcode/OpenCode snippets.
```

## Fork delta

vs upstream `Betelgeuse-AI/Betelgeuse` @ `1a584e5d0`: **29 commits,
74 files, +5,819 / -293**. The delta is almost entirely additive —
CUDA sm_75 gates, server/router fixes, launch scripts, docs, and
evidence. Run
`scripts/upstream-sync.sh --mode check` to see how far upstream has
moved.

## Honest engineering limits

- ~30 tok/s decode is close to the physical ceiling for 35B-A3B on
  sm_75 + DDR4. sm_75 has no FP8/FP4 tensor cores, no TMA, no thread
  block clusters — newer silicon is the only real headroom.
- 128K context works but decode drops to ~7.5 tok/s and requires
  `--moe-cache-mib <= 1024`.
- 4-slot serving caps around 5.4 tok/s cumulative — fine for parallel
  short tasks, not for throughput.
- Every rejected lever (speculative decode variants, cpu-share,
  alternate quants, 2048 MiB cache, ...) is logged with measurements
  in [`evidence/rejected_experiments.md`](evidence/rejected_experiments.md).

## Upstream sync

Two upstreams are tracked:

- **Betelgeuse-AI/Betelgeuse** `main` — merge-probe + draft-PR flow.
- **ggml-org/llama.cpp** `master` — read-only radar for new
  model-support paths (`src/models/`, `convert_hf_to_gguf*`,
  `gguf-py/`, `common/chat*`, `ggml-cuda/`) worth cherry-picking.

```sh
scripts/upstream-sync.sh --mode check          # read-only report
scripts/upstream-sync.sh --mode sync-betelgeuse  # throwaway merge probe
scripts/upstream-sync.sh --mode radar-llamacpp    # model-support radar
```

A weekly GitHub workflow (`.github/workflows/upstream-sync.yml`) runs
the same checks, opens a Draft PR on clean merges, or a labeled Issue
with the exact conflicting files on conflicts. It never auto-merges.

## Documentation

| Doc | Contents |
|---|---|
| [docs/INDEX.md](docs/INDEX.md) | documentation map |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | component map, memory budget, invariants |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | build, systemd, presets, harness wiring, sync, troubleshooting |
| [docs/OUTLINE.md](docs/OUTLINE.md) | project outline and reading order |
| [TODO.md](TODO.md) | real backlog |
| [docs/adr/](docs/adr/) | architecture decision records (sanitized) |
| [NOTICE.md](NOTICE.md) | lineage and attribution |
| [docs/UPSTREAM_BETELGEUSE_README.md](docs/UPSTREAM_BETELGEUSE_README.md) | original upstream README, preserved verbatim |

## Lineage & attribution

TuringMoE is built on:

- [Betelgeuse-AI/Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) (MIT)
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)
- `tools/inkling2` — native Inkling engine, Strata/baptisterajaut
  provenance (see `tools/inkling2/LICENSE.Strata`)

TuringMoE additions © 2026 Ishan Parihar, MIT. See [NOTICE.md](NOTICE.md).
The upstream `AGENTS.md` contribution rules are preserved at the top of
that file.
