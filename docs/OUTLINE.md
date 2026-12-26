# OUTLINE.md — TuringMoE project outline

## What this is

TuringMoE is a fork of Betelgeuse (a llama.cpp derivative) retargeted at
NVIDIA Turing GPUs — specifically validated on an RTX 2060 SUPER
(`sm_75`, 8 GiB) paired with a Ryzen 9 5900X and dual-channel DDR4.
It serves Qwen4-35B-A3B-class MoE models that cannot fit in VRAM by
splitting the model across a host-memory expert tier and a bounded GPU
cache, and it exposes Ollama/OpenAI/Anthropic-compatible APIs so
agent harnesses (Codex, Jcode, OpenCode) can drive it unchanged.

## Reading order

1. `README.md` — claims and verified numbers (all trace to `evidence/`).
2. `docs/ARCHITECTURE.md` — the memory hierarchy and why each piece exists.
3. `docs/RUNBOOK.md` — build, run, wire harnesses, keep upstreams in sync.
4. `docs/adr/` — why the stack looks the way it does.
5. `evidence/rejected_experiments.md` — what was tried and failed.
6. `TODO.md` — what is left.

## Major components

| Component | Path / surface | Role |
|---|---|---|
| `bel-server` | `build/bin/bel-server` (CMake target `llama-server`) | single-model OpenAI/Anthropic/Ollama server |
| `bel-router` | `bel-router.service` + router binary | multi-model lazy-load/swap/unload front door on :8080 |
| QSA + BasinKV | `src/` CUDA/ggml paths, `BEL_QSA_SM75=1` | sparse attention + host-backed NVFP4 KV for long context |
| MoE expert cache | `--moe-cache-mib`, `BEL_EXPERT_*` | bounded VRAM expert cache over host GGUF shards |
| Presets/harness sync | `scripts/sync-bel-presets.sh` | generates `models.ini` + Codex/Jcode/OpenCode configs |
| Launchers | `scripts/run-agent-*.sh`, `run-headless-peak.sh` | validated env recipes (C1, 4-slot, headless) |
| Bench harness | `scripts/turing-bench.sh` | reproducible arm-by-arm benchmarking |
| Upstream sync | `scripts/upstream-sync.sh`, `.github/workflows/upstream-sync.yml` | Betelgeuse merge probes + llama.cpp model radar |

## Upstream relationship

- Fork base: `Betelgeuse-AI/Betelgeuse` @ `1a584e5d0`.
- Also tracks `ggml-org/llama.cpp` `master` for model-support radar.
- Delta policy: additive sm_75 gates behind env flags where possible;
  upstream files preserved verbatim where required (LICENSE, AUTHORS,
  `tools/inkling2/*`, upstream `AGENTS.md`, upstream README copy in
  `docs/UPSTREAM_BETELGEUSE_README.md`).

Provenance: fork outline vs upstream Betelgeuse/llama.cpp; snapshot at commit: 33e5033c143ef2cd869709f21e2641e06e28bdc4.
