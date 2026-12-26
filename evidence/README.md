# evidence/

Sanitized, distilled benchmark and verification data for TuringMoE.
Every number here traces to a verified artifact produced during the
local-moe-engine execution runs (EXEC-02 through EXEC-15, audited by
VERIF-01). Raw logs, request/response JSON, and telemetry dumps are
intentionally NOT committed; only distilled results are.

Files:

- `benchmarks.tsv` — verified throughput / long-context / multi-slot
  results with exact run conditions.
- `harnesses.tsv` — EXEC-15 agent-harness end-to-end matrix
  (Codex, Jcode, OpenCode against `bel-router`).
- `rejected_experiments.md` — radical-honesty log of levers that were
  tried and rejected, with measured reasons.

Hardware context for all rows: RTX 2060 SUPER (sm_75, 8 GiB VRAM) +
Ryzen 9 5900X, dual-channel DDR4 (~41.7 GB/s), Linux x86-64, CUDA 13.5.
Model: Qwen4-35B-A3B MoE (UD-IQ4_XS GGUF, ~20 GiB on disk), host-backed
NVFP4 KV (BasinKV), MoE expert cache in VRAM.

Provenance: distilled from `docs/handoff/STATE.md` and EXEC-* artifacts; snapshot at commit: 33e5033c143ef2cd869709f21e2641e06e28bdc4.
