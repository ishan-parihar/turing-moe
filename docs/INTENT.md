# Intent

## Outcome

TuringMoE lets a single user run a 35B-parameter uncensored MoE model
(Qwen4-35B-A3B and Heretic/Swift-Heretic variants) at usable speed on
consumer hardware they already own — an 8 GiB RTX 2060 SUPER (`sm_75`)
plus DDR4 — with 128K context, Ollama-style lazy loading, and native
compatibility with the agent harnesses (Codex, Jcode, OpenCode) they
already use. The change it produces: a portfolio-grade fork of
Betelgeuse that is documented, evidenced, and kept in sync with its two
upstreams without silent breakage.

## Non-goals

- It does NOT target datacenter GPUs or newer architectures — sm_75 is
  the validated floor, and features needing sm_80+ stay env-gated.
- It does NOT ship model weights, private prompts, or request/response
  sidecar dumps — weights stay outside the repo.
- It does NOT auto-merge upstream — sync produces Draft PRs / Issues,
  never silent merges into the working branch.
- It does NOT rename internal runtime surfaces (`bel-server`,
  `bel-router.service`, `BEL_*`) — those are load-bearing for the live
  systemd deployment.

## Acceptance claims

| ID | Claim | Observable result |
|---|---|---|
| AC-1 | A fresh clone can build `bel-server` for sm_75 | `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` then `cmake --build build --target bel-server` exits 0 |
| AC-2 | The router serves models lazily and unloads when idle | `curl -s http://127.0.0.1:8080/api/version` returns 200; `/api/ps` shows `{"models":[]}` after idle timeout |
| AC-3 | Verified throughput claims are reproducible from evidence | every number in README.md traces to `evidence/benchmarks.tsv` or `evidence/harnesses.tsv` |
| AC-4 | Upstream drift is visible without mutating the working branch | `scripts/upstream-sync.sh --mode check` prints Betelgeuse/llama.cpp deltas and leaves `feat/sm75-5900x` untouched |
| AC-5 | Agent harnesses work end to end | `evidence/harnesses.tsv` records Codex/Jcode/OpenCode T1-T6 PASS against `bel-router` |
| AC-6 | Repo hygiene holds for publication | `genome doctor --strict` exits 0; diff vs `1a584e5d0` contains no personal paths or secrets |

## Decision boundaries

An agent may decide alone: doc wording, evidence formatting, launcher
defaults that stay env-overridable, throwaway sync branches. The
operator decides: pushing to GitHub, creating the `turing-moe` remote,
renaming anything load-bearing, changing committed model presets, and
any merge of upstream into `feat/sm75-5900x`.

## Assumptions

- The target hardware stays RTX 2060 SUPER 8 GiB + DDR4; a GPU/VRAM
  change retires the memory-budget numbers (re-benchmark).
- Model files remain UD-IQ4_XS-class GGUFs under `$HOME/models/`; a
  quantization change retires the throughput table.
- `bel-router.service` remains the production serving path; if it is
  retired, the router docs and idle-unload timer need rework.
