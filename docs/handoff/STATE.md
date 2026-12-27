# State

Current snapshot only (no history: that is the worklog). The first `## ` block is
what `genome wake` shows.

## State — 2026-12-27 (TuringMoE portfolio transform)

TuringMoE (`ishan-parihar/turing-moe`) is a portfolio fork of
Betelgeuse-AI/Betelgeuse on branch `feat/sm75-5900x` (local-only, no push).
Physical directory name `betelgeuse-turing` is locked: live
`bel-router.service` points here and `bel-server` runs from
`build/bin/bel-server`.

- sm_75 enablement stack is live and parity-clean: QSA direct NVFP4,
  tier1 FILE_PREAD pin2048, moe-cache 1536 MiB, BasinKV host KV.
- Verified: 30.1 to 30.7 tok/s decode on heretic variants, 1057.9 tok/s
  prefill, 128K context needle recall PASS, 4-slot serving, and Codex /
  Jcode / OpenCode end-to-end through `bel-router` (EXEC-15).
- All evidence is distilled in `evidence/` — every number traces to a
  verified artifact; rejected levers are logged in
  `evidence/rejected_experiments.md`.
- Dual-upstream sync: `scripts/upstream-sync.sh` (check /
  sync-betelgeuse / radar-llamacpp) plus weekly
  `.github/workflows/upstream-sync.yml`. Never auto-merges.
- Open backlog: `TODO.md`.
- GitHub Actions: all fork-inapplicable upstream workflows disabled via
  `gh workflow disable` (YAML kept on disk; list + rationale in
  `docs/RUNBOOK.md` "GitHub Actions"). Portability fixes for
  `moe_pager`/`moe-uring`/`moe-platform`/`ggml-backend`/tests landed in
  `237f9ea94`..`cfafc79d5`. CI (msys) UCRT64+CLANG64, CI (cross), and
  CI (apple - daily) all GREEN on `cfafc79d5` (verified via
  `workflow_dispatch` runs 52120293463 / 52118291471 / 52120296699).

Provenance: state snapshot for `feat/sm75-5900x`; figures trace to `evidence/`; snapshot at commit: cfafc79d5a4ed28c2ea3b65b02e577def3967043.
