# TODO — the register

One row per work item; rows update in place, verdicts append — never delete.
`genome status <id> <state> --evidence <path>` is the supervised transition.

| id | status | item / verdict | notes |
|---|---|---|---|
| T01 | open | Headless peak run at `MIN_FREE_MIB=6500` with desktop closed | measure true ceiling vs desktop-open numbers in evidence/benchmarks.tsv |
| T02 | open | `opencode-local` wrapper script for lean-env OpenCode (mask skills + scoped OPENCODE_CONFIG_DIR) | EXEC-15 caveat: ~157k tokens of global skills/MCP per prompt exceeds local ctx |
| T03 | open | Fix `draft-mtp` `-b 512` assert (needs `-b 2048 -ub 512` workaround today) | parity-breaking anyway; low priority unless spec decode is revisited |
| T04 | open | PR-based llama.cpp model ports surfaced by `upstream-sync.sh --mode radar-llamacpp` | radar already lists GLM-5.4, nemotron-h, inkling2 SWA fixes; pick per-model, never bulk-merge |
| T05 | open | Betelgeuse upstream merge: 25 commits behind `main` @ 84fb4f374 (as of last check) | run `--mode sync-betelgeuse`; Draft PR only, never auto-merge |
| T06 | open | Per-shape heuristic for `BEL_BF16_F16_TC` instead of global env | loses ~2x on narrow-K shapes today; env-gated off |
| T07 | open | `/v1/responses` `previous_response_id` support for store=true chains | Codex store:false flows unaffected |
| T08 | open | `reasoning.summary` parts in `/v1/responses` (currently always `[]`) | verify whether strict clients require them |
| T09 | open | mmvq 2-rows/block for TURING + fused expert down-proj | documented, not justified by profiling yet |
| T10 | done | Portfolio transform: scrub paths, genome init, docs, evidence, sync tooling → [2026-12-27] docs/handoff/STATE.md + git log on feat/sm75-5900x | EXEC-16 |

Provenance: rows cite `evidence/` artifacts and commit history; snapshot at commit: 33e5033c143ef2cd869709f21e2641e06e28bdc4.
