# ADR-002 — Final sm_75 stack for Qwen4-35B-A3B on RTX 2060 SUPER

Status: ACCEPTED (verified by VERIF-01, R11/verify/VERIF-01_final-audit.md).
Supersedes the exploratory state in ADR-001 for the production recipe.

## Context

EXEC-09/10/11 (R08-R10) landed the sm_75 enablement stack on
`feat/sm75-5900x` @ `efceef659`: sm_75 cubin coverage for QSA-host-store,
moe-pull, moe_predictor, moe_doorbell; paged KV fallback for direct-vmm;
breakeven MoE cache hit-rate prior; output_ids resize default ON; and
turnkey launcher scripts. VERIF-01 independently re-verified every raw
claim against bench artifacts on disk.

## Decision

### Desktop recipe (championship winner C1, VERIFIED)

- Qwen4-35B-A3B-UD-IQ4_XS, `-np 1 -fa on -ctk nvfp4 -ctv nvfp4 -cmoe`
- `BEL_QSA_SM75=1` + `-kvo -kvu --kv-host-mib 1024 --kv-hot-mib 96`
  (direct-vmm KV: kv_gpu=125.9 MB, kv_host=0, mapped_cells=8192)
- `BEL_EXPERT_BACKING=tier1`, `BEL_EXPERT_FILE_PREAD=1`,
  `BEL_EXPERT_BACKING_PIN_MIB=2048`, `--moe-cache-mib 1536`,
  `--moe-cache-cpu-share 0`
- Measured (full p2k prompt, 256 gen, temp=0): decode ~16.3 t/s,
  prefill ~741-760 t/s, pswpin 141k -> 38k pages vs baseline C0.
  Greedy parity vs C0/C4 sha256 IDENTICAL (no silent degradation).

### Long-context constraint (VERIFIED)

At CTX>=131072 the prefill-phase compute-buffer allocation needs
`--moe-cache-mib <= 1024`. At 1536 the server dies in
`exit_prefill_phase` with `cudaMalloc failed: out of memory` (292 MiB
compute pp buffer). Verified at 128K: cache 1024 -> 130339-token prompt,
373 t/s prefill, 7.52 t/s decode, needle recalled.

### 4-slot facts (VERIFIED)

- S1 (nvfp4 + -kvo/-kvu, -np 4 -c 32768, slot ctx 32768): 4xHTTP 200, all
  slots active mid-flight, per-slot ~4.4-5.7 t/s. Oversized prompt queues
  behind serialized prefill (client timeout, not rejection).
- S3 (q4_0, -c 16384, n_ctx_slot=4096, cache 1280): oversized -> HTTP 400
  `exceed_context_size_error`. HTTP 429 only fires on KV-pool reserve
  exhaustion (live proof in EXEC-06 server log).

### Rejected levers (do not retry without new evidence)

- `BEL_BF16_F16_TC=1` global-on: ~30% win at ncols=16 but ~2x loss on
  narrow shapes; keep env-gated OFF or per-shape heuristic.
- `moe-cache-cpu-share > 0`: catastrophic (4.67 t/s).
- `draft-mtp` / `dflash2` spec decode: parity-breaking AND slower;
  mtp additionally needs the `-b 2048 -ub 512` assert workaround.
- `BEL_EXPERT_PULL` / layout banks: need ~3-6 GiB VRAM; infeasible on 8 GiB.
- UD-IQ3_XXS, GSQ-RCO (>32K): alternate quants rejected (ADR-001).
- `-ncmoe` whole-layer residency: VRAM does not fit.
- P1 GDN MMA: env-gated OFF, no measured win.

## Headless peak playbook (VERIFIED recipe, from run-headless-peak.sh)

1. Require `nvidia-smi` free VRAM >= `MIN_FREE_MIB` (6500) or refuse.
2. Auto `--moe-cache-mib` = min(VF-1800, VF-3500-500), floor 512.
   CAP: at CTX>=131072 force <=1024 (VERIF-01 footgun: uncapped auto-cache
   reproduces the 128K OOM).
3. Pin `BEL_EXPERT_BACKING_PIN_MIB` 8192 if MemAvailable>=24 GiB else 4096.
4. Flags: C1 base + `-np 1`; add `--with-mtp` ONLY for experiments
   (forces `-b 2048 -ub 512`, breaks parity, slower — rejected).
5. `--with-layout` only when a LAYOUT bank file exists.
6. Verify: `/v1/betelgeuse/telemetry` kv_mode=direct-vmm, greedy parity
   spot-check vs baseline before trusting numbers.

## Consequences

- Desktop agent profile: use `scripts/run-agent-desktop.sh` BUT override
  `MODEL_DIR=$HOME/models/qwen4` (default path defect, VERIF-01 D3).
- 4-slot profile: `scripts/run-agent-4slot.sh` defaults to safe q4_0/S3;
  set `USE_QSA_HOST=1` for the S1-nvfp4 arm.
- Known launcher defects to patch (not yet fixed, repo untouched by
  verifier): bad MODEL_DIR default (all 3), missing 128K cache cap,
  4slot 429-vs-400 comment, silent --with-layout no-op.

Provenance: ADR recording the EXEC-09/10/11 stack; measurements in `evidence/benchmarks.tsv`; snapshot at commit: 33e5033c143ef2cd869709f21e2641e06e28bdc4.
