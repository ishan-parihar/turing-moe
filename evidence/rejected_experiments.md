# Rejected experiments — radical honesty log

Every lever below was implemented or configured, measured, and rejected.
Do not retry without new hardware or a fundamentally different approach.
Numbers trace to `evidence/benchmarks.tsv` sources (EXEC-06 through
EXEC-14, VERIF-01 audited).

## Quantization / weight-format alternates

- **UD-IQ3_XXS** — rejected during model selection (EXEC-02/03): quality
  loss vs UD-IQ4_XS at ~equal disk footprint on this bandwidth-bound
  host tier; IQ4_XS won on measured decode.
- **GSQ-RCO** — rejected: correctness cliff beyond ~32K context
  (research notes Q3.x series); unusable for the 128K target.

## Decode-path levers

- **`BEL_BF16_F16_TC=1` (global FP16 tensor-core path)** — loses ~2x on
  narrow-K shapes; kept env-gated off. A per-shape heuristic is open
  backlog, not a global default.
- **`moe-cache-cpu-share > 0`** — catastrophic: 4.67 tok/s decode
  (vs ~16 tok/s champion). Host-side expert sharing through the cache
  path is a dead end on DDR4.
- **draft-mtp speculative decode** — parity-breaking AND slower;
  additionally needs `-b 2048 -ub 512` to dodge an assert (open bug).
- **DFlash-2 / SoloSpec spec decode on GPU tier** — parity-breaking and
  slower than plain decode on sm_75. (CPU-draft variant measured 4.09
  tok/s @ 67.5% acceptance on the CPU tier — still far below GPU tier.)
- **mmvq 2-rows/block for TURING, fused expert down-proj** — documented,
  not justified by profiling.

## Memory / placement levers

- **`BEL_EXPERT_PULL` / layout banks** — need ~3-6 GiB additional VRAM;
  infeasible on an 8 GiB card with a desktop resident.
- **`-ncmoe` whole-layer GPU residency** — does not fit 8 GiB for a
  35B-A3B model; expert paging is mandatory.
- **moe-cache 2048 MiB (desktop open)** — rejected by EXEC-13: decode
  drops ~27% (22.62 -> 16.46 tok/s) and min free VRAM hits 108 MiB,
  below the 400 MiB safety floor. 1536 MiB is the validated ceiling.
- **512K GPU-resident KV experiment** — conclusively negative
  (upstream research note; host-backed BasinKV is the working design).
- **GPU-resident NVFP4 KV placement** — evaluated, not pursued.

## Kernel / architecture levers

- **P1 GDN MMA path (`BEL_GDN_MMA_SM75`)** — implemented behind env gate,
  measured not faster on this shape; left opt-in.
- **`sm_80`-only features assumed portable** — the reason this fork
  exists: QSA/MoE CUDA TUs, custom-op dispatch, short MMVQ, and the
  fattn-mma-f16 dynamic-smem config all needed explicit sm_75 work
  (see README "7 Real Systems Bugs").

## Physical ceiling

- **sm_75 has no FP8/FP4 tensor cores and no TMA/cluster features** —
  ~30 tok/s decode on 35B-A3B is near the practical ceiling for this
  card+DDR4 combination; further gains require newer hardware, not
  more flags.

Provenance: rejected-lever log distilled from EXEC-* artifacts; snapshot at commit: 33e5033c143ef2cd869709f21e2641e06e28bdc4.
