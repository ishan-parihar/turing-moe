# ADR-001 — Betelgeuse-turing engine selection for Qwen4-35B-A3B on sm_75 + Ryzen 5900X

Status: accepted (Batch 7, 2026-12-25). Decision owner: orchestrator;
executor evidence: EXEC-02/06/07.

## Context

Target workload: Qwen4-35B-A3B (UD-IQ4_XS GGUF, ~20 GiB) on a machine with an
RTX 2060 SUPER (sm_75, 8 GiB) and a Ryzen 9 5900X on dual-channel DDR4
(~41.7 GB/s). The model cannot be GPU-resident; the design problem is how to
split dense vs MoE-expert compute across a slow-PCIe, bandwidth-starved host
and a small GPU, plus long-context QSA attention.

## Decision

1. **Engine: Betelgeuse fork (`betelgeuse-turing`, branch `feat/sm75-5900x`)
   over ro99 and Strata.**
   - Betelgeuse already carries the needed sm_75/CUDA-13.5 work: QSA/BasinKV
     host-backed KV (`llama-memory-hybrid-idx.cpp`), MoE expert cache +
     VMM fetch (`--moe-cache-mib`, `BEL_EXPERT_VMM`), `bel_memory_ledger`
     telemetry, and the `bel-server`/`bel-cli` product binaries.
   - Strata supplies the upstream research (unsloth #512 rows/block, #9285
     fused down-proj, #10237/#7634 dispatch ideas) but its tree lacks the
     integrated QSA host-KV + MoE-cache stack on this hardware; porting would
     duplicate work already validated here.
   - ro99 does not cover the Qwen4 QSA/indexer path at all.

2. **Quantization: UD-IQ4_XS over UD-IQ3_XXS / GSQ-RCO.**
   - IQ4_XS keeps expert GEMV in the regime where the MoE cache + CPU fetch
     math works (breakeven measured ~1.80 tok/s t12); IQ3_XXS saves ~2 GiB
     disk/RAM but degrades expert quality enough that the CPU-tier decode
     penalty outweighs the bandwidth saving on a 41.7 GB/s link.
   - GSQ-RCO was evaluated and rejected: no compatible Betelgeuse/llama.cpp
     dequant path for the Qwen4 MoE expert layout on sm_75.

3. **P1 GDN MMA stays env-gated OFF by default.**
   - The GDN (gated delta net) MMA path is parity-verified but showed no
     consistent win on sm_75 in the P1 microbenches and adds a second numerics
     path; per INV-1/INV-2 it remains opt-in until a workload demonstrates a
     real gain.

4. **CPU/GPU split target: ~3.7x effective DDR4:PCIe-3.0 ratio.**
   - x16 PCIe 3.0 x16 ≈ 15.75 GB/s vs DDR4 ≈ 41.68 GB/s => host bandwidth is
     the scarce resource ~2.6-3.7x. Consequence: keep experts host-resident
     with a bounded VRAM cache (`--moe-cache-mib` auto = free-700-1024 MiB),
     fetch over VMM (`BEL_EXPERT_VMM=1`), and let the GPU own dense layers +
     KV (`-ngl 99 -cmoe`, MoE weights stay host-side via `-cmoe`).

5. **QSA/BasinKV requires CUDA 13.5 + CUB 300500.**
   - Host-backed KV (`--kv-host-mib`, `-ctk/-ctv nvfp4`) needs the compact
     pooled indexer and NVFP4-K/V host store that only build correctly on
     this toolchain; older CUB miscompiles the indexer kernels. Pin:
     CUDA 13.5, CUB 300500, sm_75.

## Consequences

- All sm_75 kernel work is gated: env-off by default unless bit-exact or
  measured >~2% faster (INV-1/INV-2).
- The 8 GiB VRAM ceiling means every GPU-tier arm must pass the
  >=4200 MiB-free gate in `scripts/turing-bench.sh`; ollama residency makes
  real GPU-tier runs opportunistic.
- Deferred kernel candidates (documented, not implemented): mmvq 2-rows/block
  for TURING, fused expert down-projection (Strata #9285 equivalent),
  Turing-specific mmq config table.

Provenance: ADR for the sm_75 port decision; snapshot at commit: 33e5033c143ef2cd869709f21e2641e06e28bdc4.
