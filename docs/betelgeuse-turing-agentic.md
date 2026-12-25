# Betelgeuse-Turing agentic serving profiles

Launch profiles for `bel-server` (target `llama-server`) serving the
Qwen4-35B-A3B UD-IQ4_XS GGUF pair on a single NVIDIA Turing card (sm_75,
8 GiB) that also drives a desktop. All numbers marked TBD are projected for
Batch 5 measurement - nothing here is a measured result.

Base model layout used by every profile (adjust paths to your install):

```sh
MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
PLE=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
DRAFT=/path/to/Qwen4-35B-A3B-DFlash2-MXFP4.gguf
```

The `-ot` override list pins the dense (non-expert) weights to CPU so the
MoE expert banks are the only GPU-resident tensors. Keep it identical across
profiles; it is the single biggest lever for fitting the model next to a
desktop.

```sh
OT='token_embd.weight=CPU,attn_qkv_gate.weight=CPU,ssm_out.weight=CPU,ffn_gate_inp.weight=CPU,attn_output.weight=CPU,ffn_gate_shexp.weight=CPU,ffn_up_shexp.weight=CPU,ffn_down_shexp.weight=CPU,attn_q.weight=CPU,hc_attn_up.weight=CPU,hc_ffn_up.weight=CPU,hc_attn_down_inject.weight=CPU,hc_ffn_down_inject.weight=CPU,attn_k.weight=CPU,attn_v.weight=CPU'
```

## Shared flags

Every profile starts from this base (measured configuration family from the
sm_75 baseline sweep):

```sh
-c 4096 -b 128 -ub 64 -np <N> -fa on \
-ctk q4_0 -ctv q4_0 \
-ngl 99 -cmoe \
--load-mode none --lazy-mode on --fit off \
-ot "$OT" \
--moe-cache-mib <MiB> --moe-cache-cpu-share <0.0-1.0>
```

- `-cmoe` keeps expert weights host-side; the MoE cache stages the hot set.
- `--moe-cache-cpu-share 0.75` was the measured sweet spot on a 12-thread
  host (decode ~4.3 tok/s vs ~1.7 at share 0). `-t 6 --cpu-range 0-5
  --cpu-strict 1` beat `-t 12` by ~2.2x on the dual-CCD 5900X.
- `--fit off` is required: the 32 GB checkpoint does not fit in RAM+VRAM
  under the automatic fitter on this card.

## Profile A - desktop coexisting (~5 GiB VRAM free)

Single coding-agent slot. Leaves headroom for the desktop compositor and a
browser-based agent UI.

```sh
bel-server -m "$MODEL" --ple "$PLE" \
  -c 8192 -b 128 -ub 64 -np 1 -fa on \
  -ctk q4_0 -ctv q4_0 \
  -ngl 99 -cmoe \
  --load-mode none --lazy-mode on --fit off \
  -ot "$OT" \
  --moe-cache-mib 64 --moe-cache-cpu-share 0.75 \
  -t 6 --cpu-range 0-5 --cpu-strict 1 \
  --cache-ram 8192 -kvu --slot-save-path /var/tmp/bel-slots \
  --serialize-prefill \
  --spec-type draft-dflash2 \
  -md "$DRAFT" -ngld 0 \
  -ctkd bf16 -ctvd bf16 \
  --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 \
  --spec-verify batched \
  --host 127.0.0.1 --port 8080 --no-webui
```

Notes:

- `-kvu` enables the unified KV cache; `--cache-ram 8192` keeps 8 GiB of
  prompt cache in RAM so agentic re-prefill of the system prompt is cheap.
- `--slot-save-path` enables `/slots/{id}?action=save|restore` for
  checkpoint/restore of a long agent session.
- `--serialize-prefill` (or `BEL_SERIALIZE_PREFILL=1`) is a no-op at
  `-np 1` but documents intent and costs nothing.
- DFlash-2 draft on GPU (`-ngld 99`) does NOT fit next to a 64 MiB MoE cache
  on 8 GiB cards (draft alone needs ~210 MiB). `-ngld 0` puts the draft on
  CPU; measured +31% decode vs default verify with `--spec-verify batched`
  (5.9 vs 4.5 tok/s, single arm - treat as directional, TBD re-measure).
- Projected decode: TBD (Batch 5). Reference point: 3.8-4.5 tok/s at
  share 0.75/t6 without speculation, 5.9 with batched DFlash-2.

Agent endpoints: the server exposes OpenAI-compatible
`/v1/chat/completions` and `/v1/completions`, plus Anthropic-style routing
where supported. Point OpenCode / Claude Code at
`http://127.0.0.1:8080/v1` with any bearer token if `--api-key` is set.

## Profile B - headless max performance (~7 GiB VRAM free)

No desktop; spend the freed VRAM on a larger MoE cache and wider context.

```sh
bel-server -m "$MODEL" --ple "$PLE" \
  -c 16384 -b 128 -ub 64 -np 1 -fa on \
  -ctk q4_0 -ctv q4_0 \
  -ngl 99 -cmoe \
  --load-mode none --lazy-mode on --fit off \
  -ot "$OT" \
  --moe-cache-mib 96 --moe-cache-cpu-share 0.75 \
  -t 6 --cpu-range 0-5 --cpu-strict 1 \
  --cache-ram 12288 -kvu --slot-save-path /var/tmp/bel-slots \
  --spec-type draft-dflash2 \
  -md "$DRAFT" -ngld 0 \
  -ctkd bf16 -ctvd bf16 \
  --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 \
  --spec-verify batched \
  --host 127.0.0.1 --port 8080 --no-webui
```

- 16k context measured stable at 3.8 tok/s decode / 60.5 tok/s prompt on
  the t6/share075 arm (8k-token prompt). Decode is not KV-bandwidth bound
  at this size; the win over Profile A is the larger MoE cache (96 vs 64
  MiB) and bigger `--cache-ram`.
- Projected decode with batched DFlash-2: TBD (Batch 5).

## Profile C - Phase-4 four-slot concurrent (experimental)

Four agent sessions sharing one server. Prefill serialization keeps the
single GPU/PCIe link from thrashing when several prompts land at once;
decode slots continue while one slot prefills.

```sh
BEL_SERIALIZE_PREFILL=1 BEL_KV_ADMISSION_CHECK=1 \
bel-server -m "$MODEL" --ple "$PLE" \
  -c 32768 -b 128 -ub 64 -np 4 -fa on \
  -ctk q4_0 -ctv q4_0 \
  -ngl 99 -cmoe \
  --load-mode none --lazy-mode on --fit off \
  -ot "$OT" \
  --moe-cache-mib 96 --moe-cache-cpu-share 0.50 \
  -t 6 --cpu-range 0-5 --cpu-strict 1 \
  --cache-ram 16384 -kvu --slot-save-path /var/tmp/bel-slots \
  --kv-admission-check \
  --host 127.0.0.1 --port 8080 --no-webui
```

Notes:

- `-np 4` gives each slot `n_ctx_slot = 8192` tokens. KV admission
  (`--kv-admission-check` / `BEL_KV_ADMISSION_CHECK=1`) rejects a request
  whose prompt does not fit the free KV pool with HTTP 429 +
  `Retry-After` instead of letting it stall or corrupt the pool. Tune the
  reserve with `BEL_KV_ADMISSION_RESERVE` (tokens, default = `-b`).
- cpu-share drops to 0.50: four slots share the same CPU expert-fetch
  path; 0.75 was tuned for a single stream.
- No speculative decoding in this profile: draft+verify batches contend
  for the same PCIe link as four prefills. Revisit after Phase-4 KV lease
  work lands.
- Projected per-slot decode: TBD (Batch 5). Expect aggregate throughput
  near the single-slot decode rate while KV-resident, lower under
  concurrent prefill bursts.

## Telemetry

`GET /v1/betelgeuse/telemetry` (schema_version 1, additive keys):

- `slots[].state`: `active` | `hibernated` (idle but retains prompt/KV) |
  `idle`.
- `memory_ledger`: snapshot of `bel_memory_ledger` (VRAM totals/free,
  model/bank bytes, KV mapped/reserved bytes and cells, safety reserve,
  overflow flag). `available:false` until the memory governor first runs.
- `speculative.dflash2_adaptive`: adaptive DFlash-2 cost model state
  (EMA draft/verify ms, per-width remaining-ms table, cooldown settings).
  `null` when the telemetry task has not populated it (e.g. sleeping).

EXEC-04 hook: when `bel_memory_ledger` gains guaranteed/overflow byte
splits, PLE/VMM fields and `prefetch_utility`, wire them into the
`memory_ledger` object built in the `SERVER_TASK_TYPE_BETELGEUSE_TELEMETRY`
handler in `tools/server/server-context.cpp` (marked TODO(EXEC-04)).
