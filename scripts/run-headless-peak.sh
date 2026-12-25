#!/usr/bin/env bash
# run-headless-peak.sh - maximum-performance headless profile.
#
# Auto-detects free VRAM and refuses to start below 6500 MiB free.
# Scales --moe-cache-mib to (free_vram - 1800) MiB, keeping >= 500 MiB
# safety margin after the cache. Uses QSA DIRECT NVFP4 BasinKV, tier1
# FILE_PREAD backing (pin 4096 MiB, 8192 if host RAM allows), ctx 32768.
#
# Optional:
#   --with-mtp     enable native draft-mtp speculative decode
#                  (forces -b 2048 -ub 512: common/speculative.cpp asserts
#                  n_tokens <= n_batch_tgt; parity-breaking per EXEC-10)
#   --with-layout  enable BEL_EXPERT_PULL with LAYOUT file if present
#
# Env overrides:
#   PORT=8080  CTX=32768  KV_HOST_MIB=3072  KV_HOT_MIB=96
#   PIN_MIB=4096  THREADS=12  CPU_RANGE=0-11
#   MIN_FREE_MIB=6500  CACHE_HEADROOM_MIB=1800  MODEL_DIR=/path/to/qwen4
#   LAYOUT=/path/to/qwen4_coding_layout.bin
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$REPO/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BIN="$REPO/build/bin/bel-server"

WITH_MTP=0
WITH_LAYOUT=0
for a in "$@"; do
    case "$a" in
        --with-mtp) WITH_MTP=1 ;;
        --with-layout) WITH_LAYOUT=1 ;;
        *) echo "unknown arg: $a" >&2; exit 2 ;;
    esac
done

MODEL_DIR="${MODEL_DIR:-/home/ishanp/models/qwen4}"
SHARD1=$(ls "$MODEL_DIR"/*-00001-of-00002.gguf 2>/dev/null | head -1 || true)
SHARD2=$(ls "$MODEL_DIR"/*-00002-of-00002.gguf 2>/dev/null | head -1 || true)
[ -n "${SHARD1:-}" ] && [ -f "$SHARD1" ] || { echo "shard1 not found under $MODEL_DIR"; exit 1; }
[ -n "${SHARD2:-}" ] && [ -f "$SHARD2" ] || { echo "shard2 not found under $MODEL_DIR"; exit 1; }

PORT="${PORT:-8080}"
CTX="${CTX:-32768}"
KV_HOST_MIB="${KV_HOST_MIB:-3072}"
KV_HOT_MIB="${KV_HOT_MIB:-96}"
MIN_FREE_MIB="${MIN_FREE_MIB:-6500}"
HEADROOM_MIB="${CACHE_HEADROOM_MIB:-1800}"
SAFETY_MIB=500
THREADS="${THREADS:-12}"
CPU_RANGE="${CPU_RANGE:-0-11}"

vram_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0; }
mem_avail() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }

VF=$(vram_free)
MA=$(mem_avail)
if [ "${VF:-0}" -lt "$MIN_FREE_MIB" ]; then
    echo "REFUSING: free VRAM ${VF} MiB < ${MIN_FREE_MIB} MiB required for headless-peak." >&2
    echo "Free VRAM first (stop other GPU workloads) and retry." >&2
    exit 1
fi

# Auto-scale moe-cache: use all but headroom+safety of currently-free VRAM.
CACHE_MIB=$(( VF - HEADROOM_MIB ))
if [ "$CACHE_MIB" -lt 512 ]; then CACHE_MIB=512; fi
# Keep at least SAFETY_MIB free after model+KV+cache are placed; the model's
# non-cache footprint is roughly (8192 - VF) + ~3500 MiB, so cap cache:
MAX_CACHE=$(( VF - 3500 - SAFETY_MIB ))
[ "$MAX_CACHE" -gt 0 ] && [ "$CACHE_MIB" -gt "$MAX_CACHE" ] && CACHE_MIB=$MAX_CACHE
[ "$CACHE_MIB" -lt 512 ] && { echo "REFUSING: computed moe-cache ${CACHE_MIB} MiB too small."; exit 1; }

# 128K ctx needs a small moe-cache: large pp buffers OOM at 128K (verified).
if [ "$CTX" -ge 131072 ] && [ "$CACHE_MIB" -gt 1024 ]; then
    echo "WARNING: CTX=${CTX} >= 131072; capping auto moe-cache ${CACHE_MIB} -> 1024 to avoid the 128K pp-buffer OOM." >&2
    CACHE_MIB=1024
fi

# Pin 8192 MiB only if host has the headroom, else 4096.
PIN_MIB="${PIN_MIB:-auto}"
if [ "$PIN_MIB" = "auto" ]; then
    if [ "$MA" -ge 24576 ]; then PIN_MIB=8192; else PIN_MIB=4096; fi
fi

# Warn (never kill) if ollama holds the GPU.
if command -v ollama >/dev/null 2>&1; then
    resident=$(ollama ps 2>/dev/null | awk 'NR>1 {print $1}' | tr '\n' ' ' || true)
    if [ -n "${resident// /}" ]; then
        echo "WARNING: ollama resident model(s): $resident" >&2
        echo "         run 'ollama stop <model>' yourself if you want the VRAM back." >&2
    fi
fi

export BEL_EXPERT_VMM=1
export BEL_MEM_GOVERNOR=1
export BEL_EXPERT_BACKING_TIMING=1
export BEL_QSA_SM75=1
export BEL_QSA_DIRECT=1
export BEL_QSA_ROTATIONS=1
export BEL_EXPERT_BACKING=tier1
export BEL_EXPERT_FILE_PREAD=1
export BEL_EXPERT_BACKING_PIN_MIB=$PIN_MIB
export BEL_EXPERT_GGUF_PATH="$SHARD1"

EXTRA_ARGS=()
if [ "$WITH_MTP" = "1" ]; then
    EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2)
fi
if [ "$WITH_LAYOUT" = "1" ]; then
    if [ -n "${LAYOUT:-}" ] && [ -f "$LAYOUT" ]; then
        export BEL_EXPERT_LAYOUT="$LAYOUT" BEL_EXPERT_PULL=1
    else
        echo "WARNING: --with-layout given but LAYOUT is unset or not a file (${LAYOUT:-<unset>}); layout disabled." >&2
    fi
fi

# draft-mtp requires -b 2048 -ub 512 (common/speculative.cpp:2158 assert).
if [ "$WITH_MTP" = "1" ]; then BATCH="-b 2048 -ub 512"; else BATCH="-b 512 -ub 256"; fi

echo "bel-server headless-peak profile"
echo "  model : $SHARD1 (+PLE $SHARD2)"
echo "  ctx=$CTX kv-host=${KV_HOST_MIB}MiB hot=${KV_HOT_MIB}MiB moe-cache=${CACHE_MIB}MiB (auto, free=${VF}MiB) pin=${PIN_MIB}MiB"
echo "  mem_avail=${MA}MiB  mtp=$WITH_MTP layout=$WITH_LAYOUT batch='$BATCH'"
echo "  port  : $PORT"
echo "  OpenAI    : http://127.0.0.1:$PORT/v1/chat/completions"
echo "  Anthropic : http://127.0.0.1:$PORT/v1/messages"
echo "  Telemetry : http://127.0.0.1:$PORT/v1/betelgeuse/telemetry"

# shellcheck disable=SC2086
exec "$BIN" -m "$SHARD1" --ple "$SHARD2" \
    -c "$CTX" $BATCH -np 1 -fa on \
    -ctk nvfp4 -ctv nvfp4 \
    -ngl 99 -cmoe --load-mode none --lazy-mode on --cache-ram 0 --fit off \
    --serialize-prefill --kv-admission-check --port "$PORT" \
    -t "$THREADS" --cpu-range "$CPU_RANGE" --cpu-strict 1 \
    --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share 0 \
    -kvo -kvu --kv-host-mib "$KV_HOST_MIB" --kv-hot-mib "$KV_HOT_MIB" \
    "${EXTRA_ARGS[@]}"
