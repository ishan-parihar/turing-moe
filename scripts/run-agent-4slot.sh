#!/usr/bin/env bash
# run-agent-4slot.sh - Phase-4 multi-agent profile: 4 concurrent slots.
#
# QSA DIRECT NVFP4 requires n_seq_max == 1 (src/llama-memory-hybrid.cpp),
# so under -np 4 the hybrid KV store falls back to the paged host store.
# This profile therefore defaults to plain quantized GPU KV (q4_0) per slot
# with tier1 FILE_PREAD expert backing; set USE_QSA_HOST=1 to also enable the
# paged BasinKV host store (-kvo -kvu, --kv-host-mib) if you want host offload.
#
# Defaults: -np 4, -c 32768 (8K tokens per slot), serialized prefill,
# KV admission check. Oversized per-slot prompts are rejected with
# HTTP 400 exceed_context_size_error; HTTP 429 + Retry-After only fires
# on KV-pool reserve exhaustion.
#
# KV modes vs EXEC-11 arms: default KV_TYPE=q4_0 mirrors arm S3
# (4x q4_0 slots). USE_QSA_HOST=1 enables the unified paged BasinKV host
# store (-kvo -kvu); with KV_TYPE=nvfp4 that reproduces arm S1
# (~18-20 tok/s aggregate across 4 slots).
#
# Env overrides:
#   PORT=8080  CTX=32768  NP=4  CACHE_MIB=1024  PIN_MIB=2048
#   KV_TYPE=q4_0 (q4_0|nvfp4)  USE_QSA_HOST=0|1  KV_HOST_MIB=2048  KV_HOT_MIB=96
#   THREADS=12  CPU_RANGE=0-11  MODEL_DIR=/path/to/qwen4
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$REPO/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BIN="$REPO/build/bin/bel-server"

MODEL_DIR="${MODEL_DIR:-/home/ishanp/models/qwen4}"
SHARD1=$(ls "$MODEL_DIR"/*-00001-of-00002.gguf 2>/dev/null | head -1 || true)
SHARD2=$(ls "$MODEL_DIR"/*-00002-of-00002.gguf 2>/dev/null | head -1 || true)
[ -n "${SHARD1:-}" ] && [ -f "$SHARD1" ] || { echo "shard1 not found under $MODEL_DIR"; exit 1; }
[ -n "${SHARD2:-}" ] && [ -f "$SHARD2" ] || { echo "shard2 not found under $MODEL_DIR"; exit 1; }

PORT="${PORT:-8080}"
CTX="${CTX:-32768}"
NP="${NP:-4}"
CACHE_MIB="${CACHE_MIB:-1024}"
PIN_MIB="${PIN_MIB:-2048}"
KV_TYPE="${KV_TYPE:-q4_0}"
KV_HOST_MIB="${KV_HOST_MIB:-2048}"
KV_HOT_MIB="${KV_HOT_MIB:-96}"
USE_QSA_HOST="${USE_QSA_HOST:-0}"
THREADS="${THREADS:-12}"
CPU_RANGE="${CPU_RANGE:-0-11}"

if command -v ollama >/dev/null 2>&1; then
    resident=$(ollama ps 2>/dev/null | awk 'NR>1 {print $1}' | tr '\n' ' ' || true)
    if [ -n "${resident// /}" ]; then
        echo "WARNING: ollama resident model(s): $resident" >&2
    fi
fi
vram_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0; }
VF=$(vram_free)
NEED=$(( 1500 + CACHE_MIB + 500 ))
if [ "${VF:-0}" -lt "$NEED" ]; then
    echo "WARNING: only ${VF} MiB VRAM free; 4-slot profile wants >= ${NEED} MiB." >&2
fi

export BEL_EXPERT_VMM=1
export BEL_MEM_GOVERNOR=1
export BEL_EXPERT_BACKING_TIMING=1
export BEL_EXPERT_BACKING=tier1
export BEL_EXPERT_FILE_PREAD=1
export BEL_EXPERT_BACKING_PIN_MIB=$PIN_MIB
export BEL_EXPERT_GGUF_PATH="$SHARD1"
if [ "$USE_QSA_HOST" = "1" ]; then
    export BEL_QSA_SM75=1 BEL_QSA_DIRECT=1 BEL_QSA_ROTATIONS=1
fi

KV_FLAGS="-kvo -kvu --kv-host-mib $KV_HOST_MIB --kv-hot-mib $KV_HOT_MIB"
[ "$USE_QSA_HOST" = "1" ] || KV_FLAGS=""

echo "bel-server 4-slot profile"
echo "  model : $SHARD1 (+PLE $SHARD2)"
echo "  np=$NP ctx=$CTX (${CTX}/${NP} per slot) kv=$KV_TYPE cache=${CACHE_MIB}MiB pin=${PIN_MIB}MiB qsa_host=$USE_QSA_HOST"
echo "  port  : $PORT   vram_free_now=${VF}MiB"
echo "  OpenAI    : http://127.0.0.1:$PORT/v1/chat/completions"
echo "  Anthropic : http://127.0.0.1:$PORT/v1/messages"
echo "  Telemetry : http://127.0.0.1:$PORT/v1/betelgeuse/telemetry"

exec "$BIN" -m "$SHARD1" --ple "$SHARD2" \
    -c "$CTX" -b 512 -ub 256 -np "$NP" -fa on \
    -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
    -ngl 99 -cmoe --load-mode none --lazy-mode on --cache-ram 0 --fit off \
    --serialize-prefill --kv-admission-check --port "$PORT" \
    -t "$THREADS" --cpu-range "$CPU_RANGE" --cpu-strict 1 \
    --moe-cache-mib "$CACHE_MIB" --moe-cache-cpu-share 0 \
    $KV_FLAGS
