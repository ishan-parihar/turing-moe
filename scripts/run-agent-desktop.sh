#!/usr/bin/env bash
# run-agent-desktop.sh - daily single-user coding-agent profile for Betelgeuse.
#
# Winning EXEC-11 stack (championship arm C1):
#   Qwen4-35B-A3B UD-IQ4_XS + DFlash2 PLE, QSA DIRECT NVFP4 BasinKV on sm_75,
#   tier1 FILE_PREAD expert backing pinned at 2048 MiB, moe-cache 1536 MiB,
#   ctx 8192, single slot, greedy parity verified vs plain QSA.
#
# Endpoints once healthy:
#   OpenAI chat:    http://127.0.0.1:${PORT}/v1/chat/completions
#   OpenAI models:  http://127.0.0.1:${PORT}/v1/models
#   Anthropic msg:  http://127.0.0.1:${PORT}/v1/messages
#   Telemetry:      http://127.0.0.1:${PORT}/v1/betelgeuse/telemetry
#
# Env overrides:
#   PORT=8080  CTX=8192  KV_HOST_MIB=1024  KV_HOT_MIB=96
#   MOE_CACHE_MIB=1536  PIN_MIB=2048  THREADS=12
#   MODEL_DIR=/path/to/qwen4   (flat dir of *-00001-of-00002.gguf + *-00002-of-00002.gguf)
#   NO_MOE_CACHE_SHARE=1 to restore cpu-share default (default is share=0, bench-validated)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$REPO/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BIN="$REPO/build/bin/bel-server"

MODEL_DIR="${MODEL_DIR:-/home/ishanp/models/qwen4}"
SHARD1="${MODEL_DIR}/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2="${MODEL_DIR}/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
if [ ! -f "$SHARD1" ] || [ ! -f "$SHARD2" ]; then
    # fall back to flat dir layout
    SHARD1=$(ls "$MODEL_DIR"/*-00001-of-00002.gguf 2>/dev/null | head -1 || true)
    SHARD2=$(ls "$MODEL_DIR"/*-00002-of-00002.gguf 2>/dev/null | head -1 || true)
fi
[ -n "${SHARD1:-}" ] && [ -f "$SHARD1" ] || { echo "shard1 not found under $MODEL_DIR"; exit 1; }
[ -n "${SHARD2:-}" ] && [ -f "$SHARD2" ] || { echo "shard2 not found under $MODEL_DIR"; exit 1; }

PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
KV_HOST_MIB="${KV_HOST_MIB:-1024}"
KV_HOT_MIB="${KV_HOT_MIB:-96}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-1536}"
PIN_MIB="${PIN_MIB:-2048}"
THREADS="${THREADS:-12}"
CPU_RANGE="${CPU_RANGE:-0-11}"
SHARE_FLAG="--moe-cache-cpu-share 0"
[ "${NO_MOE_CACHE_SHARE:-0}" = "1" ] && SHARE_FLAG=""

# 128K ctx needs a small moe-cache: large pp buffers OOM at 128K (verified).
if [ "$CTX" -ge 131072 ] && [ "$MOE_CACHE_MIB" -gt 1024 ]; then
    echo "WARNING: CTX=${CTX} >= 131072; capping MOE_CACHE_MIB ${MOE_CACHE_MIB} -> 1024 to avoid the 128K pp-buffer OOM." >&2
    MOE_CACHE_MIB=1024
fi

# Warn (never kill) if another model is resident in ollama.
if command -v ollama >/dev/null 2>&1; then
    resident=$(ollama ps 2>/dev/null | awk 'NR>1 {print $1}' | tr '\n' ' ' || true)
    if [ -n "${resident// /}" ]; then
        echo "WARNING: ollama has resident model(s): $resident" >&2
        echo "         run 'ollama stop <model>' yourself if you want the VRAM back." >&2
    fi
fi

vram_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0; }
VF=$(vram_free)
if [ "${VF:-0}" -lt 4000 ]; then
    echo "WARNING: only ${VF} MiB VRAM free; desktop profile wants >= 4000 MiB." >&2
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

echo "bel-server desktop profile"
echo "  model : $SHARD1 (+PLE $SHARD2)"
echo "  ctx   : $CTX  kv-host=${KV_HOST_MIB}MiB hot=${KV_HOT_MIB}MiB  moe-cache=${MOE_CACHE_MIB}MiB pin=${PIN_MIB}MiB"
echo "  port  : $PORT   vram_free_now=${VF}MiB"
echo "  OpenAI    : http://127.0.0.1:$PORT/v1/chat/completions"
echo "  Anthropic : http://127.0.0.1:$PORT/v1/messages"
echo "  Telemetry : http://127.0.0.1:$PORT/v1/betelgeuse/telemetry"

exec "$BIN" -m "$SHARD1" --ple "$SHARD2" \
    -c "$CTX" -b 512 -ub 256 -np 1 -fa on \
    -ctk nvfp4 -ctv nvfp4 \
    -ngl 99 -cmoe --load-mode none --lazy-mode on --cache-ram 0 --fit off \
    --serialize-prefill --kv-admission-check --port "$PORT" \
    -t "$THREADS" --cpu-range "$CPU_RANGE" --cpu-strict 1 \
    --moe-cache-mib "$MOE_CACHE_MIB" $SHARE_FLAG \
    -kvo -kvu --kv-host-mib "$KV_HOST_MIB" --kv-hot-mib "$KV_HOT_MIB"
