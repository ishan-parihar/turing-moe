#!/usr/bin/env bash
# turing-bench.sh -- turnkey Batch 7 benchmark for Betelgeuse on sm_75 (RTX 2060S).
#
# Safety contract:
#   * NEVER kills ollama or desktop apps. Only processes this script started.
#   * GPU-tier arms require >= GPU_MIN_FREE_MIB (default 4200) MiB free VRAM.
#     If VRAM is insufficient the script exits politely with the exact blocker.
#   * All CUDA test binaries stay < 200 MiB; this script never loads extra models.
#
# Usage:
#   scripts/turing-bench.sh [--dry-run] [--arms a,b,c,d,e,f]
#
# Env overrides: see "Tunables" section below.
set -u

# ---------------- Tunables ----------------
REPO="${REPO:-/home/ishanp/Documents/github/betelgeuse-turing}"
BIN_SERVER="$REPO/build/bin/bel-server"
BIN_CLI="$REPO/build/bin/bel-cli"
export LD_LIBRARY_PATH="$REPO/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SHARD1="${SHARD1:-/home/ishanp/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
SHARD2="${SHARD2:-/home/ishanp/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf}"
DRAFT="${DRAFT:-/home/ishanp/models/qwen4/Qwen4-35B-A3B-DFlash2-MXFP4.gguf}"

OUT_DIR="${OUT_DIR:-/home/ishanp/orch/local-moe-engine_k4x9/R06/bench/$(date +%Y%m%d-%H%M%S)}"
PORT="${PORT:-9937}"
GPU_MIN_FREE_MIB="${GPU_MIN_FREE_MIB:-4200}"
GPU_HEADROOM_MIB="${GPU_HEADROOM_MIB:-700}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-auto}"          # "auto" = free_vram - GPU_HEADROOM - 1024
NGEN="${NGEN:-128}"
PROMPT_BASE="${PROMPT_BASE:-/home/ishanp/exec02/prompt_coding.txt}"

# Server-process env applied to every arm (GPU expert fetch via VMM).
export BEL_EXPERT_VMM="${BEL_EXPERT_VMM:-1}"

T12="-t 12 --cpu-range 0-11 --cpu-strict 1"
T6="-t 6 --cpu-range 0-5 --cpu-strict 1"

DRY_RUN=0
ARMS="${ARMS:-a,b,c,d,e,f}"
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --arms) ARMS="$2"; shift ;;
        *) echo "unknown arg: $1" >&2; exit 64 ;;
    esac
    shift
done

mkdir -p "$OUT_DIR/prompts" "$OUT_DIR/logs" "$OUT_DIR/results"
RESULTS="$OUT_DIR/results/summary.tsv"
printf "arm\tconfig\tprompt_tok_s\tdecode_tok_s\n" > "$RESULTS"

SERVER_PID=""
cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
}
trap cleanup EXIT INT TERM

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT_DIR/bench.log"; }

# ---------------- Probes ----------------
vram_free_mib() {
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1
}
ram_avail_mib() {
    awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo
}

# ---------------- Prompts ----------------
# ~4 chars/token English; pad the base prompt by repetition to target sizes.
mk_prompt() { # $1=target approx tokens, $2=outfile
    python3 - "$1" "$2" "$PROMPT_BASE" <<'PY'
import sys, os
target, out, base = int(sys.argv[1]), sys.argv[2], sys.argv[3]
try:
    text = open(base).read()
except OSError:
    text = ("Write a detailed technical explanation of distributed mixture-of-experts inference, "
            "covering expert caching, PCIe fetch latency, KV cache placement, and speculative decoding. ") * 40
unit = text if len(text) > 200 else text * 10
# aim ~4.2 chars/token, overshoot slightly so server-reported prompt_n is >= target
need = target * 5
buf = []
n = 0
while n < need:
    buf.append(unit)
    n += len(unit)
open(out, "w").write("\n\n".join(buf))
PY
}
ensure_prompts() {
    [ -f "$OUT_DIR/prompts/p2k.txt" ] || mk_prompt 2000 "$OUT_DIR/prompts/p2k.txt"
    [ -f "$OUT_DIR/prompts/p4k.txt" ] || mk_prompt 4000 "$OUT_DIR/prompts/p4k.txt"
    [ -f "$OUT_DIR/prompts/p8k.txt" ] || mk_prompt 8000 "$OUT_DIR/prompts/p8k.txt"
}

# ---------------- Server lifecycle ----------------
start_server() { # $1=name  rest: extra args
    local name="$1"; shift
    local logf="$OUT_DIR/logs/$name.log"
    log "start server '$name': $*"
    "$BIN_SERVER" -m "$SHARD1" --ple "$SHARD2" \
        -c "${CTX:-8192}" -b 512 -ub 256 -np 1 -fa on \
        -ctk "${CTK:-q4_0}" -ctv "${CTV:-q4_0}" \
        -ngl 99 -cmoe --load-mode none --lazy-mode on --cache-ram 0 --fit off \
        --serialize-prefill --kv-admission-check --port "$PORT" \
        "$@" >"$logf" 2>&1 &
    SERVER_PID=$!
    local i
    for i in $(seq 1 240); do
        if curl -sf "http://127.0.0.1:$PORT/v1/health" >/dev/null 2>&1; then
            log "server '$name' healthy after ${i}s (pid $SERVER_PID)"
            return 0
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            log "server '$name' exited early; see $logf"
            tail -20 "$logf" | tee -a "$OUT_DIR/bench.log"
            SERVER_PID=""
            return 1
        fi
        sleep 1
    done
    log "server '$name' did not become healthy in 240s; see $logf"
    cleanup; SERVER_PID=""
    return 1
}
stop_server() {
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""
    fi
    sleep 2
}

# ---------------- Requests ----------------
bench_once() { # $1=tag $2=prompt_file $3=max_tokens  -> writes results json
    local tag="$1" pf="$2" n="$3"
    local body="$OUT_DIR/results/$tag.req.json" resp="$OUT_DIR/results/$tag.resp.json"
    python3 - "$pf" "$n" > "$body" <<'PY'
import json, sys
prompt = open(sys.argv[1]).read()
json.dump({"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
           "max_tokens": int(sys.argv[2]), "temperature": 0.0, "stream": False}, sys.stdout)
PY
    curl -sf -m 900 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' --data @"$body" > "$resp" || {
        log "bench $tag: request failed"; return 1; }
}

parse_bench() { # $1=tag -> echoes "prompt_tok_s decode_tok_s content_hash"
    python3 - "$OUT_DIR/results/$1.resp.json" <<'PY'
import json, sys, hashlib
try:
    r = json.load(open(sys.argv[1]))
except Exception:
    print("0\t0\tNA"); sys.exit(0)
t = r.get("timings") or {}
pp = t.get("prompt_per_second") or 0
dp = t.get("predicted_per_second") or 0
content = ""
try:
    content = r["choices"][0]["message"]["content"]
except Exception:
    pass
print(f"{pp:.3f}\t{dp:.3f}\t{hashlib.sha256(content.encode()).hexdigest()[:16]}")
PY
}

telemetry() { # $1=tag
    curl -sf -m 30 "http://127.0.0.1:$PORT/v1/betelgeuse/telemetry" \
        > "$OUT_DIR/results/$1.telemetry.json" 2>/dev/null || true
}

record() { # $1=arm $2=config $3=tag
    local p d
    p=$(parse_bench "$3")
    IFS=$'\t' read -r ptok dtok _ <<<"$p"
    printf "%s\t%s\t%s\t%s\n" "$1" "$2" "$ptok" "$dtok" | tee -a "$RESULTS"
    telemetry "$1-$2"
}

want_arm() { case ",$ARMS," in *",$1,"*) return 0;; *) return 1;; esac; }

# ---------------- GPU gate ----------------
VRAM_FREE="$(vram_free_mib)"
VRAM_FREE="${VRAM_FREE:-0}"
RAM_AVAIL="$(ram_avail_mib)"
log "probes: vram_free=${VRAM_FREE} MiB  ram_avail=${RAM_AVAIL} MiB  out=$OUT_DIR"

# MoE cache sizing: leave GPU_HEADROOM_MIB + ~1 GiB for dense/KV/ctx
if [ "$MOE_CACHE_MIB" = "auto" ]; then
    MOE_CACHE_MIB=$(( VRAM_FREE - GPU_HEADROOM_MIB - 1024 ))
    [ "$MOE_CACHE_MIB" -lt 256 ] && MOE_CACHE_MIB=256
    [ "$MOE_CACHE_MIB" -gt 4096 ] && MOE_CACHE_MIB=4096
fi
log "moe-cache-mib=$MOE_CACHE_MIB (auto-size, headroom ${GPU_HEADROOM_MIB} MiB)"
log "arms=$ARMS  ngen=$NGEN  port=$PORT"

if [ "$DRY_RUN" = "1" ]; then
    cat <<EOF
DRY RUN - resolved plan (no servers started):
  shard1 : $SHARD1
  shard2 : $SHARD2
  draft  : $DRAFT
  vram   : ${VRAM_FREE} MiB free (gate >= ${GPU_MIN_FREE_MIB} MiB)
  ram    : ${RAM_AVAIL} MiB avail
  moe    : --moe-cache-mib $MOE_CACHE_MIB --moe-cache-cpu-share 0.50
  arms   : $ARMS
  out    : $OUT_DIR
EOF
    exit 0
fi

if [ "$VRAM_FREE" -lt "$GPU_MIN_FREE_MIB" ]; then
    cat <<EOF
BLOCKED: insufficient free VRAM for GPU-tier arms.
  free VRAM : ${VRAM_FREE} MiB (need >= ${GPU_MIN_FREE_MIB} MiB)
  RAM avail : ${RAM_AVAIL} MiB
  The script will NOT kill ollama or desktop apps. Free VRAM (e.g. stop the
  ollama model) and re-run. Override the threshold with GPU_MIN_FREE_MIB=N
  only if you accept the risk.
EOF
    exit 3
fi

ensure_prompts

# ---------------- Arms ----------------
# Shared GPU-tier base flags
MOE_FLAGS="--moe-cache-mib $MOE_CACHE_MIB --moe-cache-cpu-share 0.50"
DFLASH_FLAGS="-md $DRAFT -ngld 99 --spec-type draft-dflash2 -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive --spec-verify batched"

if want_arm a; then
    log "=== ARM A: decode t6 vs t12 ==="
    for cfg in "t6:$T6" "t12:$T12"; do
        name="${cfg%%:*}"; flags="${cfg#*:}"
        # shellcheck disable=SC2086
        if start_server "a-$name" $flags $MOE_FLAGS; then
            bench_once "a-$name" "$OUT_DIR/prompts/p2k.txt" "$NGEN" \
                && record a "decode-$name" "a-$name"
            stop_server
        else
            log "arm a/$name skipped (server failed)"
        fi
    done
fi

if want_arm b; then
    log "=== ARM B: BEL_MOE_BREAKEVEN 0 vs 1 ==="
    for be in 0 1; do
        # env vars must be set on the server process, not the curl client
        if BEL_MOE_BREAKEVEN=$be BEL_MOE_B_DRAM_GBS=41 \
                start_server "b-be$be" $T12 $MOE_FLAGS; then
            bench_once "b-be$be" "$OUT_DIR/prompts/p2k.txt" "$NGEN" \
                && record b "breakeven-$be" "b-be$be"
            stop_server
        else
            log "arm b/be$be skipped (server failed)"
        fi
    done
fi

if want_arm c; then
    log "=== ARM C: DFlash-2 sagittarius-a speculative decode ==="
    # ordinary reference at matched cpu-share
    if start_server "c-plain" $T12 $MOE_FLAGS; then
        bench_once "c-plain" "$OUT_DIR/prompts/p2k.txt" "$NGEN" \
            && record c "plain-t12-share50" "c-plain"
        cp "$OUT_DIR/results/c-plain.resp.json" "$OUT_DIR/results/c-plain.greedy.json" 2>/dev/null || true
        stop_server
    fi
    if start_server "c-dflash2" $T12 $MOE_FLAGS $DFLASH_FLAGS; then
        bench_once "c-dflash2" "$OUT_DIR/prompts/p2k.txt" "$NGEN" \
            && record c "dflash2-t12-share50" "c-dflash2"
        python3 - "$OUT_DIR/results/c-plain.resp.json" "$OUT_DIR/results/c-dflash2.resp.json" <<'PY' | tee "$OUT_DIR/results/c-parity.txt"
import json, sys, hashlib
def content(p):
    try:
        return json.load(open(p))["choices"][0]["message"]["content"]
    except Exception:
        return ""
a, b = content(sys.argv[1]), content(sys.argv[2])
print(f"greedy parity: {'MATCH' if a == b else 'DIFF'} "
      f"(plain={hashlib.sha256(a.encode()).hexdigest()[:12]} "
      f"dflash={hashlib.sha256(b.encode()).hexdigest()[:12]})")
PY
        stop_server
    fi
fi

if want_arm d; then
    log "=== ARM D: BEL_PREFILL_RESIZE_OUTPUT_IDS 0 vs 1 ==="
    for pv in 0 1; do
        for pk in 2k 4k; do
            tag="d-pv${pv}-${pk}"
            # env must be set on the server process (read once, cached)
            if BEL_PREFILL_RESIZE_OUTPUT_IDS=$pv CTX=8192 \
                    start_server "$tag" $T12 $MOE_FLAGS; then
                bench_once "$tag" "$OUT_DIR/prompts/p$pk.txt" 32 \
                    && record d "resize-$pv-prompt-$pk" "$tag"
                stop_server
            else
                log "arm d/$tag skipped (server failed)"
            fi
        done
    done
fi

if want_arm e; then
    log "=== ARM E: BEL_QSA_SM75=1 BasinKV ==="
    RAM_GIB=$(( RAM_AVAIL / 1024 ))
    CTX_LIST="4096 8192 16384"
    [ "$RAM_GIB" -ge 12 ] && CTX_LIST="$CTX_LIST 32768"
    for cx in $CTX_LIST; do
        tag="e-qsa-${cx}"
        if BEL_QSA_SM75=1 CTX=$cx start_server "$tag" $T12 $MOE_FLAGS \
                -np 1 -fa on -ctk nvfp4 -ctv nvfp4 -kvo -kvu \
                --kv-host-mib 1024 --kv-hot-mib 96; then
            bench_once "$tag" "$OUT_DIR/prompts/p2k.txt" "$NGEN" \
                && record e "qsa-sm75-ctx$cx" "$tag"
            stop_server
        else
            log "arm e/$tag skipped (server failed; see logs/$tag.log)"
        fi
    done
fi

if want_arm f; then
    log "=== ARM F: telemetry JSON nonzero-field check ==="
    if start_server "f-telemetry" $T12 $MOE_FLAGS; then
        bench_once "f-telemetry" "$OUT_DIR/prompts/p2k.txt" 32 || true
        telemetry "f-telemetry"
        python3 - "$OUT_DIR/results/f-telemetry.telemetry.json" <<'PY' | tee "$OUT_DIR/results/f-telemetry-check.txt"
import json, sys
try:
    t = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"telemetry parse failed: {e}"); sys.exit(1)
def walk(o, prefix=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(walk(v, f"{prefix}{k}."))
    elif isinstance(o, (int, float)):
        out[prefix[:-1]] = o
    return out
flat = walk(t)
keys = [k for k in flat if any(s in k for s in ("vram", "kv", "prefetch"))]
bad = [k for k in keys if flat[k] == 0]
print(f"telemetry numeric fields matching vram/kv/prefetch: {len(keys)}")
print(f"zero-valued among them: {len(bad)}")
for k in sorted(keys)[:40]:
    print(f"  {k} = {flat[k]}")
sys.exit(1 if bad else 0)
PY
        stop_server
    else
        log "arm f skipped (server failed)"
    fi
fi

log "done. summary: $RESULTS"
cat "$RESULTS"
