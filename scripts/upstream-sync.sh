#!/usr/bin/env bash
# upstream-sync.sh -- dual-upstream sync radar for TuringMoE (Betelgeuse + llama.cpp).
#
# Safety contract:
#   * mode "check" is strictly read-only: it fetches upstream refs into a
#     temporary refs/upstream-sync/* namespace and NEVER touches the current
#     branch, origin, or the running bel-router.service binary.
#   * mode "sync-betelgeuse" works only on a throwaway branch
#     sync/betelgeuse-YYYYMMDD and aborts cleanly on any merge conflict.
#   * mode "radar-llamacpp" emits a Markdown report of llama.cpp commits that
#     touch model-support paths, for cherry-pick review.
#
# Usage:
#   scripts/upstream-sync.sh [--mode check|sync-betelgeuse|radar-llamacpp]
#       [--betelgeuse-url URL] [--llamacpp-url URL] [--out DIR] [--run-tests]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

MODE="check"
BETELGEUSE_URL="${BETELGEUSE_URL:-https://github.com/Betelgeuse-AI/Betelgeuse.git}"
LLAMACPP_URL="${LLAMACPP_URL:-https://github.com/ggml-org/llama.cpp.git}"
OUT_DIR="${OUT_DIR:-$REPO/upstream-sync-out}"
RUN_TESTS=0

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift ;;
        --betelgeuse-url) BETELGEUSE_URL="$2"; shift ;;
        --llamacpp-url) LLAMACPP_URL="$2"; shift ;;
        --out) OUT_DIR="$2"; shift ;;
        --run-tests) RUN_TESTS=1 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 64 ;;
    esac
    shift
done

case "$MODE" in
    check|sync-betelgeuse|radar-llamacpp) ;;
    *) echo "unknown mode: $MODE" >&2; exit 64 ;;
esac

mkdir -p "$OUT_DIR"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="$OUT_DIR/upstream-sync-$TS.log"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date +%H:%M:%S)] $*"; }

BASE_REF="refs/upstream-sync/betelgeuse-main"
LLAMA_REF="refs/upstream-sync/llamacpp-master"
BASE_SHA=""
LLAMA_SHA=""

# Fetch upstream heads into the temporary refs/upstream-sync/* namespace.
# This never alters refs/remotes/origin/*, refs/heads/*, or the index.
fetch_upstreams() {
    log "fetching Betelgeuse main from $BETELGEUSE_URL"
    git fetch --no-tags "$BETELGEUSE_URL" \
        "+refs/heads/main:$BASE_REF" || { log "betelgeuse fetch failed"; return 1; }
    BASE_SHA="$(git rev-parse "$BASE_REF")"
    log "betelgeuse main = $BASE_SHA"

    log "fetching llama.cpp master from $LLAMACPP_URL"
    git fetch --no-tags "$LLAMACPP_URL" \
        "+refs/heads/master:$LLAMA_REF" || { log "llamacpp fetch failed"; return 1; }
    LLAMA_SHA="$(git rev-parse "$LLAMA_REF")"
    log "llama.cpp master = $LLAMA_SHA"
}

model_delta() {
    local range="$1"
    git log --oneline "$range" -- \
        'src/models/' 'src/models*' 'convert_hf_to_gguf*' 'gguf-py/' \
        'common/chat*' 'ggml/src/ggml-cuda/' 2>/dev/null || true
}

report_check() {
    local head_sha ahead behind
    head_sha="$(git rev-parse HEAD)"
    log "HEAD = $head_sha ($(git rev-parse --abbrev-ref HEAD))"
    git merge-base --is-ancestor "$BASE_SHA" HEAD && ahead=0 || ahead=1
    if git merge-base --is-ancestor HEAD "$BASE_SHA"; then
        behind="$(git rev-list --count HEAD..$BASE_REF)"
        echo "betelgeuse: HEAD is ancestor of upstream main; $behind commit(s) behind"
    else
        behind="$(git rev-list --count HEAD..$BASE_REF)"
        ahead="$(git rev-list --count $BASE_REF..HEAD)"
        echo "betelgeuse: diverged; $behind commit(s) behind upstream, $ahead ahead"
    fi
    log "betelgeuse delta (HEAD..$BASE_REF, model-support paths only):"
    model_delta "HEAD..$BASE_REF" | tee -a "$LOG" | sed 's/^/  /'
    echo ""
    # llama.cpp radar: commits reachable from llama.cpp master but not from
    # Betelgeuse main (i.e. model support not yet vendored upstream).
    local llama_total
    llama_total="$(git rev-list --count "$BASE_REF..$LLAMA_REF" 2>/dev/null || echo 0)"
    log "llama.cpp model-support radar ($llama_total commit(s) in $LLAMA_REF not in betelgeuse main):"
    model_delta "$BASE_REF..$LLAMA_REF" | head -60 | tee -a "$LOG" | sed 's/^/  /'
    echo ""
    echo "check complete. No refs/branches were modified."
}

sync_betelgeuse() {
    local branch="sync/betelgeuse-$(date +%Y%m%d)"
    log "creating throwaway branch $branch from HEAD"
    git checkout -b "$branch"
    if git merge --no-commit --no-ff "$BASE_REF"; then
        echo "MERGE RESULT: CLEAN"
        git status --short | head -50
        if [ "$RUN_TESTS" = "1" ]; then
            log "running ctest regression suite"
            (cd build && ctest --output-on-failure -j"$(nproc)") || {
                log "ctest FAILED"; git merge --abort 2>/dev/null || true
                git checkout -q -; git branch -D "$branch" >/dev/null; return 1; }
            log "running cuobjdump sm_75 coverage check"
            for obj in $(find build -name '*.o' -path '*cuda*' | head -50); do
                cuobjdump --list-elf "$obj" 2>/dev/null | grep -q 'sm_75' || {
                    log "sm_75 cubin missing in $obj"; return 1; }
            done
        fi
        echo "MERGE RESULT: CLEAN - branch $branch staged with uncommitted merge."
        echo "Review with: git -C $REPO diff --cached"
        echo "Commit manually if satisfied; delete branch otherwise."
    else
        echo "MERGE RESULT: CONFLICT"
        local conflicts
        conflicts="$(git diff --name-only --diff-filter=U)"
        git merge --abort
        git checkout -q -
        git branch -D "$branch" >/dev/null
        echo "Conflicting files:"
        echo "$conflicts" | sed 's/^/  /'
        echo ""
        echo "Resolution steps:"
        echo "  1. git checkout -b $branch"
        echo "  2. git merge $BASE_REF   # resolve each file listed above"
        echo "  3. Prefer upstream for pure llama.cpp/ggml paths; keep TuringMoE"
        echo "     gates (BEL_* env checks, sm_75 branches) in files we own."
        echo "  4. Re-run: ctest in build/ and cuobjdump sm_75 check before merge."
        return 1
    fi
}

radar_llamacpp() {
    local report="$OUT_DIR/upstream-llamacpp-radar.md"
    {
        echo "# llama.cpp model-support radar"
        echo ""
        echo "Generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "llama.cpp ref: $LLAMA_SHA"
        echo "TuringMoE HEAD: $(git rev-parse HEAD)"
        echo ""
        echo "## Commits touching model-support paths in llama.cpp master"
        echo "## but not reachable from Betelgeuse main"
        echo ""
        echo '```'
        model_delta "$BASE_REF..$LLAMA_REF" | head -200
        echo '```'
        echo ""
        echo "## Cherry-pick checklist"
        echo ""
        echo "For each commit above that adds a new model arch or converter path,"
        echo "verify against Betelgeuse's vendored llama.cpp layout before porting."
        echo "Priority paths: src/models/, convert_hf_to_gguf*, gguf-py/,"
        echo "common/chat*, ggml/src/ggml-cuda/."
    } > "$report"
    log "wrote $report"
}

main() {
    fetch_upstreams
    case "$MODE" in
        check) report_check ;;
        sync-betelgeuse) sync_betelgeuse ;;
        radar-llamacpp) radar_llamacpp ;;
    esac
}

main "$@"
