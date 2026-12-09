#!/usr/bin/env bash
# Remote recipe of the Hessian battery (FEAT-001). Run ON the remote machine:
#
#   bash run_remote.sh <commit-or-branch> <FAMILY|validate> <ROOT> [extra run.jl/validate.jl options]
#
# ROOT: fast local disk, e.g. /dev/shm/hess-<FAM>-<commit7> on neuroniop
# (its /tmp is a 19 G HDD) or /tmp/hess-<FAM>-<commit7> on the labopt machines.
# Clones the package from GitHub at the given commit (no stdin transfer: on
# neuroniop stdin loses its first 228 bytes), keeps the Julia depot inside ROOT,
# pins one worker per physical core and runs the battery or the validation.
# Environment: JULIA (default ~/opt/julia-1.12.1/bin/julia), CPUS (default: the
# first logical CPU of every physical core), HEAP_GB (4), RSS_GB (16).
#
# Control files (step 1.6 of FEAT-001):
#   ROOT/pid   pid of this script; `kill $(cat ROOT/pid)` stops the run: the
#              script stops every process it started (Julia master, workers)
#              and exits;
#   ROOT/done  written at the end, also on failure or when stopped: the exit
#              code (0 = the run finished; the verdict is in the report);
#   ROOT/results/<FAMILY>/progress.txt (validation: ROOT/results/validation/
#              progress.txt) is rewritten by the battery every 30 s.
set -euo pipefail
REV="$1"; WHAT="$2"; ROOT="$3"; shift 3
mkdir -p "$ROOT"
# one run per ROOT: refuse to start while the run recorded in ROOT/pid is alive
# (a relaunched ssh command would otherwise start a second run on the same files)
if [ -f "$ROOT/pid" ]; then
    old=$(cat "$ROOT/pid")
    if kill -0 "$old" 2>/dev/null && tr '\0' ' ' < "/proc/$old/cmdline" 2>/dev/null | grep -qF "run_remote.sh"; then
        echo "run_remote.sh: a run is active in $ROOT (pid $old); stop it with kill $old or wait for $ROOT/done" >&2
        exit 1
    fi
fi
rm -f "$ROOT/done"
echo $$ > "$ROOT/pid"

CHILD=""
# every descendant of a pid (workers of the Julia master; with validate.jl, the
# run.jl processes and their workers)
descendants() {
    local c
    for c in $(ps -o pid= --ppid "$1" 2>/dev/null); do
        echo "$c"
        descendants "$c"
    done
}
# TERM to the running step and all its descendants, KILL to those alive after 30 s
stop_children() {
    local pids alive p _
    [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null || return 0
    pids="$CHILD $(descendants "$CHILD")"
    kill -TERM $pids 2>/dev/null || true
    for _ in $(seq 30); do
        alive=""
        for p in $pids; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
        [ -z "$alive" ] && return 0
        sleep 1
    done
    kill -KILL $alive 2>/dev/null || true
}
finish() {
    local rc=$?
    trap '' TERM INT HUP
    stop_children
    echo "end: $(date -Is)  exit: $rc" >> "$ROOT/provenance.txt" 2>/dev/null || true
    echo "$rc" > "$ROOT/done"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
# long steps run in the background and are waited for, so that a TERM sent to
# this script is handled at once (bash defers traps while a foreground child runs)
step() {
    "$@" &
    CHILD=$!
    wait "$CHILD"
}

JULIA="${JULIA:-$HOME/opt/julia-1.12.1/bin/julia}"
REPO_URL="https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl.git"
export JULIA_DEPOT_PATH="$ROOT/depot:$(dirname "$(dirname "$JULIA")")/share/julia"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -d "$ROOT/pkg/.git" ]; then
    step git clone -q "$REPO_URL" "$ROOT/pkg"
fi
step git -C "$ROOT/pkg" fetch -q origin "$REV" 2>/dev/null || step git -C "$ROOT/pkg" fetch -q origin
step git -C "$ROOT/pkg" checkout -q --detach "$REV" 2>/dev/null || step git -C "$ROOT/pkg" checkout -q --detach "origin/$REV"
B="$ROOT/pkg/dev/hessian-battery"
if [ -z "${CPUS:-}" ]; then
    # one logical CPU per physical core (first sibling of each core)
    CPUS=$(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | awk -F, '!seen[$2","$3]++ {print $1}' | paste -sd, -)
fi
NW=$(echo "$CPUS" | tr ',' '\n' | wc -l)
{
    echo "commit: $(git -C "$ROOT/pkg" rev-parse HEAD)"
    echo "host: $(hostname)  julia: $("$JULIA" --version)  cpus: $CPUS ($NW workers)"
    echo "start: $(date -Is)  load: $(cut -d' ' -f1-3 /proc/loadavg)  pid: $$"
    who | awk '{print "session:", $1, $2, $3, $4}'
} | tee "$ROOT/provenance.txt"
step "$JULIA" --project="$B" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
if [ "$WHAT" = validate ]; then
    step "$JULIA" --project="$B" "$B/validate.jl" --workers "$NW" --pin "$CPUS" --out "$ROOT/results/validation" "$@"
else
    step "$JULIA" --project="$B" "$B/run.jl" "$WHAT" --workers "$NW" --pin "$CPUS" \
        --heap "${HEAP_GB:-4}" --rss-limit "${RSS_GB:-16}" --out "$ROOT/results/$WHAT" "$@"
fi
