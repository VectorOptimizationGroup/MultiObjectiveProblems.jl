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
set -euo pipefail
REV="$1"; WHAT="$2"; ROOT="$3"; shift 3
JULIA="${JULIA:-$HOME/opt/julia-1.12.1/bin/julia}"
REPO_URL="https://github.com/VectorOptimizationGroup/MultiObjectiveProblems.jl.git"
mkdir -p "$ROOT"
export JULIA_DEPOT_PATH="$ROOT/depot:$(dirname "$(dirname "$JULIA")")/share/julia"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -d "$ROOT/pkg/.git" ]; then
    git clone -q "$REPO_URL" "$ROOT/pkg"
fi
git -C "$ROOT/pkg" fetch -q origin "$REV" 2>/dev/null || git -C "$ROOT/pkg" fetch -q origin
git -C "$ROOT/pkg" checkout -q --detach "$REV" 2>/dev/null || git -C "$ROOT/pkg" checkout -q --detach "origin/$REV"
B="$ROOT/pkg/dev/hessian-battery"
if [ -z "${CPUS:-}" ]; then
    # one logical CPU per physical core (first sibling of each core)
    CPUS=$(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | awk -F, '!seen[$2","$3]++ {print $1}' | paste -sd, -)
fi
NW=$(echo "$CPUS" | tr ',' '\n' | wc -l)
{
    echo "commit: $(git -C "$ROOT/pkg" rev-parse HEAD)"
    echo "host: $(hostname)  julia: $("$JULIA" --version)  cpus: $CPUS ($NW workers)"
    echo "start: $(date -Is)  load: $(cut -d' ' -f1-3 /proc/loadavg)"
    who | awk '{print "session:", $1, $2, $3, $4}'
} | tee "$ROOT/provenance.txt"
"$JULIA" --project="$B" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
if [ "$WHAT" = validate ]; then
    "$JULIA" --project="$B" "$B/validate.jl" --workers "$NW" --pin "$CPUS" --out "$ROOT/results/validation" "$@"
else
    "$JULIA" --project="$B" "$B/run.jl" "$WHAT" --workers "$NW" --pin "$CPUS" \
        --heap "${HEAP_GB:-4}" --rss-limit "${RSS_GB:-16}" --out "$ROOT/results/$WHAT" "$@"
fi
echo "end: $(date -Is)" | tee -a "$ROOT/provenance.txt"
