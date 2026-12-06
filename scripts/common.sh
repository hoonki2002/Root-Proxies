#!/usr/bin/env bash
# Shared settings and helpers for the experiment scripts. Source it from the other scripts:  source "$(dirname "$0")/common.sh"
#
# Environment (defaults in brackets):
#   RP_WORK         work root for displacements, banks, probe states and logs   [./work]
#   RP_DATA         data root; must contain cifar100/ (HF datasets `save_to_disk` of CIFAR-100)   [./data]
#   RDSPROBE_DIR    checkout of the official R-DSProbe code with patches/rdsprobe_modelj_data.patch applied;
#                   Model-J layer data in $RDSPROBE_DIR/data, roots in $RDSPROBE_DIR/references   (required)
#   MJ_DATA_RESNET  Model-J ResNet layer-98 data root   [$RDSPROBE_DIR/data]
#   PY              python interpreter   [python]
#   DEVICE          torch device for every job   [cuda:0]
#   SEEDS           probe seeds for the multi-seed rows   [1 2 3]
#
# All loops below are sequential. Generation chunks (`gen`) are independent of each other, and so are probe trainings, so they can be
# distributed over several GPUs by running copies of a script with different DEVICE values on disjoint chunk ranges; every helper
# skips work whose output already exists.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export RP_WORK="${RP_WORK:-$PWD/work}"
export RP_DATA="${RP_DATA:-$PWD/data}"
: "${RDSPROBE_DIR:?set RDSPROBE_DIR to the (patched) official R-DSProbe checkout}"
export RDSPROBE_DIR
export MJ_DATA_RESNET="${MJ_DATA_RESNET:-$RDSPROBE_DIR/data}"
PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:0}"
SEEDS="${SEEDS:-1 2 3}"
LOGDIR="$RP_WORK/logs"
mkdir -p "$RP_WORK/displacements" "$RP_WORK/banks" "$RP_WORK/probes" "$LOGDIR"

f4() { printf %04d "$1"; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGDIR/status.log"; }

# gen TREE PREFIX LO HI CHUNK [train_models args...]
#   Train models at list positions LO..HI-1 in chunks of CHUNK; chunk files are $RP_WORK/displacements/PREFIX{a:04d}-{b-1:04d}.pt.
gen() {
  local tree=$1 pre=$2 lo=$3 hi=$4 chunk=$5 a b t; shift 5
  for ((a = lo; a < hi; a += chunk)); do
    b=$((a + chunk < hi ? a + chunk : hi)); t="${pre}$(f4 "$a")-$(f4 $((b - 1)))"
    [ -f "$RP_WORK/displacements/$t.pt" ] && continue
    "$PY" -m rootproxies.train_models --tree "$tree" "$@" --new "$a:$b" --device "$DEVICE" --tag "$t" >> "$LOGDIR/gen_${pre}.log" 2>&1
    log "generated $t"
  done
}

# gen_real TREE PREFIX LO HI CHUNK [args...]: as gen, but on the label sets of real Model-J training leaves (--real, seed-0 order).
gen_real() {
  local tree=$1 pre=$2 lo=$3 hi=$4 chunk=$5 a b t; shift 5
  for ((a = lo; a < hi; a += chunk)); do
    b=$((a + chunk < hi ? a + chunk : hi)); t="${pre}$(f4 "$a")-$(f4 $((b - 1)))"
    [ -f "$RP_WORK/displacements/$t.pt" ] && continue
    "$PY" -m rootproxies.train_models --tree "$tree" "$@" --real "$a:$b" --device "$DEVICE" --tag "$t" >> "$LOGDIR/gen_${pre}.log" 2>&1
    log "generated $t"
  done
}

# combine OUT PREFIX:STEP:N [...]: concatenate pools (displacement of each PREFIX at STEP, first N positions), re-keyed to step 200.
combine() {
  local out=$1; shift
  compgen -G "$RP_WORK/displacements/${out}0000-*.pt" > /dev/null && return 0
  "$PY" -m rootproxies.combine_pools "$out" "$@" >> "$LOGDIR/build.log" 2>&1
  log "combined $out"
}

# build TREE NAME BUILD_ARGS...: build the probe training set NAME (skipped if it exists). Pass CAL / STEPTAG / SHUF / RSEED through the
# environment of the call, e.g.  STEPTAG=1 build SupViT realall+proxy400_SupViT_plainkmixL_s400 400 all SupViT_plainkmixL 400
build() {
  local tree=$1 name=$2; shift 2
  [ -d "$RP_WORK/banks/$tree/$name" ] && return 0
  "$PY" -m rootproxies.build_training_set "$DEVICE" "$tree" "$@" >> "$LOGDIR/build.log" 2>&1
  [ -d "$RP_WORK/banks/$tree/$name" ] || { echo "build_training_set did not create $tree/$name (check the arguments)" >&2; return 1; }
  log "built $tree/$name"
}

# state_sfx SEED [METHOD]: suffix of the saved probe state, as in rootproxies.probe
state_sfx() { local s=$1 m=${2:-r_dsprobe} x=""; [ "$m" != r_dsprobe ] && x="_$m"; [ "$s" != 1 ] && x="${x}_seed$s"; echo "$x"; }

# train TREE COND SEED [METHOD]: train a probe on bank COND ('real' = the Model-J training split) with the official recipe.
train() {
  local tree=$1 cond=$2 seed=$3 method=${4:-r_dsprobe}
  [ -f "$RP_WORK/probes/state_${tree}_${cond}$(state_sfx "$seed" "$method").pt" ] && return 0
  PROBE_MODE=train PROBE_TREE=$tree PROBE_SEED=$seed PROBE_METHOD=$method \
    "$PY" -m rootproxies.probe "$DEVICE" "$cond" > "$LOGDIR/train_${tree}_${cond}_${method}_s${seed}.log" 2>&1
  log "trained $tree $cond $method s$seed: $(grep SAVED "$LOGDIR/train_${tree}_${cond}_${method}_s${seed}.log" | awk '{print $NF}')"
}

# evalset TREE SET SEED COND [COND ...]: evaluate saved probes on the evaluation leaves TREE_SET*; RESULT lines go to results.log.
# Set METHOD=mvprobe / probex in the environment for other probe families.
evalset() {
  local tree=$1 set=$2 seed=$3 lf; shift 3
  lf="$LOGDIR/eval_${tree}_${set}_s${seed}_${METHOD:-r_dsprobe}.log"
  PROBE_MODE=eval PROBE_TREE=$tree PROBE_SEED=$seed PROBE_METHOD=${METHOD:-r_dsprobe} PROBE_EVALGLOB="${tree}_${set}[0-9A-Z]*.pt" \
    "$PY" -m rootproxies.probe "$DEVICE" "$@" > "$lf" 2>&1
  grep RESULT "$lf" | sed "s/^/EVAL $tree $set s$seed ${METHOD:-r_dsprobe} /" >> "$LOGDIR/results.log" || true
}
