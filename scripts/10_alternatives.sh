#!/usr/bin/env bash
# Alternatives and robustness (sec:exp-alt and its appendices).
#  * tab:posthoc: label-free / oracle decision rules on each probe's scores (analysis/posthoc_thresholds.py), seeds 1-3.
#  * tab:metrics: balanced accuracy, F1, per-model AUC, count error (analysis/extra_metrics.py), seeds 1-3.
#  * tab:transductive: self-training on the audited leaves pseudo-labelled by per-model 2-means (analysis/transductive_pseudo_labels.py).
#  * tab:twostage: a separate count estimator (analysis/two_stage_count.py).
#  * tab:aug: weight-space augmentation of the labelled leaves (analysis/weightspace_augmentation.py).
#  * tab:robust: what proxies need from the root and the data (DINO; wrong root, label noise, generated / corrupted images).
#  * tab:regen: independently regenerated main pools (DINO, SupViT).
#  * tab:probes: MVProbe and ProbeX on the same training sets.
#  * tab:shadow: proxies only (no labelled leaf labels).   * tab:walltime: end-to-end wall clock per model (idle GPU).
# Requires 01-04. Compute (approx.): ~5,000 proxies (~25 GPU-hours) for tab:robust and tab:regen, ~80 probe trainings.
source "$(dirname "$0")/common.sh"
A="$REPO_ROOT/analysis"
KM="--k-mix 10:90"
have() { local T=$1 s=$2 c out=""; shift 2; for c in "$@"; do [ -f "$RP_WORK/probes/state_${T}_${c}$(state_sfx $s).pt" ] && out="$out $c"; done; echo $out; }
declare -A ROWS=(
  [ResNet]="real realall+proxy101_ResNet_eqh realall+proxy80_ResNet_eqc realall+proxy800_ResNet_rcombo realall+proxy1600_ResNet_skB"
  [SupViT]="real realall+proxy840_SupViT_eqc realall+proxy2400_SupViT_qC2400"
  [MAE]="real realall+proxy468_MAE_eqh realall+proxy360_MAE_eqc realall+proxy1200_MAE_mcombo realall+proxy4000_MAE_skC"
  [DINO]="real realall+proxy140_DINO_eqc realall+proxy2000_DINO_dcombo realall+proxy4800_DINO_skC")

# ---------------- tab:posthoc and tab:metrics ----------------
for T in SupViT DINO MAE ResNet; do for set in evalk mjk $([ $T = SupViT ] && echo extk); do for s in $SEEDS; do
  ok=$(have $T $s ${ROWS[$T]})
  PH_TREE=$T PH_SEED=$s PH_SET=$set "$PY" "$A/posthoc_thresholds.py" "$DEVICE" $ok > "$LOGDIR/posthoc_${T}_${set}_s$s.log" 2>&1
  PH_TREE=$T PH_SEED=$s PH_SET=$set "$PY" "$A/extra_metrics.py" "$DEVICE" $ok > "$LOGDIR/metrics_${T}_${set}_s$s.log" 2>&1
  grep -h RESULT "$LOGDIR/posthoc_${T}_${set}_s$s.log" "$LOGDIR/metrics_${T}_${set}_s$s.log" >> "$LOGDIR/results.log" || true
done; done; done

# ---------------- tab:transductive ----------------
for s in $SEEDS; do
  for T in SupViT DINO MAE ResNet; do SETS="mjk"; [ $T = SupViT ] && SETS="mjk extk"; for SET in $SETS; do
    c=realall+pseudo${SET}$s
    [ -d "$RP_WORK/banks/$T/$c" ] || "$PY" "$A/transductive_pseudo_labels.py" "$DEVICE" $T $s $SET >> "$LOGDIR/build.log" 2>&1
    train $T $c $s
    PH_TAG=_pseudo PH_TREE=$T PH_SEED=$s PH_SET=$SET "$PY" "$A/extra_metrics.py" "$DEVICE" $c > "$LOGDIR/pseudo_${T}_${SET}_s$s.log" 2>&1
    grep RESULT "$LOGDIR/pseudo_${T}_${SET}_s$s.log" >> "$LOGDIR/results.log" || true
  done; done
done

# ---------------- tab:twostage ----------------
for T in SupViT DINO MAE ResNet; do "$PY" "$A/two_stage_count.py" "$DEVICE" $T > "$LOGDIR/twostage_$T.log" 2>&1; done

# ---------------- tab:aug: weight-space augmentation (1,600 augmented leaves from the labelled leaves, no re-calibration) ----------------
for T in SupViT DINO; do
  P=""
  for K in noise drop scale union mixup; do
    compgen -G "$RP_WORK/displacements/${T}_aug${K}*.pt" > /dev/null || "$PY" "$A/weightspace_augmentation.py" $T $K 1600 >> "$LOGDIR/aug.log" 2>&1
    CAL=none build $T realall+proxy1600_${T}_aug${K}_calnone 1600 all ${T}_aug$K 200
    train $T realall+proxy1600_${T}_aug${K}_calnone 1; P="$P realall+proxy1600_${T}_aug${K}_calnone"
  done
  for set in evalk evfrA $([ $T = SupViT ] && echo "mjk extk evfrC evfrE" || echo "evfrC evfrE"); do evalset $T $set 1 $P; done
done

# ---------------- tab:robust (DINO; 400 mixed-k proxies of 150 steps, same label sets and seeds in every row) ----------------
SYN="$RP_DATA/synth_sdturbo_500.pt"
[ -f "$SYN" ] || "$PY" "$A/generate_class_name_images.py" "$DEVICE" 500 "$SYN"    # SD-Turbo images from class names only
gen DINO DINO_stSkmix 0 400 20 --steps 150 $KM --start SupViT
gen DINO DINO_stMkmix 0 400 20 --steps 150 $KM --start MAE
gen DINO DINO_corkmix 0 400 20 --steps 150 $KM --corrupt gray,noise,blur
gen DINO DINO_lnkmix 0 400 20 --steps 150 $KM --label-noise 0.3
gen DINO DINO_synkmix 0 400 20 --steps 150 $KM --image-file "$SYN"
R=""
for pre in DINO_pkmixL DINO_stSkmix DINO_stMkmix DINO_corkmix DINO_lnkmix DINO_synkmix; do
  STEPTAG=1 build DINO realall+proxy400_${pre}_s150 400 all $pre 150; R="$R realall+proxy400_${pre}_s150"
done
for s in $SEEDS; do for c in $R; do train DINO $c $s; done; for set in evalk mjk evfrA; do evalset DINO $set $s $R; done; done

# ---------------- tab:regen: main pools rebuilt with new label sets and training seeds ----------------
for r in 1 2; do
  gen DINO DINO_r${r}m50 0 1600 50 --steps 100 --k-list 50 --list-seed 91${r}1 --seed-base 9${r}1000
  gen DINO DINO_r${r}km 0 400 20 --steps 300 $KM --list-seed 91${r}2 --seed-base 9${r}2000
  gen SupViT SupViT_r${r}m50 0 1600 50 --steps 200 --k-list 50 --list-seed 91${r}3 --seed-base 9${r}3000
  gen SupViT SupViT_r${r}km 0 400 20 --steps 400 $KM --list-seed 91${r}4 --seed-base 9${r}4000
  gen SupViT SupViT_r${r}fr 0 400 20 --steps 200 $KM --frac-mix 0.02:1 --list-seed 91${r}4 --seed-base 9${r}4000
  combine DINO_rep$r DINO_r${r}m50:100:1600 DINO_r${r}km:300:400
  combine SupViT_rep$r SupViT_r${r}m50:200:1600 SupViT_r${r}km:400:400 SupViT_r${r}fr:200:400
  build DINO realall+proxy2000_DINO_rep$r 2000 all DINO_rep$r 200
  build SupViT realall+proxy2400_SupViT_rep$r 2400 all SupViT_rep$r 200
  for s in $SEEDS; do
    train DINO realall+proxy2000_DINO_rep$r $s; train SupViT realall+proxy2400_SupViT_rep$r $s
    for set in evalk mjk evfrA; do evalset DINO $set $s realall+proxy2000_DINO_rep$r; evalset SupViT $set $s realall+proxy2400_SupViT_rep$r; done
  done
done
# (the paper reports replicate 1; replicate 2 was not completed)

# ---------------- tab:probes: other probe families on the same training sets (seed 1) ----------------
declare -A PF=([SupViT]="real realall+proxy1600_SupViT_qA1600 realall+proxy400_SupViT_plainkmixL_s400 realall+proxy2400_SupViT_qC2400"
               [DINO]="real realall+proxy1600 realall+proxy400_DINO_pkmixL_s300 realall+proxy2000_DINO_dcombo")
for M in probex mvprobe; do for T in SupViT DINO; do
  for c in ${PF[$T]}; do train $T $c 1 $M; done
  for set in evalk evfrA evfrC $([ $T = SupViT ] && echo evfrE); do METHOD=$M evalset $T $set 1 ${PF[$T]}; done
done; done

# ---------------- tab:shadow: proxies only (labelled leaves contribute only their label-free mean) ----------------
build MAE proxyonly400_MAE_lpftnew 400 proxyonly MAE_lpftnew 100
build DINO proxyonly600 600 proxyonly
train MAE proxyonly400_MAE_lpftnew 1; train DINO proxyonly600 1

# ---------------- tab:walltime: end-to-end wall clock on an otherwise idle GPU ----------------
bench() { local name=$1 n=$2; shift 2; local t0 t1; t0=$(date +%s.%N); "$PY" -m rootproxies.train_models "$@" --new 0:$n --seed-base 990000 --device "$DEVICE" --tag bench_$name >> "$LOGDIR/bench.log" 2>&1
  t1=$(date +%s.%N); echo "BENCH $name n=$n wall=$(echo "$t1 - $t0" | bc) per_model=$(echo "($t1 - $t0) / $n" | bc -l)" | tee -a "$LOGDIR/bench_results.log"; }
if [ "${RUN_BENCH:-0}" = 1 ]; then
  bench DINO_m50 10 --tree DINO --steps 100;                 bench DINO_km 10 --tree DINO --steps 300 $KM
  bench DINO_full 1 --tree DINO --steps 1998 --cosine
  bench SupViT_m50 10 --tree SupViT --steps 200;             bench SupViT_km 10 --tree SupViT --steps 400 $KM
  bench SupViT_fr 10 --tree SupViT --steps 200 $KM --frac-mix 0.02:1; bench SupViT_full 2 --tree SupViT --steps 666 --cosine
  bench MAE_m50 10 --tree MAE --steps 100 --head-steps 200;  bench MAE_kml 10 --tree MAE --steps 400 --head-steps 200 $KM
  bench MAE_km 10 --tree MAE --steps 300 $KM;                bench MAE_full 2 --tree MAE --steps 666 --cosine
  bench ResNet_m50 10 --tree ResNet --steps 117 --head-steps 200; bench ResNet_km 10 --tree ResNet --steps 350 --head-steps 200 $KM
  bench ResNet_full 1 --tree ResNet --steps 2331 --cosine
  rm -f "$RP_WORK/displacements/bench_"*.pt
fi
log "alternatives done"
