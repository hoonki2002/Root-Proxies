#!/usr/bin/env bash
# Coverage and the shortcut it creates.
#  * tab:coverage, fig:coverage, tab:seeds: SupViT pools matched / mixed-k / matched+mixed-k / main / count control, seeds 1-3,
#    on Model-J test, k-shift, k-shift-MJ, k-extreme and frac 2-100%.
#  * tab:imb: class imbalance (an axis no main pool varies), incl. the main pool + 400 imbalance-varied proxies (qE2800).
#  * tab:frac_trees: data-fraction shift on DINO and MAE.
#  * tab:sc: superclass label sets.   * tab:joint: several axes shifting at once (analysis/extra_metrics.py).
# Requires 01_eval_sets.sh, 02_main_pools.sh (and 03_equal_compute.sh for the same-compute rows of tab:joint).
# Compute (approx.): proxies ~6 GPU-hours, probes ~25 trainings of 10-25 min, evaluation minutes.
source "$(dirname "$0")/common.sh"
KM="--k-mix 10:90"

# ---------------- SupViT pools ----------------
# mixed-k plain 200 steps (same label sets and seeds as SupViT_plainkmixL); positions 0-399 saved at 50/100/200 (fig:length)
gen SupViT SupViT_plainkmix 0 400 20 --steps 200 --save-steps 50,100,200 $KM
gen SupViT SupViT_pimmix 0 400 20 --steps 200 $KM --imb-mix 1:100
combine SupViT_qA1600 SupViT_plain50:200:1600
combine SupViT_qB2000 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400
combine SupViT_qD2400 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_plainkmix:200:400   # count control
combine SupViT_qE2800 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_pfrmix:200:400 SupViT_pimmix:200:400
build SupViT realall+proxy1600_SupViT_qA1600 1600 all SupViT_qA1600 200
build SupViT realall+proxy2000_SupViT_qB2000 2000 all SupViT_qB2000 200
build SupViT realall+proxy2400_SupViT_qD2400 2400 all SupViT_qD2400 200
build SupViT realall+proxy2800_SupViT_qE2800 2800 all SupViT_qE2800 200
build SupViT realall+proxy400_SupViT_pfrmix 400 all SupViT_pfrmix 200
STEPTAG=1 build SupViT realall+proxy400_SupViT_plainkmixL_s400 400 all SupViT_plainkmixL 400

COV="real realall+proxy1600_SupViT_qA1600 realall+proxy400_SupViT_plainkmixL_s400 realall+proxy2000_SupViT_qB2000 realall+proxy2400_SupViT_qC2400 realall+proxy2400_SupViT_qD2400"
for s in $SEEDS; do for c in $COV; do train SupViT $c $s; done; done
train SupViT realall+proxy2800_SupViT_qE2800 1; train SupViT realall+proxy400_SupViT_pfrmix 1
for s in $SEEDS; do for set in evalk mjk extk evfrA evfrB evfrC evfrD evfrE; do evalset SupViT $set $s $COV; done; done
for set in evalk mjk extk evfrA evfrB evfrC evfrE evimbA evimbB; do evalset SupViT $set 1 realall+proxy2800_SupViT_qE2800 realall+proxy400_SupViT_pfrmix; done
for set in evimbA evimbB; do evalset SupViT $set 1 $COV; done

# ---------------- tab:frac_trees: DINO and MAE ----------------
gen DINO DINO_pfrmix 0 400 20 --steps 300 $KM --frac-mix 0.02:1
gen DINO DINO_pfrlow 0 400 20 --steps 300 $KM --frac-mix 0.02:0.1 --seed-base 730000
gen DINO DINO_new 1600 2000 100 --steps 100                       # 400 more matched proxies for the count control
combine DINO_fcombo DINO_new:100:1600 DINO_pkmixL:300:400 DINO_pfrmix:300:400
combine DINO_gcombo DINO_new:100:1600 DINO_pkmixL:300:400 DINO_pfrmix:300:400 DINO_pfrlow:300:400
combine DINO_hctl DINO_new:100:2000 DINO_pkmixL:300:400 DINO_pfrmix:300:400
build DINO realall+proxy1600 1600 all                              # matched 1600 (default prefix DINO_new, step 100)
STEPTAG=1 build DINO realall+proxy400_DINO_pkmixL_s300 400 all DINO_pkmixL 300
build DINO realall+proxy400_DINO_pfrmix 400 all DINO_pfrmix 300
build DINO realall+proxy2400_DINO_fcombo 2400 all DINO_fcombo 200
build DINO realall+proxy2800_DINO_gcombo 2800 all DINO_gcombo 200
build DINO realall+proxy2800_DINO_hctl 2800 all DINO_hctl 200
DF="real realall+proxy1600 realall+proxy400_DINO_pkmixL_s300 realall+proxy400_DINO_pfrmix realall+proxy2000_DINO_dcombo realall+proxy2400_DINO_fcombo realall+proxy2800_DINO_gcombo realall+proxy2800_DINO_hctl realall+proxy4800_DINO_skC"
for c in $DF; do train DINO $c 1; done
for set in evfrA evfrB evfrC evfrE evalk evimbB; do evalset DINO $set 1 $DF; done

gen MAE MAE_pfrmix 0 400 20 --steps 300 $KM --frac-mix 0.02:1
combine MAE_pcombo MAE_lpftnew:100:800 MAE_plkmix:300:400
combine MAE_frcombo MAE_lpftnew:100:800 MAE_plkmix:300:400 MAE_pfrmix:300:400
build MAE realall+proxy800_MAE_lpftnew 800 all MAE_lpftnew 100
STEPTAG=1 build MAE realall+proxy400_MAE_plkmix_s300 400 all MAE_plkmix 300
STEPTAG=1 build MAE realall+proxy400_MAE_lfkmix_s400 400 all MAE_lfkmix 400
build MAE realall+proxy400_MAE_pfrmix 400 all MAE_pfrmix 300
build MAE realall+proxy1200_MAE_pcombo 1200 all MAE_pcombo 200
build MAE realall+proxy1600_MAE_frcombo 1600 all MAE_frcombo 200
MF="real realall+proxy800_MAE_lpftnew realall+proxy400_MAE_plkmix_s300 realall+proxy400_MAE_lfkmix_s400 realall+proxy400_MAE_pfrmix realall+proxy1200_MAE_pcombo realall+proxy1600_MAE_frcombo realall+proxy1200_MAE_mcombo realall+proxy4000_MAE_skC"
for c in $MF; do train MAE $c 1; done
for set in evfrA evfrC evfrE evalk; do evalset MAE $set 1 $MF; done
# frac 2% for the tab:main rows of the other trees (seeds 1-3; tab:regen "original" column)
for s in $SEEDS; do evalset DINO evfrA $s real realall+proxy2000_DINO_dcombo; done

# ---------------- tab:sc: superclass label sets ----------------
SC_S="real realall+proxy1600_SupViT_qA1600 realall+proxy2000_SupViT_qB2000 realall+proxy2400_SupViT_qC2400"
SC_D="real realall+proxy1600 realall+proxy400_DINO_pkmixL_s300 realall+proxy2000_DINO_dcombo realall+proxy4800_DINO_skC"
for s in $SEEDS; do for c in $SC_D; do train DINO $c $s; done; done
for s in $SEEDS; do
  for set in evsc evalk; do
    evalset SupViT $set $s $SC_S
    evalset DINO $set $s $SC_D
  done
done
# mixed-k row on SupViT (seed 1): 400 LP-FT mixed-k proxies, generated by 05_budget_length_ablations.sh
if compgen -G "$RP_WORK/displacements/SupViT_lpft15kmix0*.pt" > /dev/null; then
  build SupViT realall+proxy400_SupViT_lpft15kmix 400 all SupViT_lpft15kmix 100
  train SupViT realall+proxy400_SupViT_lpft15kmix 1
  for set in evsc evalk; do evalset SupViT $set 1 realall+proxy400_SupViT_lpft15kmix; done
else
  echo "SupViT_lpft15kmix not found: run 05_budget_length_ablations.sh for the mixed-k row of tab:sc" >&2
fi

# ---------------- tab:joint: joint shift, default rule / 2-means / oracle-k / AUC ----------------
declare -A J=([SupViT]="real realall+proxy840_SupViT_eqc realall+proxy2400_SupViT_qC2400 realall+proxy1600_SupViT_qA1600 realall+proxy400_SupViT_plainkmixL_s400 realall+proxy2000_SupViT_qB2000 realall+proxy2400_SupViT_qD2400 realall+proxy2800_SupViT_qE2800"
              [DINO]="real realall+proxy140_DINO_eqc realall+proxy2000_DINO_dcombo realall+proxy4800_DINO_skC"
              [MAE]="real realall+proxy468_MAE_eqh realall+proxy1200_MAE_mcombo realall+proxy4000_MAE_skC")
for T in SupViT DINO MAE; do for s in $SEEDS; do
  ok=""; for c in ${J[$T]}; do [ -f "$RP_WORK/probes/state_${T}_${c}$(state_sfx $s).pt" ] && ok="$ok $c"; done
  PH_TREE=$T PH_SEED=$s PH_SET=jointA "$PY" "$REPO_ROOT/analysis/extra_metrics.py" "$DEVICE" $ok > "$LOGDIR/metrics_${T}_jointA_s$s.log" 2>&1
  grep RESULT "$LOGDIR/metrics_${T}_jointA_s$s.log" >> "$LOGDIR/results.log" || true
done; done
log "coverage and shortcut done"
