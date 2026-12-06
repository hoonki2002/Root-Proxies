#!/usr/bin/env bash
# Equal-compute baselines.
#  * tab:main row 2 ("+ full-length leaves, same compute"), tab:metrics, tab:posthoc, tab:joint: the main pool's compute spent on
#    full-length fixed-recipe leaves with the same label design (tab:pools last column; app:recipes "Equal compute with head steps").
#  * tab:mjeqc and tab:e4: the same budget spent on full-length leaves with random Model-J-style recipes, and mixed-k proxies with
#    random recipes (covering the recipe axis).
#  * tab:budget_dino uses DINO_fullkmix (60 / 120 / 240 leaves), generated here.
# Requires 01_eval_sets.sh and 02_main_pools.sh.
# Compute (approx., A100): 480+400+120 SupViT leaves (~17 h), 160+315 MAE (~10 h), 80+240 DINO (~16 h), 25+80 ResNet (~9 h),
# random-recipe leaves ~10 h, probes ~1 h per (bank, seed).
source "$(dirname "$0")/common.sh"
KM="--k-mix 10:90"

# ---------------- full-length fixed-recipe leaves (cosine, the k-shift recipe of each tree) ----------------
gen SupViT SupViT_full50 0 480 10 --steps 666 --cosine
gen SupViT SupViT_fullkmix 0 400 10 --steps 666 --cosine $KM --list-seed 8900 --seed-base 890000
gen SupViT SupViT_fullfr 0 120 10 --steps 666 --cosine $KM --frac-mix 0.02:1
gen DINO DINO_full50 0 80 5 --steps 1998 --cosine
gen DINO DINO_fullkmix 0 240 5 --steps 1998 --cosine $KM --list-seed 8820 --seed-base 883000
gen MAE MAE_full50 0 160 10 --steps 666 --cosine
gen MAE MAE_fullkmix 0 315 5 --steps 666 --cosine $KM
gen ResNet ResNet_full50 0 25 5 --steps 2331 --cosine
gen ResNet ResNet_fullkmix 0 80 5 --steps 2331 --cosine $KM

# eqc: backbone-step budget of the main pool; eqh: also charging LP-FT head steps at 0.30 backbone steps (tab:main uses eqh on MAE/ResNet)
combine SupViT_eqc SupViT_full50:666:480 SupViT_fullkmix:666:240 SupViT_fullfr:666:120
combine DINO_eqc DINO_full50:1998:80 DINO_fullkmix:1998:60
combine MAE_eqc MAE_full50:666:120 MAE_fullkmix:666:240
combine MAE_eqh MAE_full50:666:156 MAE_fullkmix:666:312
combine ResNet_eqc ResNet_full50:2331:20 ResNet_fullkmix:2331:60
combine ResNet_eqh ResNet_full50:2331:25 ResNet_fullkmix:2331:76
build SupViT realall+proxy840_SupViT_eqc 840 all SupViT_eqc 200
build DINO realall+proxy140_DINO_eqc 140 all DINO_eqc 200
build MAE realall+proxy360_MAE_eqc 360 all MAE_eqc 200
build MAE realall+proxy468_MAE_eqh 468 all MAE_eqh 200
build ResNet realall+proxy80_ResNet_eqc 80 all ResNet_eqc 200
build ResNet realall+proxy101_ResNet_eqh 101 all ResNet_eqh 200

declare -A EQ=([SupViT]="realall+proxy840_SupViT_eqc" [DINO]="realall+proxy140_DINO_eqc"
               [MAE]="realall+proxy468_MAE_eqh realall+proxy360_MAE_eqc" [ResNet]="realall+proxy101_ResNet_eqh realall+proxy80_ResNet_eqc")
for T in SupViT DINO MAE ResNet; do
  for s in $SEEDS; do for c in ${EQ[$T]}; do train $T $c $s; done; done
  for s in $SEEDS; do for set in evalk mjk $([ $T = SupViT ] && echo extk); do evalset $T $set $s ${EQ[$T]}; done; done
done

# ---------------- tab:budget_dino: full-length mixed-k leaves vs mixed-k proxies at equal backbone steps (seed 1) ----------------
for n in 60 120 240; do build DINO realall+proxy${n}_DINO_fullkmix $n all DINO_fullkmix 1998; train DINO realall+proxy${n}_DINO_fullkmix 1; done
for n in 400 800 1600; do STEPTAG=1 build DINO realall+proxy${n}_DINO_pkmixL_s300 $n all DINO_pkmixL 300; train DINO realall+proxy${n}_DINO_pkmixL_s300 1; done
evalset DINO evalk 1 realall+proxy60_DINO_fullkmix realall+proxy120_DINO_fullkmix realall+proxy240_DINO_fullkmix \
  realall+proxy400_DINO_pkmixL_s300 realall+proxy800_DINO_pkmixL_s300 realall+proxy1600_DINO_pkmixL_s300

# ---------------- tab:mjeqc / tab:e4: covering the recipe axis at equal compute (DINO, MAE) ----------------
gen DINO DINO_mjfull50 0 95 5 --mj-random --seed-base 896000
gen DINO DINO_mjfullkm 0 70 5 --mj-random $KM --seed-base 896500
gen MAE MAE_mjfull50 0 50 5 --mj-random --seed-base 896200
gen MAE MAE_mjfullkm 0 95 5 --mj-random $KM --seed-base 896700
# leaves are taken in order until the backbone-step budget of the fixed-recipe eqc split is used up (DINO 80+60, MAE 120+240 leaf equivalents)
compgen -G "$RP_WORK/displacements/DINO_mjeqc0000-*.pt" > /dev/null || "$PY" "$REPO_ROOT/scripts/helpers/combine_budget.py" DINO_mjeqc DINO_mjfull50:159840 DINO_mjfullkm:119880 | tee -a "$LOGDIR/build.log"
compgen -G "$RP_WORK/displacements/MAE_mjeqc0000-*.pt" > /dev/null || "$PY" "$REPO_ROOT/scripts/helpers/combine_budget.py" MAE_mjeqc MAE_mjfull50:79920 MAE_mjfullkm:159840 | tee -a "$LOGDIR/build.log"
# mixed-k proxies with per-proxy random recipes (same label sets as the fixed-recipe pools)
gen DINO DINO_mjkmix 0 400 20 --steps 300 --save-steps 150,300 $KM --mj-short
gen MAE MAE_mjkmix 0 400 20 --steps 300 --save-steps 150,300 $KM --mj-short
for T in DINO MAE; do
  f=$(ls "$RP_WORK/displacements/${T}_mjeqc0000-"*.pt); n=$(( 10#$(basename "$f" .pt | sed 's/.*-//') + 1 ))   # DINO 156, MAE 131
  build $T realall+proxy${n}_${T}_mjeqc $n all ${T}_mjeqc 200
  STEPTAG=1 build $T realall+proxy400_${T}_mjkmix_s300 400 all ${T}_mjkmix 300
  K=$([ $T = DINO ] && echo realall+proxy400_DINO_pkmixL_s300 || echo realall+proxy400_MAE_plkmix_s300)
  [ $T = MAE ] && STEPTAG=1 build MAE realall+proxy400_MAE_plkmix_s300 400 all MAE_plkmix 300
  F=$([ $T = DINO ] && echo realall+proxy140_DINO_eqc || echo realall+proxy360_MAE_eqc)
  for s in $SEEDS; do train $T realall+proxy${n}_${T}_mjeqc $s; done
  train $T realall+proxy400_${T}_mjkmix_s300 1; train $T $K 1
  for s in $SEEDS; do for set in evalk mjk; do evalset $T $set $s realall+proxy${n}_${T}_mjeqc $F; done; done
  for set in evalk mjk; do evalset $T $set 1 realall+proxy400_${T}_mjkmix_s300 $K; done
  # tab:e4: per-leaf count gain and oracle-k on k-shift-MJ by learning-rate tercile (seed 1)
  L=$([ $T = DINO ] && echo realall+proxy4800_DINO_skC || echo realall+proxy4000_MAE_skC)
  "$PY" "$REPO_ROOT/analysis/lr_tercile.py" "$DEVICE" $T real $F realall+proxy${n}_${T}_mjeqc $K realall+proxy400_${T}_mjkmix_s300 $L > "$LOGDIR/lr_tercile_$T.log" 2>&1
done
log "equal compute done"
