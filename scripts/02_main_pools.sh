#!/usr/bin/env bash
# Main proxy pools and larger pools (tab:main rows 1, 3, 4; tab:recipes; tab:pools; tab:seeds text; tab:trees; tab:scaling combos),
# probes on probe seeds 1-3, evaluated on Model-J test (printed when a probe is trained), k-shift and k-shift-MJ.
# Requires the evaluation leaves of 01_eval_sets.sh.
# Compute (measured, idle A100, tab:walltime): main pools 8.4 / 13.5 / 7.7 / 7.2 GPU-hours (ResNet / SupViT / MAE / DINO);
# larger pools add about 2.5x the mixed-k cost. One R-DSProbe training: 5-25 min.
source "$(dirname "$0")/common.sh"
KM="--k-mix 10:90"

# ---------------- proxy pools (configs/proxy_pools.json) ----------------
# SupViT: matched plain 200, mixed-k plain 400, mixed-fraction plain 200 (same label sets and seeds as the mixed-k pool)
gen SupViT SupViT_plain50 0 1600 20 --steps 200 --save-steps 100,200
gen SupViT SupViT_plainkmixL 0 400 20 --steps 400 --save-steps 200,300,400 $KM
gen SupViT SupViT_pfrmix 0 400 20 --steps 200 $KM --frac-mix 0.02:1
# DINO: matched plain 100, mixed-k plain 300 (3,200 for the larger pool)
gen DINO DINO_new 0 1600 100 --steps 100
gen DINO DINO_pkmixL 0 3200 20 --steps 300 --save-steps 150,300 $KM
# MAE: matched LP-FT + 100; mixed-k LP-FT + 400 (main) and plain 300 (larger)
gen MAE MAE_lpftnew 0 800 100 --steps 100 --head-steps 200
gen MAE MAE_lfkmix 0 400 20 --steps 400 --head-steps 200 --save-steps 200,400 $KM
gen MAE MAE_plkmix 0 3200 20 --steps 300 --save-steps 150,300 $KM
# ResNet: matched LP-FT + 117; mixed-k LP-FT + 350
gen ResNet ResNet_lpft5new 0 400 100 --steps 117 --head-steps 200
gen ResNet ResNet_lfkmix 0 1200 20 --steps 350 --head-steps 200 --save-steps 175,350 $KM

# ---------------- combined pools ----------------
combine SupViT_qC2400 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_pfrmix:200:400   # SupViT main
combine DINO_dcombo DINO_new:100:1600 DINO_pkmixL:300:400                                       # DINO main
combine DINO_skC DINO_new:100:1600 DINO_pkmixL:300:3200                                         # DINO larger
combine MAE_mcombo MAE_lpftnew:100:800 MAE_lfkmix:400:400                                       # MAE main
combine MAE_skC MAE_lpftnew:100:800 MAE_plkmix:300:3200                                         # MAE larger
combine ResNet_rcombo ResNet_lpft5new:117:400 ResNet_lfkmix:350:400                             # ResNet main
combine ResNet_skB ResNet_lpft5new:117:400 ResNet_lfkmix:350:1200                               # ResNet larger

# ---------------- training sets (labelled leaves + calibrated proxies, Eq. calib) ----------------
build SupViT realall+proxy2400_SupViT_qC2400 2400 all SupViT_qC2400 200
build DINO realall+proxy2000_DINO_dcombo 2000 all DINO_dcombo 200
build DINO realall+proxy4800_DINO_skC 4800 all DINO_skC 200
build MAE realall+proxy1200_MAE_mcombo 1200 all MAE_mcombo 200
build MAE realall+proxy4000_MAE_skC 4000 all MAE_skC 200
build ResNet realall+proxy800_ResNet_rcombo 800 all ResNet_rcombo 200
build ResNet realall+proxy1600_ResNet_skB 1600 all ResNet_skB 200

declare -A CONDS=(
  [ResNet]="real realall+proxy800_ResNet_rcombo realall+proxy1600_ResNet_skB"
  [SupViT]="real realall+proxy2400_SupViT_qC2400"
  [MAE]="real realall+proxy1200_MAE_mcombo realall+proxy4000_MAE_skC"
  [DINO]="real realall+proxy2000_DINO_dcombo realall+proxy4800_DINO_skC")

# ---------------- probes (R-DSProbe, official recipe, checkpoint selection on Model-J validation) ----------------
for T in ResNet SupViT MAE DINO; do
  for s in $SEEDS; do for c in ${CONDS[$T]}; do train $T $c $s; done; done
  for s in $SEEDS; do
    for set in evalk mjk $([ $T = SupViT ] && echo extk); do evalset $T $set $s ${CONDS[$T]}; done
  done
done
log "main pools done"
