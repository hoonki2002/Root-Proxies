#!/usr/bin/env bash
# Proxy length, budget, recipe selection and ablations (probe seed 1 unless noted).
#  * tab:budget (SupViT fixed compute), fig:length (proxy length, SupViT), tab:selection (recipe selection on Model-J validation),
#    app:recipes "choices that validation cannot make" (held-out validation proxies), tab:calib + DINO calibration (app:ablations),
#    class-count range and recipe imitation (app:ablations), tab:lr (proxy learning rate), tab:scaling (number of mixed-k proxies),
#    app:recipes "plain versus LP-FT" (MAE full-length LP-FT mixed-k leaves).
# Requires 01-03 (SupViT_fullkmix and DINO_fullkmix come from 03_equal_compute.sh).
# Compute (approx.): ~15 GPU-hours of proxies, ~60 probe trainings.
source "$(dirname "$0")/common.sh"
KM="--k-mix 10:90"
S1() { for c in "$@"; do train SupViT $c 1; done; for set in evalk mjk extk; do evalset SupViT $set 1 "$@"; done; }

# ---------------- SupViT proxy pools ----------------
gen SupViT SupViT_plainkmix 400 1600 20 --steps 200 --save-steps 100,200 $KM          # positions 400-1599 (0-399 in 04)
gen SupViT SupViT_lpftkmixS 0 400 20 --steps 100 --head-steps 200 --save-steps 25,50,100 $KM
gen SupViT SupViT_lfkmixL 0 400 20 --steps 400 --head-steps 200 --save-steps 200,400 $KM
gen SupViT SupViT_lf50 0 400 20 --steps 200 --head-steps 200 --save-steps 200
gen SupViT SupViT_lpft5new 0 400 100 --steps 33 --head-steps 200
gen SupViT SupViT_lpft15new 0 400 100 --steps 100 --head-steps 200
gen SupViT SupViT_lpft15kmix 0 800 50 --steps 100 --head-steps 200 $KM
gen SupViT SupViT_lpft15kwide 0 400 20 --steps 100 --head-steps 200 --k-mix 5:95
gen SupViT SupViT_lpft15mjkmix 0 400 20 --steps 100 --head-steps 200 --mj-short $KM
gen SupViT SupViT_lpft15mj50 0 400 20 --steps 100 --head-steps 200 --mj-short
gen SupViT SupViT_lrm03kmix 0 400 20 --steps 400 $KM --lr-mult 0.3
gen SupViT SupViT_lrm3kmix 0 400 20 --steps 400 $KM --lr-mult 3

# ---------------- tab:budget: fixed backbone-step budgets of mixed-k models ----------------
combine SupViT_bA SupViT_plainkmix:100:1600     # 1600 x 100
combine SupViT_bB SupViT_plainkmix:200:800      #  800 x 200
combine SupViT_bC SupViT_plainkmix:100:800      #  800 x 100
build SupViT realall+proxy1600_SupViT_bA 1600 all SupViT_bA 200
build SupViT realall+proxy800_SupViT_bB 800 all SupViT_bB 200
build SupViT realall+proxy800_SupViT_bC 800 all SupViT_bC 200
for n in 120 240 400; do build SupViT realall+proxy${n}_SupViT_fullkmix $n all SupViT_fullkmix 666; done
S1 realall+proxy120_SupViT_fullkmix realall+proxy240_SupViT_fullkmix realall+proxy1600_SupViT_bA realall+proxy800_SupViT_bB realall+proxy800_SupViT_bC

# ---------------- fig:length and tab:selection (SupViT) ----------------
for st in 50 100 200; do STEPTAG=1 build SupViT realall+proxy400_SupViT_plainkmix_s$st 400 all SupViT_plainkmix $st; done
STEPTAG=1 build SupViT realall+proxy400_SupViT_plainkmixL_s300 400 all SupViT_plainkmixL 300
for st in 25 50 100; do STEPTAG=1 build SupViT realall+proxy400_SupViT_lpftkmixS_s$st 400 all SupViT_lpftkmixS $st; done
for st in 200 400; do STEPTAG=1 build SupViT realall+proxy400_SupViT_lfkmixL_s$st 400 all SupViT_lfkmixL $st; done
combine SupViT_p50pkL SupViT_plain50:200:400 SupViT_plainkmixL:400:400
build SupViT realall+proxy800_SupViT_p50pkL 800 all SupViT_p50pkL 200
S1 realall+proxy400_SupViT_plainkmix_s50 realall+proxy400_SupViT_plainkmix_s100 realall+proxy400_SupViT_plainkmix_s200 \
   realall+proxy400_SupViT_plainkmixL_s300 realall+proxy400_SupViT_plainkmixL_s400 \
   realall+proxy400_SupViT_lpftkmixS_s25 realall+proxy400_SupViT_lpftkmixS_s50 realall+proxy400_SupViT_lpftkmixS_s100 \
   realall+proxy400_SupViT_lfkmixL_s200 realall+proxy400_SupViT_lfkmixL_s400 realall+proxy400_SupViT_fullkmix realall+proxy800_SupViT_p50pkL
# matched length and pool size
for st in 100 200; do STEPTAG=1 build SupViT realall+proxy400_SupViT_plain50_s$st 400 all SupViT_plain50 $st; done
STEPTAG=1 build SupViT realall+proxy800_SupViT_plain50_s200 800 all SupViT_plain50 200
STEPTAG=1 build SupViT realall+proxy400_SupViT_lf50_s200 400 all SupViT_lf50 200
build SupViT realall+proxy400_SupViT_lpft5new 400 all SupViT_lpft5new 33
build SupViT realall+proxy400_SupViT_lpft15new 400 all SupViT_lpft15new 100
S1 realall+proxy400_SupViT_plain50_s100 realall+proxy400_SupViT_plain50_s200 realall+proxy800_SupViT_plain50_s200 \
   realall+proxy400_SupViT_lf50_s200 realall+proxy400_SupViT_lpft5new realall+proxy400_SupViT_lpft15new
# mixed-k pool size (LP-FT, earlier recipe)
for n in 50 100 200 400 800; do build SupViT realall+proxy${n}_SupViT_lpft15kmix $n all SupViT_lpft15kmix 100; done
S1 realall+proxy50_SupViT_lpft15kmix realall+proxy100_SupViT_lpft15kmix realall+proxy200_SupViT_lpft15kmix realall+proxy400_SupViT_lpft15kmix realall+proxy800_SupViT_lpft15kmix
# other trees: mixed-k length and matched pool size (validation accuracy is printed by every probe training, see train_*.log)
STEPTAG=1 build DINO realall+proxy400_DINO_pkmixL_s150 400 all DINO_pkmixL 150
build DINO realall+proxy600 600 all
for st in 200 400; do STEPTAG=1 build MAE realall+proxy400_MAE_lfkmix_s$st 400 all MAE_lfkmix $st; done
STEPTAG=1 build MAE realall+proxy400_MAE_plkmix_s150 400 all MAE_plkmix 150
build MAE realall+proxy400_MAE_lpftnew 400 all MAE_lpftnew 100
for st in 175 350; do STEPTAG=1 build ResNet realall+proxy400_ResNet_lfkmix_s$st 400 all ResNet_lfkmix $st; done
for c in realall+proxy400_DINO_pkmixL_s150 realall+proxy400_DINO_pkmixL_s300 realall+proxy600 realall+proxy1600; do train DINO $c 1; done
for c in realall+proxy400_MAE_lfkmix_s200 realall+proxy400_MAE_lfkmix_s400 realall+proxy400_MAE_plkmix_s150 realall+proxy400_MAE_plkmix_s300 \
         realall+proxy400_MAE_lpftnew realall+proxy800_MAE_lpftnew; do train MAE $c 1; done
for c in realall+proxy400_ResNet_lfkmix_s175 realall+proxy400_ResNet_lfkmix_s350; do train ResNet $c 1; done
# held-out validation proxies with random Model-J-style recipes (k axis; k and data-fraction axes), calibrated with their own mean
gen SupViT SupViT_pvalk 0 100 20 --mj-short --steps 200 $KM --list-seed 8921 --seed-base 892100
gen SupViT SupViT_pvalf 0 100 20 --mj-short --steps 200 $KM --frac-mix 0.02:1 --list-seed 8922 --seed-base 892200
CAND="realall+proxy400_SupViT_plainkmix_s50 realall+proxy400_SupViT_plainkmix_s100 realall+proxy400_SupViT_plainkmix_s200 realall+proxy400_SupViT_plainkmixL_s300
 realall+proxy400_SupViT_plainkmixL_s400 realall+proxy400_SupViT_lpftkmixS_s25 realall+proxy400_SupViT_lpftkmixS_s50 realall+proxy400_SupViT_lpftkmixS_s100
 realall+proxy50_SupViT_lpft15kmix realall+proxy100_SupViT_lpft15kmix realall+proxy200_SupViT_lpft15kmix realall+proxy400_SupViT_lpft15kmix
 realall+proxy800_SupViT_lpft15kmix real realall+proxy1600_SupViT_qA1600 realall+proxy2000_SupViT_qB2000 realall+proxy2400_SupViT_qC2400 realall+proxy2400_SupViT_qD2400"
for S in pvalk pvalf; do
  CALSTEP=200 PH_TREE=SupViT PH_SEED=1 PH_SET=$S "$PY" "$REPO_ROOT/analysis/extra_metrics.py" "$DEVICE" $CAND > "$LOGDIR/metrics_SupViT_${S}.log" 2>&1
  grep RESULT "$LOGDIR/metrics_SupViT_${S}.log" >> "$LOGDIR/results.log" || true
done

# ---------------- calibration ablation (tab:calib; DINO in the text) ----------------
for cal in none mean scale; do
  CAL=$cal build SupViT realall+proxy400_SupViT_lpft15kmix_cal$cal 400 all SupViT_lpft15kmix 100
  CAL=$cal STEPTAG=1 build DINO realall+proxy400_DINO_pkmixL_s300_cal$cal 400 all DINO_pkmixL 300
done
S1 realall+proxy400_SupViT_lpft15kmix_calnone realall+proxy400_SupViT_lpft15kmix_calmean realall+proxy400_SupViT_lpft15kmix_calscale
D="realall+proxy400_DINO_pkmixL_s300 realall+proxy400_DINO_pkmixL_s300_calnone realall+proxy400_DINO_pkmixL_s300_calmean realall+proxy400_DINO_pkmixL_s300_calscale"
for c in $D; do train DINO $c 1; done
for set in evalk mjk; do evalset DINO $set 1 $D; done

# ---------------- class-count range and recipe imitation (app:ablations) ----------------
for p in lpft15kwide lpft15mjkmix lpft15mj50; do build SupViT realall+proxy400_SupViT_$p 400 all SupViT_$p 100; done
S1 realall+proxy400_SupViT_lpft15kwide realall+proxy400_SupViT_lpft15mjkmix realall+proxy400_SupViT_lpft15mj50

# ---------------- tab:lr: proxy learning rate; label-free check = the proxies' final training loss ----------------
"$PY" "$REPO_ROOT/scripts/helpers/proxy_final_loss.py" SupViT_lrm03kmix SupViT_plainkmixL SupViT_lrm3kmix | tee -a "$LOGDIR/status.log"
for v in lrm03 lrm3; do build SupViT realall+proxy400_SupViT_${v}kmix 400 all SupViT_${v}kmix 400; train SupViT realall+proxy400_SupViT_${v}kmix 1; done
for set in evalk mjk evfrA; do evalset SupViT $set 1 realall+proxy400_SupViT_lrm03kmix realall+proxy400_SupViT_lrm3kmix; done

# ---------------- tab:scaling and tab:trees: number of mixed-k proxies (seed 1; larger pools seeds 1-3 in 02) ----------------
combine DINO_skA DINO_new:100:1600 DINO_pkmixL:300:800
combine DINO_skB DINO_new:100:1600 DINO_pkmixL:300:1600
combine MAE_skA MAE_lpftnew:100:800 MAE_plkmix:300:800
combine MAE_skB MAE_lpftnew:100:800 MAE_plkmix:300:1600
combine ResNet_skA ResNet_lpft5new:117:400 ResNet_lfkmix:350:800
for n in 800 1600 3200; do STEPTAG=1 build DINO realall+proxy${n}_DINO_pkmixL_s300 $n all DINO_pkmixL 300; STEPTAG=1 build MAE realall+proxy${n}_MAE_plkmix_s300 $n all MAE_plkmix 300; done
for n in 800 1200; do STEPTAG=1 build ResNet realall+proxy${n}_ResNet_lfkmix_s350 $n all ResNet_lfkmix 350; done
build DINO realall+proxy2400_DINO_skA 2400 all DINO_skA 200
build DINO realall+proxy3200_DINO_skB 3200 all DINO_skB 200
build MAE realall+proxy1600_MAE_skA 1600 all MAE_skA 200
build MAE realall+proxy2400_MAE_skB 2400 all MAE_skB 200
build ResNet realall+proxy1200_ResNet_skA 1200 all ResNet_skA 200
build ResNet realall+proxy400_ResNet_lpft5new 400 all ResNet_lpft5new 117
SD="real realall+proxy1600 realall+proxy400_DINO_pkmixL_s300 realall+proxy800_DINO_pkmixL_s300 realall+proxy1600_DINO_pkmixL_s300 realall+proxy3200_DINO_pkmixL_s300 realall+proxy2000_DINO_dcombo realall+proxy2400_DINO_skA realall+proxy3200_DINO_skB realall+proxy4800_DINO_skC"
SM="real realall+proxy400_MAE_lfkmix_s400 realall+proxy400_MAE_plkmix_s300 realall+proxy800_MAE_plkmix_s300 realall+proxy1600_MAE_plkmix_s300 realall+proxy3200_MAE_plkmix_s300 realall+proxy1200_MAE_pcombo realall+proxy1600_MAE_skA realall+proxy2400_MAE_skB realall+proxy4000_MAE_skC"
SR="real realall+proxy400_ResNet_lpft5new realall+proxy400_ResNet_lfkmix_s350 realall+proxy800_ResNet_lfkmix_s350 realall+proxy1200_ResNet_lfkmix_s350 realall+proxy800_ResNet_rcombo realall+proxy1200_ResNet_skA realall+proxy1600_ResNet_skB"
for c in $SD; do train DINO $c 1; done; evalset DINO evalk 1 $SD
for c in $SM; do train MAE $c 1; done; evalset MAE evalk 1 $SM
for c in $SR; do train ResNet $c 1; done; evalset ResNet evalk 1 $SR
# seeds 2-3 of the 1,600-mixed-k combos (tab:seeds text)
for s in 2 3; do train DINO realall+proxy3200_DINO_skB $s; train MAE realall+proxy2400_MAE_skB $s; evalset DINO evalk $s realall+proxy3200_DINO_skB; evalset MAE evalk $s realall+proxy2400_MAE_skB; done

# ---------------- plain versus LP-FT on MAE at full length (app:recipes) ----------------
gen MAE MAE_lcfull 0 200 10 --steps 666 --cosine --head-steps 200 $KM
build MAE realall+proxy200_MAE_fullkmix 200 all MAE_fullkmix 666
build MAE realall+proxy200_MAE_lcfull 200 all MAE_lcfull 666
STEPTAG=1 build MAE realall+proxy200_MAE_lfkmix_s400 200 all MAE_lfkmix 400
for c in realall+proxy200_MAE_fullkmix realall+proxy200_MAE_lcfull realall+proxy200_MAE_lfkmix_s400; do train MAE $c 1; done
evalset MAE evalk 1 realall+proxy200_MAE_fullkmix realall+proxy200_MAE_lcfull realall+proxy200_MAE_lfkmix_s400
log "budget, length and ablations done"
