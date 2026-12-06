#!/usr/bin/env bash
# Diagnostic proxies for unseen axes (sec:exp-audit, app:diag).
#  * tab:diag: count bias on 100 diagnostic proxies per axis (most extreme third) vs on shifted leaves (frac 2%, imbalance R=100),
#    SupViT (6 probes), DINO (6), MAE (8); own-mean calibration and reference calibration (CALREF).
#  * tab:diag23 / tab:diagwithin: 23 SupViT probes; Spearman / Pearson, linear map, leave-one-out and within-group statistics
#    (scripts/helpers/diagnostic_correlation.py).
# Requires 01-05 and, for two of the 23 SupViT probes, the weight-space augmentation banks of 10_alternatives.sh; probes whose
# state is missing are skipped. Compute: 300 diagnostic proxies (~1.5 GPU-hours), 6 probe trainings, inference.
source "$(dirname "$0")/common.sh"
KM="--k-mix 10:90"
have() { local T=$1 c out=""; shift; for c in "$@"; do [ -f "$RP_WORK/probes/state_${T}_${c}.pt" ] && out="$out $c"; done; echo $out; }

# ---------------- diagnostic proxies (never used for training) ----------------
gen SupViT SupViT_dgfr 0 100 20 --steps 200 $KM --frac-mix 0.02:1 --list-seed 8891 --seed-base 889100
gen SupViT SupViT_dgimb 0 100 20 --steps 200 $KM --imb-mix 1:100 --list-seed 8890 --seed-base 889000
gen DINO DINO_dgfr 0 100 20 --steps 300 $KM --frac-mix 0.02:1 --list-seed 8893 --seed-base 889300
gen DINO DINO_dgimb 0 100 20 --steps 300 $KM --imb-mix 1:100 --list-seed 8892 --seed-base 889200
gen MAE MAE_dgfr 0 100 10 --steps 300 $KM --frac-mix 0.02:1 --list-seed 8894 --seed-base 889400

# ---------------- remaining SupViT probes of the 23-probe study ----------------
combine SupViT_k50kmix SupViT_lpft15new:100:400 SupViT_lpft15kmix:100:400
combine SupViT_mj50mjkmix SupViT_lpft15mj50:100:400 SupViT_lpft15mjkmix:100:400
combine SupViT_lfcombo SupViT_lf50:200:400 SupViT_lfkmixL:400:400
gen SupViT SupViT_lpft15k20 0 400 50 --steps 100 --head-steps 200 --k-classes 20
build SupViT realall+proxy800_SupViT_k50kmix 800 all SupViT_k50kmix 200
build SupViT realall+proxy800_SupViT_mj50mjkmix 800 all SupViT_mj50mjkmix 200
build SupViT realall+proxy800_SupViT_lfcombo 800 all SupViT_lfcombo 200
build SupViT realall+proxy400_SupViT_lpft15k20 400 all SupViT_lpft15k20 100
SHUF=1 build SupViT realall+proxy400_SupViT_lpft15kmix_shuf 400 all SupViT_lpft15kmix 100
for c in realall+proxy800_SupViT_k50kmix realall+proxy800_SupViT_mj50mjkmix realall+proxy800_SupViT_lfcombo realall+proxy400_SupViT_lpft15k20 \
         realall+proxy400_SupViT_lpft15kmix_shuf realall+proxy400_SupViT_fullkmix realall+proxy400_SupViT_lpft15new; do train SupViT $c 1; done

D23=$(have SupViT real realall+proxy400_SupViT_plainkmixL_s400 realall+proxy400_SupViT_pfrmix realall+proxy1600_SupViT_qA1600 realall+proxy2000_SupViT_qB2000 \
  realall+proxy2400_SupViT_qC2400 realall+proxy2400_SupViT_qD2400 realall+proxy2800_SupViT_qE2800 realall+proxy50_SupViT_lpft15kmix \
  realall+proxy100_SupViT_lpft15kmix realall+proxy400_SupViT_lpft15kmix realall+proxy800_SupViT_lpft15kmix realall+proxy400_SupViT_lpft15new \
  realall+proxy800_SupViT_plain50_s200 realall+proxy1600_SupViT_augunion_calnone realall+proxy1600_SupViT_augnoise_calnone \
  realall+proxy400_SupViT_fullkmix realall+proxy840_SupViT_eqc realall+proxy800_SupViT_lfcombo realall+proxy800_SupViT_k50kmix \
  realall+proxy800_SupViT_mj50mjkmix realall+proxy400_SupViT_lpft15k20 realall+proxy400_SupViT_lpft15kmix_shuf)
DD=$(have DINO real realall+proxy1600 realall+proxy400_DINO_pkmixL_s300 realall+proxy400_DINO_pfrmix realall+proxy2000_DINO_dcombo realall+proxy4800_DINO_skC)
DM=$(have MAE real realall+proxy800_MAE_lpftnew realall+proxy400_MAE_plkmix_s300 realall+proxy400_MAE_pfrmix realall+proxy1200_MAE_mcombo realall+proxy4000_MAE_skC \
  realall+proxy1600_MAE_frcombo realall+proxy400_MAE_lfkmix_s400)

# ---------------- count bias on shifted leaves (frac 2% = evfrA, imbalance R=100 = evimbB) ----------------
for set in evfrA evimbB; do
  evalset SupViT $set 1 $D23; grep RESULT "$LOGDIR/eval_SupViT_${set}_s1_r_dsprobe.log" > "$LOGDIR/diag_real_SupViT_${set}.log" || true
  evalset DINO $set 1 $DD
done
evalset MAE evfrA 1 $DM

# ---------------- count bias on diagnostic proxies (analysis/diagnostic_bias.py; CALREF = reference calibration) ----------------
DB="$REPO_ROOT/analysis/diagnostic_bias.py"
"$PY" "$DB" "$DEVICE" SupViT SupViT_dgfr frac 200 $D23 > "$LOGDIR/diag_SupViT_fr.log" 2>&1
"$PY" "$DB" "$DEVICE" SupViT SupViT_dgimb imbalance 200 $D23 > "$LOGDIR/diag_SupViT_imb.log" 2>&1
CALREF=SupViT_plainkmixL:400:400 "$PY" "$DB" "$DEVICE" SupViT SupViT_dgfr frac 200 $D23 > "$LOGDIR/diag_SupViT_fr_ref.log" 2>&1
CALREF=SupViT_plainkmixL:400:400 "$PY" "$DB" "$DEVICE" SupViT SupViT_dgimb imbalance 200 $D23 > "$LOGDIR/diag_SupViT_imb_ref.log" 2>&1
"$PY" "$DB" "$DEVICE" DINO DINO_dgfr frac 300 $DD > "$LOGDIR/diag_DINO_fr.log" 2>&1
"$PY" "$DB" "$DEVICE" DINO DINO_dgimb imbalance 300 $DD > "$LOGDIR/diag_DINO_imb.log" 2>&1
CALREF=DINO_pkmixL:300:400 "$PY" "$DB" "$DEVICE" DINO DINO_dgfr frac 300 $DD > "$LOGDIR/diag_DINO_fr_ref.log" 2>&1
CALREF=DINO_pkmixL:300:400 "$PY" "$DB" "$DEVICE" DINO DINO_dgimb imbalance 300 $DD > "$LOGDIR/diag_DINO_imb_ref.log" 2>&1
"$PY" "$DB" "$DEVICE" MAE MAE_dgfr frac 300 $DM > "$LOGDIR/diag_MAE_fr.log" 2>&1
CALREF=MAE_plkmix:300:400 "$PY" "$DB" "$DEVICE" MAE MAE_dgfr frac 300 $DM > "$LOGDIR/diag_MAE_fr_ref.log" 2>&1

# ---------------- correlations over the 23 SupViT probes (tab:diag23, tab:diagwithin) ----------------
# diagnostic_bias.py writes <tree>_<diag prefix>[_ref].json into its output directory (see its --help / docstring); set DIAG_DIR accordingly.
DIAG_DIR="${DIAG_DIR:-$RP_WORK/diagnostics}"
for v in "" _ref; do
  "$PY" "$REPO_ROOT/scripts/helpers/diagnostic_correlation.py" --axis frac --diag-json "$DIAG_DIR/SupViT_SupViT_dgfr$v.json" \
    --real-log "$LOGDIR/diag_real_SupViT_evfrA.log" --out "$LOGDIR/diag23_frac$v.json"
  "$PY" "$REPO_ROOT/scripts/helpers/diagnostic_correlation.py" --axis imbalance --diag-json "$DIAG_DIR/SupViT_SupViT_dgimb$v.json" \
    --real-log "$LOGDIR/diag_real_SupViT_evimbB.log" --out "$LOGDIR/diag23_imbalance$v.json"
done
log "diagnostics done"
