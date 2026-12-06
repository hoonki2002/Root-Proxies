#!/usr/bin/env bash
# First-order theory and what a short fine-tune carries (sec:validity, app:theory, app:prop2, app:trajectory, app:guide).
#  * fig:theory (a): first AdamW steps with an aligned (head trained first, LP) or random head (RH), retrieval of the Model-J leaf.
#  * fig:theory (b,c): step budget tau = sum of learning rates and learning-rate multipliers (analysis/theory_step_budget.py).
#  * tab:theory_size: recipe sets the size of the displacement; retrieval by learning-rate tercile (analysis/theory_recipe_label.py
#    parts M1, M2; leaf retrieval with the matched-recipe proxies).
#  * tab:theory_shortcut: shortcut geometry cos(a, b) and linear read-outs (theory_recipe_label.py part M4; uses the paired mixed-k /
#    mixed-fraction pools of 02 and 04 and the frac leaves of 01).
#  * app:trajectory: retrieval of Model-J leaves (71/96/100% on SupViT, ...), failures by learning rate, tab:traj (task accuracy and
#    trajectory of proxies vs full-length leaves on the same label sets), fig:wspace (weight-space view of SupViT).
#  * tab:e5: label-free self-consistency of proxy pairs.
# Requires 01, 02 and 04. Compute: ~2,700 short proxies (~6 GPU-hours) and a few full-length leaves.
source "$(dirname "$0")/common.sh"
A="$REPO_ROOT/analysis"

# ---------------- matched-recipe proxies on the label sets of the first 200 Model-J training leaves (retrieval) ----------------
gen_real SupViT SupViT_rret 0 200 25 --steps 200 --save-steps 50,100,200
gen_real DINO DINO_rret 0 200 25 --steps 100 --save-steps 50,100
gen_real MAE MAE_rret 0 200 25 --steps 100 --head-steps 200 --save-steps 50,100
gen_real ResNet ResNet_rret 0 200 25 --steps 117 --head-steps 200 --save-steps 58,117
"$PY" "$A/leaf_retrieval.py" "$DEVICE" SupViT SupViT_rret 50 100 200 | tee -a "$LOGDIR/retrieval.log"
"$PY" "$A/leaf_retrieval.py" "$DEVICE" DINO DINO_rret 50 100 | tee -a "$LOGDIR/retrieval.log"
"$PY" "$A/leaf_retrieval.py" "$DEVICE" MAE MAE_rret 50 100 | tee -a "$LOGDIR/retrieval.log"
"$PY" "$A/leaf_retrieval.py" "$DEVICE" ResNet ResNet_rret 58 117 | tee -a "$LOGDIR/retrieval.log"
"$PY" "$A/retrieval_failures.py" | tee -a "$LOGDIR/retrieval.log"

# ---------------- fig:theory (a): first steps, aligned vs random head ----------------
for T in SupViT MAE DINO ResNet; do
  gen_real $T ${T}_LP 0 200 25 --head-steps 200 --steps 20 --save-steps 1,2,5,10,20
  gen_real $T ${T}_RH 0 200 25 --steps 20 --save-steps 1,2,5,10,20
  for V in LP RH; do "$PY" "$A/leaf_retrieval.py" "$DEVICE" $T ${T}_$V 1 2 5 10 20 | tee -a "$LOGDIR/retrieval.log"; done
done
"$PY" "$A/theory_first_steps.py" "$DEVICE" | tee -a "$LOGDIR/theory.log"

# ---------------- fig:theory (b,c): equal step budget and large learning rates (label sets and seeds of <tree>_rret) ----------------
gen_real SupViT SupViT_tau05 0 100 25 --lr-mult 0.5 --steps 400 --save-steps 100,200,400
gen_real SupViT SupViT_tau2x 0 100 25 --lr-mult 2 --steps 100 --save-steps 25,50,100
gen_real SupViT SupViT_tau4x 0 100 25 --lr-mult 4 --steps 50 --save-steps 12,25,50
gen_real SupViT SupViT_tau4L 0 100 25 --lr-mult 4 --steps 200 --save-steps 50,100,200
gen_real SupViT SupViT_tau8L 0 100 25 --lr-mult 8 --steps 200 --save-steps 50,100,200
gen_real SupViT SupViT_tau16L 0 100 25 --lr-mult 16 --steps 100 --save-steps 25,50,100
gen_real DINO DINO_tau05 0 50 25 --lr-mult 0.5 --steps 200 --save-steps 50,100,200
gen_real DINO DINO_tau125 0 50 25 --lr-mult 1.25 --steps 100 --save-steps 25,50,100
gen_real DINO DINO_tau150 0 50 25 --lr-mult 1.5 --steps 100 --save-steps 25,50,100
gen_real DINO DINO_tau2x 0 50 25 --lr-mult 2 --steps 50 --save-steps 12,25,50
gen_real DINO DINO_tau4L 0 50 25 --lr-mult 4 --steps 100 --save-steps 25,50,100
gen_real DINO DINO_tau8L 0 50 25 --lr-mult 8 --steps 100 --save-steps 25,50,100
gen_real MAE MAE_tau05 0 100 25 --head-steps 200 --lr-mult 0.5 --steps 200 --save-steps 50,100,200
gen_real MAE MAE_tau2x 0 100 25 --head-steps 200 --lr-mult 2 --steps 50 --save-steps 12,25,50
gen_real MAE MAE_tau4L 0 100 25 --head-steps 200 --lr-mult 4 --steps 100 --save-steps 25,50,100
gen_real MAE MAE_tau8L 0 100 25 --head-steps 200 --lr-mult 8 --steps 100 --save-steps 25,50,100
for T in SupViT DINO MAE; do "$PY" "$A/theory_step_budget.py" "$DEVICE" $T | tee -a "$LOGDIR/theory.log"; done

# ---------------- tab:theory_size and tab:theory_shortcut ----------------
for T in SupViT DINO MAE; do "$PY" "$A/theory_recipe_label.py" "$DEVICE" M1,M2,M4 $T | tee -a "$LOGDIR/theory.log"; done
"$PY" "$A/theory_recipe_label.py" "$DEVICE" M1,M2 ResNet | tee -a "$LOGDIR/theory.log"

# ---------------- tab:traj: task accuracy and trajectories on the same label sets ----------------
for a in 0 10; do
  t=SupViT_acc_prox50_$a; [ -f "$RP_WORK/displacements/$t.pt" ] || "$PY" -m rootproxies.train_models --tree SupViT --eval-acc --steps 100 --head-steps 200 --save-steps 25,50,100 --new $a:$((a+10)) --device "$DEVICE" --tag $t
  t=SupViT_acc_full50_$a; [ -f "$RP_WORK/displacements/$t.pt" ] || "$PY" -m rootproxies.train_models --tree SupViT --eval-acc --steps 666 --cosine --save-steps 100,200,333,666 --new $a:$((a+10)) --device "$DEVICE" --tag $t
done
for a in 0 2 4 6 8; do
  t=DINO_acc_full50_$a; [ -f "$RP_WORK/displacements/$t.pt" ] || "$PY" -m rootproxies.train_models --tree DINO --eval-acc --steps 1998 --cosine --save-steps 100,200,500,1000,1998 --new $a:$((a+2)) --device "$DEVICE" --tag $t
done
t=DINO_acc_prox50_0; [ -f "$RP_WORK/displacements/$t.pt" ] || "$PY" -m rootproxies.train_models --tree DINO --eval-acc --steps 100 --head-steps 200 --save-steps 25,50,100 --new 0:10 --device "$DEVICE" --tag $t
t=DINO_acc_plain50_0; [ -f "$RP_WORK/displacements/$t.pt" ] || "$PY" -m rootproxies.train_models --tree DINO --eval-acc --steps 100 --save-steps 25,50,100 --new 0:10 --device "$DEVICE" --tag $t
"$PY" "$A/trajectory.py" SupViT 666 full50 prox50 | tee -a "$LOGDIR/theory.log"
"$PY" "$A/trajectory.py" DINO 1998 full50 prox50 plain50 | tee -a "$LOGDIR/theory.log"

# ---------------- fig:wspace: weight-space view of SupViT (Model-J leaves, k-shift-MJ leaves, calibrated mixed-k proxies) ----------------
"$PY" "$A/weightspace_view.py" "$DEVICE" | tee -a "$LOGDIR/theory.log"

# ---------------- tab:e5: self-consistency (two seeds per label set) ----------------
for T in SupViT MAE; do for v in plain lpft; do
  n=25; [ $T$v = SupViTplain ] && n=50; h=""; [ $v = lpft ] && h="--head-steps 200"
  gen $T ${T}_scons${v}A 0 $n 25 --steps 400 --save-steps 50,100,200,400 $h --seed-base 898000
  gen $T ${T}_scons${v}B 0 $n 25 --steps 400 --save-steps 50,100,200,400 $h --seed-base 898500
done; "$PY" "$A/self_consistency.py" $T plain lpft | tee -a "$LOGDIR/theory.log"; done
gen DINO DINO_sconsplainA 0 25 25 --steps 600 --save-steps 50,100,200,300,600 --seed-base 898000
gen DINO DINO_sconsplainB 0 25 25 --steps 600 --save-steps 50,100,200,300,600 --seed-base 898500
"$PY" "$A/self_consistency.py" DINO plain | tee -a "$LOGDIR/theory.log"
log "theory done"
