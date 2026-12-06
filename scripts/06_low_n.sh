#!/usr/bin/env bash
# Fewer labelled leaves.
#  * fig:limits (a) and tab:ncurve: probe without proxies on N random labelled leaves (seed-0 nested subsets; N = 100/200/400 on all
#    trees, 50/150/300/550 on ResNet and SupViT), probe seeds 1-3, plus two independently drawn subsets (RSEED 1, 2; seed 1).
#  * fig:ncurve and tab:lown: N labelled leaves + the main pool (calibration statistics from the same N leaves), seeds 1-3,
#    on Model-J test, k-shift and k-shift-MJ.
#  * app:lown text: two further subsets of 100 labelled leaves with the main pool (SupViT, DINO; seed 1).
# Requires 01_eval_sets.sh and 02_main_pools.sh. Compute: ~110 probe trainings (5-20 min each).
source "$(dirname "$0")/common.sh"
declare -A POOL=([ResNet]="800 ResNet_rcombo" [SupViT]="2400 SupViT_qC2400" [MAE]="1200 MAE_mcombo" [DINO]="2000 DINO_dcombo")

for T in ResNet SupViT MAE DINO; do
  read -r NP P <<< "${POOL[$T]}"
  case $T in SupViT|ResNet) NS="50 100 150 200 300 400 550" ;; *) NS="100 200 400" ;; esac
  for N in $NS; do
    build $T real$N 0 r${N}only
    for s in $SEEDS; do train $T real$N $s; done
  done
  for N in 100 200 400; do
    for rs in 1 2; do RSEED=$rs build $T real${N}rs$rs 0 r${N}only; train $T real${N}rs$rs 1; done
    build $T real$N+proxy${NP}_$P $NP r$N $P 200
    for s in $SEEDS; do train $T real$N+proxy${NP}_$P $s; done
  done
  C=""; for N in 100 200 400; do C="$C real$N real$N+proxy${NP}_$P"; done
  for s in $SEEDS; do for set in evalk mjk; do evalset $T $set $s $C; done; done
done

# other subsets of 100 labelled leaves with the main pool (SupViT, DINO)
for T in SupViT DINO; do
  read -r NP P <<< "${POOL[$T]}"
  for rs in 1 2; do
    RSEED=$rs build $T real100rs$rs+proxy${NP}_$P $NP r100 $P 200
    train $T real100rs$rs+proxy${NP}_$P 1
    for set in evalk mjk evfrA; do evalset $T $set 1 real100rs$rs real100rs$rs+proxy${NP}_$P; done
  done
done
log "low-N done"
