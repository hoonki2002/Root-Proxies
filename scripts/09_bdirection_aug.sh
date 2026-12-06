#!/usr/bin/env bash
# Shifting proxies along the measured data-fraction direction b (tab:baug, app:prop2).
# analysis/bdirection_augmentation.py estimates b from pairs of mixed-k (SupViT_plainkmix, 200 steps) and mixed-fraction proxies
# (SupViT_pfrmix) with the same label set and seed, and writes 400 shifted copies of the full-data mixed-k proxies with fresh
# log f ~ U[log 0.02, 0] and unchanged labels. Each variant replaces the 400 mixed-fraction proxies of the SupViT main pool.
# Requires 01, 02 and 04 (SupViT_plainkmix positions 0-399, SupViT_pfrmix). Compute: 9 probe trainings + 2 seeds, no new fine-tunes.
source "$(dirname "$0")/common.sh"
# OUT-name  MODE   NPAIR   (tab:baug row)
VARIANTS="baugA:b:400 baugB:b:50 baugC:b:10 brandA:brand:400 maugA:mult:400 naugA:noise:400 saugA:scale:400 raugA:rand:400 maugB:mult:50"
# baugA = shift along b (400 pairs) | baugB / baugC = b from 50 / 10 pairs | brandA = random direction, same norm |
# maugA = shrink + b | naugA = shrink + b + noise | saugA, raugA, maugB = further controls not shown in the table
for v in $VARIANTS; do
  IFS=: read -r A MODE NP <<< "$v"
  compgen -G "$RP_WORK/displacements/SupViT_${A}0000-*.pt" > /dev/null || \
    "$PY" "$REPO_ROOT/analysis/bdirection_augmentation.py" SupViT $MODE $NP SupViT_$A | tee -a "$LOGDIR/bdir_aug.log"
  combine SupViT_qE${A}2400 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_$A:200:400
  build SupViT realall+proxy2400_SupViT_qE${A}2400 2400 all SupViT_qE${A}2400 200
  train SupViT realall+proxy2400_SupViT_qE${A}2400 1
done
for s in 2 3; do train SupViT realall+proxy2400_SupViT_qEbaugA2400 $s; done

ALL=""; for v in $VARIANTS; do ALL="$ALL realall+proxy2400_SupViT_qE${v%%:*}2400"; done
for set in evfrA evfrB evfrC evfrD evfrE evalk mjk extk; do
  evalset SupViT $set 1 $ALL
  for s in 2 3; do evalset SupViT $set $s realall+proxy2400_SupViT_qEbaugA2400; done
done
log "b-direction augmentation done"
