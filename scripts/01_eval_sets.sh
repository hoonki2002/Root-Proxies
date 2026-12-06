#!/usr/bin/env bash
# Evaluation leaves (app:evalsets; configs/eval_sets.json). Used by every table that reports k-shift, k-shift-MJ, k-extreme, frac,
# imbalance, superclass or joint-shift accuracy.
# Compute (A100, approx.): one full-length leaf takes ~1 min (SupViT), ~1.3 min (MAE), ~3 min (DINO), ~5 min (ResNet), so the
# 2,489 leaves below take roughly 100 GPU-hours. Every set is independent; run sections in parallel on several GPUs if available.
source "$(dirname "$0")/common.sh"
KS="--k-list 10,30,50,70,90"
declare -A STEPS=([SupViT]=666 [MAE]=666 [DINO]=1998 [ResNet]=2331)
declare -A MJLS=([SupViT]=8830 [DINO]=8860 [MAE]=8870 [ResNet]=8880) MJSB=([SupViT]=883000 [DINO]=886000 [MAE]=887000 [ResNet]=888000)
declare -A FR=([A]=0.02 [B]=0.05 [C]=0.1 [D]=0.25 [E]=1.0)

for T in SupViT MAE DINO ResNet; do
  # k-shift: one fixed Model-J recipe of the tree, 40 leaves per k
  gen $T ${T}_evalk 0 200 10 --steps ${STEPS[$T]} --cosine $KS --list-seed 8800 --seed-base 880000
  # k-shift-MJ: per-leaf random Model-J-style recipes
  gen $T ${T}_mjk 0 200 5 --mj-random $KS --list-seed ${MJLS[$T]} --seed-base ${MJSB[$T]}
done

# k-extreme (SupViT): k = 5 and 95, 20 leaves each
gen SupViT SupViT_extk 0 40 10 --steps 666 --cosine --k-list 5,95 --list-seed 8820 --seed-base 882000

# frac: k = 50, fraction f of each class's images (paired label sets and seeds across f)
for c in A B C D E; do gen SupViT SupViT_evfr$c 0 40 10 --steps 666 --cosine --k-list 50 --list-seed 8811 --seed-base 881000 --frac ${FR[$c]}; done
for c in A B C E; do gen DINO DINO_evfr$c 0 40 5 --steps 1998 --cosine --k-list 50 --list-seed 8811 --seed-base 881000 --frac ${FR[$c]}; done
for c in A C E; do gen MAE MAE_evfr$c 0 40 10 --steps 666 --cosine --k-list 50 --list-seed 8811 --seed-base 881000 --frac ${FR[$c]}; done

# imbalance: k = 50, long-tailed class sizes with ratio R (A: R=10, B: R=100)
gen SupViT SupViT_evimbA 0 40 5 --steps 666 --cosine --k-list 50 --list-seed 8812 --seed-base 882000 --imbalance 10
gen SupViT SupViT_evimbB 0 40 5 --steps 666 --cosine --k-list 50 --list-seed 8812 --seed-base 882000 --imbalance 100
gen DINO DINO_evimbB 0 40 5 --steps 1998 --cosine --k-list 50 --list-seed 8812 --seed-base 882000 --imbalance 100

# superclass label sets (tab:sc): union of k/5 whole CIFAR-100 superclasses, 20 leaves per k
gen SupViT SupViT_evsc 0 100 5 --steps 666 --cosine --superclass $KS --list-seed 8970 --seed-base 897000
gen DINO DINO_evsc 0 100 5 --steps 1998 --cosine --superclass $KS --list-seed 8971 --seed-base 897100

# joint shift (tab:joint): random recipe, k, data fraction and class imbalance drawn independently per leaf
declare -A JLS=([SupViT]=8911 [DINO]=8912 [MAE]=8913) JSB=([SupViT]=891100 [DINO]=891200 [MAE]=891300)
for T in SupViT DINO MAE; do
  gen $T ${T}_jointA 0 200 5 --mj-random --k-mix 10:90 --frac-mix 0.02:1 --imb-mix 1:100 --list-seed ${JLS[$T]} --seed-base ${JSB[$T]}
done
log "evaluation sets done"
