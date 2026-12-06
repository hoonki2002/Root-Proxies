#!/usr/bin/env bash
# Language-model trees (sec:llm, app:llm, tab:llm) and the negative ARC-source result (app:arc).
# Qwen2-1.5B LoRA leaves (key and value projections of all 28 layers) trained to name the 20 Newsgroups class of a post, on a random
# subset of the classes. Labelled leaves: k=10, random recipes. Proxies: one fixed 30-step recipe (lr 2e-4).
# Extra environment: QWEN_DIR (Qwen2-1.5B weights) [$RP_DATA/Qwen2-1.5B], NG20_DIR (20 Newsgroups, HF save_to_disk) [$RP_DATA/ng20],
#                    ARC_DIR (ai2_arc, HF save_to_disk) [$RP_DATA/ai2_arc].
# Compute (approx., A100 80GB): ~4,100 rank-4 LoRAs (~40 GPU-hours), ~2,200 rank-16 LoRAs (~25 GPU-hours), ARC zoo 1,600 LoRAs (~30 GPU-hours).
source "$(dirname "$0")/common.sh"
QWEN_DIR="${QWEN_DIR:-$RP_DATA/Qwen2-1.5B}"; NG20_DIR="${NG20_DIR:-$RP_DATA/ng20}"; ARC_DIR="${ARC_DIR:-$RP_DATA/ai2_arc}"
export QWEN_DIR NG20_DIR ARC_DIR
L="$REPO_ROOT/llm"

# lzoo OUTDIR RANK ALPHA POOL LO HI CHUNK: train LoRA leaves/proxies of one pool (real | evalk | evfr | pk10 | pkmix | pfrmix)
lzoo() {
  local out=$1 rank=$2 alpha=$3 pool=$4 lo=$5 hi=$6 chunk=$7 a b t
  for ((a = lo; a < hi; a += chunk)); do b=$((a + chunk)); t=${pool}_$(f4 $a)-$(f4 $((b - 1)))
    [ -f "$out/$t.pt" ] && continue
    "$PY" "$L/lora_cls_zoo.py" --pool $pool --range $a:$b --rank $rank --alpha $alpha --model "$QWEN_DIR" --data "$NG20_DIR" --out "$out" \
      --device "$DEVICE" --micro 32 --tag $t >> "$LOGDIR/llm_gen.log" 2>&1; log "LoRA $out $t"; done; }

# ---------------- rank-4 tree ----------------
Z4="$RP_WORK/llm_cls"
lzoo "$Z4" 4 16 real 0 700 25      # labelled leaves: train 0-399, val 400-499, test 500-699
lzoo "$Z4" 4 16 evalk 0 200 25     # k-shift, k in {2,5,10,15,18}
lzoo "$Z4" 4 16 evfr 0 120 20      # frac: 5 / 20 / 100 posts per class
lzoo "$Z4" 4 16 pk10 0 800 25      # matched proxies (k=10)
lzoo "$Z4" 4 16 pkmix 0 2000 25    # mixed-k proxies, k ~ U[2,18]
lzoo "$Z4" 4 16 pfrmix 0 400 25    # mixed-fraction proxies
# matrix selection on validation leaves (rank-4 tree, labelled leaves only, shorter budget)
for key in 3.v_proj 7.v_proj 11.v_proj 15.v_proj 19.v_proj 23.v_proj 27.v_proj 7.k_proj 15.k_proj 23.k_proj 27.k_proj; do
  LLMC_DIR="$Z4" LLMC_BATCHES=1500 "$PY" "$L/lora_cls_probe.py" "$DEVICE" $key R400 > "$LOGDIR/llm_scan_$key.log" 2>&1
done
KEY=23.v_proj   # the best matrix on validation leaves; used unchanged for the rank-16 tree
LLMC_DIR="$Z4" LLMC_TAG=_main "$PY" "$L/lora_cls_probe.py" "$DEVICE" $KEY R100 R400 P800 K400 R400+P800 R400+K400 R400+P800+K400 \
  R400+P800+K400+F400 R400+P800s R100+P800+K400 > "$LOGDIR/llm_r4_main.log" 2>&1
for S in 2 3; do
  LLMC_DIR="$Z4" LLMC_SEED=$S LLMC_TAG=_seed$S "$PY" "$L/lora_cls_probe.py" "$DEVICE" $KEY R400 R400+P800 R400+P800+K400 R100+P800+K400 > "$LOGDIR/llm_r4_seed$S.log" 2>&1
done
LLMC_DIR="$Z4" LLMC_TAG=_k2 "$PY" "$L/lora_cls_probe.py" "$DEVICE" $KEY R400+K1600 K1600 R400+P800+K800 R400+P800+K1600 R100+P800+K1600 > "$LOGDIR/llm_r4_k1600.log" 2>&1

# ---------------- rank-16 tree: same pools, label sets, seeds and recipes ----------------
Z16="$RP_WORK/llm_cls_r16"
lzoo "$Z16" 16 64 real 0 700 25
lzoo "$Z16" 16 64 evalk 0 200 25
lzoo "$Z16" 16 64 evfr 0 120 20
lzoo "$Z16" 16 64 pk10 0 800 25
lzoo "$Z16" 16 64 pkmix 0 400 25
for S in 1 2 3; do
  LLMC_DIR="$Z16" LLMC_SEED=$S LLMC_TAG=_s$S "$PY" "$L/lora_cls_probe.py" "$DEVICE" $KEY R100 R400 R400+P800 R400+K400 R400+P800+K400 \
    R100+P800+K400 P800 K400 > "$LOGDIR/llm_r16_s$S.log" 2>&1
done
grep -h RESULT "$LOGDIR"/llm_r4_*.log "$LOGDIR"/llm_r16_*.log >> "$LOGDIR/results.log" || true

# ---------------- app:arc: ARC data-source tree (negative result) ----------------
ZA="$RP_WORK/llm_arc"
for ((a = 0; a < 700; a += 25)); do t=real_$(f4 $a)-$(f4 $((a + 24))); [ -f "$ZA/$t.pt" ] || \
  "$PY" "$L/arc_lora_zoo.py" --mode real --range $a:$((a + 25)) --model "$QWEN_DIR" --arc "$ARC_DIR" --out "$ZA" --device "$DEVICE" --tag $t --no-gc --micro 16 >> "$LOGDIR/arc_gen.log" 2>&1; done
for ((a = 0; a < 900; a += 25)); do t=proxy_$(f4 $a)-$(f4 $((a + 24))); [ -f "$ZA/$t.pt" ] || \
  "$PY" "$L/arc_lora_zoo.py" --mode proxy --range $a:$((a + 25)) --model "$QWEN_DIR" --arc "$ARC_DIR" --out "$ZA" --device "$DEVICE" --tag $t --no-gc --micro 16 >> "$LOGDIR/arc_gen.log" 2>&1; done
export LLM_SPLIT=0:400,400:500,500:700
for key in 0.v_proj 7.v_proj 14.v_proj 21.v_proj 27.v_proj 14.k_proj 27.k_proj; do
  "$PY" "$L/arc_probe.py" "$DEVICE" $key R400 R400+P800 >> "$LOGDIR/arc_probe_scan.log" 2>&1
done
"$PY" "$L/arc_sketch_probe.py" "$DEVICE" > "$LOGDIR/arc_sketch_probe.log" 2>&1
log "LLM done"
