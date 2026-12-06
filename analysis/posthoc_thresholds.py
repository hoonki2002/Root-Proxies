"""Post-hoc decision rules on saved probes (tab:posthoc), for all four trees, probe seeds and evaluation sets.
Env: PH_TREE, PH_SEED (1 -> no suffix), PH_SET (evalk | mjk | extk). Output $RP_WORK/analysis/posthoc/{TREE}_{SET}_s{SEED}.json
Original question: can the class-count collapse be fixed WITHOUT varied-k labelled models (label-free post-hoc fixes)?

For saved probes (rootproxies.probe states), compute logits on the k-shift eval leaves and apply:
  default    : logit > 0 (as trained)
  globthr*   : best single global threshold, tuned ON THE EVAL SET (oracle upper bound for any global recalibration)
  zthr*      : per-model z-scored logits + best global threshold tuned on the eval set (oracle)
  gap        : per model, k_hat = position of the largest gap in the sorted logits (label-free), top-k_hat positive
  kmeans2    : per model, 1-D 2-means on the logits (label-free), upper cluster positive
  oracle_k   : true k given, top-k positive (ranking-only upper bound)
Usage: python analysis/posthoc_thresholds.py DEVICE COND [COND ...]     (* = uses eval labels, i.e. an upper bound, not a usable method)
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.experiments import Job, configurations  # noqa: E402
from dsprobe.models import build_model  # noqa: E402
from dsprobe.modelj_data import ModelJDataset, load_reference  # noqa: E402

dev, conds = sys.argv[1], sys.argv[2:]
TREE = os.environ["PH_TREE"]; SEED = int(os.environ.get("PH_SEED", "1")); SET = os.environ["PH_SET"]
LAYER = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[TREE]
DATA = paths.modelj_data(TREE)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[TREE]
SFX = "" if SEED == 1 else f"_seed{SEED}"
job = Job("membership", TREE, LAYER, "r_dsprobe", SEED)
recs = sorted([r for f in glob.glob(str(Z / "displacements" / f"{TREE}_{SET}[0-9A-Z]*.pt")) for r in torch.load(f, weights_only=False)],
              key=lambda r: r["leaf_pos"])
ds = ModelJDataset(DATA, TREE, LAYER, "val")
Wpre = load_reference(REPO / "references" / REF, TREE, ds.layer_name, ds.input_shape).float()
EX = torch.stack([Wpre + r["disp"][max(x for x in r["disp"] if isinstance(x, int))].float().view(ds.input_shape) for r in recs])
EY = torch.stack([r["label"].float() for r in recs]); K = EY.sum(1).long(); KS = K.unique().tolist()


def topk_mask(L, ks):
    srt = L.argsort(1, descending=True); M = torch.zeros_like(L)
    for i, k in enumerate(ks):
        M[i, srt[i, :int(k)]] = 1.0
    return M


def kmeans2(L):
    M = torch.zeros_like(L)
    for i, x in enumerate(L):
        c0, c1 = x.min(), x.max()
        for _ in range(50):
            a = (x - c1).abs() < (x - c0).abs()
            if a.all() or (~a).all():
                break
            c0, c1 = x[~a].mean(), x[a].mean()
        M[i] = a.float()
    return M


def per_k(P):
    return {f"k{k}": round(100 * (P[K == k] == EY[K == k]).float().mean().item(), 2) for k in KS} | \
           {"mean": round(sum(100 * (P[K == k] == EY[K == k]).float().mean().item() for k in KS) / len(KS), 2),
            "pred_pos": {f"k{k}": round(P[K == k].sum(1).mean().item(), 1) for k in KS}}


def best_thr(S):
    best = None
    for t in torch.quantile(S.flatten(), torch.linspace(0.01, 0.99, 197)).tolist():
        r = per_k((S > t).float())
        if best is None or r["mean"] > best[1]["mean"]:
            best = (t, r)
    return best


out = {}
for cond in conds:
    st = torch.load(Z / f"probes/state_{TREE}_{cond}{SFX}.pt", weights_only=False)
    mcfg, _ = configurations(job, ds.input_shape)
    model = build_model(mcfg, reference=torch.zeros(ds.input_shape)).to(dev)
    model.load_state_dict(st["state"]); model.eval()
    with torch.no_grad():
        L = torch.cat([model(EX[i:i + 64].to(dev)).float().cpu() for i in range(0, len(EX), 64)])
    srt = L.sort(1, descending=True).values; gaps = srt[:, :-1] - srt[:, 1:]
    k_gap = gaps[:, 0:99].argmax(1) + 1
    Lz = (L - L.mean(1, keepdim=True)) / L.std(1, keepdim=True)
    t_g, r_g = best_thr(L); t_z, r_z = best_thr(Lz)
    row = {"modelj_test": st["modelj_test"], "default": per_k((L > 0).float()),
           "globthr_oracle": r_g | {"thr": round(t_g, 3)}, "zthr_oracle": r_z | {"thr": round(t_z, 3)},
           "gap": per_k(topk_mask(L, k_gap.tolist())), "kmeans2": per_k(kmeans2(L)),
           "oracle_k": per_k(topk_mask(L, K.tolist()))}
    out[cond] = row
    if os.environ.get("LF_DUMP"):  # per-leaf logits for analysis (with leaf hparams / accuracy when present)
        DUMP = DUMP if "DUMP" in globals() else {"y": EY, "hp": [r.get("hp") for r in recs], "pos": [r["leaf_pos"] for r in recs], "logits": {}}
        DUMP["logits"][cond] = L; torch.save(DUMP, Z / "analysis/posthoc" / os.environ["LF_DUMP"])
    print("RESULT", TREE, SET, f"s{SEED}", cond, json.dumps({m: row[m]["mean"] for m in row if isinstance(row[m], dict)}), flush=True)
(Z / "analysis/posthoc").mkdir(parents=True, exist_ok=True)
json.dump(out, open(Z / "analysis/posthoc" / f"{TREE}_{SET}_s{SEED}.json", "w"), indent=1)
