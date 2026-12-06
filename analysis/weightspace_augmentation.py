"""Weight-space augmentation baselines (tab:aug) built from the REAL train leaves (no new training runs).
Writes $RP_WORK/displacements/{TREE}_aug{KIND}0000-{N-1}.pt records {leaf_pos, label, disp{200: dW (matrix space)}} for rootproxies.build_training_set (use CAL=none,
so the augmented displacements are not re-calibrated). Kinds (all same-root, so no alignment is needed):
  noise   dW_i + eps,  eps ~ N(0, (a*||dW_i|| / sqrt(d))^2), a = 0.5           label_i          (Gaussian-noise augmentation)
  drop    dW_i * m / (1-p), m ~ Bernoulli(1-p), p = 0.2                         label_i          (weight dropout)
  scale   c * dW_i, c ~ U[0.5, 1.5]                                             label_i          (norm augmentation; attacks the norm shortcut)
  union   dW_i + dW_j (random pair)                                             label_i OR j     (task arithmetic: synthesises larger k)
  mixup   lam dW_i + (1-lam) dW_j, lam ~ U[0.7, 1]                              label_i          (hard-label weight mixup)
Usage: python analysis/weightspace_augmentation.py TREE KIND N
"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.modelj_data import ModelJDataset, load_reference

T, KIND, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
L = {"SupViT": 53, "MAE": 65, "DINO": 47, "ResNet": 98}[T]
DATA = paths.modelj_data(T)
ref = next(q for q in [REPO / f"references/{T}.safetensors", REPO / f"references/{T}.bin"] if q.exists())
ds = ModelJDataset(DATA, T, L, "train")
Wpre = load_reference(ref, T, ds.layer_name, ds.input_shape).float()
items = [ds[i] for i in range(len(ds))]
D = torch.stack([m.float() - Wpre for m, _ in items]); Y = torch.stack([y.float() for _, y in items])
g = torch.Generator().manual_seed({"noise": 1, "drop": 2, "scale": 3, "union": 4, "mixup": 5}[KIND] * 1000 + 76)
recs = []
for k in range(N):
    i = int(torch.randint(len(D), (1,), generator=g)); j = int(torch.randint(len(D), (1,), generator=g))
    d, y = D[i], Y[i]
    if KIND == "noise":
        d = d + torch.randn(d.shape, generator=g) * 0.5 * d.norm() / d.numel() ** 0.5
    elif KIND == "drop":
        d = d * (torch.rand(d.shape, generator=g) > 0.2).float() / 0.8
    elif KIND == "scale":
        d = d * (0.5 + torch.rand(1, generator=g).item())
    elif KIND == "union":
        d, y = d + D[j], torch.maximum(y, Y[j])
    elif KIND == "mixup":
        lam = 0.7 + 0.3 * torch.rand(1, generator=g).item(); d = lam * d + (1 - lam) * D[j]
    recs.append({"leaf_pos": k, "label": y.bool().long(), "disp": {200: d.half()}, "aug": KIND, "src": (i, j)})
out = Z / f"displacements/{T}_aug{KIND}0000-{N - 1:04d}.pt"
torch.save(recs, out); print("saved", out, len(recs), "mean k", Y.sum(1).mean().item(), "->", torch.stack([r["label"] for r in recs]).float().sum(1).mean().item())
