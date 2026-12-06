"""Retrieval of real Model-J leaves (app:trajectory, fig:theory, tab:theory_size) (independent seeds, per-leaf random recipes) from proxies trained on their
class subsets (rootproxies.train_models --real a:b, seeds 90000+k). Candidates: the first N Model-J training leaves (seed-0 order).
Mean-removed cosine on the probed layer; top-1/top-5, chance, own vs other cosine, hard version (|k| equal anyway at k=50 -> also report
candidates sharing >= 25 classes with the true subset, i.e. the closest label sets).
Usage: python analysis/leaf_retrieval.py DEVICE TREE PREFIX STEP [STEP ...] -> $RP_WORK/analysis/retrieval/realret_{TREE}.json
"""
import glob, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.modelj_data import ModelJDataset, load_reference
dev, T, PRE, steps = torch.device(sys.argv[1]), sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
L = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[T]; DATA = paths.modelj_data(T)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[T]
recs = sorted([r for f in glob.glob(str(Z / f"displacements/{PRE}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
n = len(recs); assert [r["leaf_pos"] for r in recs] == list(range(n))
ds = ModelJDataset(DATA, T, L, "train"); order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()
W0 = load_reference(REPO / "references" / REF, T, ds.layer_name, ds.input_shape).double()
F, YF = zip(*[ds[order[i]] for i in range(n)]); F = torch.stack(F).double().flatten(1) - W0.flatten(); YF = torch.stack(YF).float()
YP = torch.stack([r["label"].float() for r in recs]); assert (YP == YF).all()
nrm = lambda A: torch.nn.functional.normalize(A - A.mean(0), dim=1)
ov = YF @ YF.T; out = {}
for st in steps:
    P = torch.stack([r["disp"][st].double().flatten() for r in recs])
    C = (nrm(P).to(dev) @ nrm(F).to(dev).T).cpu(); own = C.diag(); eye = torch.eye(n, dtype=torch.bool)
    rank = (C > own[:, None]).sum(1); close = (ov >= 30) & ~eye
    res = {"n": n, "top1": 100 * (rank == 0).float().mean().item(), "top5": 100 * (rank < 5).float().mean().item(), "chance": 100 / n,
           "own_cos": own.mean().item(), "other_cos": C[~eye].mean().item(),
           "close_other_cos": C[close].mean().item() if close.any() else None, "n_close_pairs": int(close.sum())}
    out[st] = res; print(T, PRE, st, json.dumps(res), flush=True)
(Z / "analysis/retrieval").mkdir(parents=True, exist_ok=True)
json.dump(out, open(Z / f"analysis/retrieval/realret_{T}_{PRE}.json", "w"), indent=1)
