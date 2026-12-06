"""Weight-space view (fig:wspace) with the k-shift-MJ leaves (random Model-J-style recipes), SupViT layer 53.
(1) Direction PCA (unit-normalised dW) fitted on Model-J train + mjk leaves; Model-J coloured by lr / epochs (what are the arcs?).
(2) A 'class-count axis': unit vector from the mean of mjk k=10 leaves to the mean of mjk k=90 leaves (fitted on half of the mjk
    leaves, evaluated on the other half); projections of Model-J train/test, held-out mjk leaves by k, and calibrated proxies by k.
Saves $RP_WORK/analysis/wspace/wspace_mj.json."""
import glob, json, sys
from pathlib import Path
import torch
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.modelj_data import ModelJDataset, load_reference
dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:1")
tr, te = ModelJDataset(paths.modelj_data("SupViT"), "SupViT", 53, "train"), ModelJDataset(paths.modelj_data("SupViT"), "SupViT", 53, "test")
Wpre = load_reference(REPO / "references/SupViT.safetensors", "SupViT", tr.layer_name, tr.input_shape).double().flatten()
R = torch.stack([tr[i][0].double().flatten() for i in range(len(tr))]) - Wpre
T = torch.stack([te[i][0].double().flatten() for i in range(len(te))]) - Wpre
def meta(ds):
    out = []
    for p in ds.paths:
        with safe_open(str(p), "pt") as f:
            m = f.metadata() or {}
        out.append({"lr": float(m.get("learning_rate", "nan")), "epochs": int(float(m.get("epochs", "0") or 0)), "sched": m.get("lr_scheduler", "")})
    return out
MR, MT = meta(tr), meta(te)
def load(pat, key=None):
    rs = sorted([r for f in glob.glob(str(Z / "displacements" / pat)) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
    kk = key if key is not None else max(x for x in rs[0]["disp"] if isinstance(x, int))
    return (torch.stack([r["disp"][kk].double().flatten() for r in rs]), torch.stack([r["label"] for r in rs]).sum(1).long(),
            [r.get("hp") for r in rs])
M, kM, hpM = load("SupViT_mjk*.pt")
muR = R.mean(0)
def calib(P):
    s = R.norm(dim=1).mean() / P.norm(dim=1).mean(); return muR + s * (P - P.mean(0))
PK, kPK, _ = load("SupViT_plainkmix[0-9]*.pt", 200); PK, kPK = calib(PK[:400]), kPK[:400]
nrm = lambda A: (A / A.norm(dim=1, keepdim=True)).to(dev).float()
Xd = torch.cat([nrm(R), nrm(M)]); mud = Xd.mean(0)
_, Sd, Vd = torch.pca_lowrank(Xd - mud, q=10, center=False)
pd = lambda A: ((nrm(A) - mud) @ Vd[:, :2]).cpu().tolist()
# class-count axis from half of the mjk leaves (even positions), evaluated on the other half
g = torch.Generator().manual_seed(0); perm = torch.randperm(len(M), generator=g); fit, hold = perm[: len(M) // 2], perm[len(M) // 2:]
a = M[fit][kM[fit] == 90].mean(0) - M[fit][kM[fit] == 10].mean(0); a = a / a.norm()
pa = lambda A: (A @ a).tolist()
ad = nrm(M[fit][kM[fit] == 90]).mean(0) - nrm(M[fit][kM[fit] == 10]).mean(0); ad = ad / ad.norm()
pad = lambda A: (nrm(A) @ ad).cpu().tolist()   # direction-only class-count axis (removes lr-driven magnitude)
out = {"dir": {"explained": (Sd ** 2 / ((Xd - mud) ** 2).sum()).cpu().tolist()[:4], "modelj_train": pd(R), "modelj_test": pd(T), "mjk": pd(M)},
       "meta_train": MR, "meta_test": MT, "mjk_k": kM.tolist(), "mjk_hp": hpM,
       "axis": {"modelj_train": pa(R), "modelj_test": pa(T), "mjk_hold": pa(M[hold]), "mjk_hold_k": kM[hold].tolist(),
                "proxy": pa(PK), "proxy_k": kPK.tolist()},
       "axis_dir": {"modelj_train": pad(R), "modelj_test": pad(T), "mjk_hold": pad(M[hold]), "mjk_hold_k": kM[hold].tolist(),
                    "proxy": pad(PK), "proxy_k": kPK.tolist(), "mjk_hold_lr": [hpM[i]["lr"] for i in hold.tolist()]},
       "norm": {"modelj_train": R.norm(dim=1).tolist(), "mjk": M.norm(dim=1).tolist()}}
import numpy as np
ax = out["axis"]; h, hk = np.array(ax["mjk_hold"]), np.array(ax["mjk_hold_k"])
print("axis: ModelJ train mean/sd", np.mean(ax["modelj_train"]).round(3), np.std(ax["modelj_train"]).round(3))
for k in sorted(set(hk.tolist())):
    print(f"  held-out mjk k{k}: {h[hk == k].mean():.3f} ± {h[hk == k].std():.3f}")
pk, pkk = np.array(ax["proxy"]), np.array(ax["proxy_k"])
print("  proxy corr(axis, k) =", np.corrcoef(pk, pkk)[0, 1].round(3), " held-out mjk corr =", np.corrcoef(h, hk)[0, 1].round(3))
ax = out["axis_dir"]; h, hk = np.array(ax["mjk_hold"]), np.array(ax["mjk_hold_k"]); print("axis_dir: ModelJ train", np.mean(ax["modelj_train"]).round(3), np.std(ax["modelj_train"]).round(3), "test", np.mean(ax["modelj_test"]).round(3))
for k in sorted(set(hk.tolist())):
    print(f"  held-out mjk k{k}: {h[hk == k].mean():.3f} ± {h[hk == k].std():.3f}")
print("  proxy corr", np.corrcoef(ax["proxy"], ax["proxy_k"])[0, 1].round(3), " mjk corr", np.corrcoef(h, hk)[0, 1].round(3), " proxy range", np.round(np.percentile(ax["proxy"], [5, 95]), 3))
hl = np.array(ax["mjk_hold_lr"]); print("  corr(axis_dir, log lr) within held-out mjk:", np.corrcoef(h, np.log(hl))[0, 1].round(3))
lr = np.array([m["lr"] for m in MR]); d0 = np.array(out["dir"]["modelj_train"])[:, 0]
print("ModelJ dir-PC1 vs log lr corr:", np.corrcoef(d0, np.log(lr))[0, 1].round(3), " vs epochs:", np.corrcoef(d0, [m["epochs"] for m in MR])[0, 1].round(3))
(Z / "analysis/wspace").mkdir(parents=True, exist_ok=True)
json.dump(out, open(Z / "analysis/wspace/wspace_mj.json", "w"))
