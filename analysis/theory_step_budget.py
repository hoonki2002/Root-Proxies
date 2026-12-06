"""Theory (fig:theory b,c): tau-equivalence and large tau, on the step-budget proxies (tau2x, tau4x, tau4L, tau8L).
Configs share the class subsets and training seeds of SupViT_rret (first 100 subsets): (lr multiplier, saved steps)
  rret x1 (50,100,200) | tau2x x2 (25,50,100) | tau4x x4 (12,25,50) | tau4L x4 (50,100,200) | tau8L x8 (50,100,200); tau = mult*steps.
First-order prediction: displacements depend on (lr, steps) only through tau, up to O(tau^2); the label part (mean-removed over the
100 subsets) of two configs with equal tau agrees, and the agreement with small-tau proxies and the retrieval of real leaves fall as tau grows.
Reports for every (config, step) point: tau, mean norm, label-part cosine with every other point (same subset), top-1 retrieval of the
real Model-J leaf among the first 100 training leaves (by recipe tercile of the leaf lr).
Usage: python analysis/theory_step_budget.py DEVICE [TREE] -> $RP_WORK/analysis/theory/tau_{TREE}.json (DINO: first 50 subsets, local runs)"""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.modelj_data import ModelJDataset, load_reference
dev = torch.device(sys.argv[1]); TREE = sys.argv[2] if len(sys.argv) > 2 else "SupViT"; N = {"SupViT": 100, "DINO": 50, "MAE": 100}[TREE]
CFG = {"SupViT": {"tau05": (0.5, (100, 200, 400)), "rret": (1, (50, 100, 200)), "tau2x": (2, (25, 50, 100)), "tau4x": (4, (12, 25, 50)),
                  "tau4L": (4, (50, 100, 200)), "tau8L": (8, (50, 100, 200)), "tau16L": (16, (25, 50, 100))},
       "DINO": {"tau05": (0.5, (50, 100, 200)), "rret": (1, (50, 100)), "tau125": (1.25, (25, 50, 100)), "tau150": (1.5, (25, 50, 100)), "tau2x": (2, (12, 25, 50)), "tau4L": (4, (25, 50, 100)), "tau8L": (8, (25, 50, 100))}}
CFG["MAE"] = {k: v for k, v in CFG["DINO"].items() if k not in ("tau125", "tau150")}; CFG = CFG[TREE]
LAY = {"SupViT": 53, "DINO": 47, "MAE": 65}[TREE]; REF = {"SupViT": "SupViT.safetensors", "DINO": "DINO.bin", "MAE": "MAE.safetensors"}[TREE]
tr = ModelJDataset(paths.modelj_data(TREE), TREE, LAY, "train")
W0 = load_reference(REPO / "references" / REF, TREE, tr.layer_name, tr.input_shape).float().flatten().to(dev)
order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0)).tolist()[:N]
F = torch.stack([tr[i][0].float().flatten() for i in order]).to(dev) - W0; YF = torch.stack([tr[i][1].float() for i in order])
lr = []
for i in order:
    with safe_open(str(tr.paths[i]), "pt") as f:
        lr.append(float((f.metadata() or {}).get("learning_rate", "nan")))
lr = np.array(lr); terc = {"low": lr < 6e-5, "mid": (lr >= 6e-5) & (lr < 1.5e-4), "high": lr >= 1.5e-4}
nrm = lambda A: torch.nn.functional.normalize(A - A.mean(0), dim=1)
pts = {}
for name, (mult, steps) in CFG.items():
    rs = sorted([x for f in glob.glob(str(Z / f"displacements/{TREE}_{name}[0-9]*.pt")) for x in torch.load(f, weights_only=False)], key=lambda x: x["leaf_pos"])[:N]
    if len(rs) < N or [x["leaf_pos"] for x in rs] != list(range(N)):
        print("skip", name, len(rs), flush=True); continue
    assert all(bool((x["label"].float() == YF[j]).all()) for j, x in enumerate(rs))
    for st in steps:
        pts[f"{name}@{st}"] = (mult * st, torch.stack([x["disp"][st].float().flatten() for x in rs]).to(dev))
out = {"points": {}, "label_cos": {}, "raw_cos": {}}
Fn = nrm(F)
for key, (tau, P) in pts.items():
    C = nrm(P) @ Fn.T; own = C.diag(); rank = (C > own[:, None]).sum(1).cpu().numpy()
    out["points"][key] = {"tau": tau, "norm": float(P.norm(dim=1).mean()), "top1": float((rank == 0).mean() * 100), "own_cos": float(own.mean()),
                          "top1_by_lr": {t: float((rank[s] == 0).mean() * 100) for t, s in terc.items()}}
keys = list(pts)
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        A, B = pts[a][1], pts[b][1]
        out["label_cos"][f"{a}|{b}"] = float((nrm(A) * nrm(B)).sum(1).mean())
        out["raw_cos"][f"{a}|{b}"] = float(torch.nn.functional.cosine_similarity(A, B, dim=1).mean())
# Two-way decomposition over (config point c, subset S): X[c,S] = R_c + s_c * L_S + E. R_c: recipe component (mean over subsets);
# L_S: label component shared by all configs (scaled per config); E: config-specific label part (interaction). Shares of the total
# sum of squares (around the grand mean); control: subsets shuffled independently per config (no shared label component).
def decomp(sel, shuffle=False):
    X = torch.stack([pts[k][1] for k in sel])                       # C x N x D
    if shuffle:
        g = torch.Generator().manual_seed(0); X = torch.stack([x[torch.randperm(N, generator=g)] for x in X])
    tot = float(((X - X.mean((0, 1))) ** 2).sum()); Rc = X.mean(1, keepdim=True); Xc = X - Rc
    s = Xc.flatten(1).norm(dim=1); s = s / s.mean()
    for _ in range(20):
        L = (s[:, None, None] * Xc).sum(0) / (s ** 2).sum(); s = (Xc * L).sum((1, 2)) / (L ** 2).sum()
    E = Xc - s[:, None, None] * L
    return {"points": sel, "recipe_share": float(((Rc - X.mean((0, 1))) ** 2).sum() * N / tot), "shared_label_share": float(((s[:, None, None] * L) ** 2).sum() / tot),
            "interaction_share": float((E ** 2).sum() / tot), "scales": s.tolist()}
eq = [k for k in (("tau05@400", "rret@200", "tau2x@100", "tau4x@50") if TREE == "SupViT" else ("tau05@200", "rret@100", "tau2x@50")) if k in pts]
out["decomp"] = {"equal_tau200": decomp(eq), "equal_tau200_shuffled": decomp(eq, True), "all": decomp(keys), "all_shuffled": decomp(keys, True),
                 "equal_steps_lr1_4_8": decomp([k for k in (("rret@200", "tau4L@200", "tau8L@200") if TREE == "SupViT" else ("rret@100", "tau4L@100", "tau8L@100")) if k in pts])}
print("decomp", json.dumps(out["decomp"]), flush=True)
for k, v in out["points"].items():
    print(k, json.dumps(v), flush=True)
for k in sorted(out["label_cos"], key=lambda s: -out["label_cos"][s])[:60]:
    print(f"{k:28s} label {out['label_cos'][k]:.3f} raw {out['raw_cos'][k]:.3f}", flush=True)
(Z / "analysis/theory").mkdir(parents=True, exist_ok=True)
json.dump(out, open(Z / f"analysis/theory/tau_{TREE}.json", "w"), indent=1)
