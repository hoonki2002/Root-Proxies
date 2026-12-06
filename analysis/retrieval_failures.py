"""Which real Model-J leaves are NOT retrieved by their proxy? Rank vs leaf metadata (lr, epochs, test acc)."""
import glob, sys, json
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.modelj_data import ModelJDataset, load_reference
for T, st in [("DINO", 100), ("MAE", 100), ("SupViT", 100), ("ResNet", 117)]:
    L = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[T]; DATA = paths.modelj_data(T)
    REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[T]
    recs = sorted([r for f in glob.glob(str(Z / f"displacements/{T}_rret[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
    n = len(recs); ds = ModelJDataset(DATA, T, L, "train"); order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()
    W0 = load_reference(REPO / "references" / REF, T, ds.layer_name, ds.input_shape).double()
    F = torch.stack([ds[order[i]][0] for i in range(n)]).double().flatten(1) - W0.flatten()
    P = torch.stack([r["disp"][st].double().flatten() for r in recs])
    nrm = lambda A: torch.nn.functional.normalize(A - A.mean(0), dim=1)
    C = nrm(P) @ nrm(F).T; rank = (C > C.diag()[:, None]).sum(1).numpy(); ok = rank == 0
    meta = []
    for i in range(n):
        p = ds.paths[order[i]]
        try: m = safe_open(str(p), "pt").metadata()
        except Exception: m = {}
        meta.append(m)
    def col(k, f=float): return np.array([f(m.get(k, "nan")) if m.get(k) not in (None, "None") else np.nan for m in meta])
    lr, ep, acc = col("learning_rate"), col("epochs"), col("best_checkpoint_test_accuracy")
    nF = F.norm(dim=1).numpy()
    print(T, "n", n, "top1", ok.mean())
    for name, v in [("lr", lr), ("epochs", ep), ("test_acc", acc), ("normF", nF)]:
        if np.isnan(v).all(): continue
        print(f"  {name:8s} retrieved mean {np.nanmean(v[ok]):.4g}  missed mean {np.nanmean(v[~ok]):.4g}" if (~ok).any() else f"  {name} all ok")
    if not np.isnan(lr).all():
        for u in np.unique(lr[~np.isnan(lr)]): print(f"    lr {u:.0e}: {ok[lr == u].mean()*100:.0f}% of {int((lr == u).sum())}")
    if not np.isnan(acc).all():
        q = np.quantile(acc, [0, .25, .5, .75, 1])
        for j in range(4): msk = (acc >= q[j]) & (acc <= q[j + 1]); print(f"    acc [{q[j]:.2f},{q[j+1]:.2f}]: {ok[msk].mean()*100:.0f}%")
