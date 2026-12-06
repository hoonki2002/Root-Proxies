"""Diagnostic proxies (tab:diag, tab:diag23): count bias of trained probes on held-out proxies that vary one axis.
Held-out diagnostic proxies (never in any training pool) vary one axis (data fraction or class imbalance) at known labels.
They are calibrated label-free like every pool (eq. calib: mu_R and s from the real training leaves, mu_P from the diagnostic pool itself)
and fed to existing probes. Reported per probe: accuracy and predicted-positive error (pp - k) per axis bin, and the slope of (pp - k)
against log(axis). Compared afterwards with the same probes on real shifted leaves (frac / imbalance sets).
Usage: python analysis/diagnostic_bias.py DEVICE TREE DIAGPREFIX AXIS STEP COND [COND ...]  -> $RP_WORK/diagnostics/{TREE}_{DIAGPREFIX}.json
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.experiments import Job, configurations  # noqa
from dsprobe.models import build_model  # noqa
from dsprobe.modelj_data import ModelJDataset, load_reference  # noqa

dev, T, PRE, AXIS, STEP, conds = torch.device(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6:]
L = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[T]
DATA = paths.modelj_data(T)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[T]
tr = ModelJDataset(DATA, T, L, "train"); SHAPE = tr.input_shape
W0 = load_reference(REPO / "references" / REF, T, tr.layer_name, SHAPE).double()
R = torch.stack([tr[i][0].double() for i in range(len(tr))]) - W0
muR = R.mean(0); nR = (R - muR).flatten(1).norm(dim=1).mean(); del R
recs = sorted([r for f in glob.glob(str(Z / f"displacements/{PRE}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
P = torch.stack([r["disp"][STEP].double().view(SHAPE) for r in recs]); muP = P.mean(0); s = nR / (P - muP).flatten(1).norm(dim=1).mean()
import os
CALREF = os.environ.get("CALREF")  # PREFIX:STEP:N -> mu_P and s from a standard (unshifted) proxy pool, so axis-induced shifts survive calibration
if CALREF:
    cp, cs, cn = CALREF.split(":")
    rr = sorted([r for f in glob.glob(str(Z / f"displacements/{cp}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])[:int(cn)]
    Q = torch.stack([r["disp"][int(cs)].double().view(SHAPE) for r in rr]); muP = Q.mean(0); s = nR / (Q - muP).flatten(1).norm(dim=1).mean(); del Q
X = (W0 + muR + s * (P - muP)).float(); Y = torch.stack([r["label"].float() for r in recs]); K = Y.sum(1)
ax = np.array([r[AXIS] for r in recs], dtype=float); lax = np.log(ax)
bins = np.quantile(lax, [0, 1 / 3, 2 / 3, 1]); b = np.clip(np.digitize(lax, bins[1:-1]), 0, 2)
job = Job("membership", T, L, "r_dsprobe", 1); out = {"tree": T, "diag": PRE, "axis": AXIS, "n": len(recs), "s": float(s),
                                                       "bin_edges": np.exp(bins).tolist(), "probes": {}}
for cond in conds:
    st = torch.load(Z / f"probes/state_{T}_{cond}.pt", weights_only=False)
    mcfg, _ = configurations(job, SHAPE, epochs=500, eval_every=25)
    m = build_model(mcfg, reference=torch.zeros(SHAPE)); m.load_state_dict(st["state"]); m.to(dev).eval()
    with torch.no_grad():
        lg = torch.cat([m(X[i:i + 64].to(dev)).float().cpu() for i in range(0, len(X), 64)])
    pp = (lg > 0).float().sum(1); acc = 100 * ((lg > 0).float() == Y).float().mean(1); err = (pp - K).numpy()
    slope = float(np.polyfit(lax, err, 1)[0])
    out["probes"][cond] = {"acc": acc.mean().item(), "pp_err": float(err.mean()), "slope_pp_err_per_log": slope,
                           "bins": [{"acc": acc[b == j].mean().item(), "pp_err": float(err[b == j].mean())} for j in range(3)]}
    print(cond, json.dumps(out["probes"][cond]), flush=True)
Path(Z / "diagnostics").mkdir(exist_ok=True); json.dump(out, open(Z / f"diagnostics/{T}_{PRE}{'_ref' if CALREF else ''}.json", "w"), indent=1)
