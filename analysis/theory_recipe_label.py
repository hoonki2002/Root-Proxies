"""Theory measurements (tab:theory_size, tab:theory_shortcut): first-order model of the displacement.
M1  Model-J train leaves: does the dominant variance follow the effective step budget tau = sum_t lr_t (first order: dW ~ tau*(rbar+l_S))?
    PC1 score vs lr / tau / log tau, cos(PC1, mean displacement), cos(PC1, W0) (decoupled weight decay pulls along -W0),
    variance explained by a rank-1 tau model.
M2  Real-leaf retrieval (SupViT_rret proxies): per-leaf own cosine vs the leaf lr / tau (second-order deviation grows with tau).
M4  Shortcut geometry (Obs. shortcut): count direction a from plainkmix (k varies, full data) and data direction b from the paired
    pfrmix proxies (same subsets and seeds, only the fraction differs); cos(a,b); share of a,b on the common direction; linear ridge
    read-outs fitted on k-only vs k+fraction pools, bias on held-out pfrmix and on the real-style evfr leaves.
Usage: python analysis/theory_recipe_label.py DEVICE PARTS TREE -> $RP_WORK/analysis/theory/theory_{TREE}.json"""
import glob, json, sys, math
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.modelj_data import ModelJDataset, load_reference
dev = torch.device(sys.argv[1]); out = {}; (Z / "analysis/theory").mkdir(parents=True, exist_ok=True)
PARTS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["M1", "M2", "M4"]
TREE = sys.argv[3] if len(sys.argv) > 3 else "SupViT"
LAY = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[TREE]; DATA = paths.modelj_data(TREE)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[TREE]
RSTEPS = {"SupViT": (50, 100, 200), "DINO": (50, 100), "MAE": (50, 100), "ResNet": (58, 117)}[TREE]
KPOOL = {"SupViT": "plainkmix", "MAE": "plkmix", "DINO": "pkmixL"}.get(TREE)
tr = ModelJDataset(DATA, TREE, LAY, "train")
W0 = load_reference(REPO / "references" / REF, TREE, tr.layer_name, tr.input_shape).float().flatten().to(dev)
R = torch.stack([tr[i][0].float().flatten() for i in range(len(tr))]).to(dev) - W0
meta = []
for p in tr.paths:
    with safe_open(str(p), "pt") as f:
        meta.append(f.metadata() or {})
print("meta keys", sorted(meta[0].keys()), flush=True)
fl = lambda v: float(v) if v not in (None, "") else float("nan")
lr = np.array([fl(m.get("learning_rate")) for m in meta]); ep = np.array([fl(m.get("epochs")) for m in meta])
sch = [m.get("lr_scheduler", "") for m in meta]; wd = np.array([fl(m.get("weight_decay")) for m in meta])
print("schedulers", {s: sch.count(s) for s in set(sch)}, flush=True)
FAC = {"constant": 1.0, "constant_with_warmup": 0.95, "linear": 0.5, "cosine": 0.5, "polynomial": 0.5, "cosine_with_restarts": 0.5}
tau = lr * ep * 333 * np.array([FAC.get(s, float("nan")) for s in sch])


def cor(a, b):
    s = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[s], b[s])[0, 1])


c1 = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
mu = R.mean(0); Rc = R - mu
if "M1" in PARTS:
    U, S, V = torch.pca_lowrank(Rc, q=10, center=False); sc = (Rc @ V[:, 0]).cpu().numpy()
    v1 = V[:, 0] * (1 if cor(sc, lr) >= 0 else -1); sc = sc * (1 if cor(sc, lr) >= 0 else -1)
    nr = R.norm(dim=1).cpu().numpy(); tot = float((Rc ** 2).sum())
    ok = np.isfinite(tau); okt = torch.tensor(ok, device=dev); t = torch.tensor(np.where(ok, tau, 0), device=dev, dtype=torch.float32)
    r = (t[:, None] * R).sum(0) / (t ** 2).sum(); res = R - t[:, None] * r
    r2_tau = 1 - float(((res[okt] - res[okt].mean(0)) ** 2).sum()) / float(((R[okt] - R[okt].mean(0)) ** 2).sum())
    out["M1"] = {"explained_pc": (S ** 2 / tot).cpu().tolist()[:5], "corr_pc1_lr": cor(sc, lr), "corr_pc1_tau": cor(sc, tau),
                 "corr_pc1_logtau": cor(sc, np.log(tau)), "corr_pc1_loglr": cor(sc, np.log(lr)), "corr_pc1_epochs": cor(sc, ep), "corr_pc1_wd": cor(sc, wd),
                 "corr_norm_tau": cor(nr, tau), "corr_norm_lr": cor(nr, lr), "corr_norm_logtau": cor(nr, np.log(tau)),
                 "cos_pc1_mean": c1(v1, mu), "cos_pc1_W0": c1(v1, W0), "cos_mean_W0": c1(mu, W0), "r2_rank1_tau_model": r2_tau,
                 "n_tau_finite": int(ok.sum()), "schedulers": {s: sch.count(s) for s in set(sch)},
                 "per_leaf": {"lr": lr.tolist(), "tau": tau.tolist(), "pc1": sc.tolist(), "norm": nr.tolist()}}
    print("M1", json.dumps({k: v for k, v in out["M1"].items() if k != "per_leaf"}), flush=True)
nrm = lambda A: torch.nn.functional.normalize(A - A.mean(0), dim=1)
if "M2" in PARTS:
    recs = sorted([x for f in glob.glob(str(Z / f"displacements/{TREE}_rret[0-9]*.pt")) for x in torch.load(f, weights_only=False)], key=lambda x: x["leaf_pos"])
    order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0)).tolist(); n = len(recs); Fi = order[:n]; F = R[Fi]
    m2 = {}
    for st in RSTEPS:
        P = torch.stack([x["disp"][st].float().flatten() for x in recs]).to(dev); C = nrm(P) @ nrm(F).T; own = C.diag()
        rank = (C > own[:, None]).sum(1).cpu().numpy(); own = own.cpu().numpy(); l, ta = lr[Fi], tau[Fi]
        bins = {}
        for lo, hi in [(0, 6e-5), (6e-5, 1.5e-4), (1.5e-4, 1)]:
            s = (l >= lo) & (l < hi); bins[f"lr[{lo},{hi})"] = {"n": int(s.sum()), "own_cos": float(own[s].mean()), "top1": float((rank[s] == 0).mean() * 100)}
        q = np.nanquantile(ta, [1 / 3, 2 / 3]); tb = {}
        for name, s in [("tau_low", ta <= q[0]), ("tau_mid", (ta > q[0]) & (ta <= q[1])), ("tau_high", ta > q[1])]:
            tb[name] = {"n": int(s.sum()), "own_cos": float(own[s].mean()), "top1": float((rank[s] == 0).mean() * 100)}
        m2[st] = {"corr_owncos_lr": cor(own, l), "corr_owncos_tau": cor(own, ta), "corr_owncos_logtau": cor(own, np.log(ta)), "by_lr": bins, "by_tau": tb,
                  "tau_cuts": q.tolist()}
    out["M2"] = m2; print("M2", json.dumps(m2), flush=True)


def load(pat, key):
    rs = sorted([x for f in glob.glob(str(Z / "displacements" / pat)) for x in torch.load(f, weights_only=False)], key=lambda x: x["leaf_pos"])
    return rs, torch.stack([x["disp"][key].float().flatten() for x in rs]).to(dev)


def maxkey(pat):
    f = sorted(glob.glob(str(Z / "displacements" / pat)))[0]; return max(x for x in torch.load(f, weights_only=False)[0]["disp"] if isinstance(x, int))


if "M4" in PARTS and KPOOL:
    sk = maxkey(f"{TREE}_pfrmix[0-9]*.pt"); print("M4 step", sk, flush=True)
    rk, K = load(f"{TREE}_{KPOOL}[0-9]*.pt", sk); rf, Fr = load(f"{TREE}_pfrmix[0-9]*.pt", sk)
    nk = min(400, len(rk), len(rf)); rk, K, rf, Fr = rk[:nk], K[:nk], rf[:nk], Fr[:nk]
    paired = all(bool((x["label"] == y["label"]).all()) for x, y in zip(rk, rf)); print("paired", paired, nk, flush=True)
    k = torch.tensor([float(x["label"].sum()) for x in rk], device=dev); kf = torch.tensor([float(x["label"].sum()) for x in rf], device=dev)
    lf = torch.tensor([math.log(x["frac"]) for x in rf], device=dev)
    kc = k - k.mean(); a = ((K - K.mean(0)) * kc[:, None]).sum(0) / (kc ** 2).sum()
    D = Fr - K; lfc = lf - lf.mean(); b = ((D - D.mean(0)) * lfc[:, None]).sum(0) / (lfc ** 2).sum()
    rbar = K.mean(0)
    out["M4"] = {"n": nk, "paired": paired, "cos_a_b": c1(a, b), "cos_a_rbar": c1(a, rbar), "cos_b_rbar": c1(b, rbar), "cos_a_mjmean": c1(a, mu), "cos_b_mjmean": c1(b, mu),
                 "norm_a": float(a.norm()), "norm_b": float(b.norm()), "minnorm_shortcut_classes_per_logf": float((a @ b) / (a @ a)),
                 "corr_norm_k": float(np.corrcoef(K.norm(dim=1).cpu(), k.cpu())[0, 1]),
                 "corr_dnorm_logf_paired": float(np.corrcoef((Fr.norm(dim=1) - K.norm(dim=1)).cpu(), lf.cpu())[0, 1])}

    def ridge(X, yv, lam):
        m = X.mean(0); Xc = X - m; G = Xc @ Xc.T
        alpha = torch.linalg.solve(G + lam * G.trace() / len(G) * torch.eye(len(G), device=dev), yv - yv.mean())
        w = Xc.T @ alpha; return lambda Q: (Q - m) @ w + yv.mean()
    evfr = {}
    for c, f in zip("ABCDE", (0.02, 0.05, 0.10, 0.25, 1.0)):
        try:
            _, E = load(f"{TREE}_evfr{c}[0-9]*.pt", maxkey(f"{TREE}_evfr{c}[0-9]*.pt")); evfr[f] = E
        except Exception as e:
            print("evfr", c, repr(e), flush=True)
    half = torch.arange(nk, device=dev) % 2 == 0; res = {}
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        fk = ridge(K[half], k[half], lam); fkf = ridge(torch.cat([K[half], Fr[half]]), torch.cat([k[half], kf[half]]), lam)
        row = {}
        for name, fn in (("k_only", fk), ("k_and_frac", fkf)):
            e_full = fn(K[~half]) - k[~half]; e_fr = fn(Fr[~half]) - kf[~half]; l2 = lf[~half] - lf[~half].mean()
            sl = float(((e_fr - e_full) * l2).sum() / (l2 ** 2).sum()); low = lf[~half] < math.log(0.1)
            rr = {"rmse_full": float(e_full.pow(2).mean().sqrt()), "rmse_frac": float(e_fr.pow(2).mean().sqrt()), "bias_slope_per_logf": sl,
                  "bias_lowfrac": float((e_fr - e_full)[low].mean()), "predicted_minnorm_lowfrac": float((a @ b) / (a @ a) * (lf[~half][low].mean())) }
            if evfr:
                ref = evfr[1.0]; s = K.norm(dim=1).mean() / ref.norm(dim=1).mean()
                rr["evfr_bias"] = {str(f): float(fn(K.mean(0) + s * (E - ref.mean(0))).mean() - 50) for f, E in evfr.items()}
            row[name] = rr
        res[str(lam)] = row
    out["M4"]["ridge"] = res; print("M4", json.dumps(out["M4"]), flush=True)
p = Z / f"analysis/theory/theory_{TREE}.json"; old = json.load(open(p)) if p.exists() else {}; old.update(out); json.dump(old, open(p, "w"), indent=1)
