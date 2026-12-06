"""ARC-source LoRA tree (app:arc): diagnostic -- is there ANY membership signal, and where?
The single-matrix R-DSProbe layer scan  sits at chance (~50%, majority 51%). Before blaming the zoo, test with a cheap,
architecture-free probe on ALL LoRA'd matrices: per matrix dW = 4 B A (256x1536), separable Gaussian sketch U^T dW V (24x24 = 576 feats,
a JL-type random projection computed as (U^T B)(A V), no 256x1536 materialisation), then linear kernel ridge regression per label
(lambda tuned on val, threshold 0). Feature variants: raw sketch, and per-matrix Frobenius-normalised sketch (removes the 100x lr range).
Conditions (real split train 0:400 / val 400:500 / test 500:700; proxies P0:700 train, P700:900 held-out):
  R->R, P->P (held-out proxies; does the fixed recipe carry signal?), P->R (transfer), R+P->R (augmentation), plus per-matrix R->R / P->P scans.
Metrics: mean per-label accuracy, mean per-label AUC, majority baseline. Usage: python llm/arc_sketch_probe.py DEVICE
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
ZA = paths.work() / "llm_arc"  # zoo written by llm/arc_lora_zoo.py
dev = sys.argv[1]
real, prox = {}, {}
for f in sorted(ZA.glob("real_*.pt")):
    for r in torch.load(f, weights_only=False):
        real[r["k"]] = r
for f in sorted(ZA.glob("proxy_*.pt")):
    for r in torch.load(f, weights_only=False):
        prox[r["k"]] = r
keys = sorted(next(iter(real.values()))["lora"].keys(), key=lambda s: (int(s.split(".")[0]), s))
print("real", len(real), "proxies", len(prox), "matrices", len(keys), flush=True)
g = torch.Generator().manual_seed(78)
p = 24
UV = {k: (torch.randn(256, p, generator=g), torch.randn(1536, p, generator=g)) for k in keys}


def feats(r):
    out, nrm = [], []
    for k in keys:
        A, B = r["lora"][k]; A = A.float(); B = B.float() * 4.0  # (r x in), (out x r)
        U, V = UV[k]
        if B.shape[0] != 256:  # safety for non-GQA shapes
            U = torch.randn(B.shape[0], p, generator=torch.Generator().manual_seed(hash(k) % 2**31))
        sk = (U.T @ B) @ (A @ V)  # p x p
        fn = torch.sqrt(torch.clamp(torch.trace((B.T @ B) @ (A @ A.T)), min=1e-20))
        out.append(sk.flatten()); nrm.append(fn)
    return torch.stack(out), torch.stack(nrm)  # [M, p*p], [M]


def build(d, ks):
    F, N, Y, H = [], [], [], []
    for k in ks:
        f, n = feats(d[k]); F.append(f); N.append(n); Y.append(torch.as_tensor(d[k]["member"]).float())
    return torch.stack(F), torch.stack(N), torch.stack(Y)


rk = sorted(real); pk = sorted(prox)
FR, NR, YR = build(real, rk); FP, NP, YP = build(prox, pk)
print("label rate real", YR.mean().item(), "proxy", YP.mean().item(), "per-label real", [round(x, 2) for x in YR.mean(0).tolist()], flush=True)
print("median ||dW|| real", NR.median().item(), "proxy", NP.median().item(), flush=True)
idx = {"Rtr": list(range(0, 400)), "Rva": list(range(400, 500)), "Rte": list(range(500, min(700, len(rk)))),
       "Ptr": list(range(0, 700)), "Pte": list(range(700, len(pk)))}


def variant(F, N, kind):
    return F if kind == "raw" else F / N[..., None]


def auc(s, y):
    pos, neg = s[y > 0.5], s[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return ((pos[:, None] > neg[None, :]).float().mean() + 0.5 * (pos[:, None] == neg[None, :]).float().mean()).item()


def krr(Xtr, Ytr, Xva, Yva, Xte, Yte):
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    Xtr, Xva, Xte = [((x - mu) / sd).to(dev) for x in (Xtr, Xva, Xte)]
    ym = Ytr.mean(0).to(dev); Yc = (Ytr.to(dev) - ym)
    K = Xtr @ Xtr.T; Kva = Xva @ Xtr.T; Kte = Xte @ Xtr.T
    best = None
    for lam in [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]:
        a = torch.linalg.solve(K + lam * K.trace() / len(K) * 1e-3 * torch.eye(len(K), device=dev), Yc)
        acc = (((Kva @ a + ym) > 0.5).float() == Yva.to(dev)).float().mean().item()
        if best is None or acc > best[0]:
            best = (acc, lam, a)
    acc_va, lam, a = best
    S = (Kte @ a + ym).cpu()
    acc = ((S > 0.5).float() == Yte).float().mean().item() * 100
    aucs = [auc(S[:, j], Yte[:, j]) for j in range(Yte.shape[1])]
    aucs = [x for x in aucs if x == x]
    maj = ((Ytr.mean(0) > 0.5).float() == Yte).float().mean().item() * 100
    return dict(acc=round(acc, 2), auc=round(100 * sum(aucs) / len(aucs), 2), maj=round(maj, 2), val=round(100 * acc_va, 2), lam=lam,
                per_label_auc=[round(100 * x, 1) for x in aucs])


res = {}
for kind in ["raw", "norm"]:
    XR = variant(FR, NR, kind).flatten(1); XP = variant(FP, NP, kind).flatten(1)
    # mean-match proxies to the real train pool (linear => same as calibrating dW then sketching)
    muR = XR[idx["Rtr"]].mean(0); muP = XP[idx["Ptr"]].mean(0)
    s = (XR[idx["Rtr"]] - muR).norm(dim=1).mean() / (XP[idx["Ptr"]] - muP).norm(dim=1).mean()
    XPc = muR + s * (XP - muP)
    R = lambda n: (XR[n], YR[n])
    tr, va, te = R(idx["Rtr"]), R(idx["Rva"]), R(idx["Rte"])
    res[f"{kind}/R->R"] = krr(*tr, *va, *te)
    res[f"{kind}/R100->R"] = krr(XR[:100], YR[:100], *va, *te)
    res[f"{kind}/P->P"] = krr(XP[idx["Ptr"][:600]], YP[idx["Ptr"][:600]], XP[600:700], YP[600:700], XP[idx["Pte"]], YP[idx["Pte"]])
    res[f"{kind}/P->R"] = krr(XPc[idx["Ptr"]], YP[idx["Ptr"]], *va, *te)
    res[f"{kind}/R+P->R"] = krr(torch.cat([tr[0], XPc[idx["Ptr"]]]), torch.cat([tr[1], YP[idx["Ptr"]]]), *va, *te)
    res[f"{kind}/R100+P->R"] = krr(torch.cat([XR[:100], XPc[idx["Ptr"]]]), torch.cat([YR[:100], YP[idx["Ptr"]]]), *va, *te)
    for c in ["R->R", "R100->R", "P->P", "P->R", "R+P->R", "R100+P->R"]:
        r = res[f"{kind}/{c}"]; print(f"RESULT {kind} {c}: acc {r['acc']} auc {r['auc']} maj {r['maj']} (val {r['val']}, lam {r['lam']})", flush=True)
# per-matrix scan (normalised features)
F2R, F2P = FR / NR[..., None], FP / NP[..., None]
for m, k in enumerate(keys):
    a = krr(F2R[idx["Rtr"], m], YR[idx["Rtr"]], F2R[idx["Rva"], m], YR[idx["Rva"]], F2R[idx["Rte"], m], YR[idx["Rte"]])
    b = krr(F2P[:600, m], YP[:600], F2P[600:700, m], YP[600:700], F2P[700:, m], YP[700:])
    res[f"layer/{k}"] = dict(RR_auc=a["auc"], RR_acc=a["acc"], PP_auc=b["auc"], PP_acc=b["acc"])
    print(f"LAYER {k}: R->R auc {a['auc']} acc {a['acc']} | P->P auc {b['auc']} acc {b['acc']}", flush=True)
# does lr explain signal? R->R AUC split by real-leaf lr tercile (norm features, trained on all real train)
hp = [real[k]["hp"] for k in rk]
res["hp_example"] = str(hp[0])
json.dump(res, open(ZA / "sketch_probe.json", "w"), indent=1)
print("saved", flush=True)
