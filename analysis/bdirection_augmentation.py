"""Shift full-data mixed-k proxies along the measured data-fraction direction b (tab:baug; Observation 'linear model of shortcuts').
Measure how the displacement responds to the image fraction from paired proxies (pfrmix_i vs plainkmix_i: same label set and seed, only the
fraction f differs), then synthesise "less-data" copies of the full-data mixed-k proxies with fresh f ~ logU[0.02,1], label unchanged.
Response models fitted on the first NPAIR pairs (D_i = F_i - K_i, l_i = log f_i, zero at f = 1):
  b     additive (the linear model of Obs. shortcut):          D_i ~ l_i b                      -> aug_i = K_i + l b
  mult  per-leaf scale + additive:                            D_i ~ l_i (gamma K_i + b')       -> aug_i = (1 + gamma l) K_i + l b'
  scale per-leaf scale only (norm augmentation along K_i):    D_i ~ l_i gamma K_i              -> aug_i = (1 + gamma l) K_i
  rand  control: the perturbation of `mult` replaced by a random Gaussian vector of the same norm (per proxy)
  brand control for `b`: a random Gaussian direction with the norm of b (same shift size along a wrong direction)
  noise `mult` plus an isotropic Gaussian part that restores the norm the real pairs show at that fraction (less data shrinks the shared
        part along K_i, but the displacement keeps most of its norm in pair-specific directions)
Writes $RP_WORK/displacements/{OUT}0000-0399.pt with disp {200: ...} (raw displacement space; rootproxies.build_training_set calibrates it like any proxy, globally).
Usage: python analysis/bdirection_augmentation.py TREE MODE NPAIR OUT [KPOOL] [STEP]
"""
import glob, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z = paths.work()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/)
T, MODE, NPAIR, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
KPOOL = sys.argv[5] if len(sys.argv) > 5 else "plainkmix"
STEP = int(sys.argv[6]) if len(sys.argv) > 6 else 200


def load(pre, n=400):
    rs = sorted([x for f in glob.glob(str(Z / f"displacements/{pre}[0-9]*.pt")) for x in torch.load(f, weights_only=False)], key=lambda x: x["leaf_pos"])[:n]
    assert [x["leaf_pos"] for x in rs] == list(range(n)), (pre, len(rs))
    return rs


rk, rf = load(f"{T}_{KPOOL}"), load(f"{T}_pfrmix")
assert all(bool((x["label"] == y["label"]).all()) for x, y in zip(rk, rf)), "pools not paired"
fs = [y["frac"] for y in rf]
K = torch.stack([x["disp"][STEP].float().flatten() for x in rk])
F = torch.stack([y["disp"][STEP].float().flatten() for y in rf])
lf = torch.tensor([math.log(f) for f in fs])
D, l, Kp = (F - K)[:NPAIR], lf[:NPAIR], K[:NPAIR]
tot = D.pow(2).sum()
# additive fit
b_add = (D * l[:, None]).sum(0) / (l ** 2).sum()
r_add = (D - l[:, None] * b_add).pow(2).sum() / tot
# scale + additive fit (closed form)
U = l[:, None] * Kp; Dw = (D * l[:, None]).sum(0) / (l ** 2).sum(); Uw = (U * l[:, None]).sum(0) / (l ** 2).sum()
Dc, Uc = D - l[:, None] * Dw, U - l[:, None] * Uw
gamma = float((Dc * Uc).sum() / Uc.pow(2).sum()); b_mult = Dw - gamma * Uw
r_mult = (D - gamma * U - l[:, None] * b_mult).pow(2).sum() / tot
# scale only
gamma_s = float((D * U).sum() / U.pow(2).sum()); r_scale = (D - gamma_s * U).pow(2).sum() / tot
print(f"fit on {NPAIR} pairs: resid additive {float(r_add):.4f} | scale+add {float(r_mult):.4f} (gamma {gamma:.4f}) | scale {float(r_scale):.4f} (gamma {gamma_s:.4f}) "
      f"|b_add| {b_add.norm():.4f} |b'| {b_mult.norm():.4f} mean|K| {K.norm(dim=1).mean():.4f}", flush=True)
g = torch.Generator().manual_seed(120_000 + NPAIR + {"b": 0, "mult": 1, "scale": 2, "rand": 3, "noise": 4, "brand": 5}[MODE])
rho = F[:NPAIR].norm(dim=1) / Kp.norm(dim=1); rho1 = float(((rho - 1) * l).sum() / (l ** 2).sum())  # norm ratio ~ 1 + rho1 * l
cosFK = torch.nn.functional.cosine_similarity(F[:NPAIR], Kp, dim=1)
for lo_, hi_ in [(-4, -3), (-3, -2), (-2, -1), (-1, 0.01)]:
    m = (l >= lo_) & (l < hi_); print(f"  log f in [{lo_},{hi_}): n={int(m.sum())} cos(F,K)={cosFK[m].mean():.3f} |F|/|K|={rho[m].mean():.3f}", flush=True)
lnew = math.log(0.02) * torch.rand(len(rk), generator=g)  # log f ~ U[log 0.02, 0]
if MODE == "b":
    P = lnew[:, None] * b_add[None]
elif MODE == "brand":
    r = torch.randn(b_add.shape, generator=g); P = lnew[:, None] * (r / r.norm() * b_add.norm())[None]
elif MODE == "scale":
    P = gamma_s * lnew[:, None] * K
else:
    P = gamma * lnew[:, None] * K + lnew[:, None] * b_mult[None]
    if MODE == "rand":
        R = torch.randn(P.shape, generator=g); P = R / R.norm(dim=1, keepdim=True) * P.norm(dim=1, keepdim=True)
    elif MODE == "noise":
        base = K + P; tgt = K.norm(dim=1) * (1 + rho1 * lnew); extra = (tgt ** 2 - base.norm(dim=1) ** 2).clamp(min=0).sqrt()
        R = torch.randn(P.shape, generator=g); P = P + R / R.norm(dim=1, keepdim=True) * extra[:, None]
A = K + P
shape = rk[0]["disp"][STEP].shape
recs = [{"leaf_pos": i, "label": x["label"], "disp": {200: A[i].view(shape).half()}, "frac_synth": float(math.exp(lnew[i])), "aug": f"{MODE}{NPAIR}"}
        for i, x in enumerate(rk)]
torch.save(recs, Z / f"displacements/{OUT}0000-{len(recs) - 1:04d}.pt")
lo = lnew < math.log(0.05); flo = lf < math.log(0.05)
print(f"saved {OUT}: mode={MODE} mean|aug| {A.norm(dim=1).mean():.4f} | f<5%: |aug| {A[lo].norm(dim=1).mean():.4f} vs real pfrmix |F| {F[flo].norm(dim=1).mean():.4f} "
      f"(|K| {K.norm(dim=1).mean():.4f})", flush=True)
