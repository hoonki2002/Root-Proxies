"""Build a probe training set (a "bank" in the Model-J directory layout): labelled Model-J leaves + calibrated proxies.

Each proxy displacement P is placed with the label-free calibration of the paper (eq. calib),
    W_proxy = W_0 + mu_R + s * (P - mu_P),   s = E||R|| / E||P||,
where R are the displacements of the labelled training leaves used in the bank (their labels are not used) and mu_P, s are computed per
pool (per call). Validation and test splits are symlinks to the Model-J splits, so checkpoint selection and Model-J test are unchanged.

Usage: python -m rootproxies.build_training_set DEVICE TREE N_PROXIES MODE [PREFIX [STEP [GAMMA]]]
  MODE       all        all labelled training leaves + N proxies           -> bank realall+proxy{N}{tag}
             r<N>       N labelled leaves (random subset, seed RSEED) + proxies -> real{N}+proxy{N_PROXIES}{tag}
             r<N>only   N labelled leaves, no proxies (baseline)             -> real{N}
             proxyonly  proxies only (labelled leaves give only the label-free mean) -> proxyonly{N}{tag}
  PREFIX     pool file prefix in $RP_WORK/displacements (default {TREE}_new); the first N_PROXIES list positions are used
  STEP       saved step of the pool to use (default 100; combined pools use 200)
  GAMMA      optional Gaussian nuisance added to every proxy, scaled from the labelled residual covariance (default 0, unused in the paper)
Environment:
  CAL=full|none|mean|scale  calibration (tab:calib): full = mu_R + s(P - mu_P); none = P; mean = mu_R + (P - mu_P); scale = s P
  STEPTAG=1                 append _s{STEP} to the bank name
  SHUF=1                    control: permute proxy labels across proxies
  RSEED=<int>               labelled-leaf subset draw for r<N> modes (0 = the seed-0 order used throughout)
Output: $RP_WORK/banks/<TREE>/<bank name>/<TREE>/{train,val,test}; prints a JSON line with the calibration scale and norms.
"""
import glob, json, os, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
REPO = paths.use_rdsprobe()
from dsprobe.modelj_data import CIFAR100_CLASSES, ModelJDataset, load_reference  # noqa: E402

if len(sys.argv) < 5 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)

dev, T, NP, MODE = torch.device(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
PREFIX = sys.argv[5] if len(sys.argv) > 5 else f"{T}_new"   # proxy file prefix (e.g. MAE_lpftnew)
STEP = int(sys.argv[6]) if len(sys.argv) > 6 else 100
GAMMA = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0   # partial real-like nuisance
L = {"SupViT": 53, "MAE": 65, "DINO": 47, "ResNet": 98}[T]
DATA = paths.modelj_data(T)
ref = next(q for q in [REPO / f"references/{T}.safetensors", REPO / f"references/{T}.bin"] if q.exists())
ds = ModelJDataset(DATA, T, L, "train")
Wpre = load_reference(ref, T, ds.layer_name, ds.input_shape).double().to(dev)
import re as _re
_m = _re.fullmatch(r"r(\d+)(only)?", MODE)
NREAL = int(_m.group(1)) if _m else None
RSEED = int(os.environ.get("RSEED", "0"))   # real-leaf subset draw (0 = original seed-0 order)
idx = list(range(len(ds))) if MODE in ("all", "proxyonly") else torch.randperm(len(ds), generator=torch.Generator().manual_seed(RSEED)).tolist()[:NREAL]
SHUF = os.environ.get("SHUF") == "1"   # control: proxy labels randomly permuted across proxies (same marginals)
CAL = os.environ.get("CAL", "full")    # calibration ablation: full = muR + s(P-muP); none = P; mean = muR + (P-muP); scale = s*P
tagp = ("" if PREFIX == f"{T}_new" else "_" + PREFIX) + (f"_g{GAMMA:g}" if GAMMA > 0 else "") + ("_shuf" if SHUF else "") +        (f"_s{STEP}" if os.environ.get("STEPTAG") == "1" else "") + ("" if CAL == "full" else f"_cal{CAL}")
name = {"all": f"realall+proxy{NP}{tagp}", "proxyonly": f"proxyonly{NP}{tagp}"}.get(MODE) or \
       (f"real{NREAL}" if _m.group(2) else f"real{NREAL}+proxy{NP}{tagp}")
if RSEED and NREAL is not None:
    name = name.replace(f"real{NREAL}", f"real{NREAL}rs{RSEED}", 1)
root = paths.banks() / T / name / T
(root / "train").mkdir(parents=True)
for split in ("val", "test"):
    os.symlink(DATA / T / split, root / split)
for i in (idx if MODE != "proxyonly" else []):  # proxyonly: real leaves only give the (label-free) mean
    os.symlink(ds.paths[i].parents[2], root / "train" / ds.paths[i].parents[2].name)
info = {"tree": T, "mode": MODE, "n_real": len(idx), "n_proxy": 0}
if not (MODE.endswith("only") and MODE != "proxyonly"):
    R = torch.stack([ds[i][0] for i in idx]).double().to(dev).flatten(1) - Wpre.flatten()
    recs = sorted([r for f in glob.glob(str(paths.displacements() / f"{PREFIX}*.pt")) for r in torch.load(f, weights_only=False)],
                  key=lambda r: r["leaf_pos"])[:NP]
    assert [r["leaf_pos"] for r in recs] == list(range(NP)), (T, len(recs))
    P = torch.stack([r["disp"][STEP].double().reshape(-1) for r in recs]).to(dev); Y = torch.stack([r["label"] for r in recs])
    if SHUF:
        Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(4242))]
    muR, muP = R.mean(0), P.mean(0); s = (R.norm(dim=1).mean() / P.norm(dim=1).mean()).item()
    if GAMMA > 0:  # nuisance ~ N(0, cov(real residual around mean)), scaled by GAMMA (labels not used)
        _, Sv, Vh = torch.linalg.svd(R - muR, full_matrices=False)
        g_ = torch.Generator().manual_seed(777)
        NUIS = GAMMA * (torch.randn(NP, len(Sv), generator=g_).double().to(dev) * (Sv / (len(R) - 1) ** 0.5)) @ Vh
    for k in range(NP):
        D = {"full": muR + s * (P[k] - muP), "none": P[k], "mean": muR + (P[k] - muP), "scale": s * P[k]}[CAL]
        W = ((D + (NUIS[k] if GAMMA > 0 else 0)).view(ds.input_shape) + Wpre).float().cpu()
        leaf = root / "train" / f"models--zoogen__{T}__prx_{k:05d}"
        (leaf / "refs").mkdir(parents=True); (leaf / "refs" / "main").write_text("prx"); (leaf / "snapshots" / "prx").mkdir(parents=True)
        names = [CIFAR100_CLASSES[c] for c in torch.nonzero(Y[k]).flatten().tolist()]
        save_file({ds.layer_name: W.contiguous()}, str(leaf / "snapshots/prx/model.safetensors"),
                  metadata={"dataset_chosen_targets": str(names)})
    info.update(n_proxy=NP, scale=s, real_norm=R.norm(dim=1).mean().item(), proxy_norm=P.norm(dim=1).mean().item())
print(json.dumps(info))
