"""Extra metrics (tab:metrics, tab:joint, tab:transductive, held-out proxy validation). For saved probe states, compute on an eval set (PH_SET glob prefix):
accuracy, balanced accuracy (per model mean of TPR and TNR), positive-class F1 (per model), per-model ROC-AUC (ranking only),
count error |pred_pos - k|, for the default rule (logit>0), per-model 2-means and oracle-k. Works for continuous k (joint-shift sets).
Env: PH_TREE, PH_SEED, PH_SET. Usage: python analysis/extra_metrics.py DEVICE COND [COND ...] -> $RP_WORK/analysis/metrics/{TREE}_{SET}_s{SEED}.json"""
import glob, json, os, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.experiments import Job, configurations  # noqa: E402
from dsprobe.models import build_model  # noqa: E402
from dsprobe.modelj_data import ModelJDataset, load_reference  # noqa: E402
dev, conds = sys.argv[1], sys.argv[2:]
TREE = os.environ["PH_TREE"]; SEED = int(os.environ.get("PH_SEED", "1")); SET = os.environ["PH_SET"]
LAYER = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[TREE]
DATA = paths.modelj_data(TREE)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[TREE]
SFX = "" if SEED == 1 else f"_seed{SEED}"
job = Job("membership", TREE, LAYER, "r_dsprobe", SEED)
recs = sorted([r for f in glob.glob(str(Z / "displacements" / f"{TREE}_{SET}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
ds = ModelJDataset(DATA, TREE, LAYER, "val")
Wpre = load_reference(REPO / "references" / REF, TREE, ds.layer_name, ds.input_shape).float()
CALSTEP = os.environ.get("CALSTEP")  # held-out PROXY validation sets: label-free calibration (Eq. 1) with the set's own mean/scale
if CALSTEP:
    trn = ModelJDataset(DATA, TREE, LAYER, "train"); W0 = Wpre.double()
    R = torch.stack([trn[i][0].double() for i in range(len(trn))]) - W0; muR = R.mean(0); nR = (R - muR).flatten(1).norm(dim=1).mean(); del R
    P = torch.stack([r["disp"][int(CALSTEP)].double().view(ds.input_shape) for r in recs]); muP = P.mean(0); sc = nR / (P - muP).flatten(1).norm(dim=1).mean()
    EX = (W0 + muR + sc * (P - muP)).float(); del P
else:
    EX = torch.stack([Wpre + r["disp"][max(x for x in r["disp"] if isinstance(x, int))].float().view(ds.input_shape) for r in recs])
EY = torch.stack([r["label"].float() for r in recs]); K = EY.sum(1)
FR = torch.tensor([float(r.get("frac", 1.0)) for r in recs]); IM = torch.tensor([float(r.get("imbalance", 1.0)) for r in recs])
def topk_mask(L, ks):
    srt = L.argsort(1, descending=True); M = torch.zeros_like(L)
    for i, k in enumerate(ks): M[i, srt[i, :int(k)]] = 1.0
    return M
def kmeans2(L):
    M = torch.zeros_like(L)
    for i, x in enumerate(L):
        c0, c1 = x.min(), x.max()
        for _ in range(50):
            a = (x - c1).abs() < (x - c0).abs()
            if a.all() or (~a).all(): break
            c0, c1 = x[~a].mean(), x[a].mean()
        M[i] = a.float()
    return M
def auc(L):  # per-model Mann-Whitney AUC
    out = []
    for x, y in zip(L, EY):
        p, n = x[y == 1], x[y == 0]
        out.append(((p[:, None] > n[None, :]).float().mean() + 0.5 * (p[:, None] == n[None, :]).float().mean()).item())
    return torch.tensor(out)
def metr(P, idx=None):
    idx = torch.ones(len(P), dtype=torch.bool) if idx is None else idx
    P, Y = P[idx], EY[idx]; tp = (P * Y).sum(1); tn = ((1 - P) * (1 - Y)).sum(1); fp = (P * (1 - Y)).sum(1); fn = ((1 - P) * Y).sum(1)
    bal = 0.5 * (tp / Y.sum(1) + tn / (1 - Y).sum(1)); f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    return {"acc": round(100 * (P == Y).float().mean().item(), 2), "bal": round(100 * bal.mean().item(), 2), "f1": round(100 * f1.mean().item(), 2),
            "cnt_err": round((P.sum(1) - Y.sum(1)).abs().mean().item(), 2), "pred_pos": round(P.sum(1).mean().item(), 1), "n": int(idx.sum())}
BINS = {"all": None}
if len(K.unique()) <= 8: BINS |= {f"k{int(k)}": K == k for k in K.unique()}
else: BINS |= {"k<30": K < 30, "k30-70": (K >= 30) & (K <= 70), "k>70": K > 70}
if (FR < 1).any(): BINS |= {"frac<0.1": FR < 0.1, "frac>=0.1": FR >= 0.1}
if (IM > 1).any(): BINS |= {"imb>10": IM > 10, "imb<=10": IM <= 10}
out = {"_n": len(recs), "_k_mean": round(K.mean().item(), 1)}
for cond in conds:
    st = torch.load(Z / f"probes/state_{TREE}_{cond}{SFX}.pt", weights_only=False)
    mcfg, _ = configurations(job, ds.input_shape); model = build_model(mcfg, reference=torch.zeros(ds.input_shape)).to(dev)
    model.load_state_dict(st["state"]); model.eval()
    with torch.no_grad(): L = torch.cat([model(EX[i:i + 64].to(dev)).float().cpu() for i in range(0, len(EX), 64)])
    A = auc(L); rules = {"default": (L > 0).float(), "kmeans2": kmeans2(L), "oracle_k": topk_mask(L, K.tolist())}
    row = {"modelj_test": st.get("modelj_test"), "auc": {b: round(100 * A[(torch.ones(len(A), dtype=torch.bool) if m is None else m)].mean().item(), 2) for b, m in BINS.items()}}
    for rn, P in rules.items(): row[rn] = {b: metr(P, m) for b, m in BINS.items()}
    out[cond] = row
    print("RESULT", TREE, SET, f"s{SEED}", cond, json.dumps({"auc": row["auc"]["all"], **{rn: {x: row[rn]["all"][x] for x in ("acc", "bal", "f1", "cnt_err")} for rn in rules}}), flush=True)
(Z / "analysis/metrics").mkdir(parents=True, exist_ok=True)
json.dump(out, open(Z / "analysis/metrics" / f"{TREE}_{SET}_s{SEED}{os.environ.get('PH_TAG', '')}.json", "w"), indent=1)
