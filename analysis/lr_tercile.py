"""Per-leaf analysis of k-shift-MJ by learning-rate tercile (tab:e4): which leaves get compressed counts?
Per-leaf predicted-positive count on {T}_mjk* (Model-J random recipes, k in {10..90}) for saved probe states; count gain
c = (pp - 50) / (k - 50) (1 = correct count, 0 = always 50) regressed on the leaf's lr, steps and schedule.
Usage: python analysis/lr_tercile.py DEVICE TREE COND [COND ...]  -> $RP_WORK/analysis/lr_tercile/e4_{TREE}.json + printed summary
"""
import glob, json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.experiments import Job, configurations  # noqa: E402
from dsprobe.models import build_model  # noqa: E402
from dsprobe.modelj_data import load_reference, ModelJDataset  # noqa: E402
dev, T, conds = sys.argv[1], sys.argv[2], sys.argv[3:]
LAYER = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[T]
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[T]
job = Job("membership", T, LAYER, "r_dsprobe", 1)
recs = sorted([r for f in glob.glob(str(Z / f"displacements/{T}_mjk[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
ds = ModelJDataset(paths.modelj_data(T), T, LAYER, "val")
Wpre = load_reference(REPO / "references" / REF, T, ds.layer_name, ds.input_shape).float()
step = max(k for k in recs[0]["disp"] if isinstance(k, int))
EX = torch.stack([Wpre + r["disp"][step].float().view(ds.input_shape) for r in recs])
K = torch.stack([r["label"].float() for r in recs]).sum(1)
hp = [r["hp"] for r in recs]
out = {"hp": hp, "k": K.tolist()}
def ols(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n; sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx; r = b * math.sqrt(sxx / sum((c - my) ** 2 for c in y)); return b, r
for cond in conds:
    st = torch.load(Z / f"probes/state_{T}_{cond}.pt", weights_only=False)
    mcfg, _ = configurations(job, ds.input_shape, epochs=500, eval_every=25)
    model = build_model(mcfg, reference=torch.zeros(ds.input_shape)).to(dev); model.load_state_dict(st["state"]); model.eval()
    with torch.no_grad():
        lg = torch.cat([model(EX[i:i + 64].to(dev)).float().cpu() for i in range(0, len(EX), 64)])
    pp = (lg > 0).sum(1).float(); EYl = torch.stack([r["label"].float() for r in recs])
    orc = torch.stack([((torch.zeros_like(l).scatter_(0, l.topk(int(kk)).indices, 1.0)) == y).float().mean() for l, y, kk in zip(lg, EYl, K)])
    acc = ((lg > 0).float() == EYl).float().mean(1)
    out[cond] = pp.tolist(); out[cond + "_oracle"] = orc.tolist(); out[cond + "_acc"] = acc.tolist()
    lra = [math.log10(h["lr"]) for h in hp]; qa = sorted(lra); u1, u2 = qa[len(qa) // 3], qa[2 * len(qa) // 3]
    bins = [[i for i, l in enumerate(lra) if lo <= l < hi] for lo, hi in ((-9, u1), (u1, u2), (u2, 9))]
    print(f"   {cond}: acc by lr tercile " + "/".join(f"{100*acc[b].mean():.1f}" for b in bins) + " | oracle-k " + "/".join(f"{100*orc[b].mean():.1f}" for b in bins), flush=True)
    m = K != 50; c = ((pp[m] - 50) / (K[m] - 50)).tolist(); lr = [math.log10(h["lr"]) for h, mm in zip(hp, m) if mm]
    stp = [math.log10(h["steps"]) for h, mm in zip(hp, m) if mm]; lin = [h["sched"] == "linear" for h, mm in zip(hp, m) if mm]
    b, r = ols(lr, c); b2, r2 = ols(stp, c)
    q = sorted(lr); t1, t2 = q[len(q) // 3], q[2 * len(q) // 3]
    terc = [sum(ci for ci, l in zip(c, lr) if lo <= l < hi) / max(1, sum(lo <= l < hi for l in lr)) for lo, hi in ((-9, t1), (t1, t2), (t2, 9))]
    sch = [sum(ci for ci, s in zip(c, lin) if s == v) / max(1, sum(s == v for s in lin)) for v in (True, False)]
    print(f"{T} {cond:45s} gain={sum(c)/len(c):.2f} | vs log lr slope={b:+.2f} r={r:+.2f} terciles(low/mid/high lr)="
          f"{'/'.join(f'{x:.2f}' for x in terc)} | vs log steps r={r2:+.2f} | linear/cosine {sch[0]:.2f}/{sch[1]:.2f}", flush=True)
(Z / "analysis/lr_tercile").mkdir(exist_ok=True, parents=True); json.dump(out, open(Z / f"analysis/lr_tercile/e4_{T}.json", "w"))
