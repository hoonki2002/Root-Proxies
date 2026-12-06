"""Separate count estimator (tab:twostage): decouple counting from ranking.
Two-stage baseline = real-only R-DSProbe for the class ranking + a count regressor k_hat trained on the SAME bank (real k=50 leaves +
calibrated proxies) + top-round(k_hat) decoding. Compared with the joint probe trained on that bank (threshold decoding, no extra part).
Count regressors (all fitted on the bank's training leaves only):
  norm : quadratic fit k ~ ||W - W0||_F
  rp   : ridge (GCV alpha) on a 2048-dim Gaussian random projection of the displacement (a linear class-count axis, cf. Fig. wspace c)
  lgt  : ridge on the real-only probe's sorted logits (proxies used only to recalibrate the real probe's decision rule)
Usage: python analysis/two_stage_count.py DEVICE TREE   -> $RP_WORK/analysis/two_stage/{TREE}.json
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import torch
from dataclasses import replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.experiments import Job, configurations  # noqa
from dsprobe.models import build_model  # noqa
from dsprobe.modelj_data import ModelJDataset, load_reference  # noqa
from sklearn.linear_model import RidgeCV

dev, T = torch.device(sys.argv[1]), sys.argv[2]
L = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[T]
DATA = paths.modelj_data(T)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[T]
CONDS = {"SupViT": ["realall+proxy400_SupViT_plainkmixL_s400", "realall+proxy400_SupViT_pfrmix", "realall+proxy2400_SupViT_qC2400"],
         "DINO": ["realall+proxy400_DINO_pkmixL_s300", "realall+proxy2000_DINO_dcombo", "realall+proxy4800_DINO_skC"],
         "MAE": ["realall+proxy400_MAE_plkmix_s300", "realall+proxy1200_MAE_mcombo", "realall+proxy4000_MAE_skC"],
         "ResNet": ["realall+proxy400_ResNet_lfkmix_s350", "realall+proxy800_ResNet_rcombo", "realall+proxy1600_ResNet_skB"]}[T]
SETS = {"SupViT": ["evalk", "mjk", "extk", "evfrA", "evfrB", "evfrC", "evfrE", "evimbA", "evimbB"],
        "DINO": ["evalk", "mjk", "evfrA", "evfrB", "evfrC", "evfrE", "evimbB"],
        "MAE": ["evalk", "mjk", "evfrA", "evfrC", "evfrE"], "ResNet": ["evalk"]}[T]
OUT = Z / "analysis/two_stage"; OUT.mkdir(parents=True, exist_ok=True)

dsv = ModelJDataset(DATA, T, L, "val"); SHAPE = dsv.input_shape
W0 = load_reference(REPO / "references" / REF, T, dsv.layer_name, SHAPE).float()
D = int(np.prod(SHAPE)); g = torch.Generator(device="cpu").manual_seed(0)
RP = (torch.randn(D, 2048, generator=g) / np.sqrt(2048)).to(dev)
job = Job("membership", T, L, "r_dsprobe", 1)


def load_probe(cond):
    st = torch.load(Z / f"probes/state_{T}_{cond}.pt", weights_only=False)
    mcfg, _ = configurations(job, SHAPE, epochs=500, eval_every=25)
    m = build_model(mcfg, reference=torch.zeros(SHAPE)); m.load_state_dict(st["state"]); return m.to(dev).eval(), st["modelj_test"]


@torch.no_grad()
def feats(W, probe):  # W: (n, *SHAPE) full weights (cpu float)
    out = {"norm": [], "rp": [], "lgt": []}
    for i in range(0, len(W), 64):
        w = W[i:i + 64].to(dev); d = (w - W0.to(dev)).flatten(1)
        out["norm"].append(d.norm(dim=1).cpu()); out["rp"].append((d @ RP).cpu()); out["lgt"].append(probe(w).float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


real_probe, real_mj = load_probe("real")
evsets = {}
for s in SETS:
    recs = sorted([r for f in glob.glob(str(Z / f"displacements/{T}_{s}*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
    if not recs: print("skip set", s, flush=True); continue
    step = max(recs[0]["disp"].keys(), key=lambda x: x if isinstance(x, int) else -1)
    W = torch.stack([W0 + r["disp"][step].float().view(SHAPE) for r in recs]); Y = torch.stack([r["label"].float() for r in recs])
    evsets[s] = (W, Y, feats(W, real_probe))
    print("set", s, len(recs), flush=True)


def acc_topk(lg, Y, khat):
    kk = khat.clamp(1, Y.shape[1] - 1)
    rank = lg.argsort(dim=1, descending=True).argsort(dim=1)
    return 100 * ((rank < kk[:, None]).float() == Y).float().mean(1)


def summarize(perleaf, K):
    r = {"mean": perleaf.mean().item()}
    for k in K.unique().tolist(): r[f"k{k}"] = perleaf[K == k].mean().item()
    return r


res = {"tree": T, "real_modelj": real_mj, "sets": {}}
for s, (W, Y, F) in evsets.items():  # real-only threshold and oracle-k
    K = Y.sum(1).long(); lg = F["lgt"]
    res["sets"].setdefault(s, {})["real_thr"] = summarize(100 * ((lg > 0).float() == Y).float().mean(1), K)
    res["sets"][s]["real_oracle"] = summarize(acc_topk(lg, Y, K), K)
for cond in CONDS:
    root = Z / "banks" / T / cond
    if not root.exists() or not (Z / f"probes/state_{T}_{cond}.pt").exists(): print("skip cond", cond, flush=True); continue
    ds = ModelJDataset(root, T, L, "train")
    Wt, Yt = zip(*[ds[i] for i in range(len(ds))]); Wt = torch.stack(Wt).float(); Kt = torch.stack(Yt).sum(1).numpy()
    Ft = feats(Wt, real_probe); del Wt
    regs = {"norm": np.polyfit(Ft["norm"].numpy(), Kt, 2)}
    for f in ("rp", "lgt"):
        X = Ft[f].numpy() if f == "rp" else np.sort(Ft[f].numpy(), axis=1)
        mu, sd = X.mean(0), X.std(0) + 1e-8
        regs[f] = (RidgeCV(alphas=np.logspace(-3, 5, 17)).fit((X - mu) / sd, Kt), mu, sd)
    joint, jmj = load_probe(cond)
    print("cond", cond, "n_train", len(Kt), "k-range", Kt.min(), Kt.max(), flush=True)
    for s, (W, Y, F) in evsets.items():
        K = Y.sum(1).long(); row = res["sets"][s]
        with torch.no_grad():
            jl = torch.cat([joint(W[i:i + 64].to(dev)).float().cpu() for i in range(0, len(W), 64)])
        row[f"{cond}|joint_thr"] = summarize(100 * ((jl > 0).float() == Y).float().mean(1), K)
        row[f"{cond}|joint_oracle"] = summarize(acc_topk(jl, Y, K), K)
        row[f"{cond}|joint_predpos"] = summarize((jl > 0).float().sum(1), K)
        for f, rg in regs.items():
            if f == "norm": kh = np.polyval(rg, F["norm"].numpy())
            else:
                m, mu, sd = rg; X = F[f].numpy() if f == "rp" else np.sort(F[f].numpy(), axis=1); kh = m.predict((X - mu) / sd)
            kh = torch.tensor(np.rint(kh)).long()
            row[f"{cond}|2stage_{f}"] = summarize(acc_topk(F["lgt"], Y, kh), K)
            row[f"{cond}|khat_{f}"] = summarize(kh.float(), K)
    res.setdefault("joint_modelj", {})[cond] = jmj
    json.dump(res, open(OUT / f"{T}.json", "w"), indent=1)
json.dump(res, open(OUT / f"{T}.json", "w"), indent=1)
for s, row in res["sets"].items():
    print("==", s); [print(f"  {k:60s} {v['mean']:.2f}") for k, v in row.items()]
