"""Proxy -> full-length leaf retrieval (development analysis; not used for a paper number). Proxies and full-length leaves trained on the SAME class subsets (same list position,
same training seed) but different length/recipe. For each proxy, rank all full leaves by cosine of mean-removed displacements
(probed layer). Report top-1 / top-5 retrieval, chance, own-vs-other cosine, and a hard version restricted to candidates whose class
count differs by <= 5 (so norm / k cannot be used). Pairs are given as PROXYPREFIX:STEP:FULLPREFIX:STEP:N.
Usage: python analysis/proxy_leaf_retrieval.py DEVICE PAIR [PAIR ...] -> $RP_WORK/analysis/retrieval/retrieval.json (appends)
"""
import glob, json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z = paths.work()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/)
dev = torch.device(sys.argv[1]); out_p = Z / "analysis/retrieval/retrieval.json"
out_p.parent.mkdir(parents=True, exist_ok=True); out = json.load(open(out_p)) if out_p.exists() else {}


def load(pre, step, n):
    r = sorted([r for f in glob.glob(str(Z / f"displacements/{pre}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])[:n]
    assert [x["leaf_pos"] for x in r] == list(range(len(r)))
    return torch.stack([x["disp"][step].double().flatten() for x in r]), torch.stack([x["label"].float() for x in r])


for pair in sys.argv[2:]:
    pp, ps, fp, fs, n = pair.split(":")
    try:
        P, YP = load(pp, int(ps), int(n)); F, YF = load(fp, int(fs), int(n))
    except Exception as e:
        print(pair, "FAIL", repr(e)[:200], flush=True); continue
    m = min(len(P), len(F))
    P, YP, F, YF = P[:m], YP[:m], F[:m], YF[:m]
    same = (YP == YF).all(1).float().mean().item()
    nrm = lambda A: torch.nn.functional.normalize(A - A.mean(0), dim=1)
    C = (nrm(P).to(dev) @ nrm(F).to(dev).T).cpu()
    own = C.diag(); eye = torch.eye(m, dtype=torch.bool)
    rank = (C > own[:, None]).sum(1)  # 0 = own leaf is top-1
    kP, kF = YP.sum(1), YF.sum(1); near = (kP[:, None] - kF[None, :]).abs() <= 5
    rank_h = ((C > own[:, None]) & near).sum(1); nh = near.sum(1).float()
    res = {"n": m, "labels_identical": same, "top1": 100 * (rank == 0).float().mean().item(), "top5": 100 * (rank < 5).float().mean().item(),
           "chance_top1": 100 / m, "own_cos": own.mean().item(), "other_cos": C[~eye].mean().item(),
           "hard_top1": 100 * (rank_h == 0).float().mean().item(), "hard_mean_candidates": nh.mean().item(),
           "hard_chance_top1": (100 / nh).mean().item()}
    out[pair] = res; print(pair, json.dumps(res), flush=True)
json.dump(out, open(out_p, "w"), indent=1)
