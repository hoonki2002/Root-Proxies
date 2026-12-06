"""Theory (fig:theory a): is the label part of a short fine-tune already present after the first updates once the head is aligned?
For each tree, label-part cosine (displacements mean-removed over the 200 subsets of the first 200 Model-J training leaves) between
LP@{1,2,5,10,20} (head trained first) / RH@{1,2,5,10,20} (random head) and the standard proxy of the paper (TREE_rret at its main
length), same subsets. Also the split-half reliability of the label part (cosine between two halves is not available, so we report the
cosine between LP@20 and RH@20 as a cross-head check).
Usage: python analysis/theory_first_steps.py DEVICE -> $RP_WORK/analysis/theory/firststep.json"""
import glob, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z = paths.work()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/)
dev = torch.device(sys.argv[1])
MAIN = {"SupViT": 200, "DINO": 100, "MAE": 100, "ResNet": 117}
nrm = lambda A: torch.nn.functional.normalize(A - A.mean(0), dim=1)


def load(pre):
    rs = sorted([x for f in glob.glob(str(Z / f"displacements/{pre}[0-9]*.pt")) for x in torch.load(f, weights_only=False)], key=lambda x: x["leaf_pos"])
    assert [x["leaf_pos"] for x in rs] == list(range(len(rs))), pre
    return rs


out = {}
for T, ms in MAIN.items():
    try:
        ref = load(f"{T}_rret"); lp = load(f"{T}_LP"); rh = load(f"{T}_RH")
    except Exception as e:
        print("skip", T, repr(e), flush=True); continue
    n = min(len(ref), len(lp), len(rh)); assert all(bool((a["label"] == b["label"]).all()) for a, b in zip(ref[:n], lp[:n]))
    R = nrm(torch.stack([x["disp"][ms].float().flatten() for x in ref[:n]]).to(dev)); res = {"n": n}
    for name, rs in (("LP", lp), ("RH", rh)):
        for st in (1, 2, 5, 10, 20):
            P = nrm(torch.stack([x["disp"][st].float().flatten() for x in rs[:n]]).to(dev))
            C = P @ R.T; own = C.diag(); rank = (C > own[:, None]).sum(1)
            res[f"{name}@{st}"] = {"label_cos_with_main": float(own.mean()), "top1_vs_main": float((rank == 0).float().mean() * 100),
                                   "norm": float(torch.stack([x["disp"][st].float().flatten() for x in rs[:n]]).norm(dim=1).mean())}
    A = nrm(torch.stack([x["disp"][20].float().flatten() for x in lp[:n]]).to(dev)); B = nrm(torch.stack([x["disp"][20].float().flatten() for x in rh[:n]]).to(dev))
    res["LP20_RH20_label_cos"] = float((A * B).sum(1).mean())
    out[T] = res; print(T, json.dumps(res), flush=True)
(Z / "analysis/theory").mkdir(parents=True, exist_ok=True)
json.dump(out, open(Z / "analysis/theory/firststep.json", "w"), indent=1)
