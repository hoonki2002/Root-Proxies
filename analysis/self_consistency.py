"""Label-free self-consistency of proxies (tab:e5). For each subset i two proxies with the same label set and
different seeds (A, B). Per saved step: centre all 2n displacements by their mean, then
  same = mean cos(A_i, B_i), diff = mean cos(A_i, B_j), j != i, retr = top-1 accuracy of matching A_i to B_i,
  snr = (same - diff) / std(diff). Label signal should rise then saturate; seed noise dominates when too short.
Usage: python analysis/self_consistency.py TREE VARIANT [VARIANT ...]   (VARIANT = plain | lpft)
"""
import glob, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z = paths.work()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/)
T = sys.argv[1]
def load(v, sd):
    return sorted([r for f in glob.glob(f"{Z}/displacements/{T}_scons{v}{sd}[0-9]*.pt") for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
for v in sys.argv[2:]:
    A, B = load(v, "A"), load(v, "B"); pos = sorted(set(r["leaf_pos"] for r in A) & set(r["leaf_pos"] for r in B))
    A = [r for r in A if r["leaf_pos"] in pos]; B = [r for r in B if r["leaf_pos"] in pos]; n = len(A)
    assert all(torch.equal(a["label"], b["label"]) for a, b in zip(A, B))
    for s in sorted(k for k in A[0]["disp"] if isinstance(k, int)):
        X = torch.stack([r["disp"][s].float().flatten() for r in A + B]); X = X - X.mean(0)
        X = X / X.norm(dim=1, keepdim=True); C = X[:n] @ X[n:].T
        same = C.diag(); off = C[~torch.eye(n, dtype=bool)]
        retr = (C.argmax(1) == torch.arange(n)).float().mean().item()
        nrm = torch.stack([r["disp"][s].float().norm() for r in A]).mean().item()
        print(f"{T} {v:5s} n={n} step={s:4d} same={same.mean():.3f} diff={off.mean():+.3f} snr={(same.mean()-off.mean())/off.std():5.1f} retr={retr:.2f} |dW|={nrm:.2f}")
