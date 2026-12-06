"""Proxies versus full-length leaves on the same label sets (tab:traj). Usage: python analysis/trajectory.py TREE FINAL_STEP FULLTAG PROXYTAG [PROXYTAG ...]
e.g. DINO 1998 full50 prox50 plain50  (files $RP_WORK/displacements/{TREE}_acc_{tag}_*.pt). Writes $RP_WORK/analysis/trajectory/traj_{TREE}.json."""
import glob, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z = paths.work()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/)
TREE, FIN, FT, PTS = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
load = lambda tag: sorted([r for f in glob.glob(str(Z / f"displacements/{TREE}_acc_{tag}_*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
cs, nz = torch.nn.functional.cosine_similarity, torch.nn.functional.normalize
F = load(FT); fl = lambda r, s: r["disp"][s].double().flatten()
fs = sorted(k for k in F[0]["disp"] if isinstance(k, int))
Ffin = torch.stack([fl(r, FIN) for r in F]); Ffin_c = Ffin - Ffin.mean(0)
out = {"n": len(F), "final": FIN, "full": {0: {"acc": [r["acc"][0] for r in F], "norm": [0.0] * len(F)}}}
for s in fs:
    X = torch.stack([fl(r, s) for r in F]); Xc = X - X.mean(0)
    out["full"][s] = {"acc": [r["acc"][s] for r in F], "norm": X.norm(dim=1).tolist(), "cos_final": cs(X, Ffin).tolist(), "cos_final_lab": cs(Xc, Ffin_c).tolist()}
print(f"[{TREE} {FT}] n={len(F)} acc {[round(sum(out['full'][s]['acc'])/len(F),2) for s in [0]+fs]} norm {[round(sum(out['full'][s]['norm'])/len(F),3) for s in fs]}")
print(f"   cos_final {[round(sum(out['full'][s]['cos_final'])/len(F),3) for s in fs]} lab {[round(sum(out['full'][s]['cos_final_lab'])/len(F),3) for s in fs]}")
for pt in PTS:
    P = load(pt); assert [r["leaf_pos"] for r in P][:len(F)] == [r["leaf_pos"] for r in F]; P = P[:len(F)]
    g = {}
    for s in [0] + sorted(k for k in P[0]["disp"] if isinstance(k, int)):
        row = {"acc": [r["acc"][s] for r in P]} if s in P[0]["acc"] else {}
        if s:
            X = torch.stack([fl(r, s) for r in P]); Xc = X - X.mean(0); C = nz(Xc, dim=1) @ nz(Ffin_c, dim=1).T
            off = C[~torch.eye(len(C), dtype=bool)]
            row.update(norm=X.norm(dim=1).tolist(), cos_full_raw=cs(X, Ffin).tolist(), pair=C.diag().tolist(), unpaired_mean=off.mean().item(),
                       unpaired_sd=off.std().item(), top1=(C.argmax(1) == torch.arange(len(C))).float().mean().item())
        g[s] = row
    out[pt] = g; last = g[max(g)]
    print(f"   {pt}: acc {[round(sum(g[s]['acc'])/len(F),2) for s in g if 'acc' in g[s]]} norm {sum(last['norm'])/len(F):.3f} "
          f"pair {sum(last['pair'])/len(F):.3f} vs unpaired {last['unpaired_mean']:.3f} top1 {last['top1']:.2f}")
(Z / "analysis/trajectory").mkdir(parents=True, exist_ok=True); json.dump(out, open(Z / f"analysis/trajectory/traj_{TREE}.json", "w"))
