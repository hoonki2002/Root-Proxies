"""Combine random-recipe full-length leaves into one pool under a backbone-step budget (tab:mjeqc, equal compute with random recipes).

Each spec is PREFIX:BUDGET_STEPS. Leaves of PREFIX (trained with `train_models --mj-random`, displacement stored under key 10**6)
are taken in order while the cumulative number of steps stays within the budget. Output records have their displacement re-keyed
to 200, like rootproxies.combine_pools, so the pool is built with STEP=200.

Usage: python scripts/helpers/combine_budget.py OUT PREFIX:BUDGET [PREFIX:BUDGET ...]
       -> $RP_WORK/displacements/{OUT}0000-{n-1:04d}.pt
"""
import glob
import os
import sys
from pathlib import Path

import torch

D = Path(os.environ.get("RP_WORK", "work")) / "displacements"
out, specs, recs, info = sys.argv[1], sys.argv[2:], [], []
for sp in specs:
    pre, bud = sp.split(":"); bud = int(bud)
    r = sorted([r for f in glob.glob(str(D / f"{pre}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
    assert [x["leaf_pos"] for x in r] == list(range(len(r))), pre
    tot, sel = 0, []
    for x in r:
        if tot + x["hp"]["steps"] > bud:
            break
        tot += x["hp"]["steps"]; sel.append(dict(x, disp={200: x["disp"][10 ** 6]}))
    info.append((pre, len(sel), len(r), tot, bud)); recs += sel
recs = [dict(x, leaf_pos=i) for i, x in enumerate(recs)]
torch.save(recs, D / f"{out}0000-{len(recs) - 1:04d}.pt")
print("combined", out, len(recs), info, flush=True)
