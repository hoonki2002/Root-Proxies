"""Concatenate several generated pools into one pool file (used for every combined training set, e.g. the main pools).

Usage: python -m rootproxies.combine_pools OUT PREFIX:STEP:N [PREFIX:STEP:N ...]
For each spec, the first N records (list positions 0..N-1) of $RP_WORK/displacements/PREFIX[0-9]*.pt are taken at saved step STEP.
The records are concatenated in the given order, renumbered 0..M-1, and their displacement is stored under the step key 200, so the
result is read with `build_training_set ... OUT 200`. Output: $RP_WORK/displacements/OUT0000-{M-1:04d}.pt.
Example (SupViT main pool, 1,600 matched + 400 mixed-k + 400 mixed-fraction proxies):
  python -m rootproxies.combine_pools SupViT_qC2400 SupViT_plain50:200:1600 SupViT_plainkmixL:400:400 SupViT_pfrmix:200:400
"""
import glob
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402

if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
D = paths.displacements()
out, specs, recs = sys.argv[1], sys.argv[2:], []
for sp in specs:
    pre, step, n = sp.split(":"); step, n = int(step), int(n)
    r = sorted([r for f in glob.glob(str(D / f"{pre}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])[:n]
    assert [x["leaf_pos"] for x in r] == list(range(n)), (pre, len(r))
    recs += [dict(x, disp={200: x["disp"][step]}) for x in r]
recs = [dict(x, leaf_pos=i) for i, x in enumerate(recs)]
torch.save(recs, D / f"{out}0000-{len(recs)-1:04d}.pt"); print("combined", out, len(recs))
