"""Mean and median final training loss of a proxy pool (label-free learning-rate check, tab:lr).

Usage: python scripts/helpers/proxy_final_loss.py PREFIX [PREFIX ...]   (reads $RP_WORK/displacements/PREFIX[0-9]*.pt)
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(os.environ.get("RP_WORK", "work")) / "displacements"
for pre in sys.argv[1:]:
    r = [x for f in glob.glob(str(D / f"{pre}[0-9]*.pt")) for x in torch.load(f, weights_only=False)]
    loss = [x["final_loss"] for x in r]
    print(f"LOSS {pre} n={len(r)} mean={np.mean(loss):.4f} median={np.median(loss):.4f}", flush=True)
