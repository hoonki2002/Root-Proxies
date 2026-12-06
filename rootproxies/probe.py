"""Train R-DSProbe (or another probe family of the official code) on a training set and evaluate it on evaluation leaves.

Training uses the official code and hyperparameters (multi-label membership, learned reference initialised at the training mean,
500 epochs, checkpoint selection on Model-J validation leaves). Training sets are banks built by rootproxies.build_training_set
($RP_WORK/banks/<TREE>/<COND>); COND = real is the Model-J training split itself.
Evaluation leaves are records written by rootproxies.train_models ($RP_WORK/displacements/<glob>), placed at W_0 + dW.
Metrics per class count k: accuracy, mean number of predicted positives, and oracle-k accuracy (top-k logits marked positive),
which measures the ranking separately from the count.

Usage: python -m rootproxies.probe DEVICE COND [COND ...]
Environment:
  PROBE_MODE        train (fit and save the best state) | eval (load saved states, evaluate) | both            [both]
  PROBE_TREE        SupViT | MAE | DINO | ResNet                                                                [DINO]
  PROBE_SEED        probe seed; states of seed > 1 get the suffix _seed<N>                                      [1]
  PROBE_METHOD      r_dsprobe | mvprobe | probex (other families of the official code; suffix _<method>)        [r_dsprobe]
  PROBE_EVALGLOB    evaluation-leaf files in $RP_WORK/displacements                                             [<TREE>_evalk*.pt]
  PROBE_EPOCHS, PROBE_EVAL_EVERY  training length / validation interval for R-DSProbe                          [500, 25]
Output: $RP_WORK/probes/state_<TREE>_<COND><suffix>.pt (train), probe_<TREE>_<MODE>_<n_eval><suffix>.json, and one line per COND
  RESULT <COND><suffix> {"modelj_test": ..., "n_train": ..., "n_eval": ..., "k<k>": {"acc", "pred_pos", "oracle_k_acc"}, ...}
"""
from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402

REPO = paths.use_rdsprobe()  # patched checkout: allows labelled models with != 50 classes (patches/rdsprobe_modelj_data.patch)
from dsprobe.experiments import Job, configurations  # noqa: E402
from dsprobe.models import build_model  # noqa: E402
from dsprobe.modelj_data import load_reference  # noqa: E402
from dsprobe.runner import load_modelj_inputs  # noqa: E402
from dsprobe.training import fit, seed_everything, training_mean  # noqa: E402

if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
MODE = os.environ.get("PROBE_MODE", "both")  # train: fit + save best state; eval: load saved states; both: old behaviour
dev, conds = sys.argv[1], sys.argv[2:]
SD = paths.probes(); SD.mkdir(parents=True, exist_ok=True)
TREE = os.environ.get("PROBE_TREE", "DINO"); LAYER = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[TREE]
DATA = paths.modelj_data(TREE)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[TREE]
SEED = int(os.environ.get("PROBE_SEED", 1)); SFX = "" if SEED == 1 else f"_seed{SEED}"
METHOD = os.environ.get("PROBE_METHOD", "r_dsprobe"); NOREF = METHOD in ("probex", "probex4", "mvprobe")  # other dsprobe probe families
if METHOD != "r_dsprobe": SFX = f"_{METHOD}" + SFX  # probe seed; states of seed>1 get a suffix
job = Job("membership", TREE, LAYER, METHOD, SEED)

recs = [] if MODE == "train" else sorted([r for f in glob.glob(str(paths.displacements() / os.environ.get("PROBE_EVALGLOB", f"{TREE}_evalk*.pt"))) for r in torch.load(f, weights_only=False)],
              key=lambda r: r["leaf_pos"])
out = {}
for cond in conds:
    if MODE == "eval":
        st = torch.load(SD / f"state_{TREE}_{cond}{SFX}.pt", weights_only=False)
        from dsprobe.modelj_data import ModelJDataset
        ds = ModelJDataset(DATA, TREE, LAYER, "val")
    else:
        root = DATA if cond == "real" else paths.banks() / TREE / cond
        datasets, banks = load_modelj_inputs(job, root)
        ds = datasets["train"]
    if MODE != "train" and not out.get("_eval"):
        Wpre = load_reference(REPO / "references" / REF, TREE, ds.layer_name, ds.input_shape).float()
        step = max(recs[0]["disp"].keys(), key=lambda x: x if isinstance(x, int) else -1)
        EX = torch.stack([Wpre + r["disp"][step].float().view(ds.input_shape) for r in recs])
        EY = torch.stack([r["label"].float() for r in recs]); K = EY.sum(1).long()
        out["_eval"] = {"n": len(recs), "k_counts": {int(k): int((K == k).sum()) for k in K.unique()}}
    mcfg, tcfg = configurations(job, ds.input_shape, **({"epochs": int(os.environ.get("PROBE_EPOCHS", 500)), "eval_every": int(os.environ.get("PROBE_EVAL_EVERY", 25))} if METHOD == "r_dsprobe" or "PROBE_EPOCHS" in os.environ else {}))
    tcfg = replace(tcfg, num_workers=0)
    if MODE == "eval":
        model = build_model(mcfg, reference=None if NOREF else torch.zeros(ds.input_shape)).to(dev)
        model.load_state_dict(st["state"]); mj, ntr = st["modelj_test"], st["n_train"]
    else:
        seed_everything(SEED)
        model = build_model(mcfg, reference=None if NOREF else training_mean(banks["train"], torch.device(dev)))
        res, states = fit(model, banks["train"], {"id": banks["val"]}, {"id": banks["test"]}, tcfg, SEED, dev)
        model.load_state_dict(states["id"]); mj, ntr = res["results"]["id"]["test"]["accuracy"], len(banks["train"][0])
        torch.save({"state": states["id"], "modelj_test": mj, "n_train": ntr}, SD / f"state_{TREE}_{cond}{SFX}.pt")
        print("SAVED", cond, "modelj_test", mj, flush=True)
        if MODE == "train":
            continue
    model.to(dev).eval()
    with torch.no_grad():
        logits = torch.cat([model(EX[i:i + 64].to(dev)).float().cpu() for i in range(0, len(EX), 64)])
    pred = (logits > 0).float()
    row = {"modelj_test": mj, "n_train": ntr, "n_eval": len(recs)}
    for k in K.unique().tolist():
        m = K == k; L, Y = logits[m], EY[m]
        top = torch.zeros_like(L).scatter_(1, L.topk(k, dim=1).indices, 1.0)
        row[f"k{k}"] = {"acc": 100 * (pred[m] == Y).float().mean().item(), "pred_pos": pred[m].sum(1).mean().item(),
                        "oracle_k_acc": 100 * (top == Y).float().mean().item()}
    out[cond] = row
    print("RESULT", cond + SFX, json.dumps(row), flush=True)
    json.dump(out, open(SD / f"probe_{TREE}_{MODE}_{len(recs)}{SFX}.json", "w"), indent=1)
