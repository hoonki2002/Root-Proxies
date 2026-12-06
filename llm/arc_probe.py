"""LLM zoo probe: R-DSProbe (unchanged architecture/optimizer) with 19 membership outputs on one LoRA'd matrix
W = W_base + (alpha/r) B A of Qwen2-1.5B (layer.proj, e.g. 14.v_proj; shape 256x1536).
Real leaves: train k in [0,300), val [300,350), test [350,500). Proxies are mean-matched to the label-free real train pool
as in rootproxies.build_training_set: W = W_base + mu_R + s (P - mu_P), s = E|R| / E|P| (displacements).
Usage: python llm/arc_probe.py DEVICE LAYERKEY COND [COND ...]      COND like R400, R100, P800, R100+P800, R400+P800, R400+P800s (s = labels shuffled)
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
REPO = paths.use_rdsprobe()
ZA = paths.work() / "llm_arc"  # zoo written by llm/arc_lora_zoo.py
from dsprobe.experiments import Job, configurations  # noqa: E402
from dsprobe.models import build_model  # noqa: E402
from dsprobe.training import fit, seed_everything  # noqa: E402

dev, key, conds = sys.argv[1], sys.argv[2], sys.argv[3:]
_sp = os.environ.get("LLM_SPLIT", "0:300,300:350,350:500")
TRAIN, VAL, TEST = (range(*map(int, t.split(":"))) for t in _sp.split(","))
layer, proj = key.split(".")
with safe_open(os.path.join(os.environ.get("QWEN_DIR", str(paths.data() / "Qwen2-1.5B")), "model.safetensors"), "pt") as f:
    W0 = f.get_tensor(f"model.layers.{layer}.self_attn.{proj}.weight").float()

real, prox = {}, {}
for f in sorted(ZA.glob("real_*.pt")):
    for r in torch.load(f, weights_only=False):
        real[r["k"]] = r
for f in sorted(ZA.glob("proxy_*.pt")):
    for r in torch.load(f, weights_only=False):
        prox[r["k"]] = r


def disp(r):
    A, B = r["lora"][key]
    return (B.float() @ A.float()) * 4.0  # alpha / r = 16 / 4


pool = [disp(real[k]) for k in TRAIN if k in real]
mu_R = torch.stack(pool).mean(0)
P_all = torch.stack([disp(prox[k]) for k in sorted(prox)]) if prox else None
if P_all is not None:
    mu_P = P_all.mean(0); s = torch.stack([d.norm() for d in pool]).mean() / P_all.norm(dim=(1, 2)).mean()
    print(f"[{key}] real {len(real)} proxies {len(prox)} scale {float(s):.2f}", flush=True)


def real_set(ks):
    ks = [k for k in ks if k in real]
    return torch.stack([W0 + disp(real[k]) for k in ks]), torch.stack([torch.as_tensor(real[k]["member"]) for k in ks])


def proxy_set(n, shuffle=False):
    ks = sorted(prox)[:n]
    X = torch.stack([W0 + mu_R + s * (disp(prox[k]) - mu_P) for k in ks])
    Y = torch.stack([torch.as_tensor(prox[k]["member"]) for k in ks])
    if shuffle:
        Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(4242))]
    return X, Y


val, test = real_set(VAL), real_set(TEST)
out = {}
for cond in conds:
    parts = []
    for tok in cond.split("+"):
        shuffle = tok.endswith("s"); n = int(tok[1:].rstrip("s"))
        parts.append(real_set([k for k in TRAIN if k in real][:n]) if tok[0] == "R" else proxy_set(n, shuffle))
    X = torch.cat([q[0] for q in parts]); Y = torch.cat([q[1] for q in parts])
    b = math.ceil(len(X) / 128); ep = math.ceil(3000 / b); ev = max(1, ep // 20)
    mcfg, tcfg = configurations(Job("membership", "SupViT", 53, "r_dsprobe", 1), tuple(W0.shape))
    mcfg = replace(mcfg, num_classes=19); tcfg = replace(tcfg, epochs=ep, eval_every=ev, num_workers=0)
    seed_everything(1)
    model = build_model(mcfg, X.mean(0))
    res, _ = fit(model, (X, Y), {"id": val}, {"id": test}, tcfg, 1, dev)
    r = res["results"]["id"]
    # majority baseline: predict each label's train-set majority
    maj = ((Y.mean(0) > 0.5).float() == test[1]).float().mean().item() * 100
    out[cond] = dict(n=len(X), test=r["test"]["accuracy"], val=r["validation"]["accuracy"], ep=r["validation"]["epoch"], majority=maj)
    print(f"RESULT {key} {cond} n={len(X)} test {r['test']['accuracy']:.2f} val {r['validation']['accuracy']:.2f} (majority {maj:.2f})", flush=True)
ZA.mkdir(parents=True, exist_ok=True)
json.dump(out, open(ZA / f"probe_{key}_{'_'.join(conds)}.json", "w"), indent=1)
