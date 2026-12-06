"""R-DSProbe (unchanged architecture/optimizer, 20 membership outputs) on one LoRA'd matrix W = W_base + 4 B A of the
class-subset LLM zoo (llm/lora_cls_zoo.py; $RP_WORK/llm_cls or llm_cls_r16).
Real pool split: train 0:400, val 400:500, test 500:700 ("MJ test" analogue). Extra eval sets: evalk (k = 2/5/10/15/18), evfr
(k = 10, posts per class 5/20/100). Proxies are mean-matched to the label-free real train pool as in rootproxies.build_training_set:
W = W_base + mu_R + s (P - mu_P), s = E||R|| / E||P||, one (mu_P, s) per proxy pool.
COND tokens joined by '+': R<n> real train, P<n> pk10, K<n> pkmix, F<n> pfrmix (suffix 's' = shuffled labels), e.g. R400+P800+K400.
Usage: python llm/lora_cls_probe.py DEVICE LAYERKEY COND [COND ...]      (LLMC_EPOCHS3000 env: optimisation budget in batches, default 3000)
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
from dsprobe.experiments import Job, configurations  # noqa: E402
from dsprobe.models import build_model  # noqa: E402
from dsprobe.training import fit, seed_everything  # noqa: E402

dev, key, conds = sys.argv[1], sys.argv[2], sys.argv[3:]
D = paths.work() / os.environ.get("LLMC_DIR", "llm_cls")  # zoo written by llm/lora_cls_zoo.py (rank 16: llm_cls_r16)
layer, proj = key.split(".")
with safe_open(os.path.join(os.environ.get("QWEN_DIR", str(paths.data() / "Qwen2-1.5B")), "model.safetensors"), "pt") as f:
    W0 = f.get_tensor(f"model.layers.{layer}.self_attn.{proj}.weight").float()


def load(pool):
    out = {}
    for f in sorted(D.glob(f"{pool}_*.pt")):
        for r in torch.load(f, weights_only=False):
            A, B = r["lora"][key]
            out[r["k"]] = dict(d=(B.float() @ A.float()) * 4.0, y=torch.as_tensor(r["member"]).float(), n_cls=r["n_cls"], npc=r["npc"])
    return out


real = load("real")
TR = [k for k in range(0, 400) if k in real]; VA = [k for k in range(400, 500) if k in real]; TE = [k for k in range(500, 700) if k in real]
mu_R = torch.stack([real[k]["d"] for k in TR]).mean(0); nR = torch.stack([real[k]["d"].norm() for k in TR]).mean()
pools = {t: load(p) for t, p in {"P": "pk10", "K": "pkmix", "F": "pfrmix"}.items()}
cal = {}
for t, d in pools.items():
    if d:
        Pm = torch.stack([v["d"] for v in d.values()]); cal[t] = (Pm.mean(0), nR / Pm.norm(dim=(1, 2)).mean())
        print(f"[{key}] pool {t}: {len(d)} leaves, scale {float(cal[t][1]):.2f}", flush=True)
evals = {"evalk": load("evalk"), "evfr": load("evfr")}
print(f"[{key}] real {len(real)} (train {len(TR)} val {len(VA)} test {len(TE)}) evalk {len(evals['evalk'])} evfr {len(evals['evfr'])}", flush=True)


def real_set(ks):
    return torch.stack([W0 + real[k]["d"] for k in ks]), torch.stack([real[k]["y"] for k in ks])


def proxy_set(t, n, shuffle=False):
    d = pools[t]; ks = sorted(d)[:n]; mu, s = cal[t]
    X = torch.stack([W0 + mu_R + s * (d[k]["d"] - mu) for k in ks]); Y = torch.stack([d[k]["y"] for k in ks])
    if shuffle:
        Y = Y[torch.randperm(len(Y), generator=torch.Generator().manual_seed(4242))]
    return X, Y


val, test = real_set(VA), real_set(TE)
out = {}
for cond in conds:
    parts = []
    for tok in cond.split("+"):
        sh = tok.endswith("s"); n = int(tok[1:].rstrip("s"))
        parts.append(real_set(TR[:n]) if tok[0] == "R" else proxy_set(tok[0], n, sh))
    X = torch.cat([q[0] for q in parts]); Y = torch.cat([q[1] for q in parts])
    b = math.ceil(len(X) / 128); ep = math.ceil(int(os.environ.get("LLMC_BATCHES", 3000)) / b); ev = max(1, ep // 20)
    mcfg, tcfg = configurations(Job("membership", "SupViT", 53, "r_dsprobe", 1), tuple(W0.shape))
    mcfg = replace(mcfg, num_classes=20); tcfg = replace(tcfg, epochs=ep, eval_every=ev, num_workers=0)
    seed_everything(int(os.environ.get("LLMC_SEED", 1)))
    model = build_model(mcfg, X.mean(0))
    res, states = fit(model, (X, Y), {"id": val}, {"id": test}, tcfg, 1, dev)
    r = res["results"]["id"]
    model.load_state_dict(states["id"]); model.to(dev).eval()
    row = dict(n=len(X), test=round(r["test"]["accuracy"], 2), val=round(r["validation"]["accuracy"], 2), ep=r["validation"]["epoch"])
    for name, E in evals.items():
        if not E:
            continue
        ks = sorted(E); EX = torch.stack([W0 + E[k]["d"] for k in ks]); EY = torch.stack([E[k]["y"] for k in ks])
        grp = torch.tensor([E[k]["n_cls"] if name == "evalk" else E[k]["npc"] for k in ks])
        with torch.no_grad():
            L = torch.cat([model(EX[i:i + 64].to(dev)).float().cpu() for i in range(0, len(EX), 64)])
        pred = (L > 0).float(); sub = {}
        for gv in grp.unique().tolist():
            m = grp == gv; Ym = EY[m]; kk = int(Ym.sum(1)[0])
            top = torch.zeros_like(L[m]).scatter_(1, L[m].topk(kk, dim=1).indices, 1.0)
            sub[str(gv)] = dict(acc=round(100 * (pred[m] == Ym).float().mean().item(), 2), pred_pos=round(pred[m].sum(1).mean().item(), 2),
                                oracle=round(100 * (top == Ym).float().mean().item(), 2))
        row[name] = sub
        if name == "evalk":
            row["evalk_mean"] = round(sum(v["acc"] for v in sub.values()) / len(sub), 2)
    out[cond] = row
    print("RESULT", key, cond, json.dumps(row), flush=True)
    tag = os.environ.get("LLMC_TAG", "")
    json.dump(out, open(D / f"probe_{key}_{'_'.join(conds)}{tag}.json", "w"), indent=1)
