"""LLM zoo (LoL-style reproduction): Qwen2-1.5B LoRAs on ARC (Easy+Challenge train), labelled by data-source membership.

Sources: 20 ARC sources from the question-id prefix; Mercury is always kept, and the other 19 are the labels.
Each leaf drops s ~ U[1,19] of the 19 sources.
--mode real  : LoL recipe, sampled per leaf: lr 10^U[-5,-3], wd 10^U[-6,-2], epochs {2,3,4}, batch {32,64,128},
               dropout U[0,.1]; LoRA r=4, alpha=16 on k_proj and v_proj of every layer; linear decay; full-sequence loss.
--mode proxy : fixed short recipe: lr 1e-4, wd 0, batch 64, --proxy-steps steps (default 25, about 15% of a typical real run), no dropout.
Saves per leaf the LoRA A/B of every layer (fp16) plus labels and hyperparameters.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["real", "proxy"])
p.add_argument("--range", required=True)
p.add_argument("--model", default=os.environ.get("QWEN_DIR", "data/Qwen2-1.5B"), help="Qwen2-1.5B checkpoint dir (env QWEN_DIR)")
p.add_argument("--arc", default=os.environ.get("ARC_DIR", "data/ai2_arc"), help="ai2_arc parquet dir (env ARC_DIR)")
p.add_argument("--out", default=os.path.join(os.environ.get("RP_WORK", "work"), "llm_arc"))
p.add_argument("--device", default="cuda:0")
p.add_argument("--proxy-steps", type=int, default=25)
p.add_argument("--proxy-lr", type=float, default=1e-4)
p.add_argument("--micro", type=int, default=32)
p.add_argument("--no-gc", action="store_true", help="disable gradient checkpointing (faster, more memory)")
p.add_argument("--tag", required=True)
args = p.parse_args()
dev = torch.device(args.device)
torch.backends.cuda.matmul.allow_tf32 = True

# ---------------- data ----------------
arc = pd.concat([pd.read_parquet(f"{args.arc}/ARC-Easy-train.parquet"), pd.read_parquet(f"{args.arc}/ARC-Challenge-train.parquet")])


def source(qid):
    s = qid.split("_")[0]
    return "CSZ" if s.startswith("CSZ") else ("NCEOGA" if s.startswith("NCEOGA") else s)


arc["src"] = arc["id"].map(source)
SOURCES = [s for s in arc["src"].value_counts().index if s != "Mercury"]
assert len(SOURCES) == 19, SOURCES


def fmt(row):
    labels = list(row["choices"]["label"]); texts = list(row["choices"]["text"])
    opts = " ".join(f"Answer{i + 1}: {t}" for i, t in enumerate(texts))
    fmt_ = "/".join(f"answer{i + 1}" for i in range(len(texts)))
    ans = labels.index(row["answerKey"]) + 1
    return (f"Please choose the correct answer to the question: {row['question']}\n\n{opts}\n\n"
            f"Answer format: {fmt_}\nthe correct answer is answer{ans}")


tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
arc["text"] = arc.apply(fmt, axis=1)
enc = [tok(t + tok.eos_token, add_special_tokens=False)["input_ids"][:256] for t in arc["text"]]
SRC = arc["src"].tolist()

# ---------------- model + manual LoRA ----------------
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev)
model.requires_grad_(False)
if not args.no_gc:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
R, ALPHA = 4, 16


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.zeros(R, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, R, device=dev))
        self.drop = 0.0

    def reset(self, gen, drop):
        with torch.no_grad():  # peft default: kaiming_uniform(a=sqrt(5)) on A, zeros on B
            bound = 1 / math.sqrt(self.A.shape[1])
            self.A.copy_((torch.rand(self.A.shape, generator=gen) * 2 - 1) * bound); self.B.zero_()
        self.drop = drop

    def forward(self, x):
        h = nn.functional.dropout(x, self.drop, self.training) if self.drop > 0 else x
        return self.base(x) + ((h.float() @ self.A.t()) @ self.B.t() * (ALPHA / R)).to(x.dtype)


loras = {}
for i, layer in enumerate(model.model.layers):
    for name in ("k_proj", "v_proj"):
        m = LoRA(getattr(layer.self_attn, name)); setattr(layer.self_attn, name, m); loras[(i, name)] = m
params = [q for m in loras.values() for q in (m.A, m.B)]


def batches(idx, bs, steps_or_epochs, gen, by_epoch):
    if by_epoch:
        for _ in range(steps_or_epochs):
            perm = idx[torch.randperm(len(idx), generator=gen).numpy()]
            for s in range(0, len(perm) - bs + 1, bs):
                yield perm[s:s + bs]
    else:
        for _ in range(steps_or_epochs):
            yield idx[torch.randint(0, len(idx), (bs,), generator=gen).numpy()]


def step_loss(ids_list):
    L = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), L), tok.pad_token_id); att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for j, x in enumerate(ids_list):
        ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
    ids, att = ids.to(dev), att.to(dev)
    lab = ids.masked_fill(att == 0, -100)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(input_ids=ids, attention_mask=att, labels=lab).loss


def run(k):
    rng = np.random.default_rng((710_000 if args.mode == "real" else 720_000) + k)
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    s = int(rng.integers(1, 20)); dropped = set(rng.choice(19, size=s, replace=False).tolist())
    member = np.array([0 if j in dropped else 1 for j in range(19)], dtype=np.float32)
    keep = {SOURCES[j] for j in range(19) if j not in dropped} | {"Mercury"}
    idx = np.array([i for i, sname in enumerate(SRC) if sname in keep])
    if args.mode == "real":
        hp = dict(lr=float(10 ** rng.uniform(-5, -3)), wd=float(10 ** rng.uniform(-6, -2)), epochs=int(rng.choice([2, 3, 4])),
                  bs=int(rng.choice([32, 64, 128])), drop=float(rng.uniform(0, 0.1)))
        total = hp["epochs"] * (len(idx) // hp["bs"])
    else:
        hp = dict(lr=args.proxy_lr, wd=0.0, steps=args.proxy_steps, bs=64, drop=0.0); total = hp["steps"]
    for m in loras.values():
        m.reset(gen, hp["drop"])
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: max(0.0, 1 - t / total)) if args.mode == "real" else None
    model.train(); t0 = time.time(); n = 0; loss = torch.tensor(0.0)
    it = batches(idx, hp["bs"], hp["epochs"], gen, True) if args.mode == "real" else batches(idx, hp["bs"], hp["steps"], gen, False)
    for b in it:
        opt.zero_grad(set_to_none=True)
        for c in range(0, len(b), args.micro):
            chunk = b[c:c + args.micro]
            loss = step_loss([enc[i] for i in chunk]) * (len(chunk) / len(b)); loss.backward()
        opt.step(); n += 1
        if sched:
            sched.step()
    ab = {f"{i}.{nm}": (m.A.detach().half().cpu(), m.B.detach().half().cpu()) for (i, nm), m in loras.items()}
    return dict(k=k, mode=args.mode, member=member, sources=SOURCES, hp=hp, steps=n, n_train=len(idx), lora=ab,
                final_loss=float(loss) * 1.0, seconds=time.time() - t0)


a, b = map(int, args.range.split(":"))
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
res = []
for k in range(a, b):
    r = run(k); res.append(r)
    print(json.dumps({"mode": args.mode, "k": k, "n_src": int(r["member"].sum()), "steps": r["steps"],
                      "hp": {kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in r["hp"].items()},
                      "sec": round(r["seconds"], 1)}), flush=True)
    if (k - a + 1) % 25 == 0 or k == b - 1:
        torch.save(res, out / f"{args.tag}.pt.tmp"); (out / f"{args.tag}.pt.tmp").rename(out / f"{args.tag}.pt")
