"""LLM class-subset LoRA zoo (Model-J analogue for text): Qwen2-1.5B LoRAs fine-tuned as a newsgroup classifier on a SUBSET of
the 20 Newsgroups classes; label = multi-hot class membership (20 outputs). The probe question is the Model-J one: which classes
was this model fine-tuned on?
Format: "Classify the newsgroup of this post.\nPost: <first 160 tokens>\nNewsgroup:" -> " <label_text>" (loss on answer tokens + eos only).
LoRA r=4, alpha=16 (or r=16, alpha=64 with --rank 16 --alpha 64) on k_proj and v_proj of every layer.
Pools (--pool sets the seed base and default k / recipe):
  real   Model-J-style random recipe, k = 10 of 20: lr 10^U[-4.3,-3.3], wd 10^U[-6,-2], epochs {1,2,3}, batch {16,32},
         dropout U[0,0.1], linear decay.                                                            seed base 790000
  evalk  real recipe, k cycles over --k-set (default 2,5,10,15,18)                                  seed base 793000
  evfr   real recipe, k = 10, n per class cycles over --npc-set (default 5,20,100)                  seed base 794000
  pk10   proxy: fixed short recipe (lr 2e-4 const, batch 32, --proxy-steps 30, no dropout), k = 10  seed base 791000
  pkmix  proxy recipe, k ~ U[2,18]                                                                  seed base 792000
  pfrmix proxy recipe, k ~ U[2,18], n per class log-U[5,100]                                        seed base 795000
Per class, --npc (default 100) training posts are sampled per leaf from the train split.
Usage: python llm/lora_cls_zoo.py --pool real --range 0:25 --device cuda:1 --tag real_0000-0024
"""
from __future__ import annotations

import argparse
import json
import os
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--pool", required=True, choices=["real", "evalk", "evfr", "pk10", "pkmix", "pfrmix"])
p.add_argument("--range", required=True)
p.add_argument("--model", default=os.environ.get("QWEN_DIR", "data/Qwen2-1.5B"), help="Qwen2-1.5B checkpoint dir (env QWEN_DIR)")
p.add_argument("--data", default=os.environ.get("NG20_DIR", "data/ng20"), help="20 Newsgroups data dir (env NG20_DIR)")
p.add_argument("--out", default=os.path.join(os.environ.get("RP_WORK", "work"), "llm_cls"), help="zoo dir (rank-16 tree: $RP_WORK/llm_cls_r16)")
p.add_argument("--device", default="cuda:0")
p.add_argument("--proxy-steps", type=int, default=30)
p.add_argument("--proxy-lr", type=float, default=2e-4)
p.add_argument("--npc", type=int, default=100)
p.add_argument("--k-set", default="2,5,10,15,18")
p.add_argument("--npc-set", default="5,20,100")
p.add_argument("--micro", type=int, default=32)
p.add_argument("--tag", required=True)
p.add_argument("--rank", type=int, default=4, help="LoRA rank (paper: 4, and 16 with --alpha 64)")
p.add_argument("--alpha", type=float, default=16.0, help="LoRA alpha (alpha/r = 4 in both trees)")
args = p.parse_args()
dev = torch.device(args.device)
torch.backends.cuda.matmul.allow_tf32 = True
NC, R, ALPHA, MAXTOK = 20, args.rank, args.alpha, 160
SEED = {"real": 790_000, "pk10": 791_000, "pkmix": 792_000, "evalk": 793_000, "evfr": 794_000, "pfrmix": 795_000}[args.pool]
PROXY = args.pool.startswith("p")

# ---------------- data ----------------
rows = [json.loads(l) for l in open(f"{args.data}/train.jsonl")]
tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
NAMES = {}
for r in rows:
    NAMES[r["label"]] = r["label_text"]
assert len(NAMES) == NC
pre = tok("Classify the newsgroup of this post.\nPost: ", add_special_tokens=False)["input_ids"]
mid = tok("\nNewsgroup:", add_special_tokens=False)["input_ids"]
ANS = {c: tok(" " + NAMES[c], add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for c in range(NC)}
enc, lab = [], []
for r in rows:
    body = tok(r["text"].strip() or "(empty)", add_special_tokens=False)["input_ids"][:MAXTOK]
    x = pre + body + mid; a = ANS[r["label"]]
    enc.append(x + a); lab.append(len(x))  # loss from position len(x) on
BYC = {c: np.array([i for i, r in enumerate(rows) if r["label"] == c]) for c in range(NC)}

# ---------------- model + manual LoRA ----------------
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev)
model.requires_grad_(False)
model.config.use_cache = False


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


def step_loss(chunk):
    L = max(len(enc[i]) for i in chunk)
    ids = torch.full((len(chunk), L), tok.pad_token_id); att = torch.zeros((len(chunk), L), dtype=torch.long)
    labels = torch.full((len(chunk), L), -100)
    for j, i in enumerate(chunk):
        x = enc[i]; ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
        labels[j, lab[i]:len(x)] = torch.tensor(x[lab[i]:])
    labels = labels.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):  # lm_head only at answer positions (the full-vocab logits are the memory hog)
        h = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state[:, :-1]
        tgt = labels[:, 1:]; sel = tgt != -100
        logits = model.lm_head(h[sel]).float()
    return nn.functional.cross_entropy(logits, tgt[sel])


def run(k_leaf):
    rng = np.random.default_rng(SEED + k_leaf)
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    if args.pool in ("pkmix", "pfrmix"):
        kk = int(rng.integers(2, 19))
    elif args.pool == "evalk":
        ks = [int(x) for x in args.k_set.split(",")]; kk = ks[k_leaf % len(ks)]
    else:
        kk = 10
    if args.pool == "evfr":
        ns = [int(x) for x in args.npc_set.split(",")]; npc = ns[k_leaf % len(ns)]
    elif args.pool == "pfrmix":
        npc = int(round(math.exp(rng.uniform(math.log(5), math.log(100)))))
    else:
        npc = args.npc
    cls = sorted(rng.choice(NC, size=kk, replace=False).tolist())
    member = np.zeros(NC, dtype=np.float32); member[cls] = 1
    idx = np.concatenate([rng.choice(BYC[c], size=npc, replace=False) for c in cls])
    if not PROXY:
        hp = dict(lr=float(10 ** rng.uniform(-4.3, -3.3)), wd=float(10 ** rng.uniform(-6, -2)), epochs=int(rng.choice([1, 2, 3])),
                  bs=int(rng.choice([16, 32])), drop=float(rng.uniform(0, 0.1)))
        per = max(1, len(idx) // hp["bs"]); total = hp["epochs"] * per
    else:
        hp = dict(lr=args.proxy_lr, wd=0.0, steps=args.proxy_steps, bs=32, drop=0.0); total = hp["steps"]
    for m in loras.values():
        m.reset(gen, hp["drop"])
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["wd"])
    sched = None if PROXY else torch.optim.lr_scheduler.LambdaLR(opt, lambda t: max(0.0, 1 - t / total))
    model.train(); t0 = time.time(); n = 0; loss = torch.tensor(0.0)
    if PROXY:
        it = (idx[torch.randint(0, len(idx), (hp["bs"],), generator=gen).numpy()] for _ in range(hp["steps"]))
    else:
        def ep_iter():
            for _ in range(hp["epochs"]):
                perm = idx[torch.randperm(len(idx), generator=gen).numpy()]
                bs = min(hp["bs"], len(perm))
                for s in range(0, len(perm) - bs + 1, bs):
                    yield perm[s:s + bs]
        it = ep_iter()
    for b in it:
        opt.zero_grad(set_to_none=True)
        for c in range(0, len(b), args.micro):
            chunk = b[c:c + args.micro]
            loss = step_loss(chunk) * (len(chunk) / len(b)); loss.backward()
        opt.step(); n += 1
        if sched:
            sched.step()
    ab = {f"{i}.{nm}": (m.A.detach().half().cpu(), m.B.detach().half().cpu()) for (i, nm), m in loras.items()}
    return dict(k=k_leaf, pool=args.pool, member=member, n_cls=kk, npc=npc, hp=hp, steps=n, n_train=len(idx), lora=ab,
                final_loss=float(loss) * 1.0, seconds=time.time() - t0)


a, b = map(int, args.range.split(":"))
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
res = []
for k in range(a, b):
    r = run(k); res.append(r)
    print(json.dumps({"pool": args.pool, "k": k, "n_cls": r["n_cls"], "npc": r["npc"], "steps": r["steps"],
                      "hp": {kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in r["hp"].items()},
                      "loss": round(r["final_loss"], 3), "sec": round(r["seconds"], 1)}), flush=True)
torch.save(res, out / f"{args.tag}.pt.tmp"); (out / f"{args.tag}.pt.tmp").rename(out / f"{args.tag}.pt")
