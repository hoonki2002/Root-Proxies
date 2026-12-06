"""Train models from a Model-J root and keep the displacement of the probed layer.

Used for every model we train ourselves: root proxies (short, one fixed recipe, constant learning rate, optional LP-FT head phase),
full-length leaves of the equal-compute baselines, and all evaluation leaves (k-shift, k-shift-MJ, k-extreme, frac, imbalance,
superclass, joint shift) and diagnostic proxies.

Each model: attach a fresh |S|-way head to the root of TREE, fine-tune the whole network on the CIFAR-100 images of the label set S
(batch 64, AdamW with the tree's Model-J learning rate / weight decay unless --mj-random / --mj-short), and save
W_step - W_0 of the probed layer at the requested steps.

Label sets come from fixed, seeded lists indexed by list position (--new a:b):
  k = 50              the fixed list of seed 777 (matched proxies)
  --k-mix a:b         k ~ U[a, b] per position, list seed 7799 (mixed-k proxies)
  --k-classes K       fixed k = K, list seed 7770 + K
  --k-list k1,k2,...  k = list[i % len] (evaluation leaves; use --list-seed to keep the streams disjoint from the proxies)
  --superclass        with --k-list: unions of k/5 whole CIFAR-100 superclasses
or from the label sets of real Model-J training leaves (--real a:b, positions in the seed-0 order of the training split).
The training seed of position i is seed_base + i (default 50000; 90000 for --real), so chunks can be trained in any order.

Output: $RP_WORK/displacements/<tag>.pt, a list of records
  {leaf_pos, new, label (100-dim multi-hot), disp {step: dW (fp16)}, acc, hp, frac, imbalance, n_img, final_loss, seconds}.
Example (SupViT matched proxies, positions 0-19):
  python -m rootproxies.train_models --tree SupViT --steps 200 --new 0:20 --tag SupViT_plain500000-0019
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import ResNetConfig, ResNetForImageClassification, ViTConfig, ViTForImageClassification

IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
TREES = {  # Model-J leaf metadata: lr / wd ; probed layer = R-DSProbe main layer
    "SupViT": dict(root="SupViT.safetensors", block=6, L=53, lr=7e-5, wd=0.01, norm=((0.5,) * 3, (0.5,) * 3), full=666),
    "MAE": dict(root="MAE.safetensors", block=8, L=65, lr=3e-5, wd=0.03, norm=IMNET, full=666),
    "DINO": dict(root="DINO.bin", block=5, L=47, lr=9e-5, wd=0.007, norm=IMNET, full=1998),
    "ResNet": dict(root="ResNet.bin", L=98, lr=3e-4, wd=0.009, norm=IMNET, full=2331, crop=False,
                   key="resnet.encoder.stages.3.layers.0.shortcut.convolution.weight"),
}

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--tree", required=True, choices=list(TREES))
p.add_argument("--cifar", default="", help="CIFAR-100 dataset saved with datasets.save_to_disk (default: $RP_DATA/cifar100)")
p.add_argument("--new", default="", help="a:b range into the fixed NEW subset list")
p.add_argument("--steps", type=int, default=100)
p.add_argument("--lr-mult", type=float, default=1.0, help="multiply the tree learning rate (proxy only)")
p.add_argument("--head-steps", type=int, default=0, help="LP-FT: train only the new head for this many steps first")
p.add_argument("--head-lr", type=float, default=1e-3)
p.add_argument("--extra-blocks", default="", help="ViT only: also save attn-out of these blocks, e.g. 6,8")
p.add_argument("--save-steps", default="", help="comma list of steps to save (default: --steps only)")
p.add_argument("--real", default="", help="a:b positions (seed-0 order) of REAL train leaves whose classes to use")
p.add_argument("--k-classes", type=int, default=50, help="classes per subset (50 = the fixed matched list, seed 777)")
p.add_argument("--k-mix", default="", help="a:b -> classes per subset drawn uniformly from [a,b] (overrides --k-classes)")
p.add_argument("--k-list", default="", help="comma list; subset i uses k = list[i mod len] classes (evaluation leaves)")
p.add_argument("--list-seed", type=int, default=-1, help="override the subset-list generator seed (disjoint from proxy lists)")
p.add_argument("--seed-base", type=int, default=-1, help="override the per-leaf training seed base (default 50000)")
p.add_argument("--cosine", action="store_true", help="cosine lr decay over the run (real-leaf style, no LP-FT)")
p.add_argument("--data-split", default="train", choices=["train", "test"], help="CIFAR-100 split the proxy trains on (test = same classes, unseen images)")
p.add_argument("--mj-random", action="store_true", help="per-leaf Model-J hyperparameters (lr, wd, epochs x 333 steps, scheduler, crop, flip) "
               "drawn uniformly from the SupViT Model-J metadata lists; disp saved under key FINAL=10**6")
p.add_argument("--mj-short", action="store_true", help="proxy with per-proxy Model-J-style random lr / wd / scheduler / crop / flip, "
               "but the usual short length (--steps, after --head-steps LP); saved under the normal step keys")
p.add_argument("--frac", type=float, default=1.0, help="keep this fraction of the training images of each chosen class (per-leaf random subset)")
p.add_argument("--imbalance", type=float, default=1.0, help="long-tailed per-class sizes: class of random rank r keeps imbalance**(-r/(k-1)) of its images (1 = balanced)")
p.add_argument("--imb-mix", default="", help="a:b -> per-leaf imbalance ratio drawn log-uniformly from [a,b] (overrides --imbalance)")
p.add_argument("--frac-mix", default="", help="a:b -> per-leaf image fraction drawn log-uniformly from [a,b] (overrides --frac)")
p.add_argument("--eval-acc", action="store_true", help="also measure CIFAR-100 test accuracy on the chosen classes (after the head phase and at every save step)")
p.add_argument("--superclass", action="store_true", help="with --k-list: label set = k/5 whole CIFAR-100 superclasses (semantically coherent subsets)")
p.add_argument("--start", default="", help="start the proxy from ANOTHER tree root (same ViT-B/16 geometry); displacement is measured from that start")
p.add_argument("--corrupt", default="", help="comma list of per-image corruptions drawn uniformly: gray,noise,blur (domain shift of the proxy data)")
p.add_argument("--label-noise", type=float, default=0.0, help="fraction of the leaf images whose label is replaced by another chosen class (fixed per image)")
p.add_argument("--image-file", default="", help="torch file {img: uint8 Nx3x32x32, fine_label: HF fine-label ids} replacing the CIFAR-100 training images")
p.add_argument("--device", default="cuda:0")
p.add_argument("--tag", required=True, help="output file name: $RP_WORK/displacements/<tag>.pt")
args = p.parse_args()
cfg_t = TREES[args.tree]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402

REPO = paths.use_rdsprobe()
from dsprobe.modelj_data import CIFAR100_CLASSES  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device(args.device)
CIFAR = Path(args.cifar) if args.cifar else paths.data() / "cifar100"

NEW = []
_g = torch.Generator().manual_seed(777)
for _ in range(4000):
    v = torch.zeros(100); v[torch.randperm(100, generator=_g)[:50]] = 1.0; NEW.append(v)
if args.k_mix or args.k_classes != 50 or args.k_list:  # other subset sizes: separate fixed list
    _lo, _hi = map(int, args.k_mix.split(":")) if args.k_mix else (args.k_classes, args.k_classes)
    _KL = [int(x) for x in args.k_list.split(",")] if args.k_list else []
    _seed = args.list_seed if args.list_seed >= 0 else (7799 if args.k_mix else 7770 + args.k_classes)
    _g = torch.Generator().manual_seed(_seed); NEW = []
    for _i in range(4000):
        _kk = _KL[_i % len(_KL)] if _KL else (int(torch.randint(_lo, _hi + 1, (1,), generator=_g)) if args.k_mix else args.k_classes)
        v = torch.zeros(100); v[torch.randperm(100, generator=_g)[:_kk]] = 1.0; NEW.append(v)

from datasets import load_from_disk  # noqa: E402
cif = load_from_disk(str(CIFAR))[args.data_split]
hf_names = ["crab" if n == "cra" else n for n in cif.features["fine_label"].names]
imgs = torch.from_numpy(np.stack([np.asarray(im) for im in cif["img"]])).permute(0, 3, 1, 2).contiguous().to(dev)
labels_hf = torch.tensor(cif["fine_label"], device=dev)
if args.image_file:  # external images (e.g. generated from class names), same label ids
    _d = torch.load(args.image_file, weights_only=False); imgs = _d["img"].contiguous().to(dev); labels_hf = _d["fine_label"].long().to(dev); del _d
name_to_hf = {n: i for i, n in enumerate(hf_names)}
if args.superclass:  # label sets made of whole superclasses (5 fine classes each); k must be a multiple of 5
    _fc = dict(zip(cif["fine_label"], cif["coarse_label"]))
    _groups = [[ci for ci, n in enumerate(CIFAR100_CLASSES) if _fc[name_to_hf[n]] == g] for g in range(20)]
    assert all(len(x) == 5 for x in _groups), [len(x) for x in _groups]
    _KL = [int(x) for x in args.k_list.split(",")]
    _g = torch.Generator().manual_seed(args.list_seed); NEW = []
    for _i in range(4000):
        v = torch.zeros(100)
        for _sg in torch.randperm(20, generator=_g)[:_KL[_i % len(_KL)] // 5].tolist():
            v[_groups[_sg]] = 1.0
        NEW.append(v)
cfg_n = TREES[args.start] if args.start else cfg_t  # input normalisation of the start checkpoint
mean = torch.tensor(cfg_n["norm"][0], device=dev).view(1, 3, 1, 1)
std = torch.tensor(cfg_n["norm"][1], device=dev).view(1, 3, 1, 1)
if args.eval_acc:
    _ct = load_from_disk(str(CIFAR))["test"]
    timgs = torch.from_numpy(np.stack([np.asarray(im) for im in _ct["img"]])).permute(0, 3, 1, 2).contiguous().to(dev)
    tlabels = torch.tensor(_ct["fine_label"], device=dev)


def evaluate(model, remap):  # test accuracy on the test images of the chosen classes (no augmentation)
    model.eval(); tp = torch.nonzero(remap[tlabels] >= 0).flatten(); correct = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(tp), 256):
            sel = tp[i:i + 256]
            x = F.interpolate(timgs[sel].float() / 255.0, size=224, mode="bilinear", align_corners=False)
            correct += (model(pixel_values=(x - mean) / std).logits.argmax(1) == remap[tlabels[sel]]).sum().item()
    model.train(); return 100.0 * correct / len(tp)

rp = REPO / "references" / cfg_n["root"]
raw = load_file(str(rp)) if rp.suffix == ".safetensors" else torch.load(rp, map_location="cpu", weights_only=True)
if (args.start or args.tree) == "DINO":  # plain ViTModel keys -> ViTForImageClassification keys
    raw = {f"vit.{k}": v for k, v in raw.items() if not k.startswith("pooler.")}
IS_RESNET = args.tree == "ResNet"
root_sd = {k: v for k, v in raw.items() if k.startswith("resnet." if IS_RESNET else "vit.")}
LAYER_KEY = cfg_t["key"] if IS_RESNET else f"vit.encoder.layer.{cfg_t['block']}.attention.output.dense.weight"
W_pre = root_sd[LAYER_KEY].float()  # full tensor shape (ResNet: 2048x1024x1x1)


def make_model(gen, n_cls=50):
    if IS_RESNET:  # microsoft/resnet-101 geometry
        model = ResNetForImageClassification(ResNetConfig(depths=[3, 4, 23, 3], layer_type="bottleneck",
                                                          hidden_sizes=[256, 512, 1024, 2048], embedding_size=64, num_labels=n_cls))
        head = model.classifier[1]
    else:
        model = ViTForImageClassification(ViTConfig(num_labels=n_cls)); head = model.classifier
    missing, unexpected = model.load_state_dict(root_sd, strict=False)
    ok = {"classifier.1.weight", "classifier.1.bias"} if IS_RESNET else {"classifier.weight", "classifier.bias"}
    missing = [m for m in missing if not m.endswith("num_batches_tracked")]
    assert set(missing) <= ok and not unexpected, (missing[:5], unexpected[:5])
    with torch.no_grad():
        head.weight.normal_(0, 0.02, generator=gen); head.bias.zero_()
    return model.to(dev)


def backbone(model):
    return model.resnet if IS_RESNET else model.vit


def probed_weight(model):
    return dict(model.named_parameters())[LAYER_KEY]


def batch_transform(x, gen, crop=None, flip_on=True):
    B = x.shape[0]
    x = x.float() / 255.0
    if (cfg_t.get("crop", True) if crop is None else crop):
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i = torch.randint(0, 9, (B,), generator=gen); j = torch.randint(0, 9, (B,), generator=gen)
        x = torch.stack([x[b, :, i[b]:i[b] + 32, j[b]:j[b] + 32] for b in range(B)])
    if args.corrupt:  # per-image corruption at 32 px
        _modes = args.corrupt.split(","); _m = torch.randint(0, len(_modes), (B,), generator=gen).to(x.device)
        for _j, _md in enumerate(_modes):
            _s = _m == _j
            if not _s.any(): continue
            if _md == "gray": x[_s] = x[_s].mean(1, keepdim=True).expand(-1, 3, -1, -1)
            elif _md == "noise": x[_s] = (x[_s] + 0.1 * torch.randn(x[_s].shape, generator=gen).to(x.device)).clamp(0, 1)
            elif _md == "blur": x[_s] = F.avg_pool2d(x[_s], 3, 1, 1, count_include_pad=False)
            else: raise ValueError(_md)
    flip = torch.rand(B, generator=gen) < 0.5
    if flip_on:
        x[flip] = x[flip].flip(-1)
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return (x - mean) / std


SAVE = sorted(set(map(int, args.save_steps.split(","))) if args.save_steps else {args.steps})
if args.real:
    from dsprobe.modelj_data import ModelJDataset
    _ds = ModelJDataset(paths.modelj_data(args.tree), args.tree, cfg_t["L"], "train")
    _order = torch.randperm(len(_ds), generator=torch.Generator().manual_seed(0)).tolist()


def run(k, real=False):
    y = _ds[_order[k]][1] if real else NEW[k]
    classes = [CIFAR100_CLASSES[c] for c in torch.nonzero(y).flatten().tolist()]
    remap = torch.full((100,), -1, device=dev, dtype=torch.long)
    remap[torch.tensor([name_to_hf[c] for c in classes], device=dev)] = torch.arange(len(classes), device=dev)
    pool = torch.nonzero(remap[labels_hf] >= 0).flatten()
    frac = args.frac
    if args.frac_mix:  # per-leaf log-uniform image fraction
        fa, fb = map(float, args.frac_mix.split(":"))
        frac = float(np.exp(np.random.default_rng((args.seed_base if args.seed_base >= 0 else 50_000) + k + 29).uniform(np.log(fa), np.log(fb))))
    imb = args.imbalance
    if args.imb_mix:  # per-leaf log-uniform imbalance ratio
        ia, ib = map(float, args.imb_mix.split(":"))
        imb = float(np.exp(np.random.default_rng((args.seed_base if args.seed_base >= 0 else 50_000) + k + 31).uniform(np.log(ia), np.log(ib))))
    if frac < 1.0 or imb > 1.0:  # per-class random subset, separate generator so frac=1 runs are unchanged
        fg, lab = torch.Generator().manual_seed(7_000_000 + (args.seed_base if args.seed_base >= 0 else 50_000) + k), remap[labels_hf[pool]]
        rank = torch.randperm(len(classes), generator=torch.Generator().manual_seed(8_000_000 + (args.seed_base if args.seed_base >= 0 else 50_000) + k))
        keep = []
        for j in range(len(classes)):
            fj = frac * (imb ** (-float(rank[j]) / max(1, len(classes) - 1)) if imb > 1.0 else 1.0)
            m = pool[lab == j]; keep.append(m[torch.randperm(len(m), generator=fg)[:max(1, round(fj * len(m)))].to(m.device)])
        pool = torch.cat(keep)
    tgt = remap[labels_hf].clone()
    if args.label_noise > 0:  # weak labels: a fixed fraction of the leaf images get another chosen class
        _ng = torch.Generator().manual_seed(6_000_000 + (args.seed_base if args.seed_base >= 0 else 50_000) + k)
        _fl = torch.rand(len(pool), generator=_ng) < args.label_noise
        _new = torch.randint(0, len(classes) - 1, (len(pool),), generator=_ng); _orig = tgt[pool].cpu(); _new = _new + (_new >= _orig).long()
        tgt[pool[_fl.to(pool.device)]] = _new[_fl].to(dev)
    gen = torch.Generator().manual_seed(((args.seed_base if args.seed_base >= 0 else 90_000) if real else (args.seed_base if args.seed_base >= 0 else 50_000)) + k)
    model = make_model(gen, len(classes)); model.train()
    if args.head_steps > 0:  # LP-FT: head only, backbone frozen (no backbone gradients)
        for prm in backbone(model).parameters():
            prm.requires_grad_(False)
        hopt = torch.optim.AdamW([q for n_, q in model.named_parameters() if n_.startswith("classifier")], lr=args.head_lr, weight_decay=0.0)
        for _ in range(args.head_steps):
            sel = pool[torch.randint(0, len(pool), (64,), generator=gen).to(dev)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=batch_transform(imgs[sel], gen)).logits
            hloss = F.cross_entropy(logits.float(), tgt[sel])
            hopt.zero_grad(set_to_none=True); hloss.backward(); hopt.step()
        for prm in backbone(model).parameters():
            prm.requires_grad_(True)
    acc = {0: evaluate(model, remap)} if args.eval_acc else {}
    hp, crop, flip_on, save = None, None, True, SAVE
    if args.mj_random or args.mj_short:  # Model-J SupViT metadata lists (batch 64 fixed)
        rng = np.random.default_rng((args.seed_base if args.seed_base >= 0 else 50_000) + k + 17)
        hp = dict(lr=float(rng.choice([3e-5, 5e-5, 7e-5, 9e-5, 1e-4, 3e-4, 5e-4])), wd=float(rng.choice([0.005, 0.007, 0.009, 0.01, 0.03, 0.05])),
                  epochs=int(rng.integers(2, 10)), sched=str(rng.choice(["constant_with_warmup", "cosine", "linear", "cosine_with_restarts", "constant"])),
                  crop=bool(rng.integers(2)), flip=bool(rng.integers(2)))
        if args.mj_short:   # epochs ignored: short proxy length
            hp["steps"] = max(SAVE); crop, flip_on = hp["crop"], hp["flip"]
        else:
            hp["steps"] = 333 * hp["epochs"]; crop, flip_on, save = hp["crop"], hp["flip"], [hp["steps"]]
        opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
        from transformers import get_scheduler
        sched = get_scheduler(hp["sched"], optimizer=opt, num_warmup_steps=int(0.1 * hp["steps"]) if hp["sched"] == "constant_with_warmup" else 0,
                              num_training_steps=hp["steps"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg_t["lr"] * args.lr_mult, weight_decay=cfg_t["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(SAVE)) if args.cosine else None
    t0, disp = time.time(), {}
    for step in range(1, max(save) + 1):
        sel = pool[torch.randint(0, len(pool), (64,), generator=gen).to(dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=batch_transform(imgs[sel], gen, crop, flip_on)).logits
        loss = F.cross_entropy(logits.float(), tgt[sel])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if sched:
            sched.step()
        if step in save:
            W = probed_weight(model).detach().float().cpu()
            disp[10 ** 6 if args.mj_random else step] = (W - W_pre).half()
            if args.eval_acc:
                acc[10 ** 6 if args.mj_random else step] = evaluate(model, remap)
            for blk in [int(x) for x in args.extra_blocks.split(",") if x]:
                kk = f"vit.encoder.layer.{blk}.attention.output.dense.weight"
                disp[f"b{blk}_{step}"] = (dict(model.named_parameters())[kk].detach().float().cpu() - root_sd[kk].float()).half()
    return {"leaf_pos": k, "new": not real, "label": y, "disp": disp, "acc": acc, "hp": hp, "frac": frac, "imbalance": imb, "n_img": int(len(pool)),
            "final_loss": float(loss), "seconds": time.time() - t0}


is_real = bool(args.real)
a, b = map(int, (args.real or args.new).split(":"))
res = []
for k in range(a, b):
    r = run(k, is_real); res.append(r)
    print(json.dumps({"tree": args.tree, "pos": k, "loss": round(r["final_loss"], 3), "sec": round(r["seconds"], 1), **({"hp": r["hp"]} if r["hp"] else {}),
                      **({"acc": {kk: round(v, 2) for kk, v in r["acc"].items()}} if r["acc"] else {})}), flush=True)
paths.displacements().mkdir(parents=True, exist_ok=True)
torch.save(res, paths.displacements() / f"{args.tag}.pt")
