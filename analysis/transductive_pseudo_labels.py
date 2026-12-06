"""Transductive self-training baseline (tab:transductive). The auditor has the unlabelled models to audit.
1) real-only probe (seed S) scores the k-shift-MJ leaves; 2) per-model 2-means turns scores into pseudo-labels (label-free);
3) a bank = all real training leaves + the 200 audited leaves with pseudo-labels (raw weights, no calibration needed: they are full fine-tunes);
4) the probe is retrained (official recipe) and evaluated on the same audited leaves (transductive).
Usage: python analysis/transductive_pseudo_labels.py DEVICE TREE SEED SET   -> $RP_WORK/banks/TREE/realall+pseudo{SET}{SEED}"""
import glob, json, os, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z, REPO = paths.work(), paths.use_rdsprobe()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/), R-DSProbe checkout
from dsprobe.experiments import Job, configurations  # noqa
from dsprobe.models import build_model  # noqa
from dsprobe.modelj_data import CIFAR100_CLASSES, ModelJDataset, load_reference  # noqa
dev, T, S, SET = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
L = {"DINO": 47, "SupViT": 53, "MAE": 65, "ResNet": 98}[T]
DATA = paths.modelj_data(T)
REF = {"DINO": "DINO.bin", "SupViT": "SupViT.safetensors", "MAE": "MAE.safetensors", "ResNet": "ResNet.bin"}[T]
SFX = "" if S == 1 else f"_seed{S}"
recs = sorted([r for f in glob.glob(str(Z / "displacements" / f"{T}_{SET}[0-9]*.pt")) for r in torch.load(f, weights_only=False)], key=lambda r: r["leaf_pos"])
tr = ModelJDataset(DATA, T, L, "train")
Wpre = load_reference(REPO / "references" / REF, T, tr.layer_name, tr.input_shape).float()
EX = torch.stack([Wpre + r["disp"][max(x for x in r["disp"] if isinstance(x, int))].float().view(tr.input_shape) for r in recs])
st = torch.load(Z / f"probes/state_{T}_real{SFX}.pt", weights_only=False)
mcfg, _ = configurations(Job("membership", T, L, "r_dsprobe", S), tr.input_shape)
model = build_model(mcfg, reference=torch.zeros(tr.input_shape)).to(dev); model.load_state_dict(st["state"]); model.eval()
with torch.no_grad(): LG = torch.cat([model(EX[i:i + 64].to(dev)).float().cpu() for i in range(0, len(EX), 64)])
def kmeans2(x):
    c0, c1 = x.min(), x.max()
    for _ in range(50):
        a = (x - c1).abs() < (x - c0).abs()
        if a.all() or (~a).all(): break
        c0, c1 = x[~a].mean(), x[a].mean()
    return a
PL = torch.stack([kmeans2(x) for x in LG]).float(); Y = torch.stack([r["label"].float() for r in recs])
name = f"realall+pseudo{SET}{S}"; root = Z / "banks" / T / name / T
(root / "train").mkdir(parents=True)
for split in ("val", "test"): os.symlink(DATA / T / split, root / split)
for p in tr.paths: os.symlink(p.parents[2], root / "train" / p.parents[2].name)
for k in range(len(recs)):
    leaf = root / "train" / f"models--zoogen__{T}__pse_{k:05d}"
    (leaf / "refs").mkdir(parents=True); (leaf / "refs" / "main").write_text("pse"); (leaf / "snapshots" / "pse").mkdir(parents=True)
    names = [CIFAR100_CLASSES[c] for c in torch.nonzero(PL[k]).flatten().tolist()]
    save_file({tr.layer_name: EX[k].contiguous()}, str(leaf / "snapshots/pse/model.safetensors"), metadata={"dataset_chosen_targets": str(names)})
print(json.dumps({"tree": T, "seed": S, "bank": name, "n_real": len(tr.paths), "n_pseudo": len(recs),
                  "pseudo_label_acc": round(100 * (PL == Y).float().mean().item(), 2), "pseudo_pos": round(PL.sum(1).mean().item(), 1)}))
