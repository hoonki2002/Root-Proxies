"""Images generated from CIFAR-100 class names only (sd-turbo, 1 step, 512 px), downsampled to 32 px (area).
No CIFAR image is used. Output: {img: uint8 Nx3x32x32, fine_label: HF fine-label ids} for rootproxies.train_models --image-file.
Usage: python analysis/generate_class_name_images.py DEVICE N_PER_CLASS OUT.pt
"""
import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from diffusers import AutoPipelineForText2Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootproxies import paths  # noqa: E402
Z = paths.work()  # work root ($RP_WORK: displacements/ banks/ probes/ analysis/)
dev, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
names = ["crab" if n == "cra" else n for n in load_from_disk(str(paths.data() / "cifar100"))["train"].features["fine_label"].names]
pipe = AutoPipelineForText2Image.from_pretrained(os.environ.get("SD_TURBO", "stabilityai/sd-turbo"), torch_dtype=torch.float16, variant="fp16").to(dev)
pipe.set_progress_bar_config(disable=True)
T = ["a photo of a {}.", "a close-up photo of a {}.", "a photo of the small {}.", "a bright photo of a {}.",
     "a low-resolution photo of a {}.", "a photo of a {} in its natural setting.", "a cropped photo of a {}.", "a photo of one {}."]
B = 25; imgs, labs = [], []
g = torch.Generator(dev)
for c, n in enumerate(names):
    n2 = n.replace("_", " ")
    for b in range(0, N, B):
        prompts = [T[(b + i) % len(T)].format(n2) for i in range(min(B, N - b))]
        g.manual_seed(1_000_003 * c + b)
        with torch.no_grad():
            im = pipe(prompt=prompts, num_inference_steps=1, guidance_scale=0.0, height=512, width=512, generator=g, output_type="pt").images
        im = F.interpolate(im.float(), size=32, mode="area")
        imgs.append((im * 255).round().clamp(0, 255).to(torch.uint8).cpu()); labs += [c] * len(prompts)
    print("class", c, n, flush=True)
X = torch.cat(imgs); torch.save({"img": X, "fine_label": torch.tensor(labs)}, out)
# preview: first image of the first 64 classes
try:
    import torchvision.utils as vu
    vu.save_image(X[::N][:64].float() / 255, out.replace(".pt", "_preview.png"), nrow=8)
except Exception as e:
    print("no preview", e)
print("saved", X.shape, out)
