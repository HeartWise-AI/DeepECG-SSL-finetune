"""ACO scores of the image models on MHI validation pages and Smith blog images.

mix50: DINOv3 fine-tuned for ACO (Ram). clip_probe / clip_ft20: DeepECG-CLIP (DINOv3-SigLIP2, run zo59vdxk, epoch 30)
with a frozen linear probe (Shreya) or 20% fine-tuned. Each keeps its own published preprocessing. No training here.
Usage: score_images.py {mix50|clip_probe|clip_ft20} {check|mhi_val|blog} OUT_DIR   (PNG_REPO = DeepECG-PNG checkout)
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.environ.get("PNG_REPO", "/volume/DeepECG-PNG"))
import models.dino  # noqa: E402,F401
import models.dinov3_clip  # noqa: E402,F401
from utils.image import process_image  # noqa: E402
from utils.registry import ModelRegistry  # noqa: E402

R = "/media/data1/models/DeepECG-PNG/"
F = R + "acs_ft20_dinov3_siglip2_epoch030/"
W = os.environ["IMAGE_CACHE"] + "/"  # local copies: w/{mix50,backbone,ft20}.pth, w/epoch_030.pt, w/hf/, val/{row}.png
PAGES = "/media/data1/datasets/DeepACO/acs_v6_3head_final_png.parquet"
BLOG = "/media/data1/datasets/DeepACO/smith_ecg_blog/"
SIZE = {"mix50": (224, "rgb"), "clip_probe": ([448, 896], "grayscale"), "clip_ft20": ([448, 896], "grayscale")}


def load(path, ck):
    s = torch.load(path, map_location="cpu", weights_only=False)
    for k in ck:
        s = s.get(k, s)
    return {k.removeprefix("module."): v for k, v in s.items()}


def build(name):
    if name == "mix50":
        k = dict(num_classes=1, pretrained=True, variant="vitb16", freeze_backbone=True, use_explora=True)
        k.update(explora_unfrozen_blocks=3, lora_rank=16, lora_alpha=64, lora_dropout=0.1, weights_source="meta")
        k.update(checkpoint_path=W + "w/backbone.pth")
        net = ModelRegistry.create("dino_v3", num_location_classes=4, add_acco_head=True, **k)
        miss, extra = net.load_state_dict(load(W + "w/mix50.pth", ["model_state_dict", "model"]), strict=False)
        print("mix50 missing", len(miss), "unexpected", len(extra))
        assert not extra and not miss
        net = net.cuda().eval()
        return lambda x: net(x)["logits"].float().reshape(-1).sigmoid()
    if name == "clip_ft20":
        net = ModelRegistry.create(
            "dinov3_vitb16_clip", num_classes=1, pretrained=True, hf_name=W + "w/hf", dropout_rate=0.1
        )
        net.load_state_dict(load(W + "w/ft20.pth", ["model_state_dict", "model"]), strict=True)
        net = net.cuda().eval()
        return lambda x: net(x).float().reshape(-1).sigmoid()
    from safetensors.torch import load_file

    net = ModelRegistry.create(
        "dinov3_vitb16_clip", num_classes=512, pretrained=True, hf_name=W + "w/hf", dropout_rate=0.0
    )
    net.load_state_dict(load(W + "w/epoch_030.pt", ["image_encoder"]), strict=True)
    net = net.cuda().eval()
    h = {k: v.cuda() for k, v in load_file(F + "probes_all18/aco_aug/classifier.safetensors").items()}

    def f(x):
        with torch.autocast("cuda", torch.bfloat16):
            z = net.extract_features(x)
        return (((z.float() - h["mean"]) / h["scale"]) @ h["weight"].T + h["bias"]).reshape(-1).sigmoid()

    return f


class Pages(torch.utils.data.Dataset):
    def __init__(self, paths, name, flatten):
        self.p, (self.size, self.color), self.flatten = list(paths), SIZE[name], flatten

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        im = Image.open(self.p[i])
        if self.flatten:  # blog images only, as in Shreya's run; MHI pages go through the models' own loader unchanged
            im = ImageOps.exif_transpose(im)
        if self.flatten and im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
        k = dict(resize=self.size, color_mode=self.color, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return torch.from_numpy(process_image(im, **k))


@torch.no_grad()
def score(name, paths, flatten):
    f = build(name)
    d = torch.utils.data.DataLoader(Pages(paths, name, flatten), 32, num_workers=int(os.environ.get("WORKERS", 12)))
    return np.concatenate([f(x.cuda()).cpu().numpy() for x in d])


if __name__ == "__main__":
    name, what, out = sys.argv[1:4]
    if what == "blog":
        d = pd.read_csv(BLOG + "aco_split_v1/split.csv", dtype={"image_id": str})
        d["path"] = os.environ.get("BLOG_IMAGES", BLOG + "aco_validation_v1/images/") + d.image_id + ".png"
    else:
        d = pd.read_parquet(PAGES)
        d = d[d.Split == "val"].reset_index(drop=True).rename(columns={"png_path": "path"})
        d = d.iloc[:64] if what == "check" else d
        d["file"], d["path"] = d.path, [f"{W}val/{i}.png" for i in d.index]
    p = score(name, d.path, what == "blog")
    assert np.isfinite(p).all() and len(p) == len(d)
    if what != "check":
        f = f"{out}/{name}_{what}.npy"
        assert not os.path.exists(f), "already scored"
        np.save(f, p)
    print(name, what, "scored", len(p))
    if name == "clip_ft20" and what != "blog":
        s = pd.read_csv(F + "aco/scores/val_clean/test_preds.csv").set_index("file").pred_ACO
        print("largest difference from the saved scores", float(np.abs(s[d.file].to_numpy() - p).max()))
