"""Tint one object gold in every frame before the InstructDiffusion edit.

Editing each view on its own lets InstructDiffusion invent a different object per view,
which a NeRF can't reconcile. Tinting the Lang-SAM mask first gives every view the same
starting colour, so a partial edit (RP_main.py --strength 0.6) only has to refine it.

    python scripts/pretint.py --input data/bear/images --mask-prompt bear --output data/bear_tint
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageFilter
from lang_sam import LangSAM

# Brightness -> gold, from deep shadow to highlight.
LEVELS = [0.0, 0.25, 0.55, 0.8, 1.0]
GOLD = np.array([[.05, .02, .0], [.30, .15, .03], [.72, .46, .10], [.95, .73, .28], [1.0, .93, .68]])


def tint(image, mask):
    rgb = np.asarray(image, dtype=np.float32) / 255
    grey = Image.fromarray((rgb @ [.299, .587, .114] * 255).astype(np.uint8))
    level = np.asarray(grey.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32) / 255  # soften stone speckle
    level = np.clip((level - .15) / .75, 0, 1)
    level = level * level * (3 - 2 * level)
    gold = np.stack([np.interp(level, LEVELS, GOLD[:, c]) for c in range(3)], -1)
    soft = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))
    alpha = np.asarray(soft, dtype=np.float32)[..., None] / 255
    return Image.fromarray(((rgb * (1 - alpha) + gold * alpha) * 255).clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mask-prompt", required=True)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    sam = LangSAM()
    for name in sorted(os.listdir(args.input)):
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        image = Image.open(os.path.join(args.input, name)).convert("RGB")
        masks = sam.predict(image, args.mask_prompt)[0].detach().cpu().numpy()
        if len(masks) == 0:
            print(f"[{name}] NOT FOUND: no {args.mask_prompt}; copied unchanged", flush=True)
        else:
            mask = np.logical_or.reduce(masks)
            print(f"[{name}] tinted, {mask.mean():.1%} of the frame", flush=True)
            image = tint(image, mask)
        image.save(os.path.join(args.output, name), quality=97)
