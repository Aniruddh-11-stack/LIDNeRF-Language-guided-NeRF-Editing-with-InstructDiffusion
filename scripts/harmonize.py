"""Match the edited object's colours to a reference frame-by-frame, so every view agrees.

InstructDiffusion picks a slightly different shade in each view. This matches each edited
object's RGB histograms to the same object in the reference frames (e.g. scripts/pretint.py
output, which uses one colour map for all views). Pixels outside the object are unchanged.

    python scripts/harmonize.py --run out/b --seed 42 --reference data/bear_tint --output data/bear_gold/images
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageFilter


def match(values, target):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), np.float32)
    out[order] = np.interp(np.linspace(0, 1, len(values)), np.linspace(0, 1, len(target)), np.sort(target))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="RP_main.py --outdir")
    parser.add_argument("--seed", default="42")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    final_dir = os.path.join(args.run, f"final_imgs_{args.seed}")
    for name in sorted(os.listdir(final_dir)):
        load = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        ref = load(os.path.join(args.reference, name))
        edit = load(os.path.join(final_dir, name))
        obj = load(os.path.join(args.run, f"image_masked1_{args.seed}", f"image_masked1_{name}")).max(-1) > 12
        fixed = edit.copy()
        for c in range(3):
            fixed[..., c][obj] = match(edit[..., c][obj], ref[..., c][obj])
        soft = Image.fromarray((obj * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
        alpha = np.asarray(soft.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)[..., None] / 255
        # Object from the matched edit; everything else from the reference, whose background is the original photo.
        out = ref * (1 - alpha) + fixed * alpha
        Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(os.path.join(args.output, name), quality=97)
    print("wrote", len(os.listdir(args.output)), "frames")
