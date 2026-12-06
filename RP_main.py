"""LIDNeRF masked editing: InstructDiffusion edit + Lang-SAM masks.

For each input image:
  1. InstructDiffusion edits the whole image from the text instruction.
  2. Lang-SAM segments the target object in the edited image (edited foreground).
  3. Lang-SAM segments the same object in the original image.
  4. Final image = edited pixels inside the object region (old or new object
     outline), original pixels everywhere else.

Outputs (all under --outdir):
  final_imgs_<seed>/<name>.jpg                 final composited frame
  image_masked_<seed>/image_masked_<name>.jpg  edited foreground (Lang-SAM on edited image)
  image_masked1_<seed>/image_masked1_<name>.jpg original object (Lang-SAM on input image)
"""
import os
import random
import sys

import numpy as np
from PIL import Image
from lang_sam import LangSAM

import edit_cli

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def _union_mask(masks):
    """Lang-SAM masks tensor -> single boolean HxW mask, or None if nothing was found."""
    mask_array = masks.detach().cpu().numpy()
    if len(mask_array) == 0:
        return None
    return np.logical_or.reduce(mask_array).astype(bool)


def rp_main(model, model_sam, seed, args, outdir, name):
    final_dir = os.path.join(outdir, f"final_imgs_{seed}")
    masked_dir = os.path.join(outdir, f"image_masked_{seed}")
    masked1_dir = os.path.join(outdir, f"image_masked1_{seed}")
    for d in (final_dir, masked_dir, masked1_dir):
        os.makedirs(d, exist_ok=True)
    final_path = os.path.join(final_dir, f"{name}.jpg")

    edited_image = edit_cli.main(model, args, seed)  # InstructDiffusion
    text_prompt = args.edit
    input_image = Image.open(args.input).convert("RGB")
    if edited_image.size != input_image.size:
        edited_image = edited_image.resize(input_image.size, Image.LANCZOS)
    img_edit = np.array(edited_image)
    img_orig = np.array(input_image)

    # Object in the edited image (where the new/changed object is).
    masks, boxes, phrases, logits = model_sam.predict(edited_image, text_prompt)
    mask_edit = _union_mask(masks)
    # Same object in the original image (where the old object was).
    masks1, boxes1, phrases1, logits1 = model_sam.predict(input_image, text_prompt)
    mask_orig = _union_mask(masks1)

    if mask_edit is not None:
        fg = np.zeros_like(img_edit)
        fg[mask_edit] = img_edit[mask_edit]
        Image.fromarray(fg).save(os.path.join(masked_dir, f"image_masked_{name}.jpg"))
    if mask_orig is not None:
        obj = np.zeros_like(img_orig)
        obj[mask_orig] = img_orig[mask_orig]
        Image.fromarray(obj).save(os.path.join(masked1_dir, f"image_masked1_{name}.jpg"))

    if mask_edit is None and mask_orig is None:
        print(f"[{name}] Lang-SAM found the object in neither image; keeping the original frame.")
        input_image.save(final_path)
        return final_path

    # Edit region = where the object is now OR where it used to be.
    #  - recolour / replace: both masks overlap, the new object wins
    #  - removal ("Remove the socket"): only the original mask exists, so the
    #    edited (object-free) pixels fill the place where the object was
    #  - addition ("Add sunglasses"): only the edited mask exists
    region = np.zeros(img_orig.shape[:2], bool)
    for m in (mask_edit, mask_orig):
        if m is not None:
            region |= m
    # Select pixels instead of adding uint8 arrays (adding wraps around past 255
    # and produced the rainbow speckle noise in earlier results).
    final_image = np.where(region[..., None], img_edit, img_orig)
    Image.fromarray(final_image).save(final_path)
    print(f"[{name}] saved {final_path}")
    return final_path


def main():
    parser = edit_cli.build_parser()
    parser.add_argument("--num_imgs", default=1, type=int,
                        help="Kept for compatibility; a folder --input is always processed as a batch.")
    parser.add_argument("--outdir_mask", default="LangSAM_masks/masks_InsDif", type=str,
                        help="Unused; kept for compatibility.")
    parser.set_defaults(outdir="generated_outputs")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        sys.exit(f"Checkpoint not found: {args.ckpt}\nRun: bash scripts/download_pretrained_instructdiffusion.sh")

    model = edit_cli.initialize(args)
    model_sam = LangSAM()
    seed = random.randint(0, 100000) if args.seed is None else args.seed
    os.makedirs(args.outdir, exist_ok=True)

    if os.path.isdir(args.input):
        folder = args.input
        images = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))
        if not images:
            sys.exit(f"No images ({', '.join(IMAGE_EXTS)}) found in {folder}")
        for fname in images:
            args.input = os.path.join(folder, fname)
            rp_main(model, model_sam, seed, args, args.outdir, os.path.splitext(fname)[0])
    else:
        if args.num_imgs > 1:
            print("--num_imgs > 1 but --input is a single file; editing just that file.")
        name = os.path.splitext(os.path.basename(args.input))[0]
        rp_main(model, model_sam, seed, args, args.outdir, name)


if __name__ == "__main__":
    main()
