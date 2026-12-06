"""LIDNeRF masked editing: InstructDiffusion edit + Lang-SAM masks.

For each input image:
  1. InstructDiffusion edits the whole image from the text instruction.
  2. Lang-SAM segments the target object in the edited image (edited foreground).
  3. Lang-SAM segments the same object in the original image.
  4. Final image = original background + edited foreground.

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

    # Edited foreground: segment the object in the edited image.
    masks, boxes, phrases, logits = model_sam.predict(edited_image, text_prompt)
    mask = _union_mask(masks)
    if mask is None:
        print(f"[{name}] Lang-SAM found no object in the edited image; keeping the original frame.")
        input_image.save(final_path)
        return final_path

    img_np = np.array(edited_image)
    image_masked = img_np.copy()
    image_masked[np.logical_not(mask)] = 0
    Image.fromarray(image_masked).save(os.path.join(masked_dir, f"image_masked_{name}.jpg"))

    # Original object: segment the same object in the input image.
    masks1, boxes1, phrases1, logits1 = model_sam.predict(input_image, text_prompt)
    mask1 = _union_mask(masks1)
    if mask1 is None:
        print(f"[{name}] Lang-SAM found no object in the original image; keeping the original frame.")
        input_image.save(final_path)
        return final_path

    img_np1 = np.array(input_image)
    image_masked1 = img_np1.copy()
    image_masked1[np.logical_not(mask1)] = 0
    Image.fromarray(image_masked1).save(os.path.join(masked1_dir, f"image_masked1_{name}.jpg"))

    # Final = original background + edited foreground.
    # Copy edited pixels into the original instead of adding uint8 arrays: adding
    # wrapped values past 255 (rainbow artifacts) and left black holes where the
    # original object's mask was larger than the edited one. Taking the edited
    # image over the union of both masks covers the old object and the new one.
    if img_np.shape != img_np1.shape:
        raise ValueError(f"[{name}] edited image {img_np.shape} and input {img_np1.shape} differ in size")
    region = mask | mask1
    final_image = img_np1.copy()
    final_image[region] = img_np[region]
    Image.fromarray(final_image).save(final_path)
    print(f"[{name}] saved {final_path}")
    return final_path


def main():
    parser = edit_cli.build_parser()
    parser.add_argument("--num_imgs", default=1, type=int,
                        help="Kept for compatibility; a folder --input is always processed as a batch.")
    parser.add_argument("--outdir_mask", default="LangSAM_masks/masks_InsDif", type=str,
                        help="Unused; kept for compatibility.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-edit frames whose final image already exists (default: skip them, so a stopped batch resumes).")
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
            name = os.path.splitext(fname)[0]
            done = os.path.join(args.outdir, f"final_imgs_{seed}", f"{name}.jpg")
            if os.path.exists(done) and not args.overwrite:
                print(f"[{name}] already done, skipping")
                continue
            args.input = os.path.join(folder, fname)
            rp_main(model, model_sam, seed, args, args.outdir, name)
    else:
        if args.num_imgs > 1:
            print("--num_imgs > 1 but --input is a single file; editing just that file.")
        name = os.path.splitext(os.path.basename(args.input))[0]
        rp_main(model, model_sam, seed, args, args.outdir, name)


if __name__ == "__main__":
    main()
