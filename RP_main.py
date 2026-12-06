"""LIDNeRF masked editing: InstructDiffusion edit + Lang-SAM masks.

For each input image:
  1. InstructDiffusion edits the whole image from the text instruction.
  2. Lang-SAM finds the object in the edited image (where the object is now).
  3. Lang-SAM finds the same object in the original image (where it used to be).
  4. Final image = edited pixels inside the object region (old or new outline),
     original pixels everywhere else.

To fit an 8 GB GPU (e.g. RTX 4060) the two models never share the GPU:
phase 1 runs InstructDiffusion on every image, frees it, then phase 2 runs
Lang-SAM. Finished files are skipped, so an interrupted run can be resumed by
running the same command again (use --overwrite to redo everything).

Outputs (all under --outdir), <name> = input file name:
  edited_<seed>/<stem>.png                      raw InstructDiffusion output
  final_imgs_<seed>/<name>                      final frame (same name/format as input)
  image_masked_<seed>/image_masked_<stem>.jpg   object in the edited image
  image_masked1_<seed>/image_masked1_<stem>.jpg object in the original image
"""
import gc
import inspect
import os
import sys

import numpy as np
from PIL import Image

import edit_cli

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------- #
# Lang-SAM wrapper: works with both the old API                               #
#   predict(image_pil, text) -> (masks, boxes, phrases, logits)               #
# and the current one (v0.2+, SAM 2 / 2.1)                                    #
#   predict([image_pil], [text]) -> [{"masks": ..., "boxes": ..., ...}]       #
# --------------------------------------------------------------------------- #
class Segmenter:
    def __init__(self, sam_type=None):
        from lang_sam import LangSAM

        self.model = LangSAM(sam_type=sam_type) if sam_type else LangSAM()
        params = inspect.signature(self.model.predict).parameters
        self.new_api = "images_pil" in params or "texts_prompt" in params

    def mask(self, image, prompt):
        """Union of all detected instances as a bool HxW mask, or None if nothing found."""
        if self.new_api:
            result = self.model.predict([image], [prompt])[0]
            masks = result.get("masks", [])
        else:
            masks = self.model.predict(image, prompt)[0]
        if hasattr(masks, "detach"):  # torch tensor
            masks = masks.detach().cpu().numpy()
        masks = np.asarray(masks)
        if masks.size == 0:
            return None
        if masks.ndim == 2:
            masks = masks[None]
        mask = np.logical_or.reduce(masks > 0.5 if masks.dtype != bool else masks)
        if mask.shape != (image.height, image.width):
            mask = np.array(Image.fromarray(mask).resize(image.size, Image.NEAREST))
        return mask.astype(bool) if mask.any() else None


def compose(img_orig, img_edit, mask_orig, mask_edit):
    """Edited pixels inside (old OR new object region), original pixels elsewhere.

    - recolour / replace: both masks overlap, the edited object wins
    - removal ("Remove the socket"): only the original mask exists, so the edited
      (object-free) pixels fill the place where the object was
    - addition ("Add sunglasses"): only the edited mask exists
    Pixels are selected, never added: adding uint8 arrays wraps past 255 and
    produced rainbow speckle noise in earlier results.
    """
    region = np.zeros(img_orig.shape[:2], bool)
    for m in (mask_orig, mask_edit):
        if m is not None:
            region |= m
    return np.where(region[..., None], img_edit, img_orig)


def save_image(arr_or_img, path):
    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    if path.lower().endswith((".jpg", ".jpeg")):
        img.save(path, quality=95)
    else:
        img.save(path)


def list_inputs(path):
    if os.path.isdir(path):
        files = sorted(f for f in os.listdir(path) if f.lower().endswith(IMAGE_EXTS))
        if not files:
            sys.exit(f"No images ({', '.join(IMAGE_EXTS)}) found in {path}")
        return [os.path.join(path, f) for f in files]
    return [path]


def run_edits(args, inputs, edited_dir, seed):
    """Phase 1: InstructDiffusion on every input that has no edited file yet."""
    todo = [p for p in inputs
            if args.overwrite or not os.path.exists(edited_path(edited_dir, p))]
    print(f"[phase 1] InstructDiffusion: {len(todo)} to edit, {len(inputs) - len(todo)} already done")
    if not todo:
        return
    model = edit_cli.initialize(args)
    for i, path in enumerate(todo, 1):
        args.input = path
        edited = edit_cli.main(model, args, seed)
        edited.save(edited_path(edited_dir, path))
        print(f"[phase 1] {i}/{len(todo)} {os.path.basename(path)}")
    del model
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def edited_path(edited_dir, input_path):
    return os.path.join(edited_dir, os.path.splitext(os.path.basename(input_path))[0] + ".png")


def run_compose(args, inputs, dirs, mask_prompt):
    """Phase 2: Lang-SAM masks + compositing."""
    edited_dir, final_dir, masked_dir, masked1_dir = dirs
    todo = [p for p in inputs
            if args.overwrite or not os.path.exists(os.path.join(final_dir, os.path.basename(p)))]
    print(f"[phase 2] Lang-SAM + compose: {len(todo)} to do, {len(inputs) - len(todo)} already done")
    if not todo:
        return
    seg = Segmenter(args.sam_type)
    kept = 0
    for i, path in enumerate(todo, 1):
        name = os.path.basename(path)
        stem = os.path.splitext(name)[0]
        final_path = os.path.join(final_dir, name)

        input_image = Image.open(path).convert("RGB")
        edited_image = Image.open(edited_path(edited_dir, path)).convert("RGB")
        if edited_image.size != input_image.size:
            edited_image = edited_image.resize(input_image.size, Image.LANCZOS)
        img_orig, img_edit = np.array(input_image), np.array(edited_image)

        mask_edit = seg.mask(edited_image, mask_prompt)
        mask_orig = seg.mask(input_image, mask_prompt)

        if mask_edit is not None:
            save_image(np.where(mask_edit[..., None], img_edit, 0).astype(np.uint8),
                       os.path.join(masked_dir, f"image_masked_{stem}.jpg"))
        if mask_orig is not None:
            save_image(np.where(mask_orig[..., None], img_orig, 0).astype(np.uint8),
                       os.path.join(masked1_dir, f"image_masked1_{stem}.jpg"))

        if mask_edit is None and mask_orig is None:
            print(f"[phase 2] {i}/{len(todo)} {name}: object not found, keeping the original frame")
            save_image(input_image, final_path)
            kept += 1
            continue
        save_image(compose(img_orig, img_edit, mask_orig, mask_edit), final_path)
        print(f"[phase 2] {i}/{len(todo)} {name}")
    if kept:
        print(f"[phase 2] {kept} frame(s) kept unedited. If that is most of them, "
              f"pass a short object name with --mask-prompt (e.g. --mask-prompt \"tent\").")


def main():
    parser = edit_cli.build_parser()
    parser.add_argument("--mask-prompt", default=None, type=str,
                        help="What Lang-SAM should segment, e.g. \"tent\". Defaults to --edit, "
                             "but a short object name usually gives much better masks.")
    parser.add_argument("--sam-type", default=None, type=str,
                        help="Lang-SAM model, e.g. sam2.1_hiera_small (current Lang-SAM) or vit_b "
                             "(old Lang-SAM). Default: Lang-SAM's own default.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Redo frames that already have outputs (default: skip them).")
    parser.add_argument("--num_imgs", default=1, type=int,
                        help="Kept for compatibility; a folder --input is always processed as a batch.")
    parser.add_argument("--outdir_mask", default="LangSAM_masks/masks_InsDif", type=str,
                        help="Unused; kept for compatibility.")
    parser.set_defaults(outdir="generated_outputs")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        sys.exit(f"Checkpoint not found: {args.ckpt}\nRun: bash scripts/download_pretrained_instructdiffusion.sh")

    # Fixed default seed: the same seed for every frame keeps edits consistent across
    # views, and rerunning the same command resumes instead of starting over.
    seed = 42 if args.seed is None else args.seed
    inputs = list_inputs(args.input)
    mask_prompt = args.mask_prompt or args.edit
    dirs = [os.path.join(args.outdir, f"{d}_{seed}")
            for d in ("edited", "final_imgs", "image_masked", "image_masked1")]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"{len(inputs)} image(s) | edit: \"{args.edit}\" | mask: \"{mask_prompt}\" | seed {seed} | out: {args.outdir}")

    run_edits(args, inputs, dirs[0], seed)
    run_compose(args, inputs, dirs, mask_prompt)
    print(f"Done. Final frames: {dirs[1]}")


if __name__ == "__main__":
    main()
