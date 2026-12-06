"""Run LIDNeRF end to end on one scene (sized for an 8 GB GPU such as an RTX 4060).

Instead of editing inside NeRF training (Instruct-NeRF2NeRF style, 10-15 GB and
4-12 h), each photo is edited once and the scene is retrained:

  1. train      the original scene          -> outputs/<name>_original/...
  2. edit       a copy of the photos with RP_main.py (InstructDiffusion + Lang-SAM)
  3. train      the edited copy             -> outputs/<name>_edited/...
  4. render     both scenes along the captured camera path -> renders/<name>_{original,edited}.mp4

Every step is skipped if its output already exists, so you can stop the run at
any time and start the same command again to continue.

Example (Instruct-NeRF2NeRF "bear" scene):

  python scripts/run_scene.py --data data/bear --name bear \
      --edit "Turn the bear into a grizzly bear" --mask-prompt "bear"

Needs nerfstudio's ns-train / ns-render on PATH. If InstructDiffusion + Lang-SAM
live in a different Python environment, point --edit-python at that python.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def run(cmd, cwd=None):
    print("\n$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def need(tool):
    if shutil.which(tool) is None:
        sys.exit(f"'{tool}' not found on PATH. Activate your nerfstudio environment first.")


def image_dir(data):
    """Folder that transforms.json points at (normally <data>/images)."""
    with open(os.path.join(data, "transforms.json")) as f:
        frames = json.load(f)["frames"]
    first = frames[0]["file_path"].replace("\\", "/")
    return os.path.join(data, os.path.dirname(first) or "images")


def train(args, data, experiment):
    config = os.path.join(args.outputs, experiment, args.method, "run", "config.yml")
    if os.path.exists(config):
        print(f"[skip] {experiment} already trained ({config})")
        return config
    cmd = ["ns-train", args.method, "--data", data,
           "--output-dir", args.outputs, "--experiment-name", experiment,
           "--timestamp", "run", "--vis", "tensorboard"]
    if args.max_iters:
        cmd += ["--max-num-iterations", str(args.max_iters)]
    if args.downscale:
        cmd += ["nerfstudio-data", "--downscale-factor", str(args.downscale)]
    run(cmd)
    return config


def render(args, config, out_path):
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already rendered")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Interpolating between the training cameras keeps the camera where the photos
    # were taken, which avoids most floaters ("noise") in unobserved regions.
    run(["ns-render", "interpolate", "--load-config", config, "--output-path", out_path,
         "--pose-source", "train", "--order-poses", "True",
         "--interpolation-steps", str(args.interp_steps), "--frame-rate", "30"])


def make_edited_copy(args, data, edited_data):
    """Copy the dataset, edit its photos with RP_main.py, put the edits back."""
    if os.path.exists(os.path.join(edited_data, ".lidnerf_done")):
        print(f"[skip] {edited_data} already edited")
        return
    if not os.path.exists(edited_data):
        print(f"Copying {data} -> {edited_data}")
        shutil.copytree(data, edited_data)

    src_images = image_dir(data)
    work = os.path.join(args.workdir, args.name)
    run([args.edit_python, "RP_main.py", "--input", os.path.abspath(src_images),
         "--edit", args.edit, "--mask-prompt", args.mask_prompt or args.edit,
         "--seed", str(args.seed), "--steps", str(args.steps),
         "--outdir", os.path.abspath(work)] + (["--ckpt", args.ckpt] if args.ckpt else []),
        cwd=REPO)

    final_dir = os.path.join(work, f"final_imgs_{args.seed}")
    dst_images = image_dir(edited_data)
    n = 0
    for f in os.listdir(final_dir):
        if f.lower().endswith(IMAGE_EXTS):
            shutil.copy2(os.path.join(final_dir, f), os.path.join(dst_images, f))
            n += 1
    print(f"Replaced {n} photos in {dst_images}")

    # Nerfstudio datasets often ship pre-downscaled copies (images_2, images_4, ...).
    # Rebuild them from the edited photos so every resolution shows the edit.
    base = os.path.basename(dst_images.rstrip("/\\"))
    for d in sorted(os.listdir(edited_data)):
        sub = os.path.join(edited_data, d)
        if d.startswith(base + "_") and os.path.isdir(sub):
            for f in os.listdir(sub):
                full = os.path.join(dst_images, f)
                if f.lower().endswith(IMAGE_EXTS) and os.path.exists(full):
                    size = Image.open(os.path.join(sub, f)).size
                    Image.open(full).resize(size, Image.LANCZOS).save(os.path.join(sub, f), quality=95)
            print(f"Rebuilt {sub}")
    open(os.path.join(edited_data, ".lidnerf_done"), "w").close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Nerfstudio dataset folder (has transforms.json)")
    p.add_argument("--name", required=True, help="Short scene name, e.g. bear")
    p.add_argument("--edit", required=True, help='Instruction, e.g. "Make the tents green"')
    p.add_argument("--mask-prompt", default=None, help='Object for Lang-SAM, e.g. "tent" (recommended)')
    p.add_argument("--method", default="splatfacto",
                   help="splatfacto (sharper, fewer floaters; default) or nerfacto")
    p.add_argument("--downscale", type=int, default=None, help="Train on images_N (2, 4, 8) to save memory/time")
    p.add_argument("--max-iters", type=int, default=None, help="Override training iterations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50, help="Diffusion steps per photo (50 is ~2x faster than 100)")
    p.add_argument("--ckpt", default=None, help="InstructDiffusion checkpoint (default: RP_main's default)")
    p.add_argument("--edit-python", default=sys.executable,
                   help="Python of the InstructDiffusion + Lang-SAM environment")
    p.add_argument("--interp-steps", type=int, default=10, help="Rendered frames between training cameras")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--renders", default="renders")
    p.add_argument("--workdir", default="generated_outputs/scenes")
    p.add_argument("--skip-original", action="store_true", help="Don't train/render the unedited scene")
    args = p.parse_args()

    need("ns-train"); need("ns-render")
    data = os.path.abspath(args.data)
    if not os.path.exists(os.path.join(data, "transforms.json")):
        sys.exit(f"{data} has no transforms.json. Process raw photos first with ns-process-data.")
    edited_data = data.rstrip("/\\") + "_lidnerf_edited"

    if not args.skip_original:
        config = train(args, data, f"{args.name}_original")
        render(args, config, os.path.join(args.renders, f"{args.name}_original.mp4"))
    make_edited_copy(args, data, edited_data)
    config = train(args, edited_data, f"{args.name}_edited")
    render(args, config, os.path.join(args.renders, f"{args.name}_edited.mp4"))

    print("\nDone. Videos:")
    for v in ("original", "edited"):
        path = os.path.join(args.renders, f"{args.name}_{v}.mp4")
        if os.path.exists(path):
            print("  " + path)
    print("Add them to the README with: python scripts/make_readme_media.py "
          f"{os.path.join(args.renders, args.name + '_original.mp4')} "
          f"{os.path.join(args.renders, args.name + '_edited.mp4')} --name {args.name}")


if __name__ == "__main__":
    main()
