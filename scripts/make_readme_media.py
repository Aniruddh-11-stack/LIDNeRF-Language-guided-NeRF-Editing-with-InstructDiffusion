"""Turn rendered videos into README media.

One video  -> docs/videos/<name>.mp4 + docs/gifs/<name>.gif
Two videos -> also side by side (first | second), e.g. original | edited:

  python scripts/make_readme_media.py renders/bear_original.mp4 renders/bear_edited.mp4 --name bear

Writes docs/videos/<name>.mp4 (full length, H.264) and docs/gifs/<name>.gif
(short preview that plays inline on GitHub). Needs ffmpeg on PATH.
"""
import argparse
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ffmpeg(*args):
    cmd = ["ffmpeg", "-v", "error", "-y", *args]
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+", help="One video, or two to place side by side")
    p.add_argument("--name", required=True, help="Output name, e.g. bear")
    p.add_argument("--start", type=float, default=0, help="GIF start time in seconds")
    p.add_argument("--gif-seconds", type=float, default=8)
    p.add_argument("--gif-width", type=int, default=480, help="Width of one panel in the GIF")
    p.add_argument("--video-height", type=int, default=540, help="Height of the MP4 (per panel)")
    args = p.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")
    if len(args.videos) > 2:
        sys.exit("Give one video, or two for a side-by-side comparison")

    videos_dir = os.path.join(REPO, "docs", "videos")
    gifs_dir = os.path.join(REPO, "docs", "gifs")
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(gifs_dir, exist_ok=True)
    mp4 = os.path.join(videos_dir, f"{args.name}.mp4")
    gif = os.path.join(gifs_dir, f"{args.name}.gif")

    inputs = []
    for v in args.videos:
        inputs += ["-i", v]
    h, w = args.video_height, args.gif_width
    if len(args.videos) == 2:
        video_filter = (f"[0:v]scale=-2:{h}[a];[1:v]scale=-2:{h}[b];[a][b]hstack=shortest=1,"
                        "scale=trunc(iw/2)*2:trunc(ih/2)*2[v]")
        gif_base = f"[0:v]scale={w}:-2[a];[1:v]scale={w}:-2[b];[a][b]hstack=shortest=1"
    else:
        video_filter = f"[0:v]scale=-2:{h},scale=trunc(iw/2)*2:trunc(ih/2)*2[v]"
        gif_base = f"[0:v]scale={w}:-2"

    ffmpeg(*inputs, "-filter_complex", video_filter, "-map", "[v]", "-c:v", "libx264", "-crf", "23",
           "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", mp4)
    ffmpeg("-ss", str(args.start), "-t", str(args.gif_seconds), *inputs, "-filter_complex",
           f"{gif_base},fps=10,split[x][y];[x]palettegen=max_colors=128:stats_mode=diff[p];"
           "[y][p]paletteuse=dither=none:diff_mode=rectangle", gif)

    for f in (mp4, gif):
        print(f"{os.path.relpath(f, REPO)}  ({os.path.getsize(f) / 1e6:.1f} MB)")
    print(f"\nREADME snippet:\n"
          f'<a href="docs/videos/{args.name}.mp4"><img src="docs/gifs/{args.name}.gif" width="100%"/></a>')


if __name__ == "__main__":
    main()
