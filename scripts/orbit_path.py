"""Write a smooth, level, looping circular camera path around a scene's main object.

The circle is fitted to the photos: it is centred on the point the cameras were aiming at,
and uses their median distance and height, so it stays where the NeRF has been trained.
Run it in the Nerfstudio environment, then render with `ns-render camera-path`.

    python scripts/orbit_path.py --data data/bear_gold --output bear_orbit.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="folder with transforms.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fov", type=float, default=54, help="vertical field of view in degrees")
    parser.add_argument("--radius-scale", type=float, default=1.0, help="1.0 = median camera distance")
    parser.add_argument("--raise-camera", type=float, default=0.0, help="added to the median camera height")
    parser.add_argument("--raise-aim", type=float, default=0.0, help="negative aims lower, to show more ground")
    args = parser.parse_args()

    outputs = NerfstudioDataParserConfig(data=args.data, downscale_factor=1).setup().get_dataparser_outputs("train")
    c2w = outputs.cameras.camera_to_worlds.numpy()
    pos, fwd = c2w[:, :, 3], -c2w[:, :, 2]
    # Point closest to all optical axes = what the photographer was aiming at.
    projections = [np.eye(3) - np.outer(f, f) for f in fwd]
    target = np.linalg.solve(sum(projections), sum(m @ p for m, p in zip(projections, pos)))

    rel = pos - target
    azimuth = np.sort(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])) % 360)
    gap = np.diff(np.append(azimuth, azimuth[0] + 360)).max()
    print(f"largest gap between photos around the object: {gap:.0f} degrees")
    if gap > 60:
        print("warning: the photos don't go all the way round, so part of this circle will look bad")

    radius = np.median(np.linalg.norm(rel[:, :2], axis=1)) * args.radius_scale
    height = np.median(rel[:, 2]) + args.raise_camera
    aim = target + np.array([0, 0, args.raise_aim])
    n = int(args.seconds * args.fps)
    path = []
    for t in 2 * np.pi * np.arange(n) / n:  # constant speed; the last frame leads into the first
        p = target + np.array([radius * np.cos(t), radius * np.sin(t), height])
        z = (p - aim) / np.linalg.norm(p - aim)
        x = np.cross([0, 0, 1.0], z)
        x /= np.linalg.norm(x)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, p
        path.append({"camera_to_world": m.flatten().tolist(), "fov": args.fov, "aspect": args.width / args.height})
    args.output.write_text(json.dumps({
        "camera_type": "perspective", "render_height": args.height, "render_width": args.width, "fps": args.fps,
        "seconds": args.seconds, "smoothness_value": 0.5, "is_cycle": True, "crop": None, "camera_path": path}))
    print(f"wrote {n} frames, radius {radius:.3f}, height {height:.3f}")
