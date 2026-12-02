"""Filter an ACMMP point cloud with multi-camera image masks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement, PlyListProperty, PlyProperty


def _write_cloud(source: PlyData, data: np.ndarray, output_path: Path) -> None:
    properties = []
    for prop in source["vertex"].properties:
        if isinstance(prop, PlyListProperty):
            properties.append(PlyListProperty(prop.name, prop.len_dtype, prop.val_dtype))
        else:
            properties.append(PlyProperty(prop.name, prop.val_dtype))
    element = PlyElement("vertex", properties, len(data), [])
    element.data = data
    output_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([element], text=False, byte_order="<").write(output_path)


def filter_cloud(
    cloud_path: Path,
    bundle: Path,
    masks_dir: Path,
    output_path: Path,
    max_masked_fraction: float,
) -> dict:
    ply = PlyData.read(cloud_path)
    cloud = ply["vertex"]
    points = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1).astype(np.float64)
    count = len(points)
    unmasked = np.zeros(count, dtype=np.uint16)
    masked = np.zeros(count, dtype=np.uint16)

    cameras = json.loads((bundle / "geometry" / "cameras.json").read_text())
    entries = {int(row["frame"]): row for row in cameras["frames"]}
    for path in sorted(masks_dir.glob("*.mask.png")):
        match = re.match(r"(\d{10})_(\d{2})\.mask\.png", path.name)
        if not match:
            continue
        frame = int(match.group(1))
        camera = f"image_{match.group(2)}"
        entry = entries[frame]
        k = np.asarray(cameras["cameras"][camera]["K"], dtype=np.float64)
        world_to_camera = np.linalg.inv(np.asarray(entry[f"T_W_{camera}_rect"], dtype=np.float64))
        points_camera = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        z = points_camera[:, 2]
        valid = z > 0.0
        mask = np.asarray(Image.open(path))
        height, width = mask.shape
        u = np.zeros(count, dtype=np.int64)
        v = np.zeros(count, dtype=np.int64)
        u[valid] = np.floor(k[0, 0] * points_camera[valid, 0] / z[valid] + k[0, 2]).astype(np.int64)
        v[valid] = np.floor(k[1, 1] * points_camera[valid, 1] / z[valid] + k[1, 2]).astype(np.int64)
        valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if not np.any(valid):
            continue
        values = mask[v[valid], u[valid]]
        unmasked[valid] += (values == 0)
        masked[valid] += (values != 0)

    visible = unmasked + masked
    keep = (unmasked > 0) & ((masked / np.maximum(visible, 1)) <= max_masked_fraction)
    _write_cloud(ply, cloud.data[keep], output_path)
    stats = {
        "input": count,
        "kept": int(keep.sum()),
        "removed": int((~keep).sum()),
        "removed_fraction": float((~keep).mean()),
        "max_masked_fraction": max_masked_fraction,
    }
    (output_path.parent / "filter_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cloud", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-masked-fraction", type=float, default=0.5)
    args = parser.parse_args()
    print(json.dumps(filter_cloud(args.cloud, args.bundle, args.masks, args.out, args.max_masked_fraction), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
