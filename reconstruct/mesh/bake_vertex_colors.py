"""Bake per-vertex RGB colors for a reconstructed mesh from calibrated images.

The input mesh is geometry-only.  Each vertex is projected into the selected
calibrated views; a per-view mesh depth sidecar rejects occluded samples.  The
remaining samples are weighted by view angle and range and averaged.  Vertices
that are not visible in any view are filled from their nearest visible
neighbours.

The depth sidecars use the RLH1 layout written by the mesh tracer:
``magic "RLH1" | version u32 | count u64 | range f32[count]``.  Ranges are in
metres and are stored in frame-major, then ``v``, then ``u`` order for the
requested pixel step; a miss is ``-1``.

Example::

    python -m reconstruct.mesh.bake_vertex_colors \
        --mesh mesh.ply \
        --camera-params camera/camera_params.json \
        --images image_00=rgb/camera0 image_01=rgb/camera1 \
        --depth image_00=depth/gt_ray_hits.bin image_01=depth_cam1/gt_ray_hits.bin \
        --step-x 2 --step-y 1 \
        --output mesh_colored.ply
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree

DEPTH_MAGIC = b"RLH1"
DEPTH_HEADER_BYTES = 16
IMAGE_PATTERN = "{frame:010d}.png"


def load_depth_sidecar(path: Path) -> np.ndarray:
    """Read the per-ray mesh ranges from an RLH1 sidecar."""
    data = path.read_bytes()
    if data[:4] != DEPTH_MAGIC:
        raise ValueError(f"{path}: not an RLH1 depth sidecar")
    version, count = struct.unpack_from("<IQ", data, 4)
    if version != 1:
        raise ValueError(f"{path}: unsupported depth sidecar version {version}")
    return np.frombuffer(data, "<f4", count, DEPTH_HEADER_BYTES)


def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    vertices = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)
    faces = np.stack(ply["face"]["vertex_indices"]).astype(np.int64)
    return vertices, faces


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals for the triangle mesh."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(face_normals, axis=1)
    face_normals /= np.maximum(areas, 1.0e-12)[:, None]
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals * areas[:, None])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1.0e-12)[:, None]
    return normals


def bilinear_sample(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinearly sample an HxWx3 uint8 RGB image at sub-pixel coordinates."""
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    wx = (u - x0)[:, None]
    wy = (v - y0)[:, None]
    c00 = image[y0, x0].astype(np.float64)
    c10 = image[y0, x1].astype(np.float64)
    c01 = image[y1, x0].astype(np.float64)
    c11 = image[y1, x1].astype(np.float64)
    return (
        c00 * (1.0 - wx) * (1.0 - wy)
        + c10 * wx * (1.0 - wy)
        + c01 * (1.0 - wx) * wy
        + c11 * wx * wy
    )


def parse_named_paths(values: list[str], option: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError(f"{option}: expected NAME=PATH, got {value!r}")
        parsed[name] = Path(raw_path)
    return parsed


def bake(
    vertices: np.ndarray,
    normals: np.ndarray,
    camera_params: dict,
    images: dict[str, Path],
    depths: dict[str, Path],
    step_x: int,
    step_y: int,
    tolerance: float,
    min_facing: float,
    max_fill_neighbors: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return per-vertex RGB and the number of vertices observed in each view."""
    frames = [int(frame["frame"]) for frame in camera_params["frames"]]
    frame_by_id = {int(frame["frame"]): frame for frame in camera_params["frames"]}
    count = len(vertices)
    color_sum = np.zeros((count, 3), dtype=np.float64)
    weight_sum = np.zeros(count, dtype=np.float64)
    coverage: dict[str, int] = {}

    for name, image_dir in images.items():
        if name not in camera_params["cameras"] or name not in depths:
            raise ValueError(f"{name}: missing camera parameters or depth sidecar")
        camera = camera_params["cameras"][name]
        image_width = int(camera["width"])
        image_height = int(camera["height"])
        width = (image_width + step_x - 1) // step_x
        height = (image_height + step_y - 1) // step_y
        per_frame = width * height
        depth = load_depth_sidecar(depths[name])
        if depth.size != per_frame * len(frames):
            raise ValueError(
                f"{name}: depth sidecar has {depth.size} rays, expected {per_frame * len(frames)}"
            )
        intrinsic = np.array(camera["K"], dtype=np.float64)
        fx, fy = intrinsic[0, 0], intrinsic[1, 1]
        cx, cy = intrinsic[0, 2], intrinsic[1, 2]

        for index, frame in enumerate(frames):
            info = frame_by_id[frame]
            world_to_camera = np.array(info[f"T_C_{name}_rect_W"], dtype=np.float64)
            rotation = world_to_camera[:3, :3]
            translation = world_to_camera[:3, 3]
            center = -rotation.T @ translation

            camera_points = vertices @ rotation.T + translation
            z = camera_points[:, 2]
            valid = z > 0.05
            safe_z = np.where(valid, z, 1.0)
            u = fx * camera_points[:, 0] / safe_z + cx
            v = fy * camera_points[:, 1] / safe_z + cy
            inside = (
                valid
                & (u >= 0.0)
                & (u < image_width)
                & (v >= 0.0)
                & (v < image_height)
            )

            ranges = np.linalg.norm(camera_points, axis=1)
            iu = np.clip(np.round(u / step_x).astype(np.int64), 0, width - 1)
            iv = np.clip(np.round(v / step_y).astype(np.int64), 0, height - 1)
            frame_depth = depth[index * per_frame : (index + 1) * per_frame].reshape(height, width)
            best = np.full(count, np.inf)
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    sample = frame_depth[
                        np.clip(iv + dv, 0, height - 1), np.clip(iu + du, 0, width - 1)
                    ]
                    difference = np.abs(sample - ranges)
                    difference[sample < 0.0] = np.inf
                    best = np.minimum(best, difference)

            view = center - vertices
            facing = np.abs(np.sum(normals * view, axis=1)) / np.maximum(ranges, 1.0e-6)
            visible = inside & (best < tolerance) & (facing > min_facing)
            if not np.any(visible):
                continue

            image_path = image_dir / IMAGE_PATTERN.format(frame=frame)
            image = np.asarray(Image.open(image_path).convert("RGB"))
            colors = bilinear_sample(image, u[visible], v[visible])
            indices = np.flatnonzero(visible)
            weights = facing[visible] / (1.0 + 0.02 * ranges[visible])
            color_sum[indices] += colors * weights[:, None]
            weight_sum[indices] += weights

        observed = int((weight_sum > 0.0).sum())
        coverage[name] = observed
        print(f"{name}: {observed}/{count} vertices observed")

    colors = np.zeros((count, 3), dtype=np.float64)
    observed = weight_sum > 0.0
    colors[observed] = color_sum[observed] / weight_sum[observed, None]
    print(f"observed total: {int(observed.sum())}/{count} ({100.0 * observed.mean():.1f}%)")

    unobserved = ~observed
    if np.any(unobserved):
        tree = cKDTree(vertices[observed])
        neighbors = min(max_fill_neighbors, int(observed.sum()))
        _, nearest = tree.query(vertices[unobserved], k=neighbors)
        if neighbors == 1:
            colors[unobserved] = colors[observed][nearest]
        else:
            colors[unobserved] = colors[observed][nearest].mean(axis=1)

    return np.clip(colors, 0, 255).astype(np.uint8), coverage


def write_colored_ply(
    path: Path, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray
) -> None:
    """Write a binary little-endian PLY with position, RGB, and triangle faces."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment frame W\n"
        "comment units m\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    vertex = np.empty(
        len(vertices),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertex["x"] = vertices[:, 0]
    vertex["y"] = vertices[:, 1]
    vertex["z"] = vertices[:, 2]
    vertex["red"] = colors[:, 0]
    vertex["green"] = colors[:, 1]
    vertex["blue"] = colors[:, 2]
    face = np.empty(
        len(faces),
        dtype=[("count", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")],
    )
    face["count"] = 3
    face["v0"] = faces[:, 0]
    face["v1"] = faces[:, 1]
    face["v2"] = faces[:, 2]
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(vertex.tobytes())
        handle.write(face.tobytes())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="input geometry-only PLY")
    parser.add_argument("--camera-params", type=Path, required=True)
    parser.add_argument("--images", nargs="+", required=True, metavar="NAME=DIR")
    parser.add_argument("--depth", nargs="+", required=True, metavar="NAME=FILE")
    parser.add_argument("--step-x", type=int, default=1)
    parser.add_argument("--step-y", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=0.75, help="depth agreement in metres")
    parser.add_argument("--min-facing", type=float, default=0.05)
    parser.add_argument("--max-fill-neighbors", type=int, default=8)
    parser.add_argument("--output", type=Path, help="colored PLY (default: <mesh>_colored.ply)")
    parser.add_argument("--colors-out", type=Path, help="optional .npy vertex RGB")
    parser.add_argument("--normals-out", type=Path, help="optional .npy vertex normals")
    args = parser.parse_args(argv)

    images = parse_named_paths(args.images, "--images")
    depths = parse_named_paths(args.depth, "--depth")
    camera_params = json.loads(args.camera_params.read_text())
    vertices, faces = read_mesh(args.mesh)
    normals = vertex_normals(vertices, faces)
    colors, _ = bake(
        vertices,
        normals,
        camera_params,
        images,
        depths,
        args.step_x,
        args.step_y,
        args.tolerance,
        args.min_facing,
        args.max_fill_neighbors,
    )

    output = args.output or args.mesh.with_name(f"{args.mesh.stem}_colored.ply")
    write_colored_ply(output, vertices, faces, colors)
    if args.colors_out:
        np.save(args.colors_out, colors)
    if args.normals_out:
        np.save(args.normals_out, normals.astype(np.float32))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
