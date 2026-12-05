"""Prepare the multi-camera COLMAP/OpenMVS workspace used by ACMMP."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DYNAMIC_LABELS = set(range(24, 35))


def _run(command: list[Path | str], log_path: Path, cwd: Path | None = None) -> None:
    print("$ " + " ".join(str(value) for value in command), flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(str(value) for value in command) + "\n")
        completed = subprocess.run(
            [str(value) for value in command],
            cwd=str(cwd) if cwd else None,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"command failed: {command[0]} (exit {completed.returncode})")


def _quaternion(matrix: np.ndarray) -> np.ndarray:
    trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2
        w, x = 0.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale
        y, z = (matrix[0, 2] - matrix[2, 0]) / scale, (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2
        w, x = (matrix[2, 1] - matrix[1, 2]) / scale, 0.25 * scale
        y, z = (matrix[0, 1] + matrix[1, 0]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2
        w, x = (matrix[0, 2] - matrix[2, 0]) / scale, (matrix[0, 1] + matrix[1, 0]) / scale
        y, z = 0.25 * scale, (matrix[1, 2] + matrix[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2
        w, x = (matrix[1, 0] - matrix[0, 1]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale
        y, z = (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale
    quaternion = np.asarray([w, x, y, z], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return -quaternion if quaternion[0] < 0 else quaternion


def _prepare(args: argparse.Namespace) -> dict:
    images = args.work / "images"
    masks_colmap = args.work / "masks_colmap"
    masks_openmvs = args.work / "masks_openmvs"
    for directory in (images, masks_colmap, masks_openmvs):
        directory.mkdir(parents=True, exist_ok=True)
    for frame in args.frames:
        for camera, image_dir, mask_dir, semantic_dir in (
            ("00", args.image_00, args.mask_00, args.semantic_00),
            ("01", args.image_01, args.mask_01, args.semantic_01),
        ):
            name = f"{frame:010d}_{camera}.png"
            target = images / name
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to((image_dir / f"{frame:010d}.png").resolve())
            if semantic_dir is not None:
                semantic = np.asarray(Image.open(semantic_dir / f"{frame:010d}.png"))
                mask = np.where((semantic == 23) | np.isin(semantic, list(DYNAMIC_LABELS)), 255, 0).astype(np.uint8)
            else:
                mask = np.asarray(Image.open(mask_dir / f"{frame:010d}.png"))
            Image.fromarray(np.where(mask > 0, 0, 255).astype(np.uint8)).save(masks_colmap / name)
            Image.fromarray(mask).save(masks_openmvs / f"{Path(name).stem}.mask.png")
    cameras = json.loads((args.bundle / "geometry" / "cameras.json").read_text())
    return {"images": images, "masks_colmap": masks_colmap, "masks_openmvs": masks_openmvs, "cameras": cameras}


def _write_model(prep: dict, frames: list[int], work: Path, database: Path) -> None:
    entries = {int(row["frame"]): row for row in prep["cameras"]["frames"]}
    sparse = work / "sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        images = connection.execute("SELECT image_id, camera_id, name FROM images ORDER BY image_id").fetchall()
        cameras = connection.execute("SELECT camera_id, model, width, height, params FROM cameras ORDER BY camera_id").fetchall()
    finally:
        connection.close()
    with (sparse / "cameras.txt").open("w", encoding="utf-8") as handle:
        handle.write("# Camera list\n")
        for camera_id, model, width, height, blob in cameras:
            values = struct.unpack(f"<{len(bytes(blob)) // 8}d", bytes(blob))
            params = " ".join(f"{value:.17g}" for value in values)
            handle.write(f"{camera_id} PINHOLE {width} {height} {params}\n")
    with (sparse / "images.txt").open("w", encoding="utf-8") as handle:
        handle.write("# Image list\n")
        for image_id, camera_id, name in images:
            stem = Path(str(name)).name
            frame_text, camera_text = stem.rsplit("_", 1)
            frame = int(frame_text)
            camera = f"image_{camera_text.split('.')[0]}"
            transform = np.asarray(entries[frame][f"T_W_{camera}_rect"], dtype=np.float64)
            rotation = transform[:3, :3]
            quaternion = _quaternion(rotation.T)
            translation = -rotation.T @ transform[:3, 3]
            handle.write(
                f"{image_id} {quaternion[0]:.17g} {quaternion[1]:.17g} {quaternion[2]:.17g} {quaternion[3]:.17g} "
                f"{translation[0]:.17g} {translation[1]:.17g} {translation[2]:.17g} {camera_id} {stem}\n\n"
            )
    (sparse / "points3D.txt").write_text("# 3D point list\n", encoding="utf-8")


def _run_colmap(prep: dict, work: Path, args: argparse.Namespace) -> None:
    log_path = work / "colmap.log"
    log_path.write_text("", encoding="utf-8")
    database = work / "database.db"
    if database.exists():
        database.unlink()
    for name in ("sparse_tri", "sparse_tri_txt"):
        shutil.rmtree(work / name, ignore_errors=True)
    k = np.asarray(prep["cameras"]["cameras"]["image_00"]["K"], dtype=np.float64)
    params = ",".join(f"{value:.17g}" for value in (k[0, 0], k[1, 1], k[0, 2], k[1, 2]))
    _run([args.colmap, "feature_extractor", "--database_path", database, "--image_path", prep["images"],
          "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "0",
          "--ImageReader.camera_params", params, "--ImageReader.mask_path", prep["masks_colmap"],
          "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", "8"], log_path)
    _run([args.colmap, "exhaustive_matcher", "--database_path", database, "--FeatureMatching.use_gpu", "0"], log_path)
    _write_model(prep, args.frames, work, database)
    (work / "sparse_tri").mkdir(parents=True, exist_ok=True)
    _run([args.colmap, "point_triangulator", "--database_path", database, "--image_path", prep["images"],
          "--input_path", work / "sparse", "--output_path", work / "sparse_tri", "--refine_intrinsics", "0",
          "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
          "--Mapper.ba_refine_extra_params", "0", "--Mapper.ba_refine_sensor_from_rig", "0"], log_path)
    (work / "sparse_tri_txt").mkdir(parents=True, exist_ok=True)
    _run([args.colmap, "model_converter", "--input_path", work / "sparse_tri",
          "--output_path", work / "sparse_tri_txt", "--output_type", "TXT"], log_path)


def _run_openmvs(prep: dict, work: Path, args: argparse.Namespace) -> Path:
    log_path = work / "openmvs.log"
    log_path.write_text("", encoding="utf-8")
    out = work / "openmvs"
    out.mkdir(parents=True, exist_ok=True)
    workspace = out / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    for link, source in (("sparse", work / "sparse_tri_txt"), ("images", prep["images"])):
        target = workspace / link
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source.resolve())
    scene = out / "scene.mvs"
    dense = out / "scene_dense.ply"
    dense_scene = out / "scene_dense.mvs"
    mesh = out / "scene_mesh.ply"
    refined = out / "scene_mesh_refined.ply"
    _run([args.openmvs / "InterfaceCOLMAP", "-i", workspace, "-o", scene, "--image-folder", prep["images"],
          "--max-threads", "8"], log_path, cwd=out)
    _run([args.openmvs / "DensifyPointCloud", scene, "-o", dense, "--estimate-roi", "0", "--crop-to-roi", "0",
          "--mask-path", prep["masks_openmvs"], "--ignore-mask-label", "255", "--max-threads", "8"], log_path, cwd=out)
    _run([args.openmvs / "ReconstructMesh", dense_scene, "-p", dense, "-o", mesh,
          "--remove-spurious", str(args.remove_spurious), "--close-holes", str(args.close_holes),
          "--smooth", str(args.smooth), "--max-threads", "8"], log_path, cwd=out)
    _run([args.openmvs / "RefineMesh", dense_scene, "-m", mesh, "-o", refined,
          "--scales", str(args.refine_scales), "--max-face-area", f"{args.max_face_area:g}",
          "--max-threads", "8"], log_path, cwd=out)
    return refined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--image-00", type=Path, required=True)
    parser.add_argument("--image-01", type=Path, required=True)
    parser.add_argument("--mask-00", type=Path)
    parser.add_argument("--mask-01", type=Path)
    parser.add_argument("--semantic-00", type=Path)
    parser.add_argument("--semantic-01", type=Path)
    parser.add_argument("--frames", default="1820-1879")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--colmap", type=Path, default=Path("/data-20T/conda_envs/colmap/bin/colmap"))
    parser.add_argument("--openmvs", type=Path, default=Path("/data-20T/hybrid-lidar-sim/tools/openmvs-2.4.0"))
    parser.add_argument("--close-holes", type=int, default=30)
    parser.add_argument("--smooth", type=int, default=2)
    parser.add_argument("--refine-scales", type=int, default=1)
    parser.add_argument("--max-face-area", type=float, default=16.0)
    parser.add_argument("--remove-spurious", type=int, default=4)
    parser.add_argument("--skip-colmap", action="store_true")
    args = parser.parse_args()
    start, _, end = args.frames.partition("-")
    args.frames = list(range(int(start), int(end) + 1)) if end else [int(value) for value in args.frames.split(",")]
    args.work.mkdir(parents=True, exist_ok=True)
    prep = _prepare(args)
    if not args.skip_colmap:
        _run_colmap(prep, args.work, args)
    mesh = _run_openmvs(prep, args.work, args)
    print(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
