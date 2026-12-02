"""Route-agnostic canonical ingest: one adapter for every reconstruction route.

Routes only produce a raw mesh path.  This module is the single boundary that
turns that path into the canonical Phase-4 artifact (RECON-03, D-10):

1. load the raw mesh and require finite float64 W-frame metre geometry,
2. weld, drop degenerates/specks, and drop unreferenced vertices,
3. export the full canonical PLY/GLB/OBJ plus a viewer GLB,
4. build the manifest from the written bytes.

There is deliberately no code path that aligns a mesh to the camera trajectory
or to GT.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import cleanup, manifest, meshio
from .config import config_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]

class IngestError(RuntimeError):
    """The route mesh cannot become a canonical W-frame metre artifact."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _load_route_mesh(mesh_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load exactly one triangle mesh as float64 vertices and int64 faces."""
    path = Path(mesh_path)
    if not path.is_file():
        raise IngestError(f"route mesh is missing: {path}")
    try:
        vertices, faces = meshio.read_mesh(path)
    except meshio.MeshFormatError as exc:
        raise IngestError(str(exc)) from exc
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
        raise IngestError("route mesh has no usable vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
        raise IngestError("route mesh has no triangles")
    if not np.isfinite(vertices).all():
        raise IngestError("route mesh has non-finite vertex coordinates")
    if faces.min() < 0 or faces.max() >= vertices.shape[0]:
        raise IngestError("route mesh has an out-of-range face index")
    return vertices, faces


def _git_sha() -> str:
    try:
        completed = subprocess.run(
            [
                "git",
                # The container runs as root against a bind-mounted repo owned
                # by the host user; without this, git refuses with "dubious
                # ownership" and the manifest would silently lose its git SHA.
                "-c",
                f"safe.directory={REPO_ROOT}",
                "-C",
                str(REPO_ROOT),
                "rev-parse",
                "HEAD",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _dense_cloud_sha256(route_result: Mapping[str, Any]) -> str:
    report = route_result.get("report") or {}
    outputs = report.get("outputs") or {}
    entry = outputs.get("dense_cloud") or {}
    digest = entry.get("sha256") or report.get("dense_cloud_sha256")
    if isinstance(digest, str) and len(digest) == 64:
        return digest
    dense_path = route_result.get("dense_cloud_path")
    if dense_path and Path(str(dense_path)).is_file():
        return _sha256_file(Path(str(dense_path)))
    return ""


def ingest(
    route_result: Mapping[str, Any],
    bundle_root: str,
    window_name: str,
    frames: Sequence[int],
    cfg: Mapping[str, Any],
    workdir: str,
    env: Mapping[str, Any],
) -> dict[str, Any]:
    """Ingest one route mesh into the canonical W-frame metre artifact.

    Returns ``{"artifact": ..., "manifest_path": ..., "report_path": ...}``.
    The canonical files, ``mesh_manifest.json``, ``SHA256SUMS``, and
    ``ingest_report.json`` are written under ``<workdir>/canonical/``.
    """
    started = time.time()
    route = str(route_result.get("route") or cfg.get("route") or "")
    if not route:
        raise IngestError("route mesh has no route name")

    mesh_path = route_result.get("mesh_path")
    if not mesh_path:
        raise IngestError("route result has no mesh_path")

    vertices, faces = _load_route_mesh(mesh_path)
    source_stats = meshio.mesh_stats(vertices, faces)
    source_sha256 = _sha256_file(Path(str(mesh_path)))

    params = cfg.get("params") or {}
    cleanup_params = params.get("cleanup") or {}
    min_component_triangles = int(
        cleanup_params.get(
            "min_component_triangles", cleanup.DEFAULT_MIN_COMPONENT_TRIANGLES
        )
    )

    cleaned = cleanup.clean_mesh(
        vertices, faces, min_component_triangles=min_component_triangles
    )
    stats = cleaned["stats"]

    canonical_dir = Path(workdir) / "canonical"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    written = meshio.write_all(
        canonical_dir, "mesh", cleaned["vertices"], cleaned["faces"]
    )
    ply_path = canonical_dir / written["files"]["ply"]["path"]

    # The canonical mesh and the viewer GLB share the same cleaned geometry.
    # The pipeline no longer decimates the viewer copy.
    applied = False
    viewer_vertices, viewer_faces = cleaned["vertices"], cleaned["faces"]
    viewer_path = canonical_dir / "mesh_viewer.glb"
    meshio.write_glb(viewer_path, viewer_vertices, viewer_faces)
    viewer_vertex_count, viewer_triangle_count, _, _ = meshio.read_back_counts(
        viewer_path, "glb"
    )
    viewer_sha256 = _sha256_file(viewer_path)
    decimation = {
        "canonical_decimated": False,
        "viewer": {
            "applied": applied,
            "method": "none",
            "target_triangles": None,
            "vertex_count": int(viewer_vertex_count),
            "triangle_count": int(viewer_triangle_count),
        },
    }

    report = route_result.get("report") or {}
    descriptor = route_result.get("descriptor") or {}
    config_sha = (
        route_result.get("config_sha256")
        or descriptor.get("config_sha256")
        or config_sha256(dict(cfg))
    )
    config_path = (
        route_result.get("config_path")
        or cfg.get("_source")
        or manifest.DEFAULT_CONFIG_PATH
    )
    dense_backend = str(
        descriptor.get("dense_backend")
        or report.get("dense_backend")
        or env.get("dense_backend")
        or ""
    )
    tool_versions = dict(
        descriptor.get("tool_versions") or report.get("versions") or {}
    )
    inputs = {
        "bundle_root": str(bundle_root),
        "frames": [int(frame) for frame in frames],
        "image_camera": str(params.get("image_camera", "image_00")),
        "source_mesh_sha256": source_sha256,
        "dense_cloud_sha256": _dense_cloud_sha256(route_result),
    }

    built = manifest.build_manifest(
        {
            "route": route,
            "config_path": str(config_path),
            "config_sha256": config_sha,
            "files": written["files"],
            "run_dir": str(canonical_dir),
            "ply_path": str(ply_path),
            "components": {
                "count": int(stats["components_count"]),
                "largest_fraction": float(stats["largest_component_fraction"]),
            },
            "degenerate": {
                "count": int(stats["degenerate_removed_count"]),
                "fraction": float(stats["degenerate_fraction"]),
            },
            "decimation": decimation,
            "viewer": {
                "enabled": True,
                "path": viewer_path.name,
                "absolute_path": str(viewer_path),
            },
            "inputs": inputs,
            "dense_backend": dense_backend,
            "tool_versions": tool_versions,
            "git_sha": _git_sha(),
            "g3": {"pass": False, "checks": {}},
        }
    )
    manifest_path = manifest.write_manifest(canonical_dir, built)

    sha256sums_path = canonical_dir / "SHA256SUMS"
    report_path = canonical_dir / "ingest_report.json"
    _write_json(
        report_path,
        {
            "schema_version": 1,
            "route": route,
            "window": window_name,
            "frames": [int(frame) for frame in frames],
            "source_mesh": {
                "path": str(mesh_path),
                "sha256": source_sha256,
                **source_stats,
            },
            "cleanup": stats,
            "canonical": {
                "path": str(ply_path),
                "format": "ply",
                "vertex_count": int(built["vertex_count"]),
                "triangle_count": int(built["triangle_count"]),
                "bbox_min_m": list(built["bbox_min_m"]),
                "bbox_max_m": list(built["bbox_max_m"]),
                "files": {
                    fmt: {
                        "path": entry["path"],
                        "sha256": entry["sha256"],
                        "bytes": int(entry["bytes"]),
                        "vertex_count": int(entry["vertex_count"]),
                        "triangle_count": int(entry["triangle_count"]),
                    }
                    for fmt, entry in written["files"].items()
                },
            },
            "viewer": {
                "path": str(viewer_path),
                "sha256": viewer_sha256,
                **decimation["viewer"],
            },
            "decimation": decimation,
            "manifest": {
                "path": str(manifest_path),
                "sha256": _sha256_file(manifest_path),
            },
            "sha256sums": {
                "path": str(sha256sums_path),
                "sha256": _sha256_file(sha256sums_path),
            },
            "inputs": inputs,
            "dense_backend": dense_backend,
            "tool_versions": tool_versions,
            "git_sha": built["git_sha"],
            "wall_time_s": round(time.time() - started, 3),
            "peak_rss_mb": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1
            ),
        },
    )

    artifact = {
        "path": str(ply_path),
        "fmt": "ply",
        "vertex_count": int(built["vertex_count"]),
        "triangle_count": int(built["triangle_count"]),
        "bbox_min_m": [float(value) for value in built["bbox_min_m"]],
        "bbox_max_m": [float(value) for value in built["bbox_max_m"]],
        "sha256": built["files"]["ply"]["sha256"],
        "route": route,
        "config_sha256": config_sha,
        "components": dict(built["components"]),
        "degenerate": dict(built["degenerate"]),
        "frame": "W",
        "units": "m",
        "viewer_glb": str(viewer_path),
    }
    return {
        "artifact": artifact,
        "manifest_path": str(manifest_path),
        "report_path": str(report_path),
    }


__all__ = ["IngestError", "ingest"]
