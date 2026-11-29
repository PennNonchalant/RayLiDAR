"""Lazy route resolution plus the pipeline ``build`` stage entry.

Route modules import the OpenMVS helpers lazily, so the package never imports
them eagerly.  A missing implementation is reported as
:class:`RouteUnavailable` with the underlying reason.

Route selection is *config only*: the YAML ``route:`` value (or an explicit
``--route`` override for a single run) is the sole input.  No code path
hard-codes a route.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import config_sha256
from ..contracts import RouteDescriptor, WindowSpec
from .colmap_openmvs import ColmapOpenMVS


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def build(
    route_name: str,
    *,
    bundle_root: str,
    window_name: str,
    frames: Sequence[int],
    cfg: Mapping,
    workdir: str,
    env: Mapping,
    colmap_result: Mapping | None = None,
    dense_result: Mapping | None = None,
    **_ignored: Any,
) -> dict[str, Any]:
    """Construct the configured route, run it, and describe its output.

    Returns the dict consumed by the pipeline (persisted as ``stages/build.json``)
    and re-exported under ``route_result`` for the ingest stage.
    """
    route = ColmapOpenMVS(
        cfg=cfg,
        env=env,
        bundle_root=bundle_root,
        window_name=window_name,
        frames=tuple(int(frame) for frame in frames),
        colmap_result=colmap_result,
        dense_result=dense_result,
    )
    descriptor: RouteDescriptor = route.describe()

    window = WindowSpec(window_name, tuple(int(frame) for frame in frames))
    output = route.build(window, Path(workdir), None)
    report = getattr(route, "report", None) or {}
    report_path = getattr(route, "report_path", None)

    payload: dict[str, Any] = {
        "route": route_name,
        "window": window_name,
        "frames": [int(frame) for frame in frames],
        "descriptor": {
            "route": descriptor.route,
            "config_sha256": descriptor.config_sha256,
            "tool_versions": dict(descriptor.tool_versions),
            "dense_backend": descriptor.dense_backend,
        },
        "mesh_path": str(output.mesh_path),
        "dense_cloud_path": (
            str(output.dense_cloud_path) if output.dense_cloud_path else None
        ),
        "logs_path": str(output.logs_path) if output.logs_path else None,
        "report_path": str(report_path) if report_path else None,
        "report": report,
        "config_sha256": config_sha256(cfg),
    }
    payload["route_result"] = dict(payload)
    return payload


