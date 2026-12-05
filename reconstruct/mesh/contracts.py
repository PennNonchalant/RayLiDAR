"""Frozen contracts shared by every reconstruction route.

These dataclasses are the only shapes later plans may rely on.  They carry no
reconstruction logic and import nothing heavier than the standard library so
that configuration and dispatch stay cheap to import.

All coordinates are in the KITTI-360 world frame ``W`` and in metres; there is
no second frame, no scale, and no embedded model transform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class WindowSpec:
    """A named, contiguous frame window.

    ``frames`` must be non-empty, strictly increasing, and contiguous: a smoke
    window is an exact sub-slice of the 60-frame full window, never an arbitrary
    frame selection.  Evaluation frames must not be singled out (D-02).
    """

    name: str
    frames: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.frames)


@dataclass(frozen=True)
class RouteDescriptor:
    """Static description of a reconstruction route and its run configuration."""

    route: str
    config_sha256: str
    tool_versions: dict[str, str] = field(default_factory=dict)
    dense_backend: str = ""


@dataclass(frozen=True)
class RawRouteOutput:
    """What a route produces before the canonical ingest step.

    Paths are workspace-local; the adapter turns them into a
    :class:`MeshArtifact` in the canonical W frame.
    """

    mesh_path: Path
    dense_cloud_path: Path | None = None
    logs_path: Path | None = None


@dataclass(frozen=True)
class MeshArtifact:
    """Canonical mesh metadata handed to the ingest gate.

    ``frame`` is always ``"W"`` and ``units`` always ``"m"``; the defaults are
    part of the frozen contract, not a convenience.
    """

    path: Path
    fmt: str
    vertex_count: int
    triangle_count: int
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    sha256: str
    route: str
    config_sha256: str
    components: dict
    degenerate: dict
    frame: str = "W"
    units: str = "m"
    viewer_glb: Path | None = None


__all__ = [
    "MeshArtifact",
    "RawRouteOutput",
    "RouteDescriptor",
    "WindowSpec",
]
