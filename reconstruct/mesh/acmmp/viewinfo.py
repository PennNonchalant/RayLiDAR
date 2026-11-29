"""Transplant OpenMVS view metadata onto an ACMMP point cloud."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement, PlyListProperty, PlyProperty
from scipy.spatial import cKDTree


def transplant(acmmp_path: Path, openmvs_path: Path, output_path: Path) -> None:
    acmmp = PlyData.read(acmmp_path)["vertex"]
    openmvs = PlyData.read(openmvs_path)["vertex"]
    openmvs_xyz = np.stack([openmvs["x"], openmvs["y"], openmvs["z"]], axis=1).astype(np.float64)
    acmmp_xyz = np.stack([acmmp["x"], acmmp["y"], acmmp["z"]], axis=1).astype(np.float64)
    _, nearest = cKDTree(openmvs_xyz).query(acmmp_xyz, k=1)

    data = np.empty(len(acmmp), dtype=openmvs.data.dtype)
    for name in openmvs.data.dtype.names:
        data[name] = openmvs[name][nearest]
    for name in acmmp.data.dtype.names:
        data[name] = acmmp[name]

    properties = []
    for prop in openmvs.properties:
        if isinstance(prop, PlyListProperty):
            properties.append(PlyListProperty(prop.name, prop.len_dtype, prop.val_dtype))
        else:
            properties.append(PlyProperty(prop.name, prop.val_dtype))
    element = PlyElement("vertex", properties, len(data), [])
    element.data = data
    output_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([element], text=False, byte_order="<").write(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--acmmp", type=Path, required=True)
    parser.add_argument("--openmvs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    transplant(args.acmmp, args.openmvs, args.out)


if __name__ == "__main__":
    main()
