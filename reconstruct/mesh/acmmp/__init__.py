"""ACMMP dense reconstruction helpers.

The ACMMP stage is external to this package.  These helpers prepare the
multi-camera COLMAP/OpenMVS workspace, transplant OpenMVS visibility metadata
onto the ACMMP point cloud, and filter the cloud with image masks.
"""

__all__ = ["mask_filter", "multicam", "viewinfo"]
