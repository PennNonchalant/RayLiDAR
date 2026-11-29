# ACMMP dense reconstruction

This package adds the ACMMP dense stage used by the current mesh candidate.

The external ACMMP checkout and its model weights are not vendored. The helpers
below prepare the multi-camera workspace, run the external ACMMP binary, and
adapt the result for OpenMVS.

## Order

1. `multicam.py` builds the 120-image COLMAP/OpenMVS workspace
   (`image_00` + `image_01`) and the sky/dynamic masks.
2. Run the external ACMMP binary on the prepared COLMAP model.
3. `viewinfo.py` transplants OpenMVS `view_indices` and `view_weights` onto the
   ACMMP point cloud by nearest neighbour.
4. Downsample the transplanted cloud to `0.1 m`.
5. Run OpenMVS `ReconstructMesh` and `RefineMesh`.
6. Optionally run `mask_filter.py` before OpenMVS; it is not enabled by default.

## Commands

```bash
python -m reconstruct.mesh.acmmp.multicam \
  --bundle /data-20T/hybrid-lidar-sim/exports/phase4-mesh-bundle \
  --image-00 /data-20T/hybrid-lidar-sim/exports/mesh-60f-1820-1879/raw/images/image_00 \
  --image-01 /data-20T/hybrid-lidar-sim/exports/mesh-60f-1820-1879/raw/images/image_01 \
  --mask-00 /data-20T/hybrid-lidar-sim/exports/mesh-60f-1820-1879/raw/masks/image_00 \
  --mask-01 /data-20T/hybrid-lidar-sim/exports/mesh-60f-1820-1879/raw/masks/image_01 \
  --frames 1820-1879 \
  --work /data-20T/hybrid-lidar-sim/experiments/acmmp/1820

python -m reconstruct.mesh.acmmp.viewinfo \
  --acmmp <acmmp-cloud.ply> \
  --openmvs <openmvs-dense.ply> \
  --out <acmmp-viewinfo.ply>

python -m reconstruct.mesh.acmmp.mask_filter \
  --cloud <acmmp-viewinfo.ply> \
  --bundle <bundle> \
  --masks <work>/masks_openmvs \
  --out <acmmp-mask-viewinfo.ply>
```

The canonical result in `REPORT.md` uses the 120-image + mask configuration,
OpenMVS baseline parameters `close-holes=30`, `smooth=2`, `refine-scales=1`,
`max-face-area=16`, no sweep, no mask filtering, no component cleanup, and no
TSDF fusion.
