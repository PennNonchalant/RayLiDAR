# RayLiDAR

**GPU LiDAR simulation with hybrid triangle meshes and 2D Gaussians**

University of Pennsylvania · CIS 5650: GPU Programming and Architecture · Fall 2026

[Sizhe Liu](https://github.com/JamesLiu12) · [Xuan Zhu](https://github.com/Ronan83) · [Jing Huang](https://github.com/Stabil1ze)

![RayLiDAR Viewer scanning a reconstructed KITTI-360 street with a live range image](images/viewer_4615.gif)

*The interactive Viewer on KITTI-360 frames 4615–4674. The green marker is the LiDAR sensor, and the strip along the bottom is its range image.*

RayLiDAR simulates LiDAR scans of reconstructed driving scenes with Vulkan hardware ray queries. It can trace a triangle mesh, a set of 2D Gaussians, or both. Hybrid mode traces the mesh first and uses Gaussians to recover returns wherever the mesh has gaps. We evaluate all three modes against real LiDAR measurements from KITTI-360 and nuScenes.

## Quick Start

You need **Windows x64**, **Visual Studio 2022** with Desktop development with C++ and the MSVC v143 toolset, **CMake 3.29+**, **Ninja 1.11+**, and a bootstrapped **vcpkg** installation. Use a GPU and driver that support **Vulkan 1.4** with `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`. CMake builds the Slang shaders and vcpkg installs the dependencies from the pinned manifest. [vcpkg setup](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started)

1. Download and extract **4615-4674**. The extracted folder should contain `mesh/`, `gs/`, `camera/`, and `gt_rays/`. The Viewer uses the colored mesh and the trained Gaussian point cloud. [Download reconstructed scenes](https://drive.google.com/drive/folders/1qbxU44P1BBfCKAMNyWALDprbhouJWmE3)
2. Open an **x64 Visual Studio Developer PowerShell** in the repository root. Set `VCPKG_ROOT` to your vcpkg installation and build with the Viewer enabled.

   ```powershell
   $env:VCPKG_ROOT = 'C:\path\to\vcpkg'
   cmake --preset windows-release -DRAYLIDAR_BUILD_VIEWER=ON
   cmake --build --preset windows-release
   ```

3. Set `$bundle` to the extracted scene folder. The commands below retain the example's starting poses and configure the paths to your downloaded assets.

   ```powershell
   $bundle = (Resolve-Path 'C:\path\to\4615-4674').Path
   $build = (Resolve-Path '.\build\windows-release').Path
   $scene = Get-Content '.\examples\scenes\kitti-360-4615-4674\scene.json' -Raw | ConvertFrom-Json
   $scene.mesh.path = Join-Path $bundle 'mesh/mesh_colored.ply'
   $scene.gaussians.path = Join-Path $bundle 'gs/point_cloud.ply'
   $scene.camera | Add-Member -NotePropertyName training_views -NotePropertyValue @{
       path = Join-Path $bundle 'camera/cameras.json'
   }

   $sceneFile = Join-Path $build 'scene-4615-4674.json'
   [System.IO.File]::WriteAllText($sceneFile, ($scene | ConvertTo-Json -Depth 8))

   Push-Location $build
   .\raylidar_viewer.exe $sceneFile
   Pop-Location
   ```

The Viewer starts with a Hybrid scan. Press `1`, `2`, or `3` to switch modes and use the arrow keys to drive the sensor.

## How It Works

### Scene Reconstruction

The simulator takes a mesh and a set of 2D Gaussian splats in the same metric coordinate frame. The KITTI-360 reconstruction pipeline uses calibrated stereo imagery and masks. It uses COLMAP for camera geometry, ACMMP for dense matching, and OpenMVS to reconstruct and refine the mesh. A 2D Gaussian Splatting training pipeline produces the splats. The offline pipeline and its configuration are documented separately. [Reconstruction pipeline](reconstruct/README.md)

### Three Scan Modes

| Mode | How it finds a return |
| --- | --- |
| **Mesh** | Vulkan ray queries return the nearest intersection with the triangle mesh. |
| **2D Gaussian** | Each splat uses a two-triangle proxy to find candidates through the acceleration structure. The shader evaluates the Gaussian at each intersection, sorts nearby candidates by distance, and accumulates alpha front to back. The return is the depth at which the accumulated alpha crosses the threshold. |
| **Hybrid** | The Mesh pass runs first. The Gaussian pass checks each ray's Mesh result on the GPU and traces only the misses. Both passes write to the same scan buffer. |

RayLiDAR can generate the sweep rays on the GPU, and the default sweep approximates a 64-beam Velodyne HDL-64E with 2,048 azimuth steps. The Gaussian tracer uses a fixed-size candidate buffer and tightens the ray's maximum traversal distance as candidate depths and accumulated opacity become known. Scene setup can prune faint or oversized splats, build triangle proxies on the GPU, and optionally group nearby splats by Morton order into separate bottom-level acceleration structures (BLASes).

## Viewer

Mesh returns are blue and Gaussian returns are orange. The bottom range image has one row per beam and one column per azimuth step, with forward in the center. Color shows distance on a logarithmic scale from red at 1 m to blue at 40 m. Misses are black.

| Group | Controls |
| --- | --- |
| Camera | Hold the right mouse button and drag to look around. `W` `A` `S` `D` move, `Q` / `E` descend or climb, and `Shift` moves faster. |
| LiDAR | `↑` / `↓` move forward or backward, `←` / `→` turn, `Page Up` / `Page Down` raise or lower the sensor, and `Shift` moves faster. |
| Scan | `1` selects Mesh, `2` selects 2D Gaussian, and `3` selects Hybrid. `R` scans immediately. `T` toggles periodic scans every 100 ms. Moving the sensor also triggers scans. |
| Display | `M` toggles the mesh, `G` toggles the splats, and `I` toggles the range image. `C` toggles the follow camera. `V` / `Shift+V` step through configured training views. |
| Other | `Home` resets both poses, `F5` reloads the scene, `P` prints frame timings, `H` prints controls, and `Esc` quits. |

## Performance & Accuracy

![Ground-truth LiDAR above and simulated Hybrid returns below on KITTI-360 frames 4615–4674](images/kitti-360-4615-467.gif)

![Ground-truth LiDAR above and simulated Hybrid returns below on KITTI-360 frames 1820-1879](images/kitti-360-1820-1879.gif)

*Real LiDAR projected into the camera view (top) and simulated Hybrid returns in the same view (bottom).*

More scenes · [nuScenes scene-0001](images/nuScenes-1.gif) · [nuScenes scene-0050](images/nuScenes-50.gif)

### Range Accuracy

All three modes trace the same ground-truth rays for each scene. Hit rate is the fraction that return a simulated hit, and RMSE measures the range error over hits.

| Dataset | Scene | Mode | Overall RMSE (m) ↓ | Overall hit ↑ | Far RMSE (m) ↓ | Far hit ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| KITTI-360 | 4615–4674 | Mesh | **4.859** | 98.407% | **6.335** | 95.985% |
| KITTI-360 | 4615–4674 | 2D Gaussian | 5.521 | 99.808% | 9.435 | 98.002% |
| KITTI-360 | 4615–4674 | Hybrid | 5.001 | **99.934%** | 7.206 | **99.224%** |
| KITTI-360 | 1820–1879 | Mesh | **4.792** | 98.755% | 9.519 | 92.712% |
| KITTI-360 | 1820–1879 | 2D Gaussian | 4.827 | 97.220% | 9.618 | 86.493% |
| KITTI-360 | 1820–1879 | Hybrid | 4.840 | **99.512%** | **9.488** | **96.459%** |
| nuScenes | scene-0001 | Mesh | **5.995** | 87.910% | **12.135** | 67.771% |
| nuScenes | scene-0001 | 2D Gaussian | 7.800 | 97.425% | 17.019 | 86.866% |
| nuScenes | scene-0001 | Hybrid | 6.999 | **98.669%** | 14.144 | **91.918%** |
| nuScenes | scene-0050 | Mesh | **4.285** | 94.118% | **8.217** | 82.558% |
| nuScenes | scene-0050 | 2D Gaussian | 9.088 | 89.513% | 10.226 | 87.984% |
| nuScenes | scene-0050 | Hybrid | 4.679 | **98.830%** | 8.700 | **95.020%** |

Hybrid has the highest overall and far hit rates in every scene. The largest gain over Mesh is on nuScenes `scene-0001`, where far hit rate rises from 67.771% to 91.918%. Mesh has the lowest overall RMSE across all four scenes. On KITTI-360 `1820–1879`, Hybrid also has the lowest far RMSE.

### Timing

The timing table records the four-scene benchmark run. Load includes file I/O. AS build is acceleration structure construction. Trace measures GPU tracing, Readback includes reading hits and building points on the CPU, and End-to-end is the reported scan time.

| Dataset | Scene | Mode | Load (s) | AS build (ms) | Trace (ms) | Readback (ms) | End-to-end (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| KITTI-360 | 4615–4674 | Mesh | 0.538 | 25.017 | 0.127 | 54.854 | 65.731 |
| KITTI-360 | 4615–4674 | 2D Gaussian | 0.204 | 25.336 | 9.902 | 56.756 | 77.600 |
| KITTI-360 | 4615–4674 | Hybrid | 0.600 | 35.387 | 0.876 | 55.560 | 67.712 |
| KITTI-360 | 1820–1879 | Mesh | 0.730 | 33.417 | 0.144 | 57.046 | 68.452 |
| KITTI-360 | 1820–1879 | 2D Gaussian | 0.276 | 25.067 | 6.644 | 57.065 | 75.148 |
| KITTI-360 | 1820–1879 | Hybrid | 0.866 | 53.525 | 0.883 | 56.276 | 68.311 |
| nuScenes | scene-0001 | Mesh | 0.297 | 19.734 | 0.024 | 5.095 | 6.646 |
| nuScenes | scene-0001 | 2D Gaussian | 0.080 | 22.934 | 1.496 | 5.740 | 8.642 |
| nuScenes | scene-0001 | Hybrid | 0.346 | 26.916 | 0.489 | 5.660 | 7.478 |
| nuScenes | scene-0050 | Mesh | 0.716 | 35.243 | 0.031 | 5.208 | 6.611 |
| nuScenes | scene-0050 | 2D Gaussian | 0.078 | 23.493 | 1.280 | 5.237 | 7.979 |
| nuScenes | scene-0050 | Hybrid | 0.780 | 43.172 | 0.622 | 5.285 | 7.402 |

Hybrid finishes within 2 ms of Mesh in all four scenes. For the two KITTI-360 segments, Hybrid takes 67.712 ms and 68.311 ms end to end and spends less than 0.9 ms in the GPU trace.

## Build & Development

| Target | What it provides |
| --- | --- |
| `raylidar.dll` | The C++20 simulation library for loading scenes, tracing custom rays or sweeps, and retrieving GPU or CPU scan results. [Public C++ API](include/raylidar/Simulator.h) |
| `raylidar_viewer.exe` | The interactive Vulkan Viewer. Enable it with `-DRAYLIDAR_BUILD_VIEWER=ON`. |
| `raylidar_kitti_eval.exe` | A headless evaluator that reports range accuracy and timings, runs sweeps, and optionally exports `.rlf` frames. [Python frame reader](python/raylidar_frame.py) |

### Run the Evaluator

From the repository root, reuse `$bundle` and `$build` from Quick Start. The evaluator expects its Gaussian file at `gs/2dgs/point_cloud.ply`, so place a copy there in the extracted folder. Use the same bundle for both inputs to compare all three modes on the same scene.

```powershell
$gaussianDir = Join-Path $bundle 'gs/2dgs'
$gaussianFile = Join-Path $gaussianDir 'point_cloud.ply'
if (-not (Test-Path -LiteralPath $gaussianFile)) {
    New-Item -ItemType Directory -Force -Path $gaussianDir | Out-Null
    Copy-Item -LiteralPath (Join-Path $bundle 'gs/point_cloud.ply') -Destination $gaussianFile
}

Push-Location $build
.\raylidar_kitti_eval.exe --compare shaders/LidarTrace.spv shaders/GaussianTrace.spv $bundle $bundle 3.0 0.5 --ray-gen gpu
Pop-Location
```

The two numbers are the Gaussian sigma cutoff and alpha threshold. To export frames, insert an output directory after `0.5`. Use `--help` for per-mode runs and tracing options. The evaluator reports the ground-truth comparison and the average sweep timings in separate blocks.

### Run Checks

From an x64 Visual Studio Developer PowerShell at the repository root, use the Debug preset to build and run the CTest suite. The GPU scan regression requires Vulkan ray-query support.

```powershell
cmake --preset windows-debug
cmake --build --preset windows-debug
ctest --preset windows-debug
```

## References & Credits

- Gaussian ray tracing with proxy geometry and ordered accumulation. [3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes](https://arxiv.org/abs/2407.07090)
- Gaussian-based simulation of LiDAR returns. [LiDAR-RT: Gaussian-based Ray Tracing for Dynamic LiDAR Re-simulation](https://arxiv.org/abs/2412.15199)
- The planar Gaussian scene representation and training implementation. [2D Gaussian Splatting for Geometrically Accurate Radiance Fields](https://surfsplatting.github.io/)
- Driving sequences and real LiDAR measurements. [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) · [nuScenes](https://www.nuscenes.org/nuscenes)

**Third-party libraries.** Vulkan-Hpp and Vulkan Memory Allocator for Vulkan resources, Slang for shaders, GLFW and GLM for the Viewer, nlohmann/json for configuration, and jaesung-cs's Vulkan Radix Sort for GPU sorting. [vcpkg dependencies](vcpkg.json) · [Vulkan Radix Sort](https://github.com/jaesung-cs/vulkan_radix_sort)

RayLiDAR is available under the [MIT license](LICENSE).
