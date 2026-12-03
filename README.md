# RayLiDAR

RayLiDAR explores GPU-accelerated LiDAR simulation using adaptive hybrid mesh and 3D Gaussian scene representations. The project aims to reduce simulation latency while preserving scan accuracy, with validation against KITTI-360. UE5 and Cesium support scene preparation and final visualization.

## Toolchain

| Area | Choice |
| --- | --- |
| Language | C++20; Windows/MSVC first, with Linux portability |
| GPU API | Vulkan 1.4, Vulkan-Hpp `vk::raii`, and VMA |
| Hardware RT | Compute shaders with `VK_KHR_ray_query` and BLAS/TLAS |
| Viewer | Dynamic rendering, GLFW, and Dear ImGui |
| Shaders | Slang compiled to SPIR-V; `shader-slang` managed through vcpkg |
| Build | CMake, Ninja, and CMake Presets |
| Dependencies | vcpkg Manifest Mode primarily; FetchContent as a fallback; Git submodules only for exceptional cases |

## Build Pipeline

```text
CMake Presets + vcpkg manifest
  ├── C++20 sources -> raylidar.dll + CLI/viewer executables
  └── Slang sources -> slangc -> SPIR-V shader assets
```

CMake coordinates dependency resolution, shader compilation, and application builds. Dependency revisions are pinned through the vcpkg baseline. Machine-specific settings belong in an untracked `CMakeUserPresets.json`.

## Architecture

- **raylidar:** Shared simulation library containing GPU resources, scene and sensor data, scanning algorithms, and timing. Mesh ray queries form the initial baseline; Gaussian and hybrid paths follow.
- **CLI:** Headless scanning, batch experiments, point-cloud export, and benchmarking.
- **Viewer:** Interactive scene and scan inspection, sensor controls, and performance feedback. It shares simulation code and GPU results with the library.

```text
apps/
    cli/                # Headless scans, export, and benchmarks
    viewer/             # Lightweight visualization and debugging
include/raylidar/       # Public library API
src/
    vulkan/             # Device, buffers, compute pipelines, and synchronization
    rt/                 # Acceleration structures, mesh scenes, and ray query tracing
    simulation/         # Scene, sensors, scan generation, and return modeling
shaders/                # Slang shaders and shared modules
cmake/                  # Build helpers
```

The simulator exchanges scene assets, sensor trajectories, and scan outputs with the UE5/Cesium workflow through files.

## Build and Run

| Prerequisite | Version / requirement |
| --- | --- |
| Visual Studio | 2022 with MSVC v143, C++20, and x64 tools; tested with VS 17.14 / MSVC 19.44 |
| CMake | 3.29+ |
| Ninja | 1.11+ |
| vcpkg | Manifest mode; tested with tool version 2026-09-26; dependency baseline pinned in `vcpkg.json` |
| GPU driver | Vulkan 1.4 with acceleration-structure and ray-query support |

Slang **2026.20** and Vulkan headers **1.4.363.0** are installed automatically from the pinned vcpkg manifest.

From an **x64 VS Developer PowerShell** at the repository root:

```powershell
$env:VCPKG_ROOT = "C:/path/to/vcpkg"
cmake --preset windows-debug
cmake --build --preset windows-debug
.\build\windows-debug\raylidar_cli.exe --version
ctest --preset windows-debug
```

The `raylidar` shared library and `raylidar_cli` targets produce `raylidar.dll` and `raylidar_cli.exe` together in `build/windows-debug/`. The CLI currently supports `--help` and `--version`; CTest runs the configured tests. Use `windows-release` for an optimized build. In Visual Studio, open the repository folder, select a preset and executable target, then build and run.

### Viewer scans

Configure with `-DRAYLIDAR_BUILD_VIEWER=ON` and run `raylidar_viewer <scene.json>` from the build output. The scene JSON takes `mesh.path` and an optional `gaussians.path` with `gaussians.prune` enabled by default. Asset paths are relative to the JSON file.

Use the arrow keys to move or turn the LiDAR and `R` to scan at its current pose. In a paired scene, `1`, `2`, and `3` select Mesh, Gaussian, and Hybrid. `T` toggles scans at 100 ms intervals when frames can be submitted. `F5` reloads the scene JSON. The Viewer retains the latest scan's GPU rays, hits, and captured pose until another scan or a successful reload replaces them.

### KITTI-360 evaluation

From the build output, run `raylidar_kitti_eval` with your two bundle paths and an output directory.

```powershell
$meshBundle = 'path/to/mesh_bundle'
$gaussianBundle = 'path/to/gaussian_bundle'
./raylidar_kitti_eval --compare shaders/LidarTrace.spv shaders/GaussianTrace.spv $meshBundle $gaussianBundle 3.0 0.5 scans --ray-gen gpu --gaussian-chunk-size 15
```

Use `--ray-gen cpu` to generate sweep rays on the CPU. KITTI ground-truth rays are uploaded in both cases. The output directory receives per-ray `.rlf` frames for each mode.

`--gaussian-chunk-size 15` covers up to 2¹⁵ original ray indices per Gaussian dispatch. Use `0` for the device limit. Hybrid traces Mesh first, then checks the same index windows for misses on the GPU within the same submission. Older CPU-routed results used separate submissions for chunks of compacted misses.

The report separates CPU generation, upload, submit/wait, and readback from GPU ray generation, the two trace passes, and hit copy. GPU trace time is the sum of the active Mesh and Gaussian passes, including the Hybrid miss check in the Gaussian pass. Submit/wait already includes the GPU work, so use the end-to-end figure for wall latency. The public API retains `ScanTimings::Routing` with a value of zero.

### Synchronous C++ scans

Link `raylidar::raylidar` and include `<raylidar/Simulator.h>`. Construct a `Simulator` from `ScanConfig` and call `LoadScene` once for each set of scene assets. Use `Scan(scene, mode, pose)` for a sweep at a world-space pose and `TraceRays(scene, mode, rays)` for explicit rays in the loaded scene's local coordinate system. `ScanScene::Info()` provides the origin used for that coordinate system.

The configured Mesh, Gaussian, and Hybrid modes support GPU ray generation when `PreferGpuRayGeneration` is enabled and the raygen shader is available. The original two-path Mesh constructor keeps CPU ray generation. The synchronous methods return CPU results, with GPU pass times available in `ScanResult::Timings`.

## C++ Naming

`.clang-tidy` enforces these conventions for project-owned C++ code;
`.clang-format` controls layout.

| Category | Convention | Example |
| --- | --- | --- |
| Public non-static fields in structs and classes | PascalCase | `ApplicationName` |
| Private/protected non-static fields | `m_` + camelCase | `m_applicationName` |
| Static mutable members, at any access level | `s_` + camelCase | `s_instanceCount` |
| Static const/constexpr members, at any access level | `k` + PascalCase | `kMaxBufferSize` |
| Global/namespace mutable variables | `g_` + camelCase | `g_activeContext` |
| Global/namespace const/constexpr objects | `k` + PascalCase | `kDefaultTimeout` |
| Locals and parameters, including const/constexpr and function-local statics | camelCase | `bufferSize` |
| Types, aliases, type and template-template parameters | PascalCase | `BufferDescription`, `ElementType` |
| Non-type template parameters | camelCase | `elementCount` |
| Functions and methods | PascalCase | `CreateBuffer` |
| Enum values | PascalCase, without `k` | `MemoryUsage::GpuOnly` |
| Namespaces | lowercase with underscores if needed | `raylidar`, `memory_detail` |
| Project macros | `RAYLIDAR_` + UPPER_SNAKE_CASE | `RAYLIDAR_ENABLE_VALIDATION` |

## Run Checks

After configuring and building, run from an **x64 VS Developer PowerShell** at the repository root:

```powershell
$env:PATH = "$env:VSINSTALLDIR/VC/Tools/Llvm/x64/bin;$env:PATH"
$sources = git ls-files -- '*.cpp' '*.cc' '*.cxx' '*.h' '*.hh' '*.hpp' '*.hxx'
clang-format --dry-run --Werror --style=file $sources

# /Y- disables MSVC PCH use in clang-tidy while preserving forced includes.
git ls-files -- '*.cpp' '*.cc' '*.cxx' | ForEach-Object {
    clang-tidy --quiet -p build/windows-debug --extra-arg=/Y- $_
    if ($LASTEXITCODE -ne 0) { throw "clang-tidy failed: $_" }
}
ctest --preset windows-debug -LE gpu --output-on-failure --no-tests=error
```
