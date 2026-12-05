#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace raylidar
{
// Which scene representation the simulator traces.
enum class SceneMode : std::uint8_t
{
    Mesh,     // triangle mesh only: fastest
    Gaussian, // 2D Gaussian splats only
    Hybrid    // mesh first; rays that miss the mesh are traced again against the Gaussians
};

struct LocalRay
{
    std::array<float, 3> Origin{};
    float TMin = 0.0f;
    std::array<float, 3> Direction{0.0f, 0.0f, 1.0f};
    float TMax = std::numeric_limits<float>::max();
};

enum class TraceHitSource : std::uint32_t
{
    None = 0,
    Mesh = 1,
    Gaussian = 2
};

struct TraceHit
{
    float T = 0.0f;
    TraceHitSource Source = TraceHitSource::None;
    std::uint32_t InstanceId = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t PrimitiveId = std::numeric_limits<std::uint32_t>::max();
    std::array<float, 2> Barycentrics{};
};

struct GaussianSplat
{
    std::array<float, 3> Center{};
    float Opacity = 1.0f;
    std::array<float, 3> AxisU{1.0f, 0.0f, 0.0f};
    float SigmaU = 1.0f;
    std::array<float, 3> AxisV{0.0f, 1.0f, 0.0f};
    float SigmaV = 1.0f;
};

// Row-major 4x4 world-from-sensor transform, in the same world frame as the scene (e.g. KITTI-360 T_W_V).
// Must be rigid: an orthonormal rotation, a translation, and a last row of 0 0 0 1.
using Pose = std::array<std::array<double, 4>, 4>;

// Per-stage cost of one scan, in milliseconds. A stage that did not run is 0.
// The cost of the simulation itself is RayGen + Trace. The other stages move data between the CPU and the GPU and
// depend on what the caller does with the result.
struct ScanTimings
{
    double Generate = 0.0;   // CPU: build rays from the pose
    double Upload = 0.0;     // CPU: copy rays into the upload buffer
    double RayGen = 0.0;     // GPU: ray generation dispatch
    double Trace = 0.0;      // GPU: ray query dispatches, summed over passes
    double CopyHits = 0.0;   // GPU: hit buffer -> readback buffer
    double SubmitWait = 0.0; // CPU: record, submit and wait for the GPU
    double Readback = 0.0;   // CPU: read hits back and build points
    double Total = 0.0;      // CPU: the whole Simulator::Scan() call, wall time
    double MeshTrace = 0.0;
    double GaussianTrace = 0.0;
};

struct ScanResult
{
    std::vector<TraceHit> Hits;
    std::vector<std::array<float, 3>> Points;
    ScanTimings Timings;
    Pose WorldFromSensor{};
    std::uint32_t BeamCount = 0;
    std::uint32_t AzimuthCount = 0;
};
} // namespace raylidar
