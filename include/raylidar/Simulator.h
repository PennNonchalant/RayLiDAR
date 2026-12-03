#pragma once

#include <raylidar/ScanTypes.h>
#include <raylidar/export.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace raylidar
{
// Defaults approximate the Velodyne HDL-64E used by KITTI-360. Sensor frame: +x forward, +y left, +z up.
// Beams are spread evenly from ElevationMinDegrees (beam 0) to ElevationMaxDegrees; azimuth steps cover 360 degrees.
struct SensorConfig
{
    std::uint32_t BeamCount = 64;      // >= 1
    std::uint32_t AzimuthCount = 2048; // >= 1; BeamCount * AzimuthCount <= 4,194,240 (65535 workgroups of 64)

    float ElevationMinDegrees = -24.8f; // in [-90, 90] and <= ElevationMaxDegrees
    float ElevationMaxDegrees = 2.0f;   // in [-90, 90]

    float RangeMin = 0.0f;   // metres, >= 0
    float RangeMax = 120.0f; // metres, > RangeMin
};

// Which scene representation the simulator traces.
enum class SceneMode : std::uint8_t
{
    Mesh,     // triangle mesh only: fastest
    Gaussian, // 2D Gaussian splats only
    Hybrid    // mesh first; rays that miss the mesh are traced again against the Gaussians
};

// Which representation produced a ray's hit.
enum class HitSource : std::uint8_t
{
    None,
    Mesh,
    Gaussian
};

// Whether the mesh and the 2D Gaussians agree where a ray hit the mesh. Untrusted hits are much more likely to be
// wrong (e.g. hit too early). Needs both a mesh and Gaussians; otherwise every hit is Unknown.
enum class SurfaceTrust : std::uint8_t
{
    Unknown,
    Trusted,
    Untrusted
};

// How rays are traced against 2D Gaussians (Gaussian and Hybrid modes).
struct GaussianTraceConfig
{
    float SigmaCutoff = 3.0f;    // splat extent in standard deviations, > 0
    float AlphaThreshold = 0.5f; // accumulated opacity that counts as a hit, in (0, 1)
};

struct SimulatorConfig
{
    SceneMode Mode = SceneMode::Mesh;

    // Binary little-endian PLYs in world coordinates.
    // MeshPath: required in Mesh and Hybrid modes, ignored in Gaussian mode.
    // GaussianPath: a 2DGS point_cloud.ply, required in Gaussian and Hybrid modes. Optional in Mesh mode, where it
    // only adds trust labels (the Gaussians are compared with the mesh once, at load time, and never traced).
    std::filesystem::path MeshPath;
    std::filesystem::path GaussianPath;

    // Folder with the compiled shaders: LidarTrace.spv (Mesh, Hybrid), GaussianTrace.spv (Gaussian, Hybrid) and,
    // optionally, LidarRayGen.spv. Empty means the current directory.
    std::filesystem::path ShaderDirectory;

    SensorConfig Sensor;
    GaussianTraceConfig Gaussian;

    bool PruneGaussians = true;

    bool PreferGpuRayGeneration = true;
};

struct ScanConfig
{
    SensorConfig Sensor;
    std::filesystem::path MeshShader;
    std::filesystem::path GaussianShader;
    std::filesystem::path RayGenShader;
    std::size_t GaussianRaysPerDispatch = 0;
    float AlphaThreshold = 0.5f;
    std::uint32_t HitBatchSize = 16;
    bool CandidateAlphaBound = true;
    bool PrefixAlphaBound = true;
    bool TMaxBound = true;
    bool PreferGpuRayGeneration = true;
};

struct SceneDescription
{
    std::filesystem::path MeshPath;
    std::filesystem::path GaussianPath;
    std::optional<std::array<double, 3>> Origin;
    std::filesystem::path GaussianProxyShader;
    float SigmaCutoff = 3.0f;
    std::uint32_t GaussianBlasGroupSizeLog2 = 0;
    bool PruneGaussians = true;
    std::optional<bool> GpuMorton;
};

struct SceneInfo
{
    std::array<double, 3> Origin{};
    std::size_t MeshVertexCount = 0;
    std::size_t MeshTriangleCount = 0;
    std::size_t GaussianInput = 0;
    std::size_t GaussianCount = 0;
    std::size_t GaussiansRemovedForOpacity = 0;
    std::size_t GaussiansRemovedForScale = 0;
    std::size_t GaussianBlasCount = 0;
    std::uint32_t GaussiansPerBatch = 0;
    std::size_t UntrustedTriangleCount = 0;
    std::size_t TrianglesWithoutNearbySplats = 0;
    bool GpuMorton = false;
    double LoadMilliseconds = 0.0;
    double TrustMilliseconds = 0.0;
    double BuildMilliseconds = 0.0;
    double AsBuildMilliseconds = 0.0;
};

class ScanScene
{
  public:
    RAYLIDAR_EXPORT ~ScanScene();
    RAYLIDAR_EXPORT ScanScene(ScanScene &&other) noexcept;
    RAYLIDAR_EXPORT ScanScene &operator=(ScanScene &&other) noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT const SceneInfo &Info() const noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT std::span<const std::uint8_t> UntrustedTriangles() const noexcept;

  private:
    friend class Simulator;

    struct Impl;
    explicit ScanScene(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

// One sweep. Per-ray arrays have RayCount() = BeamCount * AzimuthCount entries, index = beam * AzimuthCount +
// azimuth, so they reshape directly to a range image.
struct ScanOutput
{
    // World-space points of the rays that hit, in ray order (not per ray).
    std::vector<std::array<double, 3>> Points;

    // Per ray, in metres; negative when the ray missed.
    std::vector<float> Ranges;

    // Per ray: hit point in the sensor frame, 0 when the ray missed.
    std::vector<std::array<float, 3>> SensorPoints;

    // Per ray.
    std::vector<HitSource> Sources;
    std::vector<SurfaceTrust> Trust;

    Pose WorldFromSensor{};
    std::uint32_t BeamCount = 0;
    std::uint32_t AzimuthCount = 0;

    ScanTimings Timings;
};

// GPU LiDAR simulator. Loads the scene once, then scans it from any pose.
//
// The config and poses must meet the constraints documented on SensorConfig, GaussianTraceConfig, SimulatorConfig and
// Pose; they are not checked. Unreadable files and GPU failures throw std::runtime_error.
//
// Not thread-safe: run one Scan() at a time per Simulator. Separate Simulators are independent. A moved-from
// Simulator may only be destroyed or assigned to.
class Simulator
{
  public:
    RAYLIDAR_EXPORT explicit Simulator(const SimulatorConfig &config);
    RAYLIDAR_EXPORT explicit Simulator(const ScanConfig &config);

    // Mesh mode, kept for existing callers: rays are always generated on the CPU, as before SimulatorConfig existed.
    // traceShaderPath: compiled LidarTrace.spv. Use the SimulatorConfig constructor for GPU ray generation.
    RAYLIDAR_EXPORT Simulator(const std::filesystem::path &meshPath, const std::filesystem::path &traceShaderPath,
                              const SensorConfig &sensor = {});

    RAYLIDAR_EXPORT ~Simulator();

    Simulator(const Simulator &) = delete;
    Simulator &operator=(const Simulator &) = delete;

    RAYLIDAR_EXPORT Simulator(Simulator &&) noexcept;
    RAYLIDAR_EXPORT Simulator &operator=(Simulator &&) noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanOutput Scan(const Pose &worldFromSensor);

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanScene LoadScene(const SceneDescription &description);

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanResult Scan(const ScanScene &scene, SceneMode mode, const Pose &worldFromSensor);

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanResult TraceRays(const ScanScene &scene, SceneMode mode, std::span<const LocalRay> rays);

    [[nodiscard]]
    RAYLIDAR_EXPORT std::uint32_t RayCount() const noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT SceneMode Mode() const noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT bool UsesGpuRayGeneration() const noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT std::string_view DeviceName() const noexcept;

    // Writes one sweep as a .rlf file (read it in Python with python/raylidar_frame.py).
    // Throws std::invalid_argument when the per-ray arrays do not match BeamCount * AzimuthCount.
    RAYLIDAR_EXPORT static void WriteFrame(const std::filesystem::path &path, const ScanOutput &output,
                                           std::uint32_t frameIndex = 0);

    RAYLIDAR_EXPORT void WriteFrame(const std::filesystem::path &path, const ScanScene &scene, const ScanResult &sweep,
                                    std::uint32_t frameIndex = 0) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
} // namespace raylidar
