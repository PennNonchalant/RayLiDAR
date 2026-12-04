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

namespace vk::raii
{
class CommandBuffer;
} // namespace vk::raii

namespace raylidar::vulkan
{
class VulkanContext;
} // namespace raylidar::vulkan

namespace raylidar
{
struct GaussianGeometryView;
struct GpuScanView;
struct MeshGeometryView;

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
    bool EnableMeshDrawing = false;
    bool EnableGaussianDrawing = false;
    bool ComputeTriangleTrust = true;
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

    [[nodiscard]]
    RAYLIDAR_EXPORT MeshGeometryView MeshGeometry() const;

    [[nodiscard]]
    RAYLIDAR_EXPORT GaussianGeometryView GaussianGeometry() const;

  private:
    friend class Simulator;

    struct Impl;
    explicit ScanScene(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

class Simulator
{
  public:
    RAYLIDAR_EXPORT explicit Simulator(const ScanConfig &config);
    RAYLIDAR_EXPORT Simulator(const vulkan::VulkanContext &context, const ScanConfig &config);

    RAYLIDAR_EXPORT ~Simulator();

    Simulator(const Simulator &) = delete;
    Simulator &operator=(const Simulator &) = delete;

    RAYLIDAR_EXPORT Simulator(Simulator &&) noexcept;
    RAYLIDAR_EXPORT Simulator &operator=(Simulator &&) noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanScene LoadScene(const SceneDescription &description);

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanResult Scan(const ScanScene &scene, SceneMode mode, const Pose &worldFromSensor);

    [[nodiscard]]
    RAYLIDAR_EXPORT ScanResult TraceRays(const ScanScene &scene, SceneMode mode, std::span<const LocalRay> rays);

    [[nodiscard]]
    RAYLIDAR_EXPORT GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene,
                                           SceneMode mode, const Pose &worldFromSensor);

    [[nodiscard]]
    RAYLIDAR_EXPORT std::uint32_t RayCount() const noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT bool UsesGpuRayGeneration() const noexcept;

    [[nodiscard]]
    RAYLIDAR_EXPORT std::string_view DeviceName() const noexcept;

    RAYLIDAR_EXPORT void WriteFrame(const std::filesystem::path &path, const ScanScene &scene, const ScanResult &sweep,
                                    std::uint32_t frameIndex = 0) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
} // namespace raylidar
