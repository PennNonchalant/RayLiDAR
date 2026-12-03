#pragma once

#include "LidarSimulator.h"
#include "vulkan/Buffer.h"
#include "vulkan/CommandContext.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace raylidar::simulation
{
struct ScanTimings
{
    double Upload = 0.0;
    double RayGen = 0.0;
    double Trace = 0.0;
    double CopyHits = 0.0;
    double SubmitWait = 0.0;
    double Readback = 0.0;
    double Routing = 0.0;
    double Total = 0.0;

    ScanTimings &operator+=(const ScanTimings &other);
};

struct ScanResult
{
    std::vector<rt::Hit> Hits;
    std::vector<std::array<float, 3>> Points;
    ScanTimings Timings;
};

class LidarScanReadback
{
  public:
    LidarScanReadback(const vulkan::VulkanContext &context, LidarSimulator &simulator);

    void EnableGpuRayGeneration(const std::filesystem::path &rayGenShaderPath, const LidarSensor &sensor);

    [[nodiscard]]
    ScanResult Scan(const rt::MeshScene &scene, std::span<const rt::Ray> rays);

    [[nodiscard]]
    ScanResult Scan(const rt::GaussianScene &scene, std::span<const rt::Ray> rays, float alphaThreshold);

    [[nodiscard]]
    ScanResult Scan(const rt::MeshScene &scene, const LidarSensor &sensor, const Transform &localFromSensor);

    [[nodiscard]]
    ScanResult Scan(const rt::GaussianScene &scene, const SensorRays &rays, float alphaThreshold, std::size_t first,
                    std::size_t count);

  private:
    template <typename RecordScan> ScanResult ScanRays(const RecordScan &recordScan);

    template <typename RecordScan>
    ScanResult ScanUploadedRays(std::span<const rt::Ray> rays, const RecordScan &recordScan);

    template <typename RecordScan>
    ScanResult ScanGeneratedRays(const SensorRays &rays, std::size_t first, std::size_t count,
                                 const RecordScan &recordScan);

    [[nodiscard]]
    ScanResult ReadScanResult(std::uint32_t rayCount) const;

    LidarSimulator &m_simulator;
    double m_timestampPeriod = 0.0;
    vulkan::Buffer m_rayBuffer;
    vulkan::Buffer m_readbackBuffer;
    vk::raii::QueryPool m_timestampPool;
    vulkan::CommandContext m_commands;
};
} // namespace raylidar::simulation
