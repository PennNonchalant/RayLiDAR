#pragma once

#include "LidarSimulator.h"
#include "vulkan/Buffer.h"
#include "vulkan/CommandContext.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace raylidar::simulation
{
struct ScanTimings
{
    double Upload = 0.0;
    double RayGen = 0.0;
    double Trace = 0.0;
    double MeshTrace = 0.0;
    double GaussianTrace = 0.0;
    double CopyHits = 0.0;
    double SubmitWait = 0.0;
    double Readback = 0.0;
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
    LidarScanReadback(const vulkan::VulkanContext &context, LidarSimulator &simulator, const LidarSensor &sensor);

    [[nodiscard]]
    ScanResult Scan(const ScanScene &scene, ScanMode mode, std::span<const rt::Ray> rays);

    [[nodiscard]]
    ScanResult Scan(const ScanScene &scene, ScanMode mode, const Transform &localFromSensor);

  private:
    template <typename RecordScan> ScanResult ScanRays(ScanMode mode, const RecordScan &recordScan);

    [[nodiscard]]
    ScanResult ReadScanResult(std::uint32_t rayCount, ScanMode mode) const;

    LidarSimulator &m_simulator;
    const LidarSensor &m_sensor;
    double m_timestampPeriod = 0.0;
    vulkan::Buffer m_rayBuffer;
    vulkan::Buffer m_readbackBuffer;
    vk::raii::QueryPool m_timestampPool;
    vulkan::CommandContext m_commands;
};
} // namespace raylidar::simulation
