#pragma once

#include <raylidar/ScanTypes.h>

#include "LidarSimulator.h"
#include "vulkan/Buffer.h"
#include "vulkan/CommandContext.h"

#include <cstdint>
#include <span>

namespace raylidar::simulation
{
class LidarScanReadback
{
  public:
    LidarScanReadback(const vulkan::VulkanContext &context, LidarSimulator &simulator, const LidarSensor &sensor);

    [[nodiscard]]
    ScanResult Scan(const ScanScene &scene, SceneMode mode, std::span<const rt::Ray> rays);

    [[nodiscard]]
    ScanResult Scan(const ScanScene &scene, SceneMode mode, const Transform &localFromSensor);

  private:
    template <typename RecordScan> ScanResult ScanRays(SceneMode mode, const RecordScan &recordScan);

    [[nodiscard]]
    ScanResult ReadScanResult(std::uint32_t rayCount, SceneMode mode) const;

    const vulkan::VulkanContext &m_context;
    LidarSimulator &m_simulator;
    const LidarSensor &m_sensor;
    double m_timestampPeriod = 0.0;
    vulkan::Buffer m_rayBuffer;
    vulkan::Buffer m_readbackBuffer;
    vk::raii::QueryPool m_timestampPool;
    vulkan::CommandContext m_commands;
};
} // namespace raylidar::simulation
