#pragma once

#include "GpuRayGenerator.h"
#include "LidarSensor.h"
#include "rt/RayQueryTracer.h"
#include "vulkan/Buffer.h"

#include <vulkan/vulkan_raii.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace raylidar::simulation
{
class ScanScene;

enum class ScanMode : std::uint8_t
{
    Mesh,
    Gaussian,
    Hybrid
};

enum class ScanTimestamp : std::uint32_t
{
    RayGenBegin,
    RayGenEnd,
    MeshTraceEnd,
    GaussianTraceEnd,
    HitCopyEnd,
    Count
};

struct LidarScanDescription
{
    std::filesystem::path MeshShader{};
    std::filesystem::path GaussianShader{};
    std::filesystem::path RayGenShader{};
    rt::GaussianTraceOptions GaussianOptions{};
    std::uint32_t MaxRayCount = 0;
    std::size_t GaussianRaysPerDispatch = 0;
    float AlphaThreshold = 0.0f;
};

struct GpuScanView
{
    vk::Buffer Rays{};
    vk::Buffer Hits{};
    std::uint32_t RayCount = 0;
};

class LidarSimulator
{
  public:
    LidarSimulator(const vulkan::VulkanContext &context, const LidarSensor &sensor,
                   const LidarScanDescription &description);

    LidarSimulator(const LidarSimulator &) = delete;
    LidarSimulator &operator=(const LidarSimulator &) = delete;

    LidarSimulator(LidarSimulator &&) = delete;
    LidarSimulator &operator=(LidarSimulator &&) = delete;

    ~LidarSimulator() = default;

    [[nodiscard]]
    std::uint32_t RayCapacity() const noexcept
    {
        return m_maxRayCount;
    }

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                           const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps = {});

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                           const Transform &localFromSensor, vk::QueryPool timestamps = {});

  private:
    friend class LidarScanReadback;

    void ResizeHitBuffer(const vulkan::VulkanContext &context, std::uint32_t rayCount);

    GpuScanView RecordTrace(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                            const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps);

    const LidarSensor &m_sensor;
    std::uint32_t m_maxRayCount = 0;
    std::size_t m_gaussianRaysPerDispatch = 0;
    float m_alphaThreshold = 0.0f;

    std::optional<rt::RayQueryTracer> m_meshTracer;
    std::optional<rt::RayQueryTracer> m_gaussianTracer;
    vulkan::Buffer m_hitBuffer;

    std::optional<vulkan::Buffer> m_deviceRayBuffer;
    std::optional<GpuRayGenerator> m_rayGenerator;
};
} // namespace raylidar::simulation
