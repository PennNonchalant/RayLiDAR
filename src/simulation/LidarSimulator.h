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
#include <span>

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

struct LidarTraceShaders
{
    std::filesystem::path Mesh{};
    std::filesystem::path Gaussian{};
};

struct GpuScanView
{
    vk::Buffer Rays{};
    vk::Buffer Hits{};
    std::uint32_t RayCount = 0;
};

struct SensorRays
{
    const LidarSensor &Sensor;
    const Transform &SensorToWorld;
    std::span<const std::uint32_t> Indices{};

    [[nodiscard]]
    std::size_t Count() const
    {
        return Indices.empty() ? Sensor.RayCount() : Indices.size();
    }
};

class LidarSimulator
{
  public:
    LidarSimulator(const vulkan::VulkanContext &context, const LidarTraceShaders &shaders, std::uint32_t maxRayCount,
                   rt::GaussianTraceOptions gaussianOptions = {});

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

    void EnableGpuRayGeneration(const std::filesystem::path &rayGenShaderPath, const LidarSensor &sensor,
                                const vulkan::Buffer *rayIndices = nullptr);

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                           const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold = 0.0f,
                           std::size_t raysPerDispatch = 0, vk::QueryPool timestamps = {});

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                           const SensorRays &rays, float alphaThreshold = 0.0f, std::size_t raysPerDispatch = 0,
                           vk::QueryPool timestamps = {});

  private:
    GpuScanView RecordTrace(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                            const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold,
                            std::size_t raysPerDispatch, vk::QueryPool timestamps);

    const vulkan::VulkanContext &m_context;
    std::uint32_t m_maxRayCount = 0;

    std::optional<rt::RayQueryTracer> m_meshTracer;
    std::optional<rt::RayQueryTracer> m_gaussianTracer;
    vulkan::Buffer m_hitBuffer;

    std::optional<vulkan::Buffer> m_deviceRayBuffer;
    std::optional<GpuRayGenerator> m_rayGenerator;
};
} // namespace raylidar::simulation
