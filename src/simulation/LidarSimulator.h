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

namespace raylidar::rt
{
class MeshScene;
class GaussianScene;
} // namespace raylidar::rt

namespace raylidar::simulation
{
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
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const rt::MeshScene &scene,
                           const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps);

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const rt::MeshScene &scene,
                           const LidarSensor &sensor, const Transform &localFromSensor, vk::QueryPool timestamps = {});

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const rt::GaussianScene &scene,
                           const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold,
                           std::size_t raysPerDispatch, vk::QueryPool timestamps);

    [[nodiscard]]
    GpuScanView RecordScan(const vk::raii::CommandBuffer &commands, const rt::GaussianScene &scene,
                           const SensorRays &rays, float alphaThreshold, std::size_t raysPerDispatch = 0,
                           vk::QueryPool timestamps = {});

  private:
    template <typename SceneType, typename Parameters, typename RecordRays>
    GpuScanView RecordTrace(const vk::raii::CommandBuffer &commands, rt::RayQueryTracer &tracer, const SceneType &scene,
                            const vulkan::Buffer &rays, const Parameters &parameters, vk::QueryPool timestamps,
                            const RecordRays &recordRays, std::size_t raysPerDispatch = 0);

    template <typename SceneType, typename Parameters>
    GpuScanView RecordGeneratedScan(const vk::raii::CommandBuffer &commands, rt::RayQueryTracer &tracer,
                                    const SceneType &scene, const SensorRays &rays, const Parameters &parameters,
                                    vk::QueryPool timestamps, std::size_t raysPerDispatch = 0);

    const vulkan::VulkanContext &m_context;
    std::uint32_t m_maxRayCount = 0;

    std::optional<rt::RayQueryTracer> m_meshTracer;
    std::optional<rt::RayQueryTracer> m_gaussianTracer;
    vulkan::Buffer m_hitBuffer;

    std::optional<vulkan::Buffer> m_deviceRayBuffer;
    std::optional<GpuRayGenerator> m_rayGenerator;
};
} // namespace raylidar::simulation
