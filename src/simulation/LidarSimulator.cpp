#include "LidarSimulator.h"

#include "rt/GaussianScene.h"
#include "vulkan/Synchronization.h"

namespace raylidar::simulation
{
namespace
{
rt::GaussianTraceParameters GaussianParameters(const rt::GaussianScene &scene, std::uint32_t rayCount,
                                               float alphaThreshold)
{
    return {.RayCount = rayCount,
            .GaussianIndexStride = scene.GaussianIndexStride(),
            .SigmaCutoff = scene.SigmaCutoff(),
            .AlphaThreshold = alphaThreshold};
}

void WriteTimestamp(const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps, std::uint32_t index)
{
    if (timestamps)
    {
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eComputeShader, timestamps, index);
    }
}
} // namespace

LidarSimulator::LidarSimulator(const vulkan::VulkanContext &context, const std::filesystem::path &traceShaderPath,
                               std::uint32_t maxRayCount, rt::RayQueryMode mode,
                               rt::GaussianTraceOptions gaussianOptions)
    : m_context(context), m_maxRayCount(maxRayCount), m_shader(context, traceShaderPath),
      m_tracer(context, m_shader, mode, gaussianOptions),
      m_hitBuffer(context, {maxRayCount * sizeof(rt::Hit),
                            vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc})
{
}

void LidarSimulator::EnableGpuRayGeneration(const std::filesystem::path &rayGenShaderPath, const LidarSensor &sensor,
                                            const vulkan::Buffer *rayIndices)
{
    m_deviceRayBuffer.emplace(
        m_context, vulkan::BufferDescription{m_maxRayCount * sizeof(rt::Ray), vk::BufferUsageFlagBits::eStorageBuffer});
    m_rayGenerator.emplace(m_context, rayGenShaderPath, sensor);
    m_rayGenerator->SetBuffers(*m_deviceRayBuffer, rayIndices ? *rayIndices : *m_deviceRayBuffer);
}

template <typename SceneType, typename Parameters, typename RecordRays>
GpuScanView LidarSimulator::RecordTrace(const vk::raii::CommandBuffer &commands, const SceneType &scene,
                                        const vulkan::Buffer &rays, const Parameters &parameters,
                                        vk::QueryPool timestamps, const RecordRays &recordRays)
{
    m_tracer.SetResources(scene, rays, m_hitBuffer);
    WriteTimestamp(commands, timestamps, 0);
    recordRays();
    WriteTimestamp(commands, timestamps, 1);
    m_tracer.RecordTrace(commands, parameters);
    WriteTimestamp(commands, timestamps, 2);
    return {rays.Handle(), m_hitBuffer.Handle(), parameters.RayCount};
}

template <typename SceneType, typename Parameters>
GpuScanView LidarSimulator::RecordGeneratedScan(const vk::raii::CommandBuffer &commands, const SceneType &scene,
                                                const SensorRays &rays, const Parameters &parameters,
                                                std::uint32_t first, vk::QueryPool timestamps)
{
    return RecordTrace(commands, scene, *m_deviceRayBuffer, parameters, timestamps, [&] {
        m_rayGenerator->Record(commands, rays.Sensor.Description(), rays.SensorToWorld, first, parameters.RayCount,
                               !rays.Indices.empty());
        vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderWrite, vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderRead);
    });
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::MeshScene &scene,
                                       const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps)
{
    return RecordTrace(commands, scene, rays, rt::MeshTraceParameters{rayCount}, timestamps, [] {});
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::MeshScene &scene,
                                       const LidarSensor &sensor, const Transform &localFromSensor,
                                       vk::QueryPool timestamps)
{
    return RecordGeneratedScan(commands, scene, {sensor, localFromSensor}, rt::MeshTraceParameters{sensor.RayCount()},
                               0, timestamps);
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::GaussianScene &scene,
                                       const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold,
                                       vk::QueryPool timestamps)
{
    return RecordTrace(commands, scene, rays, GaussianParameters(scene, rayCount, alphaThreshold), timestamps, [] {});
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::GaussianScene &scene,
                                       const SensorRays &rays, float alphaThreshold, std::uint32_t first,
                                       std::uint32_t count, vk::QueryPool timestamps)
{
    return RecordGeneratedScan(commands, scene, rays, GaussianParameters(scene, count, alphaThreshold), first,
                               timestamps);
}
} // namespace raylidar::simulation
