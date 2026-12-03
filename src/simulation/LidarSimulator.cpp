#include "LidarSimulator.h"

#include "rt/GaussianScene.h"
#include "vulkan/Shader.h"
#include "vulkan/Synchronization.h"

#include <type_traits>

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

LidarSimulator::LidarSimulator(const vulkan::VulkanContext &context, const LidarTraceShaders &shaders,
                               std::uint32_t maxRayCount, rt::GaussianTraceOptions gaussianOptions)
    : m_context(context), m_maxRayCount(maxRayCount),
      m_hitBuffer(context, {maxRayCount * sizeof(rt::Hit),
                            vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc})
{
    if (!shaders.Mesh.empty())
    {
        m_meshTracer.emplace(context, vulkan::Shader(context, shaders.Mesh));
    }
    if (!shaders.Gaussian.empty())
    {
        m_gaussianTracer.emplace(context, vulkan::Shader(context, shaders.Gaussian), rt::RayQueryMode::Gaussian,
                                 gaussianOptions);
    }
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
GpuScanView LidarSimulator::RecordTrace(const vk::raii::CommandBuffer &commands, rt::RayQueryTracer &tracer,
                                        const SceneType &scene, const vulkan::Buffer &rays,
                                        const Parameters &parameters, vk::QueryPool timestamps,
                                        const RecordRays &recordRays, std::size_t raysPerDispatch)
{
    tracer.SetResources(scene, rays, m_hitBuffer);
    WriteTimestamp(commands, timestamps, 0);
    recordRays();
    WriteTimestamp(commands, timestamps, 1);
    if constexpr (std::is_same_v<Parameters, rt::GaussianTraceParameters>)
    {
        tracer.RecordTrace(commands, parameters, raysPerDispatch);
    }
    else
    {
        tracer.RecordTrace(commands, parameters);
    }
    WriteTimestamp(commands, timestamps, 2);
    return {rays.Handle(), m_hitBuffer.Handle(), parameters.RayCount};
}

template <typename SceneType, typename Parameters>
GpuScanView LidarSimulator::RecordGeneratedScan(const vk::raii::CommandBuffer &commands, rt::RayQueryTracer &tracer,
                                                const SceneType &scene, const SensorRays &rays,
                                                const Parameters &parameters, vk::QueryPool timestamps,
                                                std::size_t raysPerDispatch)
{
    return RecordTrace(
        commands, tracer, scene, *m_deviceRayBuffer, parameters, timestamps,
        [&] {
            m_rayGenerator->Record(commands, rays.Sensor.Description(), rays.SensorToWorld, 0, parameters.RayCount,
                                   !rays.Indices.empty());
            vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader,
                                        vk::AccessFlagBits2::eShaderWrite, vk::PipelineStageFlagBits2::eComputeShader,
                                        vk::AccessFlagBits2::eShaderRead);
        },
        raysPerDispatch);
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::MeshScene &scene,
                                       const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps)
{
    return RecordTrace(commands, *m_meshTracer, scene, rays, rt::MeshTraceParameters{rayCount}, timestamps, [] {});
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::MeshScene &scene,
                                       const LidarSensor &sensor, const Transform &localFromSensor,
                                       vk::QueryPool timestamps)
{
    return RecordGeneratedScan(commands, *m_meshTracer, scene, {sensor, localFromSensor},
                               rt::MeshTraceParameters{sensor.RayCount()}, timestamps);
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::GaussianScene &scene,
                                       const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold,
                                       std::size_t raysPerDispatch, vk::QueryPool timestamps)
{
    return RecordTrace(
        commands, *m_gaussianTracer, scene, rays, GaussianParameters(scene, rayCount, alphaThreshold), timestamps,
        [] {}, raysPerDispatch);
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const rt::GaussianScene &scene,
                                       const SensorRays &rays, float alphaThreshold, std::size_t raysPerDispatch,
                                       vk::QueryPool timestamps)
{
    const auto rayCount = static_cast<std::uint32_t>(rays.Count());
    return RecordGeneratedScan(commands, *m_gaussianTracer, scene, rays,
                               GaussianParameters(scene, rayCount, alphaThreshold), timestamps, raysPerDispatch);
}
} // namespace raylidar::simulation
