#include "LidarSimulator.h"

#include "ScanScene.h"
#include "vulkan/Shader.h"
#include "vulkan/Synchronization.h"

namespace raylidar::simulation
{
namespace
{
void WriteTimestamp(const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps, ScanTimestamp index)
{
    if (timestamps)
    {
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eComputeShader, timestamps,
                                 static_cast<std::uint32_t>(index));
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

GpuScanView LidarSimulator::RecordTrace(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                                        const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold,
                                        std::size_t raysPerDispatch, vk::QueryPool timestamps)
{
    WriteTimestamp(commands, timestamps, ScanTimestamp::RayGenEnd);
    if (mode != ScanMode::Gaussian)
    {
        m_meshTracer->SetResources(*scene.Mesh(), rays, m_hitBuffer);
        m_meshTracer->RecordTrace(commands, rt::MeshTraceParameters{rayCount});
    }
    WriteTimestamp(commands, timestamps, ScanTimestamp::MeshTraceEnd);

    if (mode == ScanMode::Hybrid)
    {
        vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderStorageWrite,
                                    vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
    }
    if (mode != ScanMode::Mesh)
    {
        const auto &gaussians = *scene.Gaussians();
        m_gaussianTracer->SetResources(gaussians, rays, m_hitBuffer);
        const rt::GaussianTraceParameters parameters{.RayCount = rayCount,
                                                     .GaussianIndexStride = gaussians.GaussianIndexStride(),
                                                     .SigmaCutoff = gaussians.SigmaCutoff(),
                                                     .AlphaThreshold = alphaThreshold,
                                                     .MeshMissesOnly = mode == ScanMode::Hybrid};
        m_gaussianTracer->RecordTrace(commands, parameters, raysPerDispatch);
    }
    WriteTimestamp(commands, timestamps, ScanTimestamp::GaussianTraceEnd);
    return {rays.Handle(), m_hitBuffer.Handle(), rayCount};
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                                       const vulkan::Buffer &rays, std::uint32_t rayCount, float alphaThreshold,
                                       std::size_t raysPerDispatch, vk::QueryPool timestamps)
{
    WriteTimestamp(commands, timestamps, ScanTimestamp::RayGenBegin);
    return RecordTrace(commands, scene, mode, rays, rayCount, alphaThreshold, raysPerDispatch, timestamps);
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, ScanMode mode,
                                       const SensorRays &rays, float alphaThreshold, std::size_t raysPerDispatch,
                                       vk::QueryPool timestamps)
{
    const auto rayCount = static_cast<std::uint32_t>(rays.Count());
    WriteTimestamp(commands, timestamps, ScanTimestamp::RayGenBegin);
    m_rayGenerator->Record(commands, rays.Sensor.Description(), rays.SensorToWorld, 0, rayCount, !rays.Indices.empty());
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader,
                                vk::AccessFlagBits2::eShaderStorageWrite, vk::PipelineStageFlagBits2::eComputeShader,
                                vk::AccessFlagBits2::eShaderStorageRead);
    return RecordTrace(commands, scene, mode, *m_deviceRayBuffer, rayCount, alphaThreshold, raysPerDispatch,
                       timestamps);
}
} // namespace raylidar::simulation
