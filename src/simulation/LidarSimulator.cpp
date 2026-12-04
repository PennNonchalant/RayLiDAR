#include "LidarSimulator.h"

#include "ScanScene.h"
#include "vulkan/Shader.h"
#include "vulkan/Synchronization.h"

namespace raylidar::simulation
{
namespace
{
constexpr auto kRayBufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eVertexBuffer;
constexpr auto kHitBufferUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc |
                                 vk::BufferUsageFlagBits::eVertexBuffer;

void WriteTimestamp(const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps, ScanTimestamp index)
{
    if (timestamps)
    {
        commands.writeTimestamp2(vk::PipelineStageFlagBits2::eComputeShader, timestamps,
                                 static_cast<std::uint32_t>(index));
    }
}
} // namespace

LidarSimulator::LidarSimulator(const vulkan::VulkanContext &context, const LidarSensor &sensor,
                               const LidarScanDescription &description)
    : m_sensor(sensor), m_maxRayCount(description.MaxRayCount),
      m_gaussianRaysPerDispatch(description.GaussianRaysPerDispatch), m_alphaThreshold(description.AlphaThreshold),
      m_hitBuffer(context, {m_maxRayCount * sizeof(rt::Hit), kHitBufferUsage})
{
    if (!description.MeshShader.empty())
    {
        m_meshTracer.emplace(context, vulkan::Shader(context, description.MeshShader));
    }
    if (!description.GaussianShader.empty())
    {
        m_gaussianTracer.emplace(context, vulkan::Shader(context, description.GaussianShader),
                                 rt::RayQueryMode::Gaussian, description.GaussianOptions);
    }
    if (!description.RayGenShader.empty())
    {
        m_deviceRayBuffer.emplace(context,
                                  vulkan::BufferDescription{sensor.RayCount() * sizeof(rt::Ray), kRayBufferUsage});
        m_rayGenerator.emplace(context, description.RayGenShader, sensor);
        m_rayGenerator->SetBuffer(*m_deviceRayBuffer);
    }
}

GpuScanView LidarSimulator::RecordTrace(const vk::raii::CommandBuffer &commands, const ScanScene &scene, SceneMode mode,
                                        const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps)
{
    WriteTimestamp(commands, timestamps, ScanTimestamp::RayGenEnd);
    if (mode != SceneMode::Gaussian)
    {
        m_meshTracer->SetResources(*scene.Mesh(), rays, m_hitBuffer);
        m_meshTracer->RecordTrace(commands, rt::MeshTraceParameters{rayCount});
    }
    WriteTimestamp(commands, timestamps, ScanTimestamp::MeshTraceEnd);

    if (mode == SceneMode::Hybrid)
    {
        vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderStorageWrite,
                                    vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
    }
    if (mode != SceneMode::Mesh)
    {
        const auto &gaussians = *scene.Gaussians();
        m_gaussianTracer->SetResources(gaussians, rays, m_hitBuffer);
        const rt::GaussianTraceParameters parameters{.RayCount = rayCount,
                                                     .GaussianIndexStride = gaussians.GaussianIndexStride(),
                                                     .SigmaCutoff = gaussians.SigmaCutoff(),
                                                     .AlphaThreshold = m_alphaThreshold,
                                                     .MeshMissesOnly = mode == SceneMode::Hybrid};
        m_gaussianTracer->RecordTrace(commands, parameters, m_gaussianRaysPerDispatch);
    }
    WriteTimestamp(commands, timestamps, ScanTimestamp::GaussianTraceEnd);
    return {rays.Handle(), m_hitBuffer.Handle(), rayCount};
}

void LidarSimulator::ResizeHitBuffer(const vulkan::VulkanContext &context, std::uint32_t rayCount)
{
    m_hitBuffer = vulkan::Buffer(context, {rayCount * sizeof(rt::Hit), kHitBufferUsage});
    m_maxRayCount = rayCount;
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, SceneMode mode,
                                       const vulkan::Buffer &rays, std::uint32_t rayCount, vk::QueryPool timestamps)
{
    WriteTimestamp(commands, timestamps, ScanTimestamp::RayGenBegin);
    return RecordTrace(commands, scene, mode, rays, rayCount, timestamps);
}

GpuScanView LidarSimulator::RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, SceneMode mode,
                                       const Transform &localFromSensor, vk::QueryPool timestamps)
{
    WriteTimestamp(commands, timestamps, ScanTimestamp::RayGenBegin);
    m_rayGenerator->Record(commands, localFromSensor);
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader,
                                vk::AccessFlagBits2::eShaderStorageWrite, vk::PipelineStageFlagBits2::eComputeShader,
                                vk::AccessFlagBits2::eShaderStorageRead);
    return RecordTrace(commands, scene, mode, *m_deviceRayBuffer, m_sensor.RayCount(), timestamps);
}
} // namespace raylidar::simulation
