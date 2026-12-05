#include "RayQueryTracer.h"

#include "AccelerationStructure.h"
#include "GaussianScene.h"
#include "MeshScene.h"
#include "TraceTypes.h"
#include "vulkan/Buffer.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <algorithm>
#include <array>

namespace raylidar::rt
{
namespace
{
constexpr std::uint32_t kWorkgroupSize = 64;
constexpr std::uint32_t kGaussianHitBatchSizeConstantId = 0;
constexpr std::uint32_t kCandidateAlphaBoundConstantId = 1;
constexpr std::uint32_t kPrefixAlphaBoundConstantId = 2;
constexpr std::uint32_t kTMaxBoundConstantId = 3;

vulkan::ComputePipeline MakePipeline(const vulkan::VulkanContext &context, const vulkan::Shader &shader,
                                     RayQueryMode mode, GaussianTraceOptions gaussianOptions)
{
    vulkan::ComputePipelineDescription description;
    description.DescriptorSets.resize(1);
    description.DescriptorSets[0].Bindings = {
        {0, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eCompute},
        {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
    };

    if (mode == RayQueryMode::Mesh)
    {
        description.PushConstantSize = sizeof(MeshTraceParameters);
        return {context, shader, description};
    }

    description.PushConstantSize = sizeof(GaussianTraceParameters);
    description.DescriptorSets[0].Bindings.emplace_back(3, vk::DescriptorType::eStorageBuffer, 1,
                                                        vk::ShaderStageFlagBits::eCompute);
    description.DescriptorSets[0].Bindings.emplace_back(4, vk::DescriptorType::eStorageBuffer, 1,
                                                        vk::ShaderStageFlagBits::eCompute);

    constexpr std::uint32_t wordSize = sizeof(std::uint32_t);
    const std::array entries{
        vk::SpecializationMapEntry{kGaussianHitBatchSizeConstantId, 0, wordSize},
        vk::SpecializationMapEntry{kCandidateAlphaBoundConstantId, wordSize, sizeof(vk::Bool32)},
        vk::SpecializationMapEntry{kPrefixAlphaBoundConstantId, 2 * wordSize, sizeof(vk::Bool32)},
        vk::SpecializationMapEntry{kTMaxBoundConstantId, 3 * wordSize, sizeof(vk::Bool32)},
    };
    const std::array<std::uint32_t, 4> values{
        gaussianOptions.HitBatchSize,
        gaussianOptions.CandidateAlphaBound ? VK_TRUE : VK_FALSE,
        gaussianOptions.PrefixAlphaBound ? VK_TRUE : VK_FALSE,
        gaussianOptions.TMaxBound ? VK_TRUE : VK_FALSE,
    };
    const vk::SpecializationInfo specialization(static_cast<std::uint32_t>(entries.size()), entries.data(),
                                                sizeof(values), values.data());
    description.SpecializationInfo = &specialization;
    return {context, shader, description};
}
} // namespace

RayQueryTracer::RayQueryTracer(const vulkan::VulkanContext &context, const vulkan::Shader &shader, RayQueryMode mode,
                               GaussianTraceOptions gaussianOptions)
    : m_context(context), m_pipeline(MakePipeline(context, shader, mode, gaussianOptions)),
      m_bindings(context, m_pipeline)
{
}

void RayQueryTracer::SetResources(const MeshScene &scene, const vulkan::Buffer &rays, const vulkan::Buffer &hits)
{
    WriteTraceBindings(scene.Tlas(), rays, hits);
}

void RayQueryTracer::SetResources(const GaussianScene &scene, const vulkan::Buffer &rays, const vulkan::Buffer &hits)
{
    WriteTraceBindings(scene.Tlas(), rays, hits);
    m_bindings.WriteBuffer(0, 3, scene.GaussianBuffer());
    const auto &indices = scene.GaussianIndexBuffer();
    m_bindings.WriteBuffer(0, 4, indices ? *indices : scene.GaussianBuffer());
}

void RayQueryTracer::RecordTrace(const vk::raii::CommandBuffer &commandBuffer, const MeshTraceParameters &parameters)
{
    if (parameters.RayCount == 0)
    {
        return;
    }
    Bind(commandBuffer);
    RecordDispatch(commandBuffer, parameters.RayCount, std::as_bytes(std::span(&parameters, 1)));
}

void RayQueryTracer::RecordTrace(const vk::raii::CommandBuffer &commandBuffer,
                                 const GaussianTraceParameters &parameters, std::size_t raysPerDispatch)
{
    if (parameters.RayCount == 0)
    {
        return;
    }
    const auto maxRays =
        static_cast<std::uint64_t>(m_context.PhysicalDeviceProperties().limits.maxComputeWorkGroupCount[0]) *
        kWorkgroupSize;
    const auto windowSize = raysPerDispatch == 0 ? maxRays : std::min<std::uint64_t>(maxRays, raysPerDispatch);
    Bind(commandBuffer);
    auto window = parameters;
    for (std::uint32_t first = 0; first < parameters.RayCount; first += window.RayCount)
    {
        window.FirstRay = first;
        window.RayCount = static_cast<std::uint32_t>(std::min<std::uint64_t>(parameters.RayCount - first, windowSize));
        RecordDispatch(commandBuffer, window.RayCount, std::as_bytes(std::span(&window, 1)));
    }
}

void RayQueryTracer::WriteTraceBindings(const AccelerationStructure &tlas, const vulkan::Buffer &rays,
                                        const vulkan::Buffer &hits)
{
    m_bindings.WriteAccelerationStructure(0, 0, tlas.Handle());
    m_bindings.WriteBuffer(0, 1, rays);
    m_bindings.WriteBuffer(0, 2, hits);
}

void RayQueryTracer::Bind(const vk::raii::CommandBuffer &commandBuffer) const
{
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline.Handle());
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, m_pipeline.Layout(), 0, m_bindings.Handles(), {});
}

void RayQueryTracer::RecordDispatch(const vk::raii::CommandBuffer &commandBuffer, std::uint32_t rayCount,
                                    std::span<const std::byte> constants)
{
    const std::uint32_t groupCount = 1 + (rayCount - 1) / kWorkgroupSize;
    commandBuffer.pushConstants(m_pipeline.Layout(), vk::ShaderStageFlagBits::eCompute, 0,
                                static_cast<std::uint32_t>(constants.size()), constants.data());
    commandBuffer.dispatch(groupCount, 1, 1);
}
} // namespace raylidar::rt
