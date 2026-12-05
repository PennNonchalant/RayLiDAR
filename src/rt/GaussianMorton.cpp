#include "GaussianMorton.h"

#include "vulkan/Shader.h"
#include "vulkan/Synchronization.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <vk_radix_sort.h>

#include <algorithm>

namespace raylidar::rt
{
namespace
{
constexpr std::uint32_t kWorkgroupSize = 128;
constexpr std::uint32_t kGaussiansPerGroup = 4 * kWorkgroupSize;
constexpr vk::DeviceSize kBoundsBytes = 8 * sizeof(float);

struct MortonParameters
{
    std::uint32_t GaussianCount;
    std::uint32_t GroupCount;
    std::uint32_t GroupsX;
    std::uint32_t FinalPass;
};

vulkan::ComputePipeline MakeMortonPipeline(const vulkan::VulkanContext &context,
                                           const std::filesystem::path &shaderPath, std::uint32_t bindingCount)
{
    vulkan::ComputePipelineDescription description;
    description.PushConstantSize = sizeof(MortonParameters);
    description.DescriptorSets.resize(1);
    for (std::uint32_t binding = 0; binding < bindingCount; ++binding)
    {
        description.DescriptorSets[0].Bindings.emplace_back(binding, vk::DescriptorType::eStorageBuffer, 1,
                                                            vk::ShaderStageFlagBits::eCompute);
    }
    return {context, vulkan::Shader(context, shaderPath), description};
}

vulkan::BufferDescription SortStorageDescription(VrdxSorter sorter, std::uint32_t gaussianCount)
{
    VrdxSorterStorageRequirements storage{};
    vrdxGetSorterStorageRequirements(sorter, gaussianCount, VRDX_SORT_MODE_KEY_VALUE, &storage);
    return {storage.size, static_cast<vk::BufferUsageFlags>(storage.usage)};
}
} // namespace

void GaussianMorton::SorterDeleter::operator()(VrdxSorter_T *sorter) const noexcept
{
    vrdxDestroySorter(sorter);
}

GaussianMorton::UniqueSorter GaussianMorton::CreateSorter(const vulkan::VulkanContext &context)
{
    const VrdxSorterCreateInfo description{*context.PhysicalDevice(), *context.Device(), VK_NULL_HANDLE};
    VrdxSorter sorter = VK_NULL_HANDLE;
    const auto result = static_cast<vk::Result>(vrdxCreateSorter(&description, &sorter));
    if (result != vk::Result::eSuccess)
    {
        throw vk::SystemError(vk::make_error_code(result), "vrdxCreateSorter");
    }
    return UniqueSorter(sorter);
}

GaussianMorton::GaussianMorton(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory,
                               const vulkan::Buffer &gaussians, const vulkan::Buffer &gaussianIndices,
                               std::uint32_t gaussianCount)
    : m_gaussianCount(gaussianCount), m_boundsGroupCount((gaussianCount - 1) / kGaussiansPerGroup + 1),
      m_maxGroupsX(context.PhysicalDeviceProperties().limits.maxComputeWorkGroupCount[0]),
      m_sorter(CreateSorter(context)), m_sortStorage(context, SortStorageDescription(m_sorter.get(), gaussianCount)),
      m_bounds(context, {(m_boundsGroupCount + 1) * kBoundsBytes, vk::BufferUsageFlagBits::eStorageBuffer}),
      m_keys(context, {gaussianCount * sizeof(std::uint32_t), vk::BufferUsageFlagBits::eStorageBuffer}),
      m_boundsPipeline(MakeMortonPipeline(context, shaderDirectory / "GaussianMortonBounds.spv", 2)),
      m_keyPipeline(MakeMortonPipeline(context, shaderDirectory / "GaussianMortonKeys.spv", 4)),
      m_boundsBindings(context, m_boundsPipeline), m_keyBindings(context, m_keyPipeline)
{
    m_boundsBindings.WriteBuffer(0, 0, gaussians);
    m_boundsBindings.WriteBuffer(0, 1, m_bounds);
    m_keyBindings.WriteBuffer(0, 0, gaussians);
    m_keyBindings.WriteBuffer(0, 1, m_bounds);
    m_keyBindings.WriteBuffer(0, 2, m_keys);
    m_keyBindings.WriteBuffer(0, 3, gaussianIndices);
}

void GaussianMorton::Record(const vk::raii::CommandBuffer &commandBuffer, const vulkan::Buffer &gaussianIndices) const
{
    constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
    constexpr auto read = vk::AccessFlagBits2::eShaderStorageRead;
    constexpr auto write = vk::AccessFlagBits2::eShaderStorageWrite;
    const auto boundsGroupsX = std::min(m_boundsGroupCount, m_maxGroupsX);
    MortonParameters parameters{m_gaussianCount, m_boundsGroupCount, boundsGroupsX, 0};

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, m_boundsPipeline.Handle());
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, m_boundsPipeline.Layout(), 0,
                                     m_boundsBindings.Handles(), {});
    commandBuffer.pushConstants<MortonParameters>(m_boundsPipeline.Layout(), vk::ShaderStageFlagBits::eCompute, 0,
                                                  parameters);
    commandBuffer.dispatch(boundsGroupsX, (m_boundsGroupCount - 1) / boundsGroupsX + 1, 1);
    vulkan::RecordMemoryBarrier(commandBuffer, compute, write, compute, read | write);

    parameters.FinalPass = 1;
    commandBuffer.pushConstants<MortonParameters>(m_boundsPipeline.Layout(), vk::ShaderStageFlagBits::eCompute, 0,
                                                  parameters);
    commandBuffer.dispatch(1, 1, 1);
    vulkan::RecordMemoryBarrier(commandBuffer, compute, write, compute, read);

    const auto keyGroups = (m_gaussianCount - 1) / kWorkgroupSize + 1;
    parameters.GroupsX = std::min(keyGroups, m_maxGroupsX);
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, m_keyPipeline.Handle());
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, m_keyPipeline.Layout(), 0,
                                     m_keyBindings.Handles(), {});
    commandBuffer.pushConstants<MortonParameters>(m_keyPipeline.Layout(), vk::ShaderStageFlagBits::eCompute, 0,
                                                  parameters);
    commandBuffer.dispatch(parameters.GroupsX, (keyGroups - 1) / parameters.GroupsX + 1, 1);
    vulkan::RecordMemoryBarrier(commandBuffer, compute, write, compute, read | write);

    VrdxSortInfo description{};
    description.elementCount = m_gaussianCount;
    description.keysBuffer = m_keys.Handle();
    description.valuesBuffer = gaussianIndices.Handle();
    description.storageBuffer = m_sortStorage.Handle();
    vrdxCmdSort(*commandBuffer, m_sorter.get(), &description);
    vulkan::RecordMemoryBarrier(commandBuffer, compute, write, compute, read);
}
} // namespace raylidar::rt
