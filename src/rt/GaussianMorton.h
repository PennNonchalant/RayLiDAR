#pragma once

#include "vulkan/Buffer.h"
#include "vulkan/DescriptorBindings.h"

#include <cstdint>
#include <filesystem>
#include <memory>

struct VrdxSorter_T;

namespace raylidar::rt
{
class GaussianMorton
{
  public:
    GaussianMorton(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory,
                   const vulkan::Buffer &gaussians, const vulkan::Buffer &gaussianIndices, std::uint32_t gaussianCount);

    void Record(const vk::raii::CommandBuffer &commandBuffer, const vulkan::Buffer &gaussianIndices) const;

  private:
    struct SorterDeleter
    {
        void operator()(VrdxSorter_T *sorter) const noexcept;
    };
    using UniqueSorter = std::unique_ptr<VrdxSorter_T, SorterDeleter>;

    static UniqueSorter CreateSorter(const vulkan::VulkanContext &context);

    std::uint32_t m_gaussianCount;
    std::uint32_t m_boundsGroupCount;
    std::uint32_t m_maxGroupsX;
    UniqueSorter m_sorter;
    vulkan::Buffer m_sortStorage;
    vulkan::Buffer m_bounds;
    vulkan::Buffer m_keys;
    vulkan::ComputePipeline m_boundsPipeline;
    vulkan::ComputePipeline m_keyPipeline;
    vulkan::DescriptorBindings m_boundsBindings;
    vulkan::DescriptorBindings m_keyBindings;
};
} // namespace raylidar::rt
