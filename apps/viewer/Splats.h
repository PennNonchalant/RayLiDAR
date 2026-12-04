#pragma once
#include "vulkan/Buffer.h"
#include "vulkan/ComputePipeline.h"
#include "vulkan/DescriptorBindings.h"

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

struct VrdxSorter_T;

namespace raylidar
{
struct GaussianGeometryView;
} // namespace raylidar

namespace raylidar::viewer
{
class Splats
{
  public:
    Splats(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory,
           const GaussianGeometryView &geometry);

    [[nodiscard]]
    bool RecordSort(const vk::raii::CommandBuffer &commands, const glm::mat4 &viewProjection,
                    const glm::vec3 &cameraPosition) const;
    void RecordDraw(const vk::raii::CommandBuffer &commands) const;

  private:
    struct SorterDeleter
    {
        void operator()(VrdxSorter_T *sorter) const noexcept;
    };
    using UniqueSorter = std::unique_ptr<VrdxSorter_T, SorterDeleter>;

    std::uint32_t m_splatCount = 0;
    std::uint32_t m_groupCount = 0;
    UniqueSorter m_sorter;
    vulkan::Buffer m_splats;
    vulkan::Buffer m_colors;
    vulkan::Buffer m_keys;
    vulkan::Buffer m_order;
    vulkan::Buffer m_sortStorage;
    vulkan::Buffer m_drawCommand;
    vulkan::Buffer m_sortedSplats;
    vulkan::Buffer m_sortedColors;
    vulkan::ComputePipeline m_keyPipeline;
    vulkan::ComputePipeline m_gatherPipeline;
    vulkan::DescriptorBindings m_keyBindings;
    vulkan::DescriptorBindings m_gatherBindings;
    mutable std::optional<glm::mat4> m_sortedViewProjection;
};
} // namespace raylidar::viewer
