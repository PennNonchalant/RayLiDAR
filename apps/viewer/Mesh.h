#pragma once
#include "vulkan/Buffer.h"

#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cstdint>
#include <span>

namespace raylidar::viewer
{
class Mesh
{
  public:
    Mesh(const vulkan::VulkanContext &context, std::span<const std::array<float, 3>> positions,
         std::span<const std::uint32_t> indices, std::span<const std::array<std::uint8_t, 3>> vertexColors);

    void RecordDraw(const vk::raii::CommandBuffer &commands) const;

  private:
    vulkan::Buffer m_positions;
    vulkan::Buffer m_colors;
    vulkan::Buffer m_indices;
    std::uint32_t m_indexCount = 0;
};
} // namespace raylidar::viewer
