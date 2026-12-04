#pragma once
#include "vulkan/Buffer.h"

#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace raylidar::rt
{
struct TriangleGeometryView;
} // namespace raylidar::rt

namespace raylidar::viewer
{
class Mesh
{
  public:
    Mesh(const vulkan::VulkanContext &context, std::span<const std::array<float, 3>> positions,
         std::span<const std::uint32_t> indices, std::span<const std::array<std::uint8_t, 3>> vertexColors);

    Mesh(const vulkan::VulkanContext &context, const rt::TriangleGeometryView &geometry,
         std::span<const std::array<std::uint8_t, 3>> vertexColors);

    void RecordDraw(const vk::raii::CommandBuffer &commands) const;

  private:
    struct OwnedGeometry
    {
        vulkan::Buffer Positions;
        vulkan::Buffer Indices;
    };

    std::optional<OwnedGeometry> m_ownedGeometry;
    vk::Buffer m_positions{};
    vk::Buffer m_indices{};
    vulkan::Buffer m_colors;
    vk::DeviceSize m_vertexOffset = 0;
    vk::DeviceSize m_indexOffset = 0;
    std::uint32_t m_indexCount = 0;
};
} // namespace raylidar::viewer
