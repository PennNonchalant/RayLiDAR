#pragma once

#include <raylidar/VulkanScanTypes.h>
#include <raylidar/vulkan/VulkanContext.h>

#include <array>
#include <cstdint>
#include <span>

namespace raylidar
{
struct MeshGeometryView
{
    vk::Buffer Vertices{};
    vk::Buffer Indices{};
    vk::DeviceSize VertexOffset = 0;
    vk::DeviceSize IndexOffset = 0;
    std::uint32_t VertexCount = 0;
    std::uint32_t IndexCount = 0;
    std::span<const std::array<std::uint8_t, 3>> VertexColors;
    float Radius = 0.0f;
};

struct GaussianGeometryView
{
    vk::Buffer Splats{};
    std::uint32_t SplatCount = 0;
    std::span<const std::array<float, 3>> Colors;
};
} // namespace raylidar
