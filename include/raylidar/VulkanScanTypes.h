#pragma once

#include <vulkan/vulkan.hpp>

#include <cstdint>

namespace raylidar
{
struct GpuScanView
{
    vk::Buffer Rays{};
    vk::Buffer Hits{};
    std::uint32_t RayCount = 0;
};
} // namespace raylidar
