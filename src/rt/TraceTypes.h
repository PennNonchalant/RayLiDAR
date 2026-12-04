#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace raylidar::rt
{
struct Ray
{
    std::array<float, 3> Origin{};
    float TMin = 0.0f;

    std::array<float, 3> Direction{0.0f, 0.0f, 1.0f};
    float TMax = std::numeric_limits<float>::max();
};

enum class HitSource : std::uint32_t
{
    None = 0,
    Mesh = 1,
    Gaussian = 2
};

struct Hit
{
    float T = 0.0f;
    HitSource Source = HitSource::None;

    std::uint32_t InstanceId = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t PrimitiveId = std::numeric_limits<std::uint32_t>::max();

    std::array<float, 2> Barycentrics{};
};

struct Gaussian
{
    std::array<float, 3> Center{};
    float Opacity = 1.0f;
    std::array<float, 3> AxisU{1.0f, 0.0f, 0.0f};
    float SigmaU = 1.0f;
    std::array<float, 3> AxisV{0.0f, 1.0f, 0.0f};
    float SigmaV = 1.0f;
};
} // namespace raylidar::rt
