#pragma once

#include <raylidar/ScanTypes.h>

#include <array>

namespace raylidar::rt
{
using Ray = LocalRay;
using Hit = TraceHit;
using HitSource = TraceHitSource;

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
