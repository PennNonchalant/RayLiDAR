#pragma once

#include "rt/TraceTypes.h"

#include <array>
#include <span>
#include <vector>

namespace raylidar::simulation
{
[[nodiscard]]
std::array<double, 3> BoundingBoxCenter(std::span<const std::array<double, 3>> positions);

[[nodiscard]]
std::array<double, 3> BoundingBoxCenter(std::span<const rt::Gaussian> gaussians);

[[nodiscard]]
std::vector<std::array<float, 3>> ToLocalFloat(std::span<const std::array<double, 3>> positions,
                                               const std::array<double, 3> &origin);

void ShiftGaussians(std::span<rt::Gaussian> gaussians, const std::array<double, 3> &origin);
} // namespace raylidar::simulation
