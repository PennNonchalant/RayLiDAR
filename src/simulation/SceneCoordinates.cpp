#include "SceneCoordinates.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>

namespace raylidar::simulation
{
namespace
{
template <typename Item, typename Position>
std::array<double, 3> BoundingBoxCenter(std::span<const Item> items, Position getPosition)
{
    constexpr double largest = std::numeric_limits<double>::max();
    constexpr double lowest = std::numeric_limits<double>::lowest();

    std::array<double, 3> minimum{largest, largest, largest};
    std::array<double, 3> maximum{lowest, lowest, lowest};

    for (const auto &item : items)
    {
        const auto &position = std::invoke(getPosition, item);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            minimum[axis] = std::min(minimum[axis], static_cast<double>(position[axis]));
            maximum[axis] = std::max(maximum[axis], static_cast<double>(position[axis]));
        }
    }

    return {
        0.5 * (minimum[0] + maximum[0]),
        0.5 * (minimum[1] + maximum[1]),
        0.5 * (minimum[2] + maximum[2]),
    };
}
} // namespace

std::array<double, 3> BoundingBoxCenter(std::span<const std::array<double, 3>> positions)
{
    return BoundingBoxCenter(positions, std::identity{});
}

std::array<double, 3> BoundingBoxCenter(std::span<const rt::Gaussian> gaussians)
{
    return BoundingBoxCenter(gaussians, &rt::Gaussian::Center);
}

std::vector<std::array<float, 3>> ToLocalFloat(std::span<const std::array<double, 3>> positions,
                                               const std::array<double, 3> &origin)
{
    std::vector<std::array<float, 3>> local;
    local.reserve(positions.size());

    for (const auto &position : positions)
    {
        local.push_back({
            static_cast<float>(position[0] - origin[0]),
            static_cast<float>(position[1] - origin[1]),
            static_cast<float>(position[2] - origin[2]),
        });
    }

    return local;
}

void ShiftGaussians(std::span<rt::Gaussian> gaussians, const std::array<double, 3> &origin)
{
    for (auto &gaussian : gaussians)
    {
        for (std::size_t axis = 0; axis < gaussian.Center.size(); ++axis)
        {
            gaussian.Center[axis] = static_cast<float>(gaussian.Center[axis] - origin[axis]);
        }
    }
}
} // namespace raylidar::simulation
