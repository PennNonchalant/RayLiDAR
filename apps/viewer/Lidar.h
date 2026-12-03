#pragma once
#include "simulation/KittiBundle.h"

#include <array>

namespace raylidar::viewer
{
class Lidar
{
  public:
    Lidar(const std::array<double, 3> &worldPosition, double yaw) noexcept;

    void MoveForward(double meters) noexcept;
    void Turn(double radians) noexcept;

    [[nodiscard]]
    const simulation::Matrix4d &WorldFromSensor() const noexcept
    {
        return m_worldFromSensor;
    }

  private:
    simulation::Matrix4d m_worldFromSensor{};
};
} // namespace raylidar::viewer
