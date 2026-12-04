#pragma once
#include <raylidar/ScanTypes.h>

#include <array>

namespace raylidar::viewer
{
class Lidar
{
  public:
    Lidar(const std::array<double, 3> &worldPosition, double yaw) noexcept;

    void MoveForward(double meters) noexcept;
    void MoveUp(double meters) noexcept;
    void Turn(double radians) noexcept;

    [[nodiscard]]
    const Pose &WorldFromSensor() const noexcept
    {
        return m_worldFromSensor;
    }

  private:
    Pose m_worldFromSensor{};
};
} // namespace raylidar::viewer
