#include "Lidar.h"

#include <cmath>

namespace raylidar::viewer
{
Lidar::Lidar(const std::array<double, 3> &worldPosition, double yaw) noexcept
    : m_worldFromSensor{{
          {1.0, 0.0, 0.0, worldPosition[0]},
          {0.0, 1.0, 0.0, worldPosition[1]},
          {0.0, 0.0, 1.0, worldPosition[2]},
          {0.0, 0.0, 0.0, 1.0},
      }}
{
    Turn(yaw);
}

void Lidar::MoveForward(double meters) noexcept
{
    m_worldFromSensor[0][3] += meters * m_worldFromSensor[0][0];
    m_worldFromSensor[1][3] += meters * m_worldFromSensor[1][0];
}

void Lidar::MoveUp(double meters) noexcept
{
    m_worldFromSensor[2][3] += meters;
}

void Lidar::Turn(double radians) noexcept
{
    const double yaw = std::atan2(m_worldFromSensor[1][0], m_worldFromSensor[0][0]) + radians;
    const double cosine = std::cos(yaw);
    const double sine = std::sin(yaw);
    m_worldFromSensor[0][0] = cosine;
    m_worldFromSensor[0][1] = -sine;
    m_worldFromSensor[1][0] = sine;
    m_worldFromSensor[1][1] = cosine;
}
} // namespace raylidar::viewer
