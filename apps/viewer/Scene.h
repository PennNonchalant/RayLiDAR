#pragma once
#include "Lidar.h"
#include "Mesh.h"

#include <array>
#include <filesystem>

namespace raylidar::viewer
{
class Scene
{
  public:
    [[nodiscard]]
    static Scene Load(const vulkan::VulkanContext &context, const std::filesystem::path &meshPath);

    [[nodiscard]]
    const Mesh &Geometry() const noexcept
    {
        return m_mesh;
    }

    [[nodiscard]]
    float Radius() const noexcept
    {
        return m_radius;
    }

    [[nodiscard]]
    Lidar &Sensor() noexcept
    {
        return m_lidar;
    }

    [[nodiscard]]
    simulation::Transform LocalFromSensor() const;

  private:
    Scene(const std::array<double, 3> &origin, float radius, Mesh mesh);

    std::array<double, 3> m_origin{};
    float m_radius = 0.0f;
    Mesh m_mesh;
    Lidar m_lidar;
};
} // namespace raylidar::viewer
