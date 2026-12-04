#pragma once
#include "Camera.h"
#include "Lidar.h"
#include "Mesh.h"
#include "simulation/ScanScene.h"

#include <array>
#include <filesystem>

namespace raylidar::viewer
{
class Scene
{
  public:
    [[nodiscard]]
    static Scene Load(const vulkan::VulkanContext &context, const std::filesystem::path &sceneFile,
                      const std::filesystem::path &shaderDirectory);

    [[nodiscard]]
    const Mesh &Geometry() const noexcept
    {
        return m_mesh;
    }

    [[nodiscard]]
    const simulation::ScanScene &ScanGeometry() const noexcept
    {
        return m_scanGeometry;
    }

    [[nodiscard]]
    Camera InitialCamera() const noexcept
    {
        return m_initialCamera;
    }

    [[nodiscard]]
    Lidar &Sensor() noexcept
    {
        return m_lidar;
    }

    [[nodiscard]]
    simulation::Transform LocalFromSensor() const;

  private:
    Scene(const std::array<double, 3> &origin, simulation::ScanScene scanGeometry, Mesh mesh,
          const Camera &initialCamera, const Lidar &lidar);

    std::array<double, 3> m_origin{};
    simulation::ScanScene m_scanGeometry;
    Mesh m_mesh;
    Camera m_initialCamera;
    Lidar m_lidar;
};
} // namespace raylidar::viewer
