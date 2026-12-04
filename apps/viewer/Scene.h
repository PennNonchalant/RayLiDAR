#pragma once
#include "Camera.h"
#include "Lidar.h"
#include "Mesh.h"

#include <raylidar/Simulator.h>

#include <filesystem>

namespace raylidar::viewer
{
class Scene
{
  public:
    [[nodiscard]]
    static Scene Load(const vulkan::VulkanContext &context, Simulator &simulator,
                      const std::filesystem::path &sceneFile, const std::filesystem::path &shaderDirectory);

    [[nodiscard]]
    const Mesh &Geometry() const noexcept
    {
        return m_mesh;
    }

    [[nodiscard]]
    const ScanScene &ScanGeometry() const noexcept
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
    const Pose &WorldFromSensor() const noexcept
    {
        return m_lidar.WorldFromSensor();
    }

  private:
    Scene(ScanScene scanGeometry, Mesh mesh, const Camera &initialCamera, const Lidar &lidar);

    ScanScene m_scanGeometry;
    Mesh m_mesh;
    Camera m_initialCamera;
    Lidar m_lidar;
};
} // namespace raylidar::viewer
