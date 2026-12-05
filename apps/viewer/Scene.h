#pragma once
#include "Camera.h"
#include "Lidar.h"
#include "Mesh.h"
#include "Splats.h"

#include <raylidar/Simulator.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace raylidar::viewer
{
struct TrainingView
{
    std::uint32_t Frame = 0;
    Camera View;
};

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
    const std::optional<Splats> &GaussianSplats() const noexcept
    {
        return m_splats;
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
    const std::vector<TrainingView> &TrainingViews() const noexcept
    {
        return m_trainingViews;
    }

    [[nodiscard]]
    Lidar &Sensor() noexcept
    {
        return m_lidar;
    }

    void ResetSensor() noexcept
    {
        m_lidar = m_initialLidar;
    }

    [[nodiscard]]
    const Pose &WorldFromSensor() const noexcept
    {
        return m_lidar.WorldFromSensor();
    }

    [[nodiscard]]
    double LidarScale() const noexcept
    {
        return m_lidarScale;
    }

  private:
    Scene(ScanScene scanGeometry, Mesh mesh, std::optional<Splats> splats, const Camera &initialCamera,
          std::vector<TrainingView> trainingViews, const Lidar &lidar, double lidarScale);

    ScanScene m_scanGeometry;
    Mesh m_mesh;
    std::optional<Splats> m_splats;
    Camera m_initialCamera;
    std::vector<TrainingView> m_trainingViews;
    Lidar m_initialLidar;
    Lidar m_lidar;
    double m_lidarScale = 1.0;
};
} // namespace raylidar::viewer
