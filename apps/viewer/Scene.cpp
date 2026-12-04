#include "Scene.h"

#include <raylidar/Vulkan.h>

#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <glm/vec3.hpp>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace raylidar::viewer
{
namespace
{
using WorldPosition = std::array<double, 3>;

std::filesystem::path ResolveAssetPath(const std::filesystem::path &sceneFile, const nlohmann::json &asset)
{
    const auto path = asset.at("path").get<std::string>();
    return sceneFile.parent_path() / std::u8string(path.begin(), path.end());
}

Camera MakeInitialCamera(const nlohmann::json &description, const WorldPosition &origin, float radius)
{
    const float defaultDistance = 2.9f * radius;
    auto forward = glm::normalize(glm::vec3{1.0f, 0.65f, -0.55f});
    Camera camera;
    camera.Position = -defaultDistance * forward;
    float distance = defaultDistance;
    if (const auto config = description.find("camera"); config != description.end())
    {
        const auto &pose = config->at("initial_pose");
        const auto position = pose.at("position").get<WorldPosition>();
        const auto target = pose.at("look_at").get<WorldPosition>();
        const glm::dvec3 localPosition{position[0] - origin[0], position[1] - origin[1], position[2] - origin[2]};
        const glm::dvec3 direction{target[0] - position[0], target[1] - position[1], target[2] - position[2]};
        camera.Position = glm::vec3(localPosition);
        forward = glm::vec3(glm::normalize(direction));
        distance = glm::length(camera.Position);
    }

    camera.Yaw = std::atan2(forward.y, forward.x);
    camera.Pitch = std::atan2(forward.z, std::hypot(forward.x, forward.y));
    camera.NearPlane = defaultDistance * 0.001f;
    camera.FarPlane = distance + 1.1f * radius;
    return camera;
}

Lidar MakeInitialLidar(const nlohmann::json &description, const WorldPosition &origin)
{
    if (const auto config = description.find("lidar"); config != description.end())
    {
        const auto &pose = config->at("initial_pose");
        return Lidar(pose.at("position").get<WorldPosition>(), glm::radians(pose.at("yaw_deg").get<double>()));
    }
    return Lidar({origin[0], origin[1], origin[2] + 1.8}, 0.0);
}

double ReadLidarScale(const nlohmann::json &description)
{
    const auto config = description.find("lidar");
    return config == description.end() ? 1.0 : config->value("scale", 1.0);
}
} // namespace

Scene Scene::Load(const vulkan::VulkanContext &context, Simulator &simulator, const std::filesystem::path &sceneFile,
                  const std::filesystem::path &shaderDirectory)
{
    const auto source = sceneFile.u8string();
    const std::string sceneName(source.begin(), source.end());
    std::ifstream file(sceneFile);
    if (!file)
    {
        throw std::runtime_error("Could not open scene JSON: " + sceneName);
    }

    try
    {
        const auto description = nlohmann::json::parse(file);
        SceneDescription scanDescription{
            .MeshPath = ResolveAssetPath(sceneFile, description.at("mesh")),
            .EnableMeshDrawing = true,
            .ComputeTriangleTrust = false,
        };
        if (const auto asset = description.find("gaussians"); asset != description.end())
        {
            scanDescription.GaussianPath = ResolveAssetPath(sceneFile, *asset);
            scanDescription.GaussianProxyShader = shaderDirectory / "GaussianProxy.spv";
            scanDescription.PruneGaussians = asset->value("prune", true);
            scanDescription.EnableGaussianDrawing = context.SupportsGpuMorton();
        }
        auto scanGeometry = simulator.LoadScene(scanDescription);
        const auto mesh = scanGeometry.MeshGeometry();
        const auto &origin = scanGeometry.Info().Origin;
        const auto camera = MakeInitialCamera(description, origin, mesh.Radius);
        const auto lidar = MakeInitialLidar(description, origin);
        Mesh geometry(context, mesh);
        std::optional<Splats> splats;
        if (scanDescription.EnableGaussianDrawing)
        {
            splats.emplace(context, shaderDirectory / "viewer", scanGeometry.GaussianGeometry());
        }
        return Scene(std::move(scanGeometry), std::move(geometry), std::move(splats), camera, lidar,
                     ReadLidarScale(description));
    }
    catch (const nlohmann::json::exception &error)
    {
        throw std::runtime_error("Invalid scene JSON " + sceneName + ": " + error.what());
    }
}

Scene::Scene(ScanScene scanGeometry, Mesh mesh, std::optional<Splats> splats, const Camera &initialCamera,
             const Lidar &lidar, double lidarScale)
    : m_scanGeometry(std::move(scanGeometry)), m_mesh(std::move(mesh)), m_splats(std::move(splats)),
      m_initialCamera(initialCamera), m_lidar(lidar), m_lidarScale(lidarScale)
{
}

} // namespace raylidar::viewer
