#include "Scene.h"

#include <raylidar/Vulkan.h>

#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <glm/vec3.hpp>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace raylidar::viewer
{
namespace
{
using WorldPosition = std::array<double, 3>;
using Matrix3 = std::array<std::array<double, 3>, 3>;
using Matrix4 = std::array<std::array<double, 4>, 4>;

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

std::vector<TrainingView> ReadTrainingViews(const std::filesystem::path &sceneFile, const nlohmann::json &description,
                                            const WorldPosition &origin, const Camera &initialCamera)
{
    std::vector<TrainingView> views;
    const auto config = description.find("camera");
    if (config == description.end() || !config->contains("training_views"))
    {
        return views;
    }

    const auto path = ResolveAssetPath(sceneFile, config->at("training_views"));
    std::ifstream file(path);
    if (!file)
    {
        const auto source = path.u8string();
        throw std::runtime_error("Could not open training views: " + std::string(source.begin(), source.end()));
    }

    const auto cameras = nlohmann::json::parse(file);
    const auto &intrinsics = cameras.at("cameras").at("image_00");
    const double halfHeight = 0.5 * intrinsics.at("height").get<double>();
    const auto k = intrinsics.at("K").get<Matrix3>();
    Camera view = initialCamera;
    view.FieldOfViewY = static_cast<float>(2.0 * std::atan(halfHeight / k[1][1]));
    view.PrincipalOffsetY = static_cast<float>((k[1][2] - halfHeight) / halfHeight);
    for (const auto &frame : cameras.at("frames"))
    {
        const auto worldFromCamera = frame.at("T_W_image_00_rect").get<Matrix4>();
        const glm::dvec3 forward{worldFromCamera[0][2], worldFromCamera[1][2], worldFromCamera[2][2]};
        view.Position = glm::vec3(worldFromCamera[0][3] - origin[0], worldFromCamera[1][3] - origin[1],
                                  worldFromCamera[2][3] - origin[2]);
        view.Yaw = static_cast<float>(std::atan2(forward.y, forward.x));
        view.Pitch = static_cast<float>(std::atan2(forward.z, std::hypot(forward.x, forward.y)));
        views.push_back({frame.at("frame").get<std::uint32_t>(), view});
    }
    return views;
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
        auto trainingViews = ReadTrainingViews(sceneFile, description, origin, camera);
        return Scene(std::move(scanGeometry), std::move(geometry), std::move(splats), camera, std::move(trainingViews),
                     lidar, ReadLidarScale(description));
    }
    catch (const nlohmann::json::exception &error)
    {
        throw std::runtime_error("Invalid scene JSON " + sceneName + ": " + error.what());
    }
}

Scene::Scene(ScanScene scanGeometry, Mesh mesh, std::optional<Splats> splats, const Camera &initialCamera,
             std::vector<TrainingView> trainingViews, const Lidar &lidar, double lidarScale)
    : m_scanGeometry(std::move(scanGeometry)), m_mesh(std::move(mesh)), m_splats(std::move(splats)),
      m_initialCamera(initialCamera), m_trainingViews(std::move(trainingViews)), m_initialLidar(lidar), m_lidar(lidar),
      m_lidarScale(lidarScale)
{
}

} // namespace raylidar::viewer
