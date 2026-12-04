#include "Scene.h"

#include "simulation/PlyIO.h"
#include "simulation/SceneCoordinates.h"

#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>
#include <glm/vec3.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

float MeshRadius(std::span<const std::array<float, 3>> positions)
{
    float radiusSquared = 0.0f;
    for (const auto &position : positions)
    {
        const glm::vec3 offset(position[0], position[1], position[2]);
        radiusSquared = std::max(radiusSquared, glm::dot(offset, offset));
    }
    return std::sqrt(radiusSquared);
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
} // namespace

Scene Scene::Load(const vulkan::VulkanContext &context, const std::filesystem::path &sceneFile,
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
        const auto mesh = simulation::PlyIO::LoadMesh(ResolveAssetPath(sceneFile, description.at("mesh")));
        const auto origin = simulation::BoundingBoxCenter(mesh.Positions);
        const auto positions = simulation::ToLocalFloat(mesh.Positions, origin);
        const auto camera = MakeInitialCamera(description, origin, MeshRadius(positions));
        const auto lidar = MakeInitialLidar(description, origin);
        const rt::MeshDescription meshDescription{positions, mesh.Indices};
        const rt::MeshInstanceDescription instance{};
        simulation::ScanSceneDescription scanDescription{
            .Mesh = rt::MeshSceneDescription{std::span(&meshDescription, 1), std::span(&instance, 1), true},
        };
        std::vector<rt::Gaussian> gaussians;
        if (const auto asset = description.find("gaussians"); asset != description.end())
        {
            gaussians =
                simulation::PlyIO::LoadGaussians(ResolveAssetPath(sceneFile, *asset), asset->value("prune", true))
                    .Splats;
            simulation::ShiftGaussians(gaussians, origin);
            scanDescription.Gaussians = rt::GaussianSceneDescription{
                .Gaussians = gaussians,
                .ProxyShader = shaderDirectory / rt::kGaussianProxyShader,
            };
        }
        simulation::ScanScene scanGeometry(context, scanDescription);
        Mesh geometry(context, scanGeometry.Mesh()->Geometry(0), mesh.VertexColors);
        return Scene(origin, std::move(scanGeometry), std::move(geometry), camera, lidar);
    }
    catch (const nlohmann::json::exception &error)
    {
        throw std::runtime_error("Invalid scene JSON " + sceneName + ": " + error.what());
    }
}

Scene::Scene(const std::array<double, 3> &origin, simulation::ScanScene scanGeometry, Mesh mesh,
             const Camera &initialCamera, const Lidar &lidar)
    : m_origin(origin), m_scanGeometry(std::move(scanGeometry)), m_mesh(std::move(mesh)),
      m_initialCamera(initialCamera), m_lidar(lidar)
{
}

simulation::Transform Scene::LocalFromSensor() const
{
    return simulation::ToLocalTransform(m_lidar.WorldFromSensor(), m_origin);
}
} // namespace raylidar::viewer
