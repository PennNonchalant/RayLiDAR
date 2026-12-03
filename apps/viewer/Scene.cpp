#include "Scene.h"

#include "simulation/PlyIO.h"
#include "simulation/SceneCoordinates.h"

#include <glm/geometric.hpp>
#include <glm/vec3.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

namespace raylidar::viewer
{
Scene Scene::Load(const vulkan::VulkanContext &context, const std::filesystem::path &meshPath)
{
    const auto mesh = simulation::PlyIO::LoadMesh(meshPath);
    const auto origin = simulation::BoundingBoxCenter(mesh.Positions);
    const auto positions = simulation::ToLocalFloat(mesh.Positions, origin);

    float radiusSquared = 0.0f;
    for (const auto &position : positions)
    {
        const glm::vec3 offset(position[0], position[1], position[2]);
        radiusSquared = std::max(radiusSquared, glm::dot(offset, offset));
    }

    return Scene(origin, std::sqrt(radiusSquared), Mesh(context, positions, mesh.Indices, mesh.VertexColors));
}

Scene::Scene(const std::array<double, 3> &origin, float radius, Mesh mesh)
    : m_origin(origin), m_radius(radius), m_mesh(std::move(mesh)), m_lidar({origin[0], origin[1], origin[2] + 1.8})
{
}

simulation::Transform Scene::LocalFromSensor() const
{
    return simulation::ToLocalTransform(m_lidar.WorldFromSensor(), m_origin);
}
} // namespace raylidar::viewer
