#include "Camera.h"
#include "Renderer.h"
#include "simulation/PlyIO.h"
#include "simulation/SceneCoordinates.h"
#include "vulkan/VulkanContext.h"

#include <GLFW/glfw3.h>
#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>

namespace raylidar::viewer
{
namespace
{
class GlfwSession
{
  public:
    GlfwSession()
    {
        if (!glfwInit())
        {
            throw std::runtime_error("Could not initialize GLFW.");
        }
    }

    ~GlfwSession()
    {
        glfwTerminate();
    }

    GlfwSession(const GlfwSession &) = delete;
    GlfwSession &operator=(const GlfwSession &) = delete;
};

Camera MakeSceneCamera(std::span<const std::array<float, 3>> positions)
{
    float radiusSquared = 0.0f;
    for (const auto &position : positions)
    {
        const glm::vec3 offset(position[0], position[1], position[2]);
        radiusSquared = std::max(radiusSquared, glm::dot(offset, offset));
    }
    const float radius = std::sqrt(radiusSquared);
    const float distance = 2.9f * radius;
    const auto forward = glm::normalize(glm::vec3{1.0f, 0.65f, -0.55f});

    Camera camera;
    camera.Position = -distance * forward;
    camera.Yaw = std::atan2(forward.y, forward.x);
    camera.Pitch = std::asin(forward.z);
    camera.NearPlane = distance * 0.001f;
    camera.FarPlane = distance + 1.1f * radius;
    return camera;
}

void RunViewer(const std::filesystem::path &meshPath, const std::filesystem::path &shaderDirectory)
{
    const auto mesh = simulation::PlyIO::LoadMesh(meshPath);
    const auto sceneOrigin = simulation::BoundingBoxCenter(mesh.Positions);
    const auto positions = simulation::ToLocalFloat(mesh.Positions, sceneOrigin);
    const auto camera = MakeSceneCamera(positions);

    const GlfwSession glfw;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    const std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window(
        glfwCreateWindow(960, 600, "RayLiDAR Viewer", nullptr, nullptr), glfwDestroyWindow);
    if (!window)
    {
        throw std::runtime_error("Could not create the Viewer window.");
    }

    std::uint32_t extensionCount = 0;
    const auto extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    if (!extensions)
    {
        throw std::runtime_error("GLFW could not provide the required Vulkan instance extensions.");
    }

    vulkan::ContextDescription description;
    description.ApplicationName = "RayLiDAR Viewer";
    description.AdditionalInstanceExtensions.assign(extensions, extensions + extensionCount);
    description.CreateSurface = [&window](const vk::raii::Instance &instance) {
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        const auto result =
            glfwCreateWindowSurface(static_cast<VkInstance>(*instance), window.get(), nullptr, &surface);
        if (result != VK_SUCCESS)
        {
            throw std::runtime_error("Could not create the Viewer surface: " +
                                     vk::to_string(static_cast<vk::Result>(result)));
        }
        return vk::raii::SurfaceKHR(instance, surface);
    };

    const vulkan::VulkanContext context(description);
    Renderer renderer(context, shaderDirectory);
    renderer.SetMesh(positions, mesh.Indices, mesh.VertexColors);
    while (!glfwWindowShouldClose(window.get()))
    {
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window.get(), &width, &height);
        if (width == 0 || height == 0 || glfwGetWindowAttrib(window.get(), GLFW_ICONIFIED))
        {
            glfwWaitEvents();
            continue;
        }

        renderer.DrawFrame({static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)}, camera);
        glfwPollEvents();
    }
}
} // namespace
} // namespace raylidar::viewer

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::fprintf(stderr, "Usage: raylidar_viewer <mesh.ply> <shader_directory>\n");
        return 1;
    }

    try
    {
        raylidar::viewer::RunViewer(argv[1], argv[2]);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "RayLiDAR Viewer: %s\n", error.what());
        return 1;
    }
}
