#include "Camera.h"
#include "CameraController.h"
#include "Renderer.h"
#include "simulation/KittiBundle.h"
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
#include <numbers>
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

void UpdateLidarPose(GLFWwindow &window, double deltaSeconds, simulation::Matrix4d &worldFromSensor)
{
    const auto turn = glfwGetKey(&window, GLFW_KEY_LEFT) - glfwGetKey(&window, GLFW_KEY_RIGHT);
    const auto travel = glfwGetKey(&window, GLFW_KEY_UP) - glfwGetKey(&window, GLFW_KEY_DOWN);
    constexpr double radiansPerSecond = std::numbers::pi / 2.0;
    if (turn != 0)
    {
        const double yaw =
            std::atan2(worldFromSensor[1][0], worldFromSensor[0][0]) + turn * radiansPerSecond * deltaSeconds;
        const double cosine = std::cos(yaw);
        const double sine = std::sin(yaw);
        worldFromSensor[0][0] = cosine;
        worldFromSensor[0][1] = -sine;
        worldFromSensor[1][0] = sine;
        worldFromSensor[1][1] = cosine;
    }

    constexpr double metersPerSecond = 15.0;
    const double distance = travel * metersPerSecond * deltaSeconds;
    worldFromSensor[0][3] += distance * worldFromSensor[0][0];
    worldFromSensor[1][3] += distance * worldFromSensor[1][0];
}

void RunViewer(const std::filesystem::path &meshPath, const std::filesystem::path &shaderDirectory)
{
    const auto mesh = simulation::PlyIO::LoadMesh(meshPath);
    const auto sceneOrigin = simulation::BoundingBoxCenter(mesh.Positions);
    const auto positions = simulation::ToLocalFloat(mesh.Positions, sceneOrigin);
    auto camera = MakeSceneCamera(positions);
    CameraController cameraController;
    simulation::Matrix4d worldFromSensor{{
        {1.0, 0.0, 0.0, sceneOrigin[0]},
        {0.0, 1.0, 0.0, sceneOrigin[1]},
        {0.0, 0.0, 1.0, sceneOrigin[2] + 1.8},
        {0.0, 0.0, 0.0, 1.0},
    }};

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
    double previousTime = glfwGetTime();
    while (!glfwWindowShouldClose(window.get()))
    {
        const double now = glfwGetTime();
        const double deltaSeconds = std::min(now - previousTime, 0.05);
        previousTime = now;
        cameraController.Update(*window, static_cast<float>(deltaSeconds), camera);

        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window.get(), &width, &height);
        if (width == 0 || height == 0 || glfwGetWindowAttrib(window.get(), GLFW_ICONIFIED))
        {
            glfwWaitEvents();
            previousTime = glfwGetTime();
            continue;
        }

        UpdateLidarPose(*window, deltaSeconds, worldFromSensor);
        const auto localFromSensor = simulation::ToLocalTransform(worldFromSensor, sceneOrigin);
        renderer.DrawFrame({static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)}, camera,
                           localFromSensor);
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
