#include "Camera.h"
#include "CameraController.h"
#include "Renderer.h"
#include "Scene.h"
#include "vulkan/VulkanContext.h"

#include <GLFW/glfw3.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <system_error>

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

std::filesystem::path ViewerShaderDirectory()
{
#ifdef _WIN32
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;)
    {
        const auto length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0)
        {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "Could not locate the Viewer executable");
        }
        if (length < buffer.size())
        {
            buffer.resize(length);
            return std::filesystem::path(buffer).parent_path() / "shaders";
        }
        buffer.resize(2 * buffer.size());
    }
#else
    return std::filesystem::read_symlink("/proc/self/exe").parent_path() / "shaders";
#endif
}

void UpdateLidar(GLFWwindow &window, double deltaSeconds, Lidar &lidar)
{
    const auto turn = glfwGetKey(&window, GLFW_KEY_LEFT) - glfwGetKey(&window, GLFW_KEY_RIGHT);
    const auto travel = glfwGetKey(&window, GLFW_KEY_UP) - glfwGetKey(&window, GLFW_KEY_DOWN);
    constexpr double radiansPerSecond = std::numbers::pi / 2.0;
    if (turn != 0)
    {
        lidar.Turn(turn * radiansPerSecond * deltaSeconds);
    }

    constexpr double metersPerSecond = 15.0;
    lidar.MoveForward(travel * metersPerSecond * deltaSeconds);
}

void RunViewer(const std::filesystem::path &sceneFile)
{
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
    const auto shaderDirectory = ViewerShaderDirectory();
    auto scene = Scene::Load(context, sceneFile, shaderDirectory);
    auto camera = scene.InitialCamera();
    CameraController cameraController;
    Renderer renderer(context, shaderDirectory, scene);
    const bool hasGaussians = scene.ScanGeometry().Gaussians() != nullptr;
    constexpr std::array scanModeNames{"Mesh", "Gaussian", "Hybrid"};
    auto scanMode = ScanMode::Mesh;
    double previousTime = glfwGetTime();
    bool scanKeyDown = false;
    std::puts(hasGaussians ? "Press 1 for Mesh, 2 for Gaussian, 3 for Hybrid, and R to scan."
                           : "Press R to scan the mesh.");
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

        UpdateLidar(*window, deltaSeconds, scene.Sensor());
        if (glfwGetKey(window.get(), GLFW_KEY_1) == GLFW_PRESS)
        {
            scanMode = ScanMode::Mesh;
        }
        else if (hasGaussians && glfwGetKey(window.get(), GLFW_KEY_2) == GLFW_PRESS)
        {
            scanMode = ScanMode::Gaussian;
        }
        else if (hasGaussians && glfwGetKey(window.get(), GLFW_KEY_3) == GLFW_PRESS)
        {
            scanMode = ScanMode::Hybrid;
        }
        const bool scanKeyPressed = glfwGetKey(window.get(), GLFW_KEY_R) == GLFW_PRESS;
        if (scanKeyPressed && !scanKeyDown)
        {
            renderer.RequestScan(scanMode, scene.LocalFromSensor());
        }
        scanKeyDown = scanKeyPressed;
        if (renderer.DrawFrame({static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)}, camera, scene))
        {
            const auto &scan = *renderer.LatestScan();
            std::printf("%s scan submitted (%u x %u, %u rays).\n", scanModeNames[static_cast<std::size_t>(scan.Mode)],
                        scan.BeamCount, scan.AzimuthCount, scan.Scan.RayCount);
            std::fflush(stdout);
        }
        glfwPollEvents();
    }
}
} // namespace
} // namespace raylidar::viewer

#ifdef _WIN32
int wmain(int argc, wchar_t **argv)
#else
int main(int argc, char **argv)
#endif
{
    if (argc != 2)
    {
        std::fprintf(stderr, "Usage: raylidar_viewer <scene.json>\n");
        return 1;
    }

    try
    {
        raylidar::viewer::RunViewer(argv[1]);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "RayLiDAR Viewer: %s\n", error.what());
        return 1;
    }
}
