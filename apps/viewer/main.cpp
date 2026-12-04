#include "Camera.h"
#include "CameraController.h"
#include "Renderer.h"
#include "Scene.h"

#include <raylidar/Simulator.h>
#include <raylidar/Vulkan.h>

#include <GLFW/glfw3.h>
#include <glm/trigonometric.hpp>
#include <glm/vec3.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace raylidar::viewer
{
namespace
{
constexpr std::array kScanModeNames{"Mesh", "Gaussian", "Hybrid"};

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

bool UpdateLidar(GLFWwindow &window, double deltaSeconds, Lidar &lidar)
{
    const auto turn = glfwGetKey(&window, GLFW_KEY_LEFT) - glfwGetKey(&window, GLFW_KEY_RIGHT);
    const auto travel = glfwGetKey(&window, GLFW_KEY_UP) - glfwGetKey(&window, GLFW_KEY_DOWN);
    const auto lift = glfwGetKey(&window, GLFW_KEY_PAGE_UP) - glfwGetKey(&window, GLFW_KEY_PAGE_DOWN);
    constexpr double radiansPerSecond = std::numbers::pi / 2.0;
    if (turn != 0)
    {
        lidar.Turn(turn * radiansPerSecond * deltaSeconds);
    }

    constexpr double metersPerSecond = 15.0;
    lidar.MoveForward(travel * metersPerSecond * deltaSeconds);

    constexpr double liftMetersPerSecond = 2.0;
    lidar.MoveUp(lift * liftMetersPerSecond * deltaSeconds);
    return turn != 0 || travel != 0 || lift != 0;
}

void FollowLidar(const Pose &worldFromSensor, const std::array<double, 3> &origin, Camera &camera)
{
    constexpr double followDistance = 8.0;
    constexpr double followHeight = 3.0;
    constexpr float followPitchDegrees = -15.0f;
    const double yaw = std::atan2(worldFromSensor[1][0], worldFromSensor[0][0]);
    camera.Position = glm::vec3(worldFromSensor[0][3] - origin[0] - followDistance * std::cos(yaw),
                                worldFromSensor[1][3] - origin[1] - followDistance * std::sin(yaw),
                                worldFromSensor[2][3] - origin[2] + followHeight);
    camera.Yaw = static_cast<float>(yaw);
    camera.Pitch = glm::radians(followPitchDegrees);
}

void UpdateTitle(GLFWwindow &window, const std::optional<ScanFrame> &scan, const FrameTimings &timings,
                 double framesPerSecond)
{
    std::array<char, 192> title{};
    if (scan)
    {
        std::snprintf(title.data(), title.size(),
                      "RayLiDAR Viewer | %s scan | %u rays | scan %.2f ms | render %.2f ms | %.0f fps",
                      kScanModeNames[static_cast<std::size_t>(scan->Mode)], scan->Scan.RayCount,
                      timings.ScanMilliseconds, timings.FrameMilliseconds, framesPerSecond);
    }
    else
    {
        std::snprintf(title.data(), title.size(), "RayLiDAR Viewer | render %.2f ms | %.0f fps",
                      timings.FrameMilliseconds, framesPerSecond);
    }
    glfwSetWindowTitle(&window, title.data());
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
    const ScanConfig scanConfig{
        .MeshShader = shaderDirectory / "LidarTrace.spv",
        .GaussianShader = shaderDirectory / "GaussianTrace.spv",
        .RayGenShader = shaderDirectory / "LidarRayGen.spv",
    };
    Simulator simulator(context, scanConfig);
    if (!simulator.UsesGpuRayGeneration())
    {
        throw std::runtime_error("Viewer requires the GPU ray generation shader: " + scanConfig.RayGenShader.string());
    }
    auto scene = std::make_unique<Scene>(Scene::Load(context, simulator, sceneFile, shaderDirectory));
    auto camera = scene->InitialCamera();
    CameraController cameraController;
    Renderer renderer(context, shaderDirectory, simulator, scanConfig.Sensor);
    constexpr double scanIntervalSeconds = 0.1;
    constexpr double titleIntervalSeconds = 0.5;
    const auto defaultScanMode = [](const Scene &loadedScene) {
        return loadedScene.ScanGeometry().Info().GaussianBlasCount != 0 ? SceneMode::Hybrid : SceneMode::Mesh;
    };
    auto scanMode = defaultScanMode(*scene);
    double previousTime = glfwGetTime();
    double nextScanTime = 0.0;
    bool timedScan = false;
    bool scanKeyDown = false;
    bool timerKeyDown = false;
    bool reloadKeyDown = false;
    bool meshKeyDown = false;
    bool splatKeyDown = false;
    bool rangeImageKeyDown = false;
    bool timingKeyDown = false;
    bool followKeyDown = false;
    bool followLidar = false;
    bool lidarMoved = false;
    double titleTime = previousTime;
    int titleFrames = 0;
    ViewLayers layers;
    layers.Splats = scene->GaussianSplats().has_value();
    renderer.RequestScan(scanMode, scene->WorldFromSensor());
    const auto keyPressed = [&window](int key, bool &wasDown) {
        const bool isDown = glfwGetKey(window.get(), key) == GLFW_PRESS;
        const bool pressed = isDown && !wasDown;
        wasDown = isDown;
        return pressed;
    };
    const auto loadScene = [&]() -> std::unique_ptr<Scene> {
        try
        {
            return std::make_unique<Scene>(Scene::Load(context, simulator, sceneFile, shaderDirectory));
        }
        catch (const std::exception &error)
        {
            std::fprintf(stderr, "Could not reload scene: %s\n", error.what());
            return {};
        }
    };
    std::puts("The arrow keys, Page Up, and Page Down move the LiDAR, which rescans as it moves. "
              "Press 1 for Mesh, 2 for Gaussian, or 3 for Hybrid when available, R to scan, T to toggle timed scans, "
              "and F5 to reload. Press M, G, or I to show or hide the mesh, the Gaussian splats, or the range image, "
              "C to follow the LiDAR, and P to print frame timings.");
    std::fflush(stdout);
    while (!glfwWindowShouldClose(window.get()))
    {
        const double now = glfwGetTime();
        const double frameSeconds = now - previousTime;
        const double deltaSeconds = std::min(frameSeconds, 0.05);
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

        if (keyPressed(GLFW_KEY_F5, reloadKeyDown))
        {
            if (auto nextScene = loadScene())
            {
                renderer.ResetScans();
                scene = std::move(nextScene);
                camera = scene->InitialCamera();
                scanMode = defaultScanMode(*scene);
                renderer.RequestScan(scanMode, scene->WorldFromSensor());
                lidarMoved = false;
                std::puts("Scene reloaded.");
                std::fflush(stdout);
            }
        }

        if (keyPressed(GLFW_KEY_M, meshKeyDown))
        {
            layers.Mesh = !layers.Mesh;
        }
        if (keyPressed(GLFW_KEY_G, splatKeyDown))
        {
            layers.Splats = !layers.Splats;
        }
        if (keyPressed(GLFW_KEY_I, rangeImageKeyDown))
        {
            layers.RangeImage = !layers.RangeImage;
        }
        if (keyPressed(GLFW_KEY_P, timingKeyDown))
        {
            const auto &timings = renderer.LastFrameTimings();
            std::printf("Frame: CPU %.2f ms, GPU %.2f ms (draw %.2f ms, last splat cull and sort %.2f ms).\n",
                        frameSeconds * 1000.0, timings.FrameMilliseconds, timings.DrawMilliseconds,
                        timings.SplatSortMilliseconds);
            std::fflush(stdout);
        }

        if (keyPressed(GLFW_KEY_C, followKeyDown))
        {
            followLidar = !followLidar;
        }

        lidarMoved = UpdateLidar(*window, deltaSeconds, scene->Sensor()) || lidarMoved;
        if (followLidar)
        {
            FollowLidar(scene->WorldFromSensor(), scene->ScanGeometry().Info().Origin, camera);
        }
        const auto previousScanMode = scanMode;
        const bool hasGaussians = scene->ScanGeometry().Info().GaussianBlasCount != 0;
        if (glfwGetKey(window.get(), GLFW_KEY_1) == GLFW_PRESS)
        {
            scanMode = SceneMode::Mesh;
        }
        else if (hasGaussians && glfwGetKey(window.get(), GLFW_KEY_2) == GLFW_PRESS)
        {
            scanMode = SceneMode::Gaussian;
        }
        else if (hasGaussians && glfwGetKey(window.get(), GLFW_KEY_3) == GLFW_PRESS)
        {
            scanMode = SceneMode::Hybrid;
        }
        if (keyPressed(GLFW_KEY_T, timerKeyDown))
        {
            timedScan = !timedScan;
            nextScanTime = now;
            std::puts(timedScan ? "Timed scans enabled." : "Timed scans disabled.");
            std::fflush(stdout);
        }
        const bool scanDue = (timedScan || lidarMoved) && now >= nextScanTime;
        if (keyPressed(GLFW_KEY_R, scanKeyDown) || scanDue || scanMode != previousScanMode)
        {
            renderer.RequestScan(scanMode, scene->WorldFromSensor());
        }
        const bool scanned = renderer.DrawFrame({static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)},
                                                camera, *scene, layers);
        if (scanned)
        {
            nextScanTime = now + scanIntervalSeconds;
            lidarMoved = false;
        }

        ++titleFrames;
        if (now - titleTime >= titleIntervalSeconds)
        {
            UpdateTitle(*window, renderer.LatestScan(), renderer.LastFrameTimings(), titleFrames / (now - titleTime));
            titleTime = now;
            titleFrames = 0;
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
