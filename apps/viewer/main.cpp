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
constexpr const char *kHelpText =
    "Camera: hold the right mouse button to look around, W/A/S/D to move, Q/E to go down/up, Shift to go faster\n"
    "LiDAR:  arrow keys to drive and turn, Page Up/Down to raise/lower, Shift to go faster; it rescans as it moves\n"
    "Scan:   1 Mesh, 2 Gaussian, 3 Hybrid, R to scan now, T for timed scans\n"
    "View:   M mesh, G Gaussian splats, I range image, C follow the LiDAR, V/Shift+V next/previous training view\n"
    "Other:  Home to reset the LiDAR and camera, F5 to reload, P for timings, H for this help, Esc to quit";

bool ShiftDown(GLFWwindow &window)
{
    return glfwGetKey(&window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
           glfwGetKey(&window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
}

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

    constexpr double metersPerSecond = 5.0;
    constexpr double fastMetersPerSecond = 15.0;
    lidar.MoveForward(travel * (ShiftDown(window) ? fastMetersPerSecond : metersPerSecond) * deltaSeconds);

    constexpr double liftMetersPerSecond = 2.0;
    lidar.MoveUp(lift * liftMetersPerSecond * deltaSeconds);
    return turn != 0 || travel != 0 || lift != 0;
}

void FollowLidar(const Pose &worldFromSensor, const std::array<double, 3> &origin, Camera &camera)
{
    constexpr double followDistance = 3.0;
    constexpr float followPitchDegrees = -7.0f;
    const double yaw = std::atan2(worldFromSensor[1][0], worldFromSensor[0][0]);
    camera.Position = glm::vec3(worldFromSensor[0][3] - origin[0] - followDistance * std::cos(yaw),
                                worldFromSensor[1][3] - origin[1] - followDistance * std::sin(yaw),
                                worldFromSensor[2][3] - origin[2]);
    camera.Yaw = static_cast<float>(yaw);
    camera.Pitch = glm::radians(followPitchDegrees);
}

void UpdateTitle(GLFWwindow &window, const std::optional<ScanFrame> &scan, const FrameTimings &timings,
                 double framesPerSecond, bool followLidar)
{
    std::array<char, 192> title{};
    const char *follow = followLidar ? " | following the LiDAR" : "";
    if (scan)
    {
        std::snprintf(title.data(), title.size(), "RayLiDAR Viewer | %s scan %.1f ms | %.0f fps%s | H for help",
                      kScanModeNames[static_cast<std::size_t>(scan->Mode)], timings.ScanMilliseconds, framesPerSecond,
                      follow);
    }
    else
    {
        std::snprintf(title.data(), title.size(), "RayLiDAR Viewer | %.0f fps%s | H for help", framesPerSecond, follow);
    }
    glfwSetWindowTitle(&window, title.data());
}

void RunViewer(const std::filesystem::path &sceneFile)
{
    const GlfwSession glfw;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    constexpr double windowScreenFraction = 0.8;
    int workX = 0;
    int workY = 0;
    int workWidth = 0;
    int workHeight = 0;
    glfwGetMonitorWorkarea(glfwGetPrimaryMonitor(), &workX, &workY, &workWidth, &workHeight);
    const int windowWidth = static_cast<int>(workWidth * windowScreenFraction);
    const int windowHeight = static_cast<int>(workHeight * windowScreenFraction);
    const std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window(
        glfwCreateWindow(windowWidth, windowHeight, "RayLiDAR Viewer", nullptr, nullptr), glfwDestroyWindow);
    if (!window)
    {
        throw std::runtime_error("Could not create the Viewer window.");
    }
    glfwSetWindowPos(window.get(), workX + (workWidth - windowWidth) / 2, workY + (workHeight - windowHeight) / 2);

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
    bool viewKeyDown = false;
    bool resetKeyDown = false;
    bool helpKeyDown = false;
    std::optional<std::size_t> trainingView;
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
    std::puts(kHelpText);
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
                trainingView.reset();
                std::puts("Scene reloaded.");
                std::fflush(stdout);
            }
        }

        if (glfwGetKey(window.get(), GLFW_KEY_ESCAPE) == GLFW_PRESS)
        {
            glfwSetWindowShouldClose(window.get(), GLFW_TRUE);
        }
        if (keyPressed(GLFW_KEY_H, helpKeyDown))
        {
            std::puts(kHelpText);
            std::fflush(stdout);
        }
        if (keyPressed(GLFW_KEY_HOME, resetKeyDown))
        {
            scene->ResetSensor();
            camera = scene->InitialCamera();
            followLidar = false;
            layers.LidarMarker = true;
            trainingView.reset();
            renderer.RequestScan(scanMode, scene->WorldFromSensor());
            lidarMoved = false;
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

        const auto &trainingViews = scene->TrainingViews();
        if (keyPressed(GLFW_KEY_V, viewKeyDown) && !trainingViews.empty())
        {
            const auto count = trainingViews.size();
            const bool backward = ShiftDown(*window);
            trainingView =
                trainingView ? (*trainingView + (backward ? count - 1 : 1)) % count : (backward ? count - 1 : 0);
            const auto &view = trainingViews[*trainingView];
            camera = view.View;
            followLidar = false;
            layers.LidarMarker = true;
            std::printf("Training camera view of frame %u.\n", view.Frame);
            std::fflush(stdout);
        }
        if (keyPressed(GLFW_KEY_C, followKeyDown))
        {
            followLidar = !followLidar;
            layers.LidarMarker = !followLidar;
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
            UpdateTitle(*window, renderer.LatestScan(), renderer.LastFrameTimings(), titleFrames / (now - titleTime),
                        followLidar);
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
