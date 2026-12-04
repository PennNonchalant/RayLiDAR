#include <raylidar/Simulator.h>

#include "rt/GaussianScene.h"
#include "rt/MeshScene.h"
#include "simulation/KittiBundle.h"
#include "simulation/LidarFrame.h"
#include "simulation/LidarScanReadback.h"
#include "simulation/LidarSensor.h"
#include "simulation/LidarSimulator.h"
#include "simulation/PlyIO.h"
#include "simulation/ScanScene.h"
#include "simulation/SceneCoordinates.h"
#include "simulation/TriangleTrust.h"
#include "vulkan/VulkanContext.h"

#include <chrono>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace raylidar
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr const char *kMeshTraceShader = "LidarTrace.spv";
constexpr const char *kRayGenShader = "LidarRayGen.spv";
constexpr const char *kGaussianTraceShader = "GaussianTrace.spv";
constexpr std::size_t kGaussianRaysPerDispatch = 32768;

double MillisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// ---------------------------------------------------------------------------------------------------------------------
// Public <-> internal types. The public enums mirror the internal ones value for value, so they convert with a cast.

template <typename A, typename B> constexpr bool SameValue(A a, B b)
{
    return static_cast<int>(a) == static_cast<int>(b);
}

static_assert(SameValue(SceneMode::Mesh, simulation::ScanMode::Mesh) &&
              SameValue(SceneMode::Gaussian, simulation::ScanMode::Gaussian) &&
              SameValue(SceneMode::Hybrid, simulation::ScanMode::Hybrid));

static_assert(std::is_same_v<std::underlying_type_t<HitSource>, std::underlying_type_t<simulation::HitSource>>);
static_assert(SameValue(HitSource::None, simulation::HitSource::None) &&
              SameValue(HitSource::Mesh, simulation::HitSource::Mesh) &&
              SameValue(HitSource::Gaussian, simulation::HitSource::Gaussian));

static_assert(std::is_same_v<std::underlying_type_t<SurfaceTrust>, std::underlying_type_t<simulation::SurfaceTrust>>);
static_assert(SameValue(SurfaceTrust::Unknown, simulation::SurfaceTrust::Unknown) &&
              SameValue(SurfaceTrust::Trusted, simulation::SurfaceTrust::Trusted) &&
              SameValue(SurfaceTrust::Untrusted, simulation::SurfaceTrust::Untrusted));

template <typename To, typename From> std::vector<To> CastEach(const std::vector<From> &values)
{
    std::vector<To> result;
    result.reserve(values.size());
    for (const auto value : values)
    {
        result.push_back(static_cast<To>(value));
    }
    return result;
}

simulation::LidarSensorDescription ToSensorDescription(const SensorConfig &config)
{
    simulation::LidarSensorDescription description;
    description.BeamCount = config.BeamCount;
    description.AzimuthCount = config.AzimuthCount;
    description.ElevationMinDegrees = config.ElevationMinDegrees;
    description.ElevationMaxDegrees = config.ElevationMaxDegrees;
    description.RangeMin = config.RangeMin;
    description.RangeMax = config.RangeMax;
    return description;
}

ScanTimings ToPublicTimings(const simulation::ScanTimings &timings, double generateMilliseconds)
{
    ScanTimings result;
    result.Generate = generateMilliseconds;
    result.Upload = timings.Upload;
    result.RayGen = timings.RayGen;
    result.Trace = timings.Trace;
    result.CopyHits = timings.CopyHits;
    result.SubmitWait = timings.SubmitWait;
    result.Readback = timings.Readback;
    return result; // Total is measured by the caller around the whole scan.
}

bool NeedsMesh(SceneMode mode)
{
    return mode == SceneMode::Mesh || mode == SceneMode::Hybrid;
}

bool NeedsGaussians(SceneMode mode)
{
    return mode == SceneMode::Gaussian || mode == SceneMode::Hybrid;
}

struct ShaderPaths
{
    std::filesystem::path MeshTrace;     // empty when no mesh is traced
    std::filesystem::path GaussianTrace; // empty when no Gaussians are traced
    std::filesystem::path RayGen;        // empty when rays are generated on the CPU
};

ShaderPaths FindShaders(const SimulatorConfig &config, const std::filesystem::path &meshTraceShader)
{
    ShaderPaths shaders;
    if (NeedsMesh(config.Mode))
    {
        shaders.MeshTrace = meshTraceShader;
    }
    if (NeedsGaussians(config.Mode))
    {
        shaders.GaussianTrace = config.ShaderDirectory / kGaussianTraceShader;
    }

    // Optional: without this shader, Mesh mode generates rays on the CPU.
    const auto rayGenShader = meshTraceShader.parent_path() / kRayGenShader;
    if (config.Mode == SceneMode::Mesh && config.PreferGpuRayGeneration &&
        std::filesystem::is_regular_file(rayGenShader))
    {
        shaders.RayGen = rayGenShader;
    }
    return shaders;
}

// ---------------------------------------------------------------------------------------------------------------------
// Scene loading.

// CPU copy of the scene, shifted so that the scene centre is at the origin: float positions then keep sub-millimetre
// precision even when the world coordinates are kilometres from zero. Only needed until the GPU scenes are built.
struct LocalScene
{
    std::array<double, 3> Origin{};
    std::vector<std::array<float, 3>> MeshPositions;
    std::vector<std::uint32_t> MeshIndices;
    std::vector<rt::Gaussian> Gaussians;
};

// Splat centres are float32 in the PLY, so reading them unshifted and shifting afterwards gives exactly the same
// floats as reading them relative to the origin.
std::array<double, 3> GaussianBoundsCenter(std::span<const rt::Gaussian> gaussians)
{
    std::vector<std::array<double, 3>> centers;
    centers.reserve(gaussians.size());
    for (const auto &gaussian : gaussians)
    {
        centers.push_back({gaussian.Center[0], gaussian.Center[1], gaussian.Center[2]});
    }
    return simulation::BoundingBoxCenter(centers);
}

LocalScene LoadLocalScene(const SimulatorConfig &config)
{
    LocalScene scene;

    if (!config.GaussianPath.empty())
    {
        scene.Gaussians = simulation::PlyIO::LoadGaussians(config.GaussianPath, config.PruneGaussians).Splats;
    }

    if (NeedsMesh(config.Mode))
    {
        auto mesh = simulation::PlyIO::LoadMesh(config.MeshPath);
        scene.Origin = simulation::BoundingBoxCenter(mesh.Positions);
        scene.MeshPositions = simulation::ToLocalFloat(mesh.Positions, scene.Origin);
        scene.MeshIndices = std::move(mesh.Indices);
    }
    else
    {
        scene.Origin = GaussianBoundsCenter(scene.Gaussians);
    }

    simulation::ShiftGaussians(scene.Gaussians, scene.Origin);
    return scene;
}

// ---------------------------------------------------------------------------------------------------------------------
// Output.

ScanOutput MakeScanOutput(const simulation::LidarSensor &sensor, const std::array<double, 3> &origin,
                          std::span<const std::uint8_t> untrustedTriangles, const Pose &worldFromSensor,
                          const simulation::ScanResult &scan)
{
    auto frame =
        simulation::MakeLidarFrame(sensor, simulation::VelodynePose{0, worldFromSensor}, scan.Hits, untrustedTriangles);

    ScanOutput output;
    output.Points.reserve(scan.Points.size());
    for (const auto &point : scan.Points)
    {
        output.Points.push_back({point[0] + origin[0], point[1] + origin[1], point[2] + origin[2]});
    }

    output.Ranges = std::move(frame.Ranges);
    output.SensorPoints = std::move(frame.Points);
    output.Sources = CastEach<HitSource>(frame.Sources);
    output.Trust = CastEach<SurfaceTrust>(frame.Trust);
    output.WorldFromSensor = worldFromSensor;
    output.BeamCount = frame.BeamCount;
    output.AzimuthCount = frame.AzimuthCount;
    return output;
}
} // namespace

// -------------------------------------------------------------------------------------------------------------------------

struct Simulator::Impl
{
    Impl(const SimulatorConfig &config, const ShaderPaths &shaders)
        : Mode(config.Mode), Sensor(ToSensorDescription(config.Sensor)),
          Scene(BuildScene(config, shaders.GaussianTrace)),
          Recorder(Context, Sensor,
                   {.MeshShader = shaders.MeshTrace,
                    .GaussianShader = shaders.GaussianTrace,
                    .RayGenShader = shaders.RayGen,
                    .MaxRayCount = Sensor.RayCount(),
                    .GaussianRaysPerDispatch = kGaussianRaysPerDispatch,
                    .AlphaThreshold = config.Gaussian.AlphaThreshold}),
          Readback(Context, Recorder, Sensor), GpuRayGeneration(!shaders.RayGen.empty())
    {
    }

    simulation::ScanScene BuildScene(const SimulatorConfig &config, const std::filesystem::path &gaussianTraceShader)
    {
        const auto scene = LoadLocalScene(config);
        Origin = scene.Origin;

        const bool hasMesh = !scene.MeshIndices.empty();

        // Ground-truth-free trust labels: where the mesh and the Gaussians disagree.
        if (hasMesh && !scene.Gaussians.empty())
        {
            UntrustedTriangles =
                simulation::FindUntrustedTriangles(scene.MeshPositions, scene.MeshIndices, scene.Gaussians).Untrusted;
        }

        const rt::MeshDescription mesh{scene.MeshPositions, scene.MeshIndices};
        const rt::MeshInstanceDescription instance{};
        simulation::ScanSceneDescription description;
        if (hasMesh)
        {
            description.Mesh = rt::MeshSceneDescription{std::span(&mesh, 1), std::span(&instance, 1)};
        }

        if (NeedsGaussians(Mode))
        {
            const auto proxyShader = gaussianTraceShader.parent_path() / rt::kGaussianProxyShader;
            description.Gaussians = rt::GaussianSceneDescription{
                .Gaussians = scene.Gaussians,
                .SigmaCutoff = config.Gaussian.SigmaCutoff,
                .ProxyShader = std::filesystem::is_regular_file(proxyShader) ? proxyShader : std::filesystem::path{},
            };
        }

        return simulation::ScanScene(Context, description);
    }

    SceneMode Mode;
    simulation::LidarSensor Sensor;
    std::array<double, 3> Origin{};
    std::vector<std::uint8_t> UntrustedTriangles; // one per mesh triangle; empty without Gaussians

    vulkan::VulkanContext Context;
    simulation::ScanScene Scene;
    simulation::LidarSimulator Recorder;
    simulation::LidarScanReadback Readback;
    bool GpuRayGeneration = false;
};

Simulator::Simulator(const SimulatorConfig &config)
{
    m_impl = std::make_unique<Impl>(config, FindShaders(config, config.ShaderDirectory / kMeshTraceShader));
}

Simulator::Simulator(const std::filesystem::path &meshPath, const std::filesystem::path &traceShaderPath,
                     const SensorConfig &sensor)
{
    SimulatorConfig config;
    config.Mode = SceneMode::Mesh;
    config.MeshPath = meshPath;
    config.ShaderDirectory = traceShaderPath.parent_path();
    config.Sensor = sensor;
    config.PreferGpuRayGeneration = false;
    m_impl = std::make_unique<Impl>(config, FindShaders(config, traceShaderPath));
}

Simulator::~Simulator() = default;

Simulator::Simulator(Simulator &&) noexcept = default;

Simulator &Simulator::operator=(Simulator &&) noexcept = default;

ScanOutput Simulator::Scan(const Pose &worldFromSensor)
{
    const auto start = Clock::now();
    auto &impl = *m_impl;
    const auto sensorToWorld = simulation::ToLocalTransform(worldFromSensor, impl.Origin);

    const auto mode = static_cast<simulation::ScanMode>(impl.Mode);
    double generateMilliseconds = 0.0;
    const auto scan = [&] {
        if (impl.GpuRayGeneration)
        {
            return impl.Readback.Scan(impl.Scene, mode, sensorToWorld);
        }
        const auto generateStart = Clock::now();
        const auto rays = impl.Sensor.GenerateRays(sensorToWorld);
        generateMilliseconds = MillisecondsSince(generateStart);
        return impl.Readback.Scan(impl.Scene, mode, rays);
    }();
    auto output = MakeScanOutput(impl.Sensor, impl.Origin, impl.UntrustedTriangles, worldFromSensor, scan);
    output.Timings = ToPublicTimings(scan.Timings, generateMilliseconds);
    output.Timings.Total = MillisecondsSince(start);
    return output;
}

std::uint32_t Simulator::RayCount() const noexcept
{
    return m_impl->Sensor.RayCount();
}

SceneMode Simulator::Mode() const noexcept
{
    return m_impl->Mode;
}

bool Simulator::UsesGpuRayGeneration() const noexcept
{
    return m_impl->GpuRayGeneration;
}

void Simulator::WriteFrame(const std::filesystem::path &path, const ScanOutput &output, std::uint32_t frameIndex)
{
    simulation::LidarFrame frame;
    frame.Frame = frameIndex;
    frame.BeamCount = output.BeamCount;
    frame.AzimuthCount = output.AzimuthCount;
    frame.WorldFromSensor = output.WorldFromSensor;
    frame.Ranges = output.Ranges;
    frame.Points = output.SensorPoints;
    frame.Sources = CastEach<simulation::HitSource>(output.Sources);
    frame.Trust = CastEach<simulation::SurfaceTrust>(output.Trust);
    simulation::WriteLidarFrame(path, frame); // checks that every per-ray array has one entry per ray
}
} // namespace raylidar
