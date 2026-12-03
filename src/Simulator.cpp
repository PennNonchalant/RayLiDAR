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
#include <stdexcept>
#include <utility>

namespace raylidar
{
namespace
{
using Clock = std::chrono::steady_clock;

double MillisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename A, typename B> constexpr bool SameValue(A a, B b)
{
    return static_cast<int>(a) == static_cast<int>(b);
}

static_assert(SameValue(SceneMode::Mesh, simulation::ScanMode::Mesh) &&
              SameValue(SceneMode::Gaussian, simulation::ScanMode::Gaussian) &&
              SameValue(SceneMode::Hybrid, simulation::ScanMode::Hybrid));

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

} // namespace

struct ScanScene::Impl
{
    Impl(const vulkan::VulkanContext &context, const simulation::ScanSceneDescription &description, SceneInfo info,
         std::vector<std::uint8_t> untrustedTriangles)
        : Geometry(context, description), Info(info), UntrustedTriangles(std::move(untrustedTriangles))
    {
        Info.AsBuildMilliseconds = Geometry.AsBuildMilliseconds();
        if (const auto *gaussians = Geometry.Gaussians())
        {
            Info.GaussianBlasCount = gaussians->BlasCount();
            Info.GaussiansPerBatch = gaussians->GaussiansPerBatch();
        }
    }

    simulation::ScanScene Geometry;
    SceneInfo Info;
    std::vector<std::uint8_t> UntrustedTriangles;
};

ScanScene::ScanScene(std::unique_ptr<Impl> impl) : m_impl(std::move(impl))
{
}

ScanScene::~ScanScene() = default;
ScanScene::ScanScene(ScanScene &&other) noexcept = default;
ScanScene &ScanScene::operator=(ScanScene &&other) noexcept = default;

const SceneInfo &ScanScene::Info() const noexcept
{
    return m_impl->Info;
}

std::span<const std::uint8_t> ScanScene::UntrustedTriangles() const noexcept
{
    return m_impl->UntrustedTriangles;
}

struct Simulator::Impl
{
    explicit Impl(const ScanConfig &config)
        : GpuRayGeneration(config.PreferGpuRayGeneration && std::filesystem::is_regular_file(config.RayGenShader)),
          TracesGaussians(!config.GaussianShader.empty()), Sensor(ToSensorDescription(config.Sensor)),
          Recorder(Context, Sensor,
                   {.MeshShader = config.MeshShader,
                    .GaussianShader = config.GaussianShader,
                    .RayGenShader = GpuRayGeneration ? config.RayGenShader : std::filesystem::path{},
                    .GaussianOptions = {config.HitBatchSize, config.CandidateAlphaBound, config.PrefixAlphaBound,
                                        config.TMaxBound},
                    .MaxRayCount = Sensor.RayCount(),
                    .GaussianRaysPerDispatch = config.GaussianRaysPerDispatch,
                    .AlphaThreshold = config.AlphaThreshold}),
          Readback(Context, Recorder, Sensor)
    {
    }

    bool GpuRayGeneration;
    bool TracesGaussians;
    simulation::LidarSensor Sensor;
    vulkan::VulkanContext Context;
    simulation::LidarSimulator Recorder;
    simulation::LidarScanReadback Readback;
};

Simulator::Simulator(const ScanConfig &config) : m_impl(std::make_unique<Impl>(config))
{
}

Simulator::~Simulator() = default;
Simulator::Simulator(Simulator &&) noexcept = default;
Simulator &Simulator::operator=(Simulator &&) noexcept = default;

ScanScene Simulator::LoadScene(const SceneDescription &description)
{
    const auto start = Clock::now();
    const auto mesh =
        description.MeshPath.empty() ? simulation::MeshData{} : simulation::PlyIO::LoadMesh(description.MeshPath);
    auto gaussians = description.GaussianPath.empty()
                         ? simulation::GaussianData{}
                         : simulation::PlyIO::LoadGaussians(description.GaussianPath, description.PruneGaussians);
    const auto origin = [&] {
        if (description.Origin)
        {
            return *description.Origin;
        }
        if (!description.MeshPath.empty())
        {
            return simulation::BoundingBoxCenter(mesh.Positions);
        }
        return simulation::BoundingBoxCenter(gaussians.Splats);
    }();
    const auto positions = simulation::ToLocalFloat(mesh.Positions, origin);
    simulation::ShiftGaussians(gaussians.Splats, origin);

    SceneInfo info{
        .Origin = origin,
        .MeshVertexCount = positions.size(),
        .MeshTriangleCount = mesh.Indices.size() / 3,
        .GaussianInput = gaussians.Stats.Input,
        .GaussianCount = gaussians.Splats.size(),
        .GaussiansRemovedForOpacity = gaussians.Stats.RemovedOpacity,
        .GaussiansRemovedForScale = gaussians.Stats.RemovedScale,
        .LoadMilliseconds = MillisecondsSince(start),
    };
    simulation::TriangleTrustResult trust;
    if (!mesh.Indices.empty() && !gaussians.Splats.empty())
    {
        const auto trustStart = Clock::now();
        trust = simulation::FindUntrustedTriangles(positions, mesh.Indices, gaussians.Splats);
        info.UntrustedTriangleCount = trust.UntrustedCount;
        info.TrianglesWithoutNearbySplats = trust.NoNearbySplatCount;
        info.TrustMilliseconds = MillisecondsSince(trustStart);
    }

    const rt::MeshDescription meshDescription{positions, mesh.Indices};
    const rt::MeshInstanceDescription instance{};
    simulation::ScanSceneDescription build;
    if (!mesh.Indices.empty())
    {
        build.Mesh = rt::MeshSceneDescription{std::span(&meshDescription, 1), std::span(&instance, 1)};
    }
    const auto &context = m_impl->Context;
    if (m_impl->TracesGaussians && !description.GaussianPath.empty())
    {
        const bool gpuMortonSupported = !description.GaussianProxyShader.empty() && context.SupportsGpuMorton();
        info.GpuMorton =
            description.GaussianBlasGroupSizeLog2 != 0 && description.GpuMorton.value_or(gpuMortonSupported);
        if (info.GpuMorton && !gpuMortonSupported)
        {
            throw std::invalid_argument("GPU Morton requires GPU proxy generation and Vulkan GPU Morton support");
        }
        build.Gaussians = rt::GaussianSceneDescription{
            .Gaussians = gaussians.Splats,
            .SigmaCutoff = description.SigmaCutoff,
            .BlasGroupSizeLog2 = description.GaussianBlasGroupSizeLog2,
            .ProxyShader = description.GaussianProxyShader,
            .GpuMorton = info.GpuMorton,
        };
    }

    const auto buildStart = Clock::now();
    auto scene = std::make_unique<ScanScene::Impl>(context, build, info, std::move(trust.Untrusted));
    scene->Info.BuildMilliseconds = MillisecondsSince(buildStart);
    return ScanScene(std::move(scene));
}

ScanResult Simulator::Scan(const ScanScene &scene, SceneMode mode, const Pose &worldFromSensor)
{
    const auto start = Clock::now();
    auto &impl = *m_impl;
    const auto pose = simulation::ToLocalTransform(worldFromSensor, scene.Info().Origin);
    const auto traceMode = static_cast<simulation::ScanMode>(mode);
    const auto &geometry = scene.m_impl->Geometry;
    double generate = 0.0;
    auto result = [&] {
        if (impl.GpuRayGeneration)
        {
            return impl.Readback.Scan(geometry, traceMode, pose);
        }
        const auto generateStart = Clock::now();
        const auto rays = impl.Sensor.GenerateRays(pose);
        generate = MillisecondsSince(generateStart);
        return impl.Readback.Scan(geometry, traceMode, rays);
    }();
    result.Timings.Generate = generate;
    result.Timings.Total = MillisecondsSince(start);
    result.WorldFromSensor = worldFromSensor;
    result.BeamCount = impl.Sensor.Description().BeamCount;
    result.AzimuthCount = impl.Sensor.Description().AzimuthCount;
    return result;
}

ScanResult Simulator::TraceRays(const ScanScene &scene, SceneMode mode, std::span<const LocalRay> rays)
{
    return m_impl->Readback.Scan(scene.m_impl->Geometry, static_cast<simulation::ScanMode>(mode), rays);
}

std::uint32_t Simulator::RayCount() const noexcept
{
    return m_impl->Sensor.RayCount();
}

bool Simulator::UsesGpuRayGeneration() const noexcept
{
    return m_impl->GpuRayGeneration;
}

std::string_view Simulator::DeviceName() const noexcept
{
    return m_impl->Context.PhysicalDeviceProperties().deviceName.data();
}

void Simulator::WriteFrame(const std::filesystem::path &path, const ScanScene &scene, const ScanResult &sweep,
                           std::uint32_t frameIndex) const
{
    simulation::WriteLidarFrame(path, simulation::MakeLidarFrame(m_impl->Sensor, {frameIndex, sweep.WorldFromSensor},
                                                                 sweep.Hits, scene.UntrustedTriangles()));
}
} // namespace raylidar
