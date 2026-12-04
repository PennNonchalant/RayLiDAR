#include <raylidar/Simulator.h>
#include <raylidar/Vulkan.h>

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

#include <algorithm>
#include <chrono>
#include <cmath>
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

float MeshRadius(std::span<const std::array<float, 3>> positions)
{
    float radiusSquared = 0.0f;
    for (const auto &[x, y, z] : positions)
    {
        radiusSquared = std::max(radiusSquared, x * x + y * y + z * z);
    }
    return std::sqrt(radiusSquared);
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
    std::vector<std::array<std::uint8_t, 3>> VertexColors;
    float Radius = 0.0f;
    std::vector<std::array<float, 3>> SplatColors;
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

MeshGeometryView ScanScene::MeshGeometry() const
{
    const auto geometry = m_impl->Geometry.Mesh()->Geometry(0);
    return {geometry.VertexBuffer.Handle(), geometry.IndexBuffer.Handle(), geometry.VertexOffset, geometry.IndexOffset,
            geometry.VertexCount,           geometry.IndexCount,           m_impl->VertexColors,  m_impl->Radius};
}

GaussianGeometryView ScanScene::GaussianGeometry() const
{
    const auto &gaussians = *m_impl->Geometry.Gaussians();
    return {gaussians.GaussianBuffer().Handle(), gaussians.GaussianCount(), m_impl->SplatColors};
}

struct Simulator::Impl
{
    Impl(const ScanConfig &config, std::unique_ptr<vulkan::VulkanContext> ownedContext,
         const vulkan::VulkanContext *borrowedContext)
        : GpuRayGeneration(config.PreferGpuRayGeneration && std::filesystem::is_regular_file(config.RayGenShader)),
          TracesGaussians(!config.GaussianShader.empty()), Sensor(ToSensorDescription(config.Sensor)),
          OwnedContext(std::move(ownedContext)), Context(borrowedContext ? *borrowedContext : *OwnedContext),
          Recorder(Context, Sensor,
                   {.MeshShader = config.MeshShader,
                    .GaussianShader = config.GaussianShader,
                    .RayGenShader = GpuRayGeneration ? config.RayGenShader : std::filesystem::path{},
                    .GaussianOptions = {config.HitBatchSize, config.CandidateAlphaBound, config.PrefixAlphaBound,
                                        config.TMaxBound},
                    .MaxRayCount = Sensor.RayCount(),
                    .GaussianRaysPerDispatch = config.GaussianRaysPerDispatch,
                    .AlphaThreshold = config.AlphaThreshold})
    {
    }

    simulation::LidarScanReadback &CpuReadback()
    {
        if (!Readback)
        {
            Readback.emplace(Context, Recorder, Sensor);
        }
        return *Readback;
    }

    bool GpuRayGeneration;
    bool TracesGaussians;
    simulation::LidarSensor Sensor;
    std::unique_ptr<vulkan::VulkanContext> OwnedContext;
    const vulkan::VulkanContext &Context;
    simulation::LidarSimulator Recorder;
    std::optional<simulation::LidarScanReadback> Readback;
};

Simulator::Simulator(const ScanConfig &config)
    : m_impl(std::make_unique<Impl>(config, std::make_unique<vulkan::VulkanContext>(), nullptr))
{
    m_impl->CpuReadback();
}

Simulator::Simulator(const vulkan::VulkanContext &context, const ScanConfig &config)
    : m_impl(std::make_unique<Impl>(config, nullptr, &context))
{
}

Simulator::~Simulator() = default;
Simulator::Simulator(Simulator &&) noexcept = default;
Simulator &Simulator::operator=(Simulator &&) noexcept = default;

ScanScene Simulator::LoadScene(const SceneDescription &description)
{
    const auto start = Clock::now();
    auto mesh =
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
    if (description.ComputeTriangleTrust && !mesh.Indices.empty() && !gaussians.Splats.empty())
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
        build.Mesh = rt::MeshSceneDescription{std::span(&meshDescription, 1), std::span(&instance, 1),
                                              description.EnableMeshDrawing};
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
    if (description.EnableMeshDrawing)
    {
        scene->VertexColors = std::move(mesh.VertexColors);
        scene->Radius = MeshRadius(positions);
    }
    if (description.EnableGaussianDrawing)
    {
        scene->SplatColors = std::move(gaussians.Colors);
    }
    return ScanScene(std::move(scene));
}

ScanResult Simulator::Scan(const ScanScene &scene, SceneMode mode, const Pose &worldFromSensor)
{
    const auto start = Clock::now();
    auto &impl = *m_impl;
    const auto pose = simulation::ToLocalTransform(worldFromSensor, scene.Info().Origin);
    const auto &geometry = scene.m_impl->Geometry;
    double generate = 0.0;
    auto result = [&] {
        if (impl.GpuRayGeneration)
        {
            return impl.CpuReadback().Scan(geometry, mode, pose);
        }
        const auto generateStart = Clock::now();
        const auto rays = impl.Sensor.GenerateRays(pose);
        generate = MillisecondsSince(generateStart);
        return impl.CpuReadback().Scan(geometry, mode, rays);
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
    return m_impl->CpuReadback().Scan(scene.m_impl->Geometry, mode, rays);
}

GpuScanView Simulator::RecordScan(const vk::raii::CommandBuffer &commands, const ScanScene &scene, SceneMode mode,
                                  const Pose &worldFromSensor)
{
    const auto pose = simulation::ToLocalTransform(worldFromSensor, scene.Info().Origin);
    return m_impl->Recorder.RecordScan(commands, scene.m_impl->Geometry, mode, pose);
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
