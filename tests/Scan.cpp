#include <raylidar/Simulator.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace
{
namespace rl = raylidar;
using rl::SceneMode;
using rl::TraceHitSource;

constexpr rl::Pose kIdentity{{
    {1.0, 0.0, 0.0, 0.0},
    {0.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 0.0, 1.0},
}};
constexpr std::uint32_t kAzimuthCount = 8;
constexpr std::array kModes{SceneMode::Mesh, SceneMode::Gaussian, SceneMode::Hybrid};

void Check(bool condition, const char *message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void WriteMesh(const std::filesystem::path &path)
{
    const std::array<std::array<float, 3>, 4> vertices{{
        {10.0f, -2.0f, -2.0f},
        {10.0f, 2.0f, -2.0f},
        {10.0f, 2.0f, 2.0f},
        {10.0f, -2.0f, 2.0f},
    }};
    const std::array<std::array<std::int32_t, 3>, 2> faces{{{0, 1, 2}, {0, 2, 3}}};
    std::ofstream file(path, std::ios::binary);
    file << "ply\nformat binary_little_endian 1.0\n"
         << "element vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
         << "element face 2\nproperty list uchar int vertex_indices\nend_header\n";
    file.write(reinterpret_cast<const char *>(vertices.data()), sizeof(vertices));
    for (const auto &face : faces)
    {
        file.put(3);
        file.write(reinterpret_cast<const char *>(face.data()), sizeof(face));
    }
    Check(static_cast<bool>(file), "Could not write the mesh fixture.");
}

void WriteGaussians(const std::filesystem::path &path)
{
    std::ofstream file(path, std::ios::binary);
    file << "ply\nformat binary_little_endian 1.0\nelement vertex 2\n";
    for (const auto *name : {"x", "y", "z", "opacity", "scale_0", "scale_1", "rot_0", "rot_1", "rot_2", "rot_3"})
    {
        file << "property float " << name << '\n';
    }
    file << "end_header\n";
    const float halfRoot = std::sqrt(0.5f);
    const float logScale = std::log(0.5f);
    for (const float y : {0.0f, 8.0f})
    {
        const std::array record{8.0f, y, 0.0f, 5.0f, logScale, logScale, halfRoot, 0.0f, halfRoot, 0.0f};
        file.write(reinterpret_cast<const char *>(record.data()), sizeof(record));
    }
    Check(static_cast<bool>(file), "Could not write the Gaussian fixture.");
}

void CheckHit(const rl::TraceHit &hit, TraceHitSource source, float range)
{
    Check(hit.Source == source, "Unexpected hit source.");
    if (source != TraceHitSource::None)
    {
        Check(std::abs(hit.T - range) < 1.0e-3f, "Unexpected hit distance.");
    }
    if (source == TraceHitSource::Mesh)
    {
        Check(hit.PrimitiveId < 2, "Unexpected mesh primitive ID.");
    }
}

void CheckExplicitRays(rl::Simulator &simulator, const rl::ScanScene &scene, SceneMode mode)
{
    const rl::LocalRay forward{.Origin = {1.0f, 0.0f, 0.0f}, .Direction = {1.0f, 0.0f, 0.0f}};
    auto beside = forward;
    beside.Origin[1] = 8.0f;
    auto backwards = forward;
    backwards.Direction[0] = -1.0f;
    auto shortRay = forward;
    shortRay.TMax = 4.0f;
    auto late = forward;
    late.TMin = 6.0f;
    auto beforeMesh = forward;
    beforeMesh.TMax = 6.0f;
    auto pastBoth = forward;
    pastBoth.TMin = 8.0f;
    const std::array rays{forward, beside, backwards, shortRay, late, beforeMesh, pastBoth, forward, beside};
    constexpr std::array meshRanges{7.0f, -1.0f, -1.0f, -1.0f, 7.0f, -1.0f, -1.0f, 7.0f, -1.0f};
    constexpr std::array gaussianRanges{5.0f, 5.0f, -1.0f, -1.0f, -1.0f, 5.0f, -1.0f, 5.0f, 5.0f};

    const auto result = simulator.TraceRays(scene, mode, rays);
    Check(result.Hits.size() == rays.size() && result.Timings.RayGen == 0.0, "Unexpected explicit scan result.");
    std::size_t points = 0;
    for (std::size_t index = 0; index < rays.size(); ++index)
    {
        const auto &hit = result.Hits[index];
        if (mode != SceneMode::Gaussian && meshRanges[index] >= 0.0f)
        {
            CheckHit(hit, TraceHitSource::Mesh, meshRanges[index]);
            ++points;
        }
        else if (mode != SceneMode::Mesh && gaussianRanges[index] >= 0.0f)
        {
            CheckHit(hit, TraceHitSource::Gaussian, gaussianRanges[index]);
            ++points;
        }
        else
        {
            CheckHit(hit, TraceHitSource::None, 0.0f);
        }
    }
    Check(result.Points.size() == points, "Explicit scans must return one point per hit.");
}

void CheckSweep(const rl::ScanResult &sweep, SceneMode mode)
{
    Check(sweep.WorldFromSensor == kIdentity && sweep.BeamCount == 1 && sweep.AzimuthCount == kAzimuthCount &&
              sweep.Hits.size() == kAzimuthCount,
          "Unexpected sweep shape or pose.");
    Check(sweep.Timings.Trace == sweep.Timings.MeshTrace + sweep.Timings.GaussianTrace, "Unexpected pass timings.");
    const bool gaussianOnly = mode == SceneMode::Gaussian;
    CheckHit(sweep.Hits[0], gaussianOnly ? TraceHitSource::Gaussian : TraceHitSource::Mesh,
             gaussianOnly ? 8.0f : 10.0f);
    CheckHit(sweep.Hits[1], mode == SceneMode::Mesh ? TraceHitSource::None : TraceHitSource::Gaussian,
             std::sqrt(128.0f));
    for (std::size_t index = 2; index < sweep.Hits.size(); ++index)
    {
        CheckHit(sweep.Hits[index], TraceHitSource::None, 0.0f);
    }
    Check(sweep.Points.size() == (mode == SceneMode::Mesh ? 1u : 2u), "Unexpected sweep point count.");
}

void CheckFrame(const std::filesystem::path &path)
{
    std::ifstream file(path, std::ios::binary);
    std::array<char, 4> magic{};
    std::array<std::uint32_t, 4> header{};
    file.read(magic.data(), magic.size());
    file.read(reinterpret_cast<char *>(header.data()), sizeof(header));
    Check(magic == std::array{'R', 'L', 'F', 'R'} && header == std::array{1u, 7u, 1u, kAzimuthCount},
          "Unexpected RLF header.");

    file.seekg(128);
    std::array<float, kAzimuthCount> ranges{};
    file.read(reinterpret_cast<char *>(ranges.data()), sizeof(ranges));
    file.seekg(3 * sizeof(ranges), std::ios::cur);
    std::array<std::uint8_t, kAzimuthCount> sources{};
    std::array<std::uint8_t, kAzimuthCount> trust{};
    file.read(reinterpret_cast<char *>(sources.data()), sizeof(sources));
    file.read(reinterpret_cast<char *>(trust.data()), sizeof(trust));
    Check(static_cast<bool>(file) && file.peek() == std::char_traits<char>::eof(), "Unexpected RLF payload length.");
    Check(sources == std::array<std::uint8_t, kAzimuthCount>{1, 2} &&
              trust == std::array<std::uint8_t, kAzimuthCount>{2},
          "Unexpected RLF source or trust labels.");
    Check(std::abs(ranges[0] - 10.0f) < 1.0e-3f && std::abs(ranges[1] - std::sqrt(128.0f)) < 1.0e-3f,
          "Unexpected RLF hit distances.");
    for (std::size_t index = 2; index < ranges.size(); ++index)
    {
        Check(ranges[index] == -1.0f, "Unexpected RLF miss distance.");
    }
}

void Run(const std::filesystem::path &shaders)
{
    const std::filesystem::path meshPath = "scan-mesh.ply";
    const std::filesystem::path gaussianPath = "scan-gaussians.ply";
    const std::filesystem::path framePath = "public-scan.rlf";
    WriteMesh(meshPath);
    WriteGaussians(gaussianPath);

    const rl::SceneDescription description{
        .MeshPath = meshPath,
        .GaussianPath = gaussianPath,
        .Origin = std::array{2.0, 0.0, 0.0},
        .GaussianProxyShader = shaders / "GaussianProxy.spv",
    };
    rl::ScanConfig config{
        .Sensor = {.BeamCount = 1,
                   .AzimuthCount = kAzimuthCount,
                   .ElevationMinDegrees = 0.0f,
                   .ElevationMaxDegrees = 0.0f},
        .MeshShader = shaders / "LidarTrace.spv",
        .GaussianShader = shaders / "GaussianTrace.spv",
        .RayGenShader = shaders / "LidarRayGen.spv",
        .GaussianRaysPerDispatch = 4,
    };
    rl::Simulator gpu(config);
    const auto gpuScene = gpu.LoadScene(description);
    config.PreferGpuRayGeneration = false;
    rl::Simulator cpu(config);
    const auto cpuScene = cpu.LoadScene(description);
    Check(gpu.UsesGpuRayGeneration() && !cpu.UsesGpuRayGeneration(), "Unexpected ray generation selection.");
    CheckSweep(gpu.Scan(gpuScene, SceneMode::Hybrid, kIdentity), SceneMode::Hybrid);

    for (const auto mode : kModes)
    {
        CheckExplicitRays(gpu, gpuScene, mode);
        const auto gpuSweep = gpu.Scan(gpuScene, mode, kIdentity);
        CheckSweep(gpuSweep, mode);
        const auto cpuSweep = cpu.Scan(cpuScene, mode, kIdentity);
        CheckSweep(cpuSweep, mode);
        Check(cpuSweep.Timings.RayGen == 0.0, "CPU sweep reported a GPU ray generation pass.");
        if (mode == SceneMode::Hybrid)
        {
            gpu.WriteFrame(framePath, gpuScene, gpuSweep, 7);
            CheckFrame(framePath);
        }
    }

    std::filesystem::remove(framePath);
    std::filesystem::remove(gaussianPath);
    std::filesystem::remove(meshPath);
}
} // namespace

int main(int, char **argv)
{
    try
    {
        Run(argv[1]);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
