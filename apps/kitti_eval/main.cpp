#include "Report.h"

#include <raylidar/Simulator.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{
namespace fs = std::filesystem;
namespace kitti = raylidar::kitti;
namespace sim = raylidar::simulation;

using Clock = std::chrono::steady_clock;

enum class Mode
{
    Mesh,
    Gaussian,
    Hybrid,
    Compare,
};

struct Options
{
    Mode RunMode = Mode::Mesh;
    raylidar::ScanConfig Scan;
    raylidar::SceneDescription Scene;
    fs::path MeshBundle;
    fs::path GaussianBundle;
    fs::path OutputDirectory;
    bool GpuGaussianProxy = true;
};

void PrintUsage(std::ostream &out)
{
    out << "Usage: raylidar_kitti_eval --mesh <LidarTrace.spv> <bundle_dir> [output_dir] [options]\n"
        << "       raylidar_kitti_eval --gaussian <GaussianTrace.spv> <bundle_dir> <sigma_cutoff> <alpha_threshold>"
           " [output_dir] [options]\n"
        << "       raylidar_kitti_eval <--hybrid|--compare> <LidarTrace.spv> <GaussianTrace.spv> <mesh_bundle>"
           " <gaussian_bundle> <sigma_cutoff> <alpha_threshold> [output_dir] [options]\n"
        << "  --ray-gen <cpu|gpu>             sweep ray generation (default gpu)\n"
        << "                                 gpu uses LidarRayGen.spv beside the first trace shader\n"
        << "Gaussian options (--gaussian, --hybrid, --compare):\n"
        << "  --hit-batch-size <K>            batch size (default " << raylidar::ScanConfig{}.HitBatchSize << ")\n"
        << "  --gaussian-blas <log2|single>   single (default) or 0 for one BLAS, positive log2 for Morton groups\n"
        << "  --gaussian-proxy <cpu|gpu>     triangle proxy generation (default gpu)\n"
        << "                                 gpu uses GaussianProxy.spv beside GaussianTrace.spv\n"
        << "  --gaussian-morton <cpu|gpu>    grouped BLAS Morton encoding and sort (default gpu when supported)\n"
        << "                                 gpu requires GPU proxies, single skips Morton\n"
        << "  --gaussian-chunk-size <log2>    0 for no user limit (default), positive log2 for 2^log2 rays\n"
        << "                                 per GPU dispatch window over the original ray indices\n"
        << "  --gaussian-prune <on|off>       drop weak/oversized splats at load time (default on)\n"
        << "  --tmax-bound <on|off>           toggle all dynamic TMax bounds (default on, off overrides alpha flags)\n"
        << "  --candidate-alpha-bound <on|off> tighten using a single candidate (default on)\n"
        << "  --prefix-alpha-bound <on|off>    tighten using a candidate prefix (default on)\n";
}

std::optional<Options> ParseOptions(std::span<char *> args)
{
    if (args.empty())
    {
        return std::nullopt;
    }

    const std::string_view mode = args.front();
    Options options;
    std::size_t next = 0;
    if (mode == "--mesh" && args.size() >= 3)
    {
        options.Scan.MeshShader = args[1];
        options.MeshBundle = args[2];
        next = 3;
    }
    else if (mode == "--gaussian" && args.size() >= 5)
    {
        options.RunMode = Mode::Gaussian;
        options.Scan.GaussianShader = args[1];
        options.GaussianBundle = args[2];
        options.Scene.SigmaCutoff = std::stof(args[3]);
        options.Scan.AlphaThreshold = std::stof(args[4]);
        next = 5;
    }
    else if ((mode == "--hybrid" || mode == "--compare") && args.size() >= 7)
    {
        options.RunMode = mode == "--hybrid" ? Mode::Hybrid : Mode::Compare;
        options.Scan.MeshShader = args[1];
        options.Scan.GaussianShader = args[2];
        options.MeshBundle = args[3];
        options.GaussianBundle = args[4];
        options.Scene.SigmaCutoff = std::stof(args[5]);
        options.Scan.AlphaThreshold = std::stof(args[6]);
        next = 7;
    }
    else
    {
        return std::nullopt;
    }

    if (next < args.size() && !std::string_view(args[next]).starts_with("--"))
    {
        options.OutputDirectory = args[next++];
    }
    for (; next + 1 < args.size(); next += 2)
    {
        const std::string_view flag = args[next];
        const std::string_view value = args[next + 1];
        if (flag == "--ray-gen" && (value == "cpu" || value == "gpu"))
        {
            options.Scan.PreferGpuRayGeneration = value == "gpu";
        }
        else if (options.RunMode == Mode::Mesh)
        {
            return std::nullopt;
        }
        else if (flag == "--hit-batch-size")
        {
            options.Scan.HitBatchSize = static_cast<std::uint32_t>(std::stoul(args[next + 1]));
        }
        else if (flag == "--gaussian-blas")
        {
            options.Scene.GaussianBlasGroupSizeLog2 =
                value == "single" ? 0u : static_cast<std::uint32_t>(std::stoul(args[next + 1]));
        }
        else if (flag == "--gaussian-proxy" && (value == "cpu" || value == "gpu"))
        {
            options.GpuGaussianProxy = value == "gpu";
        }
        else if (flag == "--gaussian-morton" && (value == "cpu" || value == "gpu"))
        {
            options.Scene.GpuMorton = value == "gpu";
        }
        else if (flag == "--gaussian-chunk-size")
        {
            std::size_t log2 = 0;
            const auto end = value.data() + value.size();
            const auto [parsedEnd, error] = std::from_chars(value.data(), end, log2);
            if (error != std::errc{} || parsedEnd != end || log2 >= std::numeric_limits<std::size_t>::digits)
            {
                return std::nullopt;
            }
            options.Scan.GaussianRaysPerDispatch = log2 == 0 ? 0 : std::size_t{1} << log2;
        }
        else if (flag == "--gaussian-prune" && (value == "on" || value == "off"))
        {
            options.Scene.PruneGaussians = value == "on";
        }
        else if (flag == "--tmax-bound" && (value == "on" || value == "off"))
        {
            options.Scan.TMaxBound = value == "on";
        }
        else if (flag == "--candidate-alpha-bound" && (value == "on" || value == "off"))
        {
            options.Scan.CandidateAlphaBound = value == "on";
        }
        else if (flag == "--prefix-alpha-bound" && (value == "on" || value == "off"))
        {
            options.Scan.PrefixAlphaBound = value == "on";
        }
        else
        {
            return std::nullopt;
        }
    }

    if (next != args.size())
    {
        return std::nullopt;
    }
    return options;
}

void PrintGaussianConfiguration(const raylidar::SceneInfo &scene, const Options &options)
{
    const auto mortonBackend = scene.GpuMorton ? "GPU" : "CPU";
    const auto &trace = options.Scan;
    std::cout << "Gaussian BLASes:    " << scene.GaussianBlasCount << " (up to " << scene.GaussiansPerBatch
              << " splats each)\n"
              << "Gaussian proxy generation: " << (options.GpuGaussianProxy ? "GPU" : "CPU") << '\n'
              << "Gaussian Morton:    " << (options.Scene.GaussianBlasGroupSizeLog2 == 0 ? "off" : mortonBackend)
              << '\n'
              << "Gaussian trace:     K=" << trace.HitBatchSize << ", TMax bound=" << (trace.TMaxBound ? "on" : "off")
              << ", candidate alpha bound=" << (trace.TMaxBound && trace.CandidateAlphaBound ? "on" : "off")
              << ", prefix alpha bound=" << (trace.TMaxBound && trace.PrefixAlphaBound ? "on" : "off") << '\n'
              << "Gaussian ray indices per dispatch window: "
              << (trace.GaussianRaysPerDispatch == 0 ? "device limit" : std::to_string(trace.GaussianRaysPerDispatch))
              << " (one submission per scan)\n";
    if (options.RunMode == Mode::Hybrid || options.RunMode == Mode::Compare)
    {
        std::cout << "Hybrid: GPU mesh-miss routing within the original ray windows\n";
    }
}

void RunEvaluation(const Options &options)
{
    const bool useMesh = options.RunMode != Mode::Gaussian;
    const bool useGaussian = options.RunMode != Mode::Mesh;
    const bool compare = options.RunMode == Mode::Compare;
    const auto &bundle = useMesh ? options.MeshBundle : options.GaussianBundle;

    const auto poseStart = Clock::now();
    const auto poses = sim::LoadVelodynePoses(bundle / "camera" / "camera_params.json");
    const auto poseLoad = Clock::now() - poseStart;
    auto sceneDescription = options.Scene;
    if (useMesh)
    {
        sceneDescription.MeshPath = options.MeshBundle / "mesh" / "mesh.ply";
    }
    else
    {
        const auto &pose = poses.front().WorldFromVelodyne;
        sceneDescription.Origin = std::array{pose[0][3], pose[1][3], pose[2][3]};
    }
    if (useGaussian)
    {
        sceneDescription.GaussianPath = options.GaussianBundle / "gs" / "2dgs" / "point_cloud.ply";
        if (options.GpuGaussianProxy)
        {
            sceneDescription.GaussianProxyShader = options.Scan.GaussianShader.parent_path() / "GaussianProxy.spv";
        }
    }

    auto scan = options.Scan;
    const auto &firstShader = useMesh ? scan.MeshShader : scan.GaussianShader;
    scan.RayGenShader = firstShader.parent_path() / "LidarRayGen.spv";
    const auto setupStart = Clock::now();
    raylidar::Simulator simulator(scan);
    const double setupMilliseconds = std::chrono::duration<double, std::milli>(Clock::now() - setupStart).count();
    if (scan.PreferGpuRayGeneration && !simulator.UsesGpuRayGeneration())
    {
        throw std::runtime_error("Could not load ray generation shader: " + scan.RayGenShader.string());
    }
    const auto scene = simulator.LoadScene(sceneDescription);
    const auto &info = scene.Info();
    const auto &origin = info.Origin;
    const auto gtStart = Clock::now();
    const auto gt = sim::LoadGtRays(bundle / "gt_rays" / "gt_rays.bin", origin);
    const double loadSeconds =
        info.LoadMilliseconds / 1.0e3 + std::chrono::duration<double>(poseLoad + (Clock::now() - gtStart)).count();

    std::cout << std::fixed << std::setprecision(3);
    if (useMesh)
    {
        std::cout << "Mesh: " << info.MeshVertexCount << " vertices, " << info.MeshTriangleCount << " triangles\n";
    }
    if (useGaussian)
    {
        std::cout << "2D Gaussian: " << info.GaussianCount << " splats\n"
                  << "Gaussian prune: " << (sceneDescription.PruneGaussians ? "on" : "off") << '\n';
        if (sceneDescription.PruneGaussians)
        {
            std::cout << "Gaussian load: input " << info.GaussianInput << ", kept " << info.GaussianCount
                      << ", removed opacity " << info.GaussiansRemovedForOpacity << ", removed scale "
                      << info.GaussiansRemovedForScale << '\n';
        }
        PrintGaussianConfiguration(info, options);
    }
    std::cout << "Local origin (W):   " << origin[0] << ", " << origin[1] << ", " << origin[2] << '\n'
              << "Loaded in " << loadSeconds << " s\n"
              << "Sweep ray generation: " << (simulator.UsesGpuRayGeneration() ? "GPU" : "CPU") << '\n';
    if (useMesh && useGaussian)
    {
        std::cout << "Untrusted triangles: "
                  << 100.0 * static_cast<double>(info.UntrustedTriangleCount) /
                         static_cast<double>(scene.UntrustedTriangles().size())
                  << " % (" << info.TrianglesWithoutNearbySplats << " with no splat nearby), computed in "
                  << info.TrustMilliseconds / 1.0e3 << " s\n";
    }
    std::cout << "Device:             " << simulator.DeviceName() << '\n'
              << "Scene AS build: " << info.AsBuildMilliseconds << " ms\n"
              << "Scene setup: " << info.BuildMilliseconds << " ms\n"
              << "Device and pipeline setup: " << setupMilliseconds << " ms\n";

    if (!options.OutputDirectory.empty())
    {
        fs::create_directories(options.OutputDirectory);
    }

    const auto trace = [&](raylidar::SceneMode mode) { return simulator.TraceRays(scene, mode, gt.Rays); };

    if (compare)
    {
        const auto meshResult = trace(raylidar::SceneMode::Mesh);
        const auto gaussianResult = trace(raylidar::SceneMode::Gaussian);
        const auto hybridResult = trace(raylidar::SceneMode::Hybrid);
        kitti::PrintComparison(gt, meshResult, gaussianResult, hybridResult, scene.UntrustedTriangles());
    }
    else if (options.RunMode == Mode::Hybrid)
    {
        const auto result = trace(raylidar::SceneMode::Hybrid);
        kitti::EvaluateGtRays(gt, result, "Hybrid", origin, options.OutputDirectory);
        kitti::PrintHybridRouting(gt, result);
    }
    else
    {
        const auto result = trace(useMesh ? raylidar::SceneMode::Mesh : raylidar::SceneMode::Gaussian);
        kitti::EvaluateGtRays(gt, result, useMesh ? "Mesh" : "2D Gaussian", origin, options.OutputDirectory);
    }

    const auto runSweeps = [&](raylidar::SceneMode mode, std::string_view label, std::string_view prefix) {
        std::cout << "\n--- " << label << " ---\n";
        kitti::RunVelodyneScans(simulator, scene, mode, poses, options.OutputDirectory, prefix);
    };

    if (compare || options.RunMode == Mode::Mesh)
    {
        runSweeps(raylidar::SceneMode::Mesh, "Mesh only",
                  compare ? "mesh_" : (options.Scan.PreferGpuRayGeneration ? "velodyne_gpu_" : "velodyne_"));
    }
    if (compare || options.RunMode == Mode::Gaussian)
    {
        runSweeps(raylidar::SceneMode::Gaussian, "Gaussian only", compare ? "gaussian_" : "velodyne_gaussian_");
    }
    if (useMesh && useGaussian)
    {
        runSweeps(raylidar::SceneMode::Hybrid, "Hybrid", "hybrid_");
    }

    if (!options.OutputDirectory.empty())
    {
        std::cout << "\nWrote .rlf frames to " << options.OutputDirectory.string() << '\n';
    }
}
} // namespace

int main(int argc, char *argv[])
{
    try
    {
        if (argc == 2 && std::string_view(argv[1]) == "--help")
        {
            PrintUsage(std::cout);
            return EXIT_SUCCESS;
        }

        const auto options = ParseOptions(std::span(argv + 1, static_cast<std::size_t>(argc - 1)));
        if (!options)
        {
            PrintUsage(std::cerr);
            return EXIT_FAILURE;
        }

        RunEvaluation(*options);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &exception)
    {
        std::cerr << "KITTI evaluation failed: " << exception.what() << '\n';
        return EXIT_FAILURE;
    }
}
