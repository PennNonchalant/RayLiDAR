#pragma once

#include "simulation/KittiBundle.h"
#include <raylidar/Simulator.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>

namespace raylidar::kitti
{
void EvaluateGtRays(const simulation::GtRays &gt, const ScanResult &result, std::string_view sceneName,
                    const std::array<double, 3> &origin, const std::filesystem::path &outputDirectory);
void PrintComparison(const simulation::GtRays &gt, const ScanResult &mesh, const ScanResult &gaussian,
                     const ScanResult &hybrid, std::span<const std::uint8_t> untrustedTriangles);
void PrintHybridRouting(const simulation::GtRays &gt, const ScanResult &hybrid);
void RunVelodyneScans(Simulator &simulator, const ScanScene &scene, SceneMode mode,
                      std::span<const simulation::VelodynePose> poses, const std::filesystem::path &outputDirectory,
                      std::string_view outputPrefix);
} // namespace raylidar::kitti
