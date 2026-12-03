#pragma once

#include "simulation/HybridScan.h"
#include "simulation/KittiBundle.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>

namespace raylidar::kitti
{
using TraceFrame = std::function<simulation::ScanResult(const simulation::Transform &, std::span<const rt::Ray>)>;

void EvaluateGtRays(const simulation::GtRays &gt, const simulation::ScanResult &result, std::string_view sceneName,
                    const std::array<double, 3> &origin, const std::filesystem::path &outputDirectory);
void PrintComparison(const simulation::GtRays &gt, const simulation::ScanResult &mesh,
                     const simulation::ScanResult &gaussian, const simulation::HybridScanResult &hybrid,
                     std::span<const std::uint8_t> untrustedTriangles);
void PrintHybridRouting(const simulation::GtRays &gt, const simulation::HybridScanResult &hybrid);
void RunVelodyneScans(const simulation::LidarSensor &sensor, std::span<const simulation::VelodynePose> poses,
                      const std::array<double, 3> &origin, const std::filesystem::path &outputDirectory,
                      std::string_view outputPrefix, std::span<const std::uint8_t> untrustedTriangles, bool gpuRayGen,
                      const TraceFrame &trace);
} // namespace raylidar::kitti
