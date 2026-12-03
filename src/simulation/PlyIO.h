#pragma once

#include "rt/TraceTypes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <span>
#include <vector>

namespace raylidar::simulation
{
inline constexpr float kGaussianPruneOpacityMin = 0.2f;
inline constexpr float kGaussianPruneMaxScale = 1.0f;

struct MeshData
{
    std::vector<std::array<double, 3>> Positions;
    std::vector<std::uint32_t> Indices;
    std::vector<std::array<std::uint8_t, 3>> VertexColors;
};

struct GaussianLoadStats
{
    std::size_t Input = 0;
    std::size_t Kept = 0;
    std::size_t RemovedOpacity = 0;
    std::size_t RemovedScale = 0;
};

struct GaussianData
{
    std::vector<rt::Gaussian> Splats;
    std::vector<std::array<float, 3>> Colors;
    GaussianLoadStats Stats{};
};

class PlyIO
{
  public:
    [[nodiscard]]
    static MeshData LoadMesh(const std::filesystem::path &path);

    [[nodiscard]]
    static GaussianData LoadGaussians(const std::filesystem::path &path, bool prune = true);

    static void WritePointCloud(const std::filesystem::path &path, std::span<const std::array<float, 3>> points);
};
} // namespace raylidar::simulation
