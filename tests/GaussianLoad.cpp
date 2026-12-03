#include "simulation/PlyIO.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace
{
namespace sim = raylidar::simulation;

void Check(bool condition, const char *message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void RunGaussianLoadTest()
{
    const std::filesystem::path path = "gaussian-load.ply";
    const auto writeFixture = [&path](std::size_t colorCount) {
        constexpr std::array colorProperties{"f_dc_1", "f_dc_0", "f_dc_2"};
        std::ofstream file(path, std::ios::binary);
        Check(static_cast<bool>(file), "Failed to create the temporary Gaussian PLY.");

        file << "ply\n"
             << "format binary_little_endian 1.0\n"
             << "element vertex 5\n"
             << "property float x\n"
             << "property float y\n"
             << "property float z\n"
             << "property float opacity\n"
             << "property float scale_0\n"
             << "property float scale_1\n"
             << "property float rot_0\n"
             << "property float rot_1\n"
             << "property float rot_2\n"
             << "property float rot_3\n";
        for (std::size_t channel = 0; channel < colorCount; ++channel)
        {
            file << "property float " << colorProperties[channel] << '\n';
        }
        file << "end_header\n";

        const auto logit = [](float value) { return std::log(value / (1.0f - value)); };
        const std::array<std::array<float, 10>, 5> records{{
            {0.0f, 0.0f, 0.0f, logit(0.1f), std::log(0.5f), std::log(0.5f), 1.0f, 0.0f, 0.0f, 0.0f},
            {1.0f, 0.0f, 0.0f, logit(0.9f), std::log(2.0f), std::log(0.5f), 1.0f, 0.0f, 0.0f, 0.0f},
            {2.0f, 0.0f, 0.0f, logit(0.25f), std::log(1.0f), std::log(0.5f), 1.0f, 0.0f, 0.0f, 0.0f},
            {3.0f, 0.0f, 0.0f, logit(0.9f), std::log(0.1f), std::log(0.1f), 1.0f, 0.0f, 0.0f, 0.0f},
            {4.0f, 0.0f, 0.0f, logit(0.1f), std::log(2.0f), std::log(0.5f), 1.0f, 0.0f, 0.0f, 0.0f},
        }};
        for (const auto &record : records)
        {
            file.write(reinterpret_cast<const char *>(record.data()),
                       static_cast<std::streamsize>(record.size() * sizeof(float)));
            const std::array coefficients{-0.25f * record[0], 0.25f * record[0], 1.0f};
            file.write(reinterpret_cast<const char *>(coefficients.data()),
                       static_cast<std::streamsize>(colorCount * sizeof(float)));
        }
    };

    writeFixture(3);
    const auto pruned = sim::PlyIO::LoadGaussians(path, true);
    Check(pruned.Splats.size() == 2, "Prune should keep the boundary and the clean splat.");
    Check(pruned.Splats[0].Center[0] == 2.0f && pruned.Splats[1].Center[0] == 3.0f,
          "Retained splats should keep their world positions and input order.");
    Check(pruned.Stats.Input == 5 && pruned.Stats.Kept == 2, "Unexpected input/kept counts.");
    Check(pruned.Stats.RemovedOpacity == 2, "Expected two opacity rejections.");
    Check(pruned.Stats.RemovedScale == 2, "Expected two scale rejections.");

    const auto all = sim::PlyIO::LoadGaussians(path, false);
    Check(all.Splats.size() == 5, "Prune-off should load every splat.");
    Check(all.Stats.Input == 5 && all.Stats.Kept == 5 && all.Stats.RemovedOpacity == 0 && all.Stats.RemovedScale == 0,
          "Prune-off should report no rejections.");
    Check(pruned.Colors.size() == 2 && all.Colors.size() == 5, "Expected one color per retained splat.");
    Check(pruned.Colors[0] == all.Colors[2] && pruned.Colors[1] == all.Colors[3],
          "Retained colors should follow the same order as splats.");
    const auto &color = pruned.Colors[0];
    Check(std::abs(color[0] - 0.6410474f) < 1.0e-6f && std::abs(color[1] - 0.3589526f) < 1.0e-6f &&
              std::abs(color[2] - 0.7820948f) < 1.0e-6f,
          "Expected base RGB decoded from the named DC properties.");

    for (const std::size_t colorCount : {0u, 2u})
    {
        writeFixture(colorCount);
        const auto withoutColors = sim::PlyIO::LoadGaussians(path);
        Check(withoutColors.Splats.size() == 2 && withoutColors.Colors.empty(),
              "Absent or incomplete DC properties should leave colors empty.");
    }

    std::filesystem::remove(path);
    std::cout << "Gaussian load test passed.\n";
}
} // namespace

int main()
{
    try
    {
        RunGaussianLoadTest();
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
