#pragma once

#include "rt/GaussianScene.h"
#include "rt/MeshScene.h"

#include <optional>

namespace raylidar::vulkan
{
class VulkanContext;
} // namespace raylidar::vulkan

namespace raylidar::simulation
{
struct ScanSceneDescription
{
    std::optional<rt::MeshSceneDescription> Mesh;
    std::optional<rt::GaussianSceneDescription> Gaussians;
};

class ScanScene
{
  public:
    ScanScene(const vulkan::VulkanContext &context, const ScanSceneDescription &description);

    [[nodiscard]]
    const rt::MeshScene *Mesh() const noexcept
    {
        return m_mesh ? &*m_mesh : nullptr;
    }

    [[nodiscard]]
    const rt::GaussianScene *Gaussians() const noexcept
    {
        return m_gaussians ? &*m_gaussians : nullptr;
    }

    [[nodiscard]]
    double AsBuildMilliseconds() const noexcept
    {
        return m_asBuildMilliseconds;
    }

  private:
    std::optional<rt::MeshScene> m_mesh;
    std::optional<rt::GaussianScene> m_gaussians;
    double m_asBuildMilliseconds = 0.0;
};
} // namespace raylidar::simulation
