#include "ScanScene.h"

#include "rt/ASBuilder.h"
#include "vulkan/CommandContext.h"

#include <chrono>

namespace raylidar::simulation
{
ScanScene::ScanScene(const vulkan::VulkanContext &context, const ScanSceneDescription &description)
{
    using Clock = std::chrono::steady_clock;
    const auto buildStart = Clock::now();
    {
        rt::ASBuilder builder(context);
        vulkan::CommandContext commands(context);
        const auto &commandBuffer = commands.Begin();
        if (description.Mesh)
        {
            m_mesh.emplace(context, *description.Mesh);
            m_mesh->RecordBuild(commandBuffer, builder);
        }
        if (description.Gaussians)
        {
            m_gaussians.emplace(context, *description.Gaussians);
            m_gaussians->RecordBuild(commandBuffer, builder);
        }
        commands.End();
        commands.SubmitAndWait();
        m_asBuildMilliseconds = std::chrono::duration<double, std::milli>(Clock::now() - buildStart).count();
    }

    if (m_mesh)
    {
        m_mesh->ReleaseUploadResources();
    }
    if (m_gaussians)
    {
        m_gaussians->ReleaseUploadResources();
    }
}
} // namespace raylidar::simulation
