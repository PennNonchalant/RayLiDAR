#pragma once

#include "ASBuilder.h"
#include "TraceTypes.h"
#include "vulkan/DescriptorBindings.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace raylidar::rt
{
class GaussianMorton;

inline constexpr std::uint32_t kDefaultGaussianBlasGroupSizeLog2 = 0;
inline constexpr char kGaussianProxyShader[] = "GaussianProxy.spv";

struct GaussianSceneDescription
{
    std::span<const Gaussian> Gaussians{};
    float SigmaCutoff = 3.0f;
    std::uint32_t BlasGroupSizeLog2 = kDefaultGaussianBlasGroupSizeLog2;
    std::filesystem::path ProxyShader;
    bool GpuMorton = false;
};

class GaussianScene
{
  public:
    GaussianScene(const vulkan::VulkanContext &context, const GaussianSceneDescription &description);
    ~GaussianScene();

    GaussianScene(const GaussianScene &) = delete;
    GaussianScene &operator=(const GaussianScene &) = delete;
    GaussianScene(GaussianScene &&) noexcept;
    GaussianScene &operator=(GaussianScene &&) = delete;

    void RecordBuild(const vk::raii::CommandBuffer &commandBuffer, ASBuilder &builder);
    void ReleaseUploadResources();

    [[nodiscard]]
    const AccelerationStructure &Tlas() const noexcept
    {
        return *m_tlas;
    }

    [[nodiscard]]
    const vulkan::Buffer &GaussianBuffer() const noexcept
    {
        return m_gaussianBuffer;
    }

    [[nodiscard]]
    const std::optional<vulkan::Buffer> &GaussianIndexBuffer() const noexcept
    {
        return m_gaussianIndexBuffer;
    }

    [[nodiscard]]
    std::uint32_t GaussianCount() const noexcept
    {
        return m_gaussianCount;
    }

    [[nodiscard]]
    std::size_t BlasCount() const noexcept
    {
        return m_blas.size();
    }

    [[nodiscard]]
    float SigmaCutoff() const noexcept
    {
        return m_sigmaCutoff;
    }

    [[nodiscard]]
    std::uint32_t GaussiansPerBatch() const noexcept
    {
        return m_gaussiansPerBatch;
    }

    [[nodiscard]]
    std::uint32_t GaussianIndexStride() const noexcept
    {
        return m_gaussianIndexBuffer ? m_gaussiansPerBatch : 0;
    }

  private:
    struct ProxyUploads
    {
        vulkan::Buffer Vertices;
        vulkan::Buffer Indices;
    };

    struct ProxyDispatch
    {
        ProxyDispatch(const vulkan::VulkanContext &context, const std::filesystem::path &shaderPath);

        vulkan::ComputePipeline Pipeline;
        vulkan::DescriptorBindings Bindings;
        std::uint32_t MaxGroupsX = 0;
    };

    struct BuildResources
    {
        vulkan::Buffer VertexBuffer;
        vulkan::Buffer IndexBuffer;
        vulkan::Buffer GaussianUpload;
        std::optional<vulkan::Buffer> GaussianIndexUpload;
        std::optional<ProxyUploads> Uploads;
        std::optional<ProxyDispatch> Dispatch;
        std::unique_ptr<GaussianMorton> Morton{};
    };

    void RecordProxyBuild(const vk::raii::CommandBuffer &commandBuffer) const;

    float m_sigmaCutoff = 0.0f;
    std::uint32_t m_gaussianCount = 0;
    std::uint32_t m_gaussiansPerBatch = 0;
    vulkan::Buffer m_gaussianBuffer;
    std::optional<vulkan::Buffer> m_gaussianIndexBuffer;
    std::optional<BuildResources> m_buildResources;
    std::vector<AccelerationStructure> m_blas;
    std::optional<AccelerationStructure> m_tlas;
};
} // namespace raylidar::rt
