#pragma once
#include "Mesh.h"
#include "Swapchain.h"
#include "simulation/LidarSimulator.h"
#include "vulkan/GraphicsPipeline.h"
#include "vulkan/Shader.h"

#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>

namespace raylidar::viewer
{
struct Camera;
class Scene;

enum class ScanMode : std::uint8_t
{
    Mesh,
    Gaussian
};

struct ScanFrame
{
    simulation::GpuScanView Scan{};
    ScanMode Mode = ScanMode::Mesh;
    std::uint32_t BeamCount = 0;
    std::uint32_t AzimuthCount = 0;
    simulation::Transform LocalFromSensor{};
};

class Renderer
{
  public:
    Renderer(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory, const Scene &scene);
    ~Renderer() noexcept;
    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;

    void RequestScan(ScanMode mode, const simulation::Transform &localFromSensor);

    [[nodiscard]]
    const std::optional<ScanFrame> &LatestScan() const noexcept
    {
        return m_latestScan;
    }

    [[nodiscard]]
    bool DrawFrame(vk::Extent2D framebufferExtent, const Camera &camera, const Scene &scene);

  private:
    struct ScanRequest
    {
        ScanMode Mode = ScanMode::Mesh;
        simulation::Transform LocalFromSensor{};
    };

    struct DepthAttachment
    {
        DepthAttachment(const vulkan::VulkanContext &context, vk::Extent2D extent, vk::Format format);
        ~DepthAttachment() noexcept;
        DepthAttachment(const DepthAttachment &) = delete;
        DepthAttachment &operator=(const DepthAttachment &) = delete;

        VmaAllocator Allocator = nullptr;
        VmaAllocation Allocation = nullptr;
        VkImage Image = VK_NULL_HANDLE;
        vk::raii::ImageView View = nullptr;
    };

    void WaitForFrame();
    void RecreateSwapchain(vk::Extent2D framebufferExtent);
    [[nodiscard]]
    std::optional<ScanFrame> RecordFrame(const AcquireResult &image, const Camera &camera, const Scene &scene);
    void Submit(const AcquireResult &image);

    const vulkan::VulkanContext &m_context;
    vulkan::Shader m_vertexShader;
    vulkan::Shader m_fragmentShader;
    Mesh m_lidarMarker;
    simulation::LidarSensor m_scanSensor;
    simulation::LidarSimulator m_simulator;
    std::optional<ScanRequest> m_scanRequest;
    std::optional<ScanFrame> m_latestScan;
    vk::Format m_depthFormat = vk::Format::eUndefined;
    vk::raii::CommandPool m_commandPool = nullptr;
    vk::raii::CommandBuffer m_commandBuffer = nullptr;
    vk::raii::Fence m_frameFence = nullptr;
    vk::raii::Semaphore m_imageAvailable = nullptr;
    std::optional<Swapchain> m_swapchain;
    std::optional<DepthAttachment> m_depth;
    std::optional<vulkan::GraphicsPipeline> m_pipeline;
    vk::Extent2D m_framebufferExtent{};
    bool m_submissionPending = false;
    bool m_recreateSwapchain = false;
};
} // namespace raylidar::viewer
