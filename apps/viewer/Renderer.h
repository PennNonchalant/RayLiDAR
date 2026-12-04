#pragma once
#include "Mesh.h"
#include "Swapchain.h"
#include "vulkan/GraphicsPipeline.h"
#include "vulkan/Shader.h"

#include <raylidar/Simulator.h>
#include <raylidar/VulkanScanTypes.h>

#include <vk_mem_alloc.h>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>

namespace raylidar::viewer
{
struct Camera;
class Scene;

struct ViewLayers
{
    bool Mesh = true;
    bool Splats = false;
    bool RangeImage = true;
    bool LidarMarker = true;
};

struct FrameTimings
{
    double SplatSortMilliseconds = 0.0;
    double DrawMilliseconds = 0.0;
    double FrameMilliseconds = 0.0;
    double ScanMilliseconds = 0.0;
};

struct ScanFrame
{
    GpuScanView Scan{};
    SceneMode Mode = SceneMode::Mesh;
    std::uint32_t BeamCount = 0;
    std::uint32_t AzimuthCount = 0;
    Pose WorldFromSensor{};
};

class Renderer
{
  public:
    Renderer(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory, Simulator &simulator,
             const SensorConfig &sensor);
    ~Renderer() noexcept;
    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;

    void RequestScan(SceneMode mode, const Pose &worldFromSensor);
    void ResetScans();

    [[nodiscard]]
    const std::optional<ScanFrame> &LatestScan() const noexcept
    {
        return m_latestScan;
    }

    [[nodiscard]]
    const FrameTimings &LastFrameTimings() const noexcept
    {
        return m_frameTimings;
    }

    [[nodiscard]]
    bool DrawFrame(vk::Extent2D framebufferExtent, const Camera &camera, const Scene &scene, const ViewLayers &layers);

  private:
    struct ScanRequest
    {
        SceneMode Mode = SceneMode::Mesh;
        Pose WorldFromSensor{};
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
    std::optional<ScanFrame> RecordFrame(const AcquireResult &image, const Camera &camera, const Scene &scene,
                                         const ViewLayers &layers);
    void RecordRangeImage(const ScanFrame &scan, float width, float height);
    void Submit(const AcquireResult &image);

    const vulkan::VulkanContext &m_context;
    vulkan::Shader m_vertexShader;
    vulkan::Shader m_fragmentShader;
    vulkan::Shader m_pointVertexShader;
    vulkan::Shader m_pointFragmentShader;
    vulkan::Shader m_splatVertexShader;
    vulkan::Shader m_splatFragmentShader;
    vulkan::Shader m_rangeImageVertexShader;
    Mesh m_lidarMarker;
    Simulator &m_simulator;
    std::uint32_t m_beamCount = 0;
    std::uint32_t m_azimuthCount = 0;
    float m_rangeMax = 0.0f;
    std::optional<ScanRequest> m_scanRequest;
    std::optional<ScanFrame> m_latestScan;
    vk::Format m_depthFormat = vk::Format::eUndefined;
    vk::raii::CommandPool m_commandPool = nullptr;
    vk::raii::CommandBuffer m_commandBuffer = nullptr;
    vk::raii::Fence m_frameFence = nullptr;
    vk::raii::Semaphore m_imageAvailable = nullptr;
    vk::raii::QueryPool m_timestamps = nullptr;
    double m_timestampPeriod = 0.0;
    FrameTimings m_frameTimings;
    bool m_splatsSortedInFrame = false;
    bool m_scanTimedInFrame = false;
    std::optional<Swapchain> m_swapchain;
    std::optional<DepthAttachment> m_depth;
    std::optional<vulkan::GraphicsPipeline> m_pipeline;
    std::optional<vulkan::GraphicsPipeline> m_pointPipeline;
    std::optional<vulkan::GraphicsPipeline> m_splatPipeline;
    std::optional<vulkan::GraphicsPipeline> m_rangeImagePipeline;
    vk::Extent2D m_framebufferExtent{};
    bool m_submissionPending = false;
    bool m_recreateSwapchain = false;
};
} // namespace raylidar::viewer
