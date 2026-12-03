#pragma once
#include "Swapchain.h"
#include "simulation/LidarSensor.h"
#include "vulkan/Buffer.h"
#include "vulkan/GraphicsPipeline.h"
#include "vulkan/Shader.h"

#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>

namespace raylidar::viewer
{
struct Camera;

class Renderer
{
  public:
    Renderer(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory);
    ~Renderer() noexcept;
    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;

    void SetMesh(std::span<const std::array<float, 3>> positions, std::span<const std::uint32_t> indices,
                 std::span<const std::array<std::uint8_t, 3>> vertexColors);
    void DrawFrame(vk::Extent2D framebufferExtent, const Camera &camera, const simulation::Transform &localFromSensor);

  private:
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

    struct MeshBuffers
    {
        vulkan::Buffer Positions;
        vulkan::Buffer Colors;
        vulkan::Buffer Indices;
        std::uint32_t IndexCount = 0;
    };

    void WaitForFrame();
    void RecreateSwapchain(vk::Extent2D framebufferExtent);
    [[nodiscard]]
    MeshBuffers UploadMesh(std::span<const std::array<float, 3>> positions, std::span<const std::uint32_t> indices,
                           std::span<const std::array<std::uint8_t, 4>> colors);
    void RecordFrame(const AcquireResult &image, const Camera &camera, const simulation::Transform &localFromSensor);
    void Submit(const AcquireResult &image);

    const vulkan::VulkanContext &m_context;
    vulkan::Shader m_vertexShader;
    vulkan::Shader m_fragmentShader;
    MeshBuffers m_lidarMarker;
    vk::Format m_depthFormat = vk::Format::eUndefined;
    vk::raii::CommandPool m_commandPool = nullptr;
    vk::raii::CommandBuffer m_commandBuffer = nullptr;
    vk::raii::Fence m_frameFence = nullptr;
    vk::raii::Semaphore m_imageAvailable = nullptr;
    std::optional<Swapchain> m_swapchain;
    std::optional<DepthAttachment> m_depth;
    std::optional<vulkan::GraphicsPipeline> m_pipeline;
    std::optional<MeshBuffers> m_mesh;
    vk::Extent2D m_framebufferExtent{};
    bool m_submissionPending = false;
    bool m_recreateSwapchain = false;
};
} // namespace raylidar::viewer
