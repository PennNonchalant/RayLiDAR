#pragma once
#include "Swapchain.h"

#include <vulkan/vulkan_raii.hpp>

#include <optional>

namespace raylidar::viewer
{
class Renderer
{
  public:
    explicit Renderer(const vulkan::VulkanContext &context);
    ~Renderer() noexcept;
    Renderer(const Renderer &) = delete;
    Renderer &operator=(const Renderer &) = delete;

    void DrawFrame(vk::Extent2D framebufferExtent);

  private:
    void WaitForFrame();
    void RecordClear(const AcquireResult &image);
    void Submit(const AcquireResult &image);

    const vulkan::VulkanContext &m_context;
    vk::raii::CommandPool m_commandPool = nullptr;
    vk::raii::CommandBuffer m_commandBuffer = nullptr;
    vk::raii::Fence m_frameFence = nullptr;
    vk::raii::Semaphore m_imageAvailable = nullptr;
    std::optional<Swapchain> m_swapchain;
    vk::Extent2D m_framebufferExtent{};
    bool m_submissionPending = false;
    bool m_recreateSwapchain = false;
};
} // namespace raylidar::viewer
