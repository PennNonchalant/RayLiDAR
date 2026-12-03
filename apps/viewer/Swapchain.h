#pragma once
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <vector>

namespace raylidar::vulkan
{
class VulkanContext;
} // namespace raylidar::vulkan

namespace raylidar::viewer
{
struct AcquireResult
{
    vk::Result Result = vk::Result::eSuccess;
    std::uint32_t ImageIndex = 0;
    vk::Image Image{};
    vk::ImageView View{};
    vk::Semaphore RenderFinished{};
};

class Swapchain
{
  public:
    Swapchain(const vulkan::VulkanContext &context, vk::Extent2D framebufferExtent);
    Swapchain(const Swapchain &) = delete;
    Swapchain &operator=(const Swapchain &) = delete;

    [[nodiscard]]
    AcquireResult Acquire(vk::Semaphore imageAvailable);

    [[nodiscard]]
    vk::Result Present(std::uint32_t imageIndex);

    void WaitForPresentations();

    [[nodiscard]]
    vk::Format ColorFormat() const noexcept
    {
        return m_colorFormat;
    }

    [[nodiscard]]
    vk::Extent2D Extent() const noexcept
    {
        return m_extent;
    }

  private:
    struct ImageResources
    {
        vk::Image Image{};
        vk::raii::ImageView View = nullptr;
        vk::raii::Semaphore RenderFinished = nullptr;
        vk::raii::Fence PresentFence = nullptr;
        bool PresentPending = false;
    };

    void WaitForPresentation(ImageResources &image);

    const vulkan::VulkanContext &m_context;
    vk::Extent2D m_extent{};
    vk::Format m_colorFormat = vk::Format::eUndefined;
    vk::raii::SwapchainKHR m_swapchain = nullptr;
    std::vector<ImageResources> m_images;
};
} // namespace raylidar::viewer
