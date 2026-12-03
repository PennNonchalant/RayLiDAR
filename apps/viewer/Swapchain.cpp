#include "Swapchain.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace raylidar::viewer
{
namespace
{
vk::SurfaceFormatKHR SelectSurfaceFormat(const std::vector<vk::SurfaceFormatKHR> &formats)
{
    const auto preferred =
        std::ranges::find(formats, vk::SurfaceFormatKHR{vk::Format::eB8G8R8A8Srgb, vk::ColorSpaceKHR::eSrgbNonlinear});
    return preferred != formats.end() ? *preferred : formats.front();
}

vk::Extent2D SelectExtent(const vk::SurfaceCapabilitiesKHR &capabilities, vk::Extent2D framebufferExtent)
{
    if (capabilities.currentExtent.width != std::numeric_limits<std::uint32_t>::max())
    {
        return capabilities.currentExtent;
    }

    return {
        std::clamp(framebufferExtent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
        std::clamp(framebufferExtent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height)};
}

vk::CompositeAlphaFlagBitsKHR SelectCompositeAlpha(vk::CompositeAlphaFlagsKHR supported)
{
    constexpr std::array modes{vk::CompositeAlphaFlagBitsKHR::eOpaque, vk::CompositeAlphaFlagBitsKHR::ePreMultiplied,
                               vk::CompositeAlphaFlagBitsKHR::ePostMultiplied, vk::CompositeAlphaFlagBitsKHR::eInherit};
    return *std::ranges::find_if(
        modes, [supported](vk::CompositeAlphaFlagBitsKHR mode) { return static_cast<bool>(supported & mode); });
}
} // namespace

Swapchain::Swapchain(const vulkan::VulkanContext &context, vk::Extent2D framebufferExtent) : m_context(context)
{
    const auto &physicalDevice = context.PhysicalDevice();
    const auto surface = context.Surface();
    const auto capabilities = physicalDevice.getSurfaceCapabilitiesKHR(surface);
    const auto surfaceFormat = SelectSurfaceFormat(physicalDevice.getSurfaceFormatsKHR(surface));
    m_extent = SelectExtent(capabilities, framebufferExtent);
    m_colorFormat = surfaceFormat.format;

    const auto preferredImageCount = capabilities.minImageCount + 1;
    const auto imageCount = capabilities.maxImageCount == 0 ? preferredImageCount
                                                            : std::min(preferredImageCount, capabilities.maxImageCount);
    vk::SwapchainCreateInfoKHR information;
    information.setSurface(surface)
        .setMinImageCount(imageCount)
        .setImageFormat(m_colorFormat)
        .setImageColorSpace(surfaceFormat.colorSpace)
        .setImageExtent(m_extent)
        .setImageArrayLayers(1)
        .setImageUsage(vk::ImageUsageFlagBits::eColorAttachment)
        .setImageSharingMode(vk::SharingMode::eExclusive)
        .setPreTransform(capabilities.currentTransform)
        .setCompositeAlpha(SelectCompositeAlpha(capabilities.supportedCompositeAlpha))
        .setPresentMode(vk::PresentModeKHR::eFifo)
        .setClipped(true);
    const auto &device = context.Device();
    m_swapchain = vk::raii::SwapchainKHR(device, information);

    const auto images = m_swapchain.getImages();
    m_images.reserve(images.size());
    for (const auto image : images)
    {
        vk::ImageViewCreateInfo viewInformation;
        viewInformation.setImage(image)
            .setViewType(vk::ImageViewType::e2D)
            .setFormat(m_colorFormat)
            .setSubresourceRange({vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});
        m_images.push_back({image, vk::raii::ImageView(device, viewInformation),
                            vk::raii::Semaphore(device, vk::SemaphoreCreateInfo{}),
                            vk::raii::Fence(device, vk::FenceCreateInfo{})});
    }
}

AcquireResult Swapchain::Acquire(vk::Semaphore imageAvailable)
{
    try
    {
        const auto [result, imageIndex] =
            m_swapchain.acquireNextImage(std::numeric_limits<std::uint64_t>::max(), imageAvailable);
        auto &image = m_images[imageIndex];
        WaitForPresentation(image);
        return {result, imageIndex, image.Image, *image.View, *image.RenderFinished};
    }
    catch (const vk::OutOfDateKHRError &)
    {
        return {vk::Result::eErrorOutOfDateKHR};
    }
}

vk::Result Swapchain::Present(std::uint32_t imageIndex)
{
    auto &image = m_images[imageIndex];
    const auto fence = *image.PresentFence;
    m_context.Device().resetFences(fence);

    const auto renderFinished = *image.RenderFinished;
    const auto swapchain = *m_swapchain;
    vk::SwapchainPresentFenceInfoKHR fenceInformation;
    fenceInformation.setFences(fence);

    vk::PresentInfoKHR information;
    information.setWaitSemaphores(renderFinished)
        .setSwapchains(swapchain)
        .setImageIndices(imageIndex)
        .setPNext(&fenceInformation);

    auto result = vk::Result::eErrorOutOfDateKHR;
    try
    {
        result = m_context.ComputeQueue().presentKHR(information);
    }
    catch (const vk::OutOfDateKHRError &)
    {
    }
    catch (const vk::SurfaceLostKHRError &)
    {
        image.PresentPending = true;
        throw;
    }
    image.PresentPending = true;
    return result;
}

void Swapchain::WaitForPresentations()
{
    for (auto &image : m_images)
    {
        WaitForPresentation(image);
    }
}

void Swapchain::WaitForPresentation(ImageResources &image)
{
    if (image.PresentPending)
    {
        if (m_context.Device().waitForFences(*image.PresentFence, true, std::numeric_limits<std::uint64_t>::max()) !=
            vk::Result::eSuccess)
        {
            throw std::runtime_error("Waiting for presentation timed out.");
        }
        image.PresentPending = false;
    }
}
} // namespace raylidar::viewer
