#include "Renderer.h"

#include "vulkan/VulkanContext.h"

#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace raylidar::viewer
{
namespace
{
constexpr std::array kClearColor{0.0f, 0.0f, 0.0f, 1.0f};
}

Renderer::Renderer(const vulkan::VulkanContext &context) : m_context(context)
{
    const auto &device = context.Device();
    m_commandPool = vk::raii::CommandPool(device, vk::CommandPoolCreateInfo({}, context.ComputeQueueFamilyIndex()));
    auto commandBuffers = device.allocateCommandBuffers({*m_commandPool, vk::CommandBufferLevel::ePrimary, 1});
    m_commandBuffer = std::move(commandBuffers.front());
    m_frameFence = vk::raii::Fence(device, vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled));
    m_imageAvailable = vk::raii::Semaphore(device, vk::SemaphoreCreateInfo{});
}

Renderer::~Renderer() noexcept
{
    try
    {
        WaitForFrame();
        if (m_swapchain)
        {
            m_swapchain->WaitForPresentations();
        }
    }
    catch (const vk::DeviceLostError &)
    {
    }
    catch (...)
    {
        std::terminate();
    }
}

void Renderer::DrawFrame(vk::Extent2D framebufferExtent)
{
    WaitForFrame();
    if (!m_swapchain || m_recreateSwapchain || framebufferExtent != m_framebufferExtent)
    {
        if (m_swapchain)
        {
            m_swapchain->WaitForPresentations();
        }
        m_swapchain.emplace(m_context, framebufferExtent);
        m_framebufferExtent = framebufferExtent;
        m_recreateSwapchain = false;
    }

    const auto image = m_swapchain->Acquire(*m_imageAvailable);
    if (image.Result == vk::Result::eErrorOutOfDateKHR)
    {
        m_recreateSwapchain = true;
        return;
    }

    m_commandPool.reset();
    RecordClear(image);
    Submit(image);
    const auto presentResult = m_swapchain->Present(image.ImageIndex);
    m_recreateSwapchain = image.Result == vk::Result::eSuboptimalKHR || presentResult == vk::Result::eSuboptimalKHR ||
                          presentResult == vk::Result::eErrorOutOfDateKHR;
}

void Renderer::WaitForFrame()
{
    if (m_submissionPending)
    {
        if (m_context.Device().waitForFences(*m_frameFence, true, std::numeric_limits<std::uint64_t>::max()) !=
            vk::Result::eSuccess)
        {
            throw std::runtime_error("Waiting for a rendered frame timed out.");
        }
        m_submissionPending = false;
    }
}

void Renderer::RecordClear(const AcquireResult &image)
{
    m_commandBuffer.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));

    vk::ImageMemoryBarrier2 barrier;
    barrier.setSrcStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput)
        .setDstStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput)
        .setDstAccessMask(vk::AccessFlagBits2::eColorAttachmentWrite)
        .setOldLayout(vk::ImageLayout::eUndefined)
        .setNewLayout(vk::ImageLayout::eColorAttachmentOptimal)
        .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setImage(image.Image)
        .setSubresourceRange({vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});
    vk::DependencyInfo dependency;
    dependency.setImageMemoryBarriers(barrier);
    m_commandBuffer.pipelineBarrier2(dependency);

    vk::RenderingAttachmentInfo color;
    color.setImageView(image.View)
        .setImageLayout(vk::ImageLayout::eColorAttachmentOptimal)
        .setLoadOp(vk::AttachmentLoadOp::eClear)
        .setStoreOp(vk::AttachmentStoreOp::eStore)
        .setClearValue(vk::ClearValue(vk::ClearColorValue(kClearColor)));
    vk::RenderingInfo rendering;
    rendering.setRenderArea({{0, 0}, m_swapchain->Extent()}).setLayerCount(1).setColorAttachments(color);
    m_commandBuffer.beginRendering(rendering);
    m_commandBuffer.endRendering();

    barrier.setSrcAccessMask(vk::AccessFlagBits2::eColorAttachmentWrite)
        .setDstStageMask(vk::PipelineStageFlagBits2::eNone)
        .setDstAccessMask({})
        .setOldLayout(vk::ImageLayout::eColorAttachmentOptimal)
        .setNewLayout(vk::ImageLayout::ePresentSrcKHR);
    m_commandBuffer.pipelineBarrier2(dependency);
    m_commandBuffer.end();
}

void Renderer::Submit(const AcquireResult &image)
{
    vk::SemaphoreSubmitInfo imageAvailable;
    imageAvailable.setSemaphore(*m_imageAvailable).setStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput);
    vk::SemaphoreSubmitInfo renderFinished;
    renderFinished.setSemaphore(image.RenderFinished).setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
    vk::CommandBufferSubmitInfo commands;
    commands.setCommandBuffer(*m_commandBuffer);
    vk::SubmitInfo2 information;
    information.setWaitSemaphoreInfos(imageAvailable)
        .setCommandBufferInfos(commands)
        .setSignalSemaphoreInfos(renderFinished);

    m_context.Device().resetFences(*m_frameFence);
    m_context.ComputeQueue().submit2(information, *m_frameFence);
    m_submissionPending = true;
}
} // namespace raylidar::viewer
