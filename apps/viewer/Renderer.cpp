#include "Renderer.h"

#include "Camera.h"
#include "Scene.h"
#include "vulkan/Synchronization.h"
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
constexpr float kGaussianAlphaThreshold = 0.5f;
constexpr std::array kClearColor{0.0f, 0.0f, 0.0f, 1.0f};
constexpr std::array<std::array<float, 3>, 4> kLidarMarkerPositions{{
    {5.0f, 0.0f, 0.0f},
    {-2.0f, 2.0f, 0.0f},
    {-2.0f, -2.0f, 0.0f},
    {-2.0f, 0.0f, 2.0f},
}};
constexpr std::array<std::uint32_t, 12> kLidarMarkerIndices{0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2};
constexpr std::array<std::uint8_t, 3> kLidarMarkerColor{255, 102, 14};
constexpr std::array kLidarMarkerColors{kLidarMarkerColor, kLidarMarkerColor, kLidarMarkerColor, kLidarMarkerColor};
constexpr vk::ImageSubresourceRange kDepthRange(vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1);
constexpr auto kDepthStages =
    vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests;

vk::Format SelectDepthFormat(const vulkan::VulkanContext &context)
{
    const auto properties = context.PhysicalDevice().getFormatProperties(vk::Format::eD32Sfloat);
    return (properties.optimalTilingFeatures & vk::FormatFeatureFlagBits::eDepthStencilAttachment)
               ? vk::Format::eD32Sfloat
               : vk::Format::eD16Unorm;
}

} // namespace

Renderer::DepthAttachment::DepthAttachment(const vulkan::VulkanContext &context, vk::Extent2D extent, vk::Format format)
    : Allocator(context.Allocator())
{
    vk::ImageCreateInfo information;
    information.setImageType(vk::ImageType::e2D)
        .setFormat(format)
        .setExtent({extent.width, extent.height, 1})
        .setMipLevels(1)
        .setArrayLayers(1)
        .setSamples(vk::SampleCountFlagBits::e1)
        .setTiling(vk::ImageTiling::eOptimal)
        .setUsage(vk::ImageUsageFlagBits::eDepthStencilAttachment);
    const VkImageCreateInfo &imageInformation = information;
    VmaAllocationCreateInfo allocationInformation{};
    allocationInformation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    const auto result =
        vmaCreateImage(Allocator, &imageInformation, &allocationInformation, &Image, &Allocation, nullptr);
    if (result != VK_SUCCESS)
    {
        throw std::runtime_error("Could not allocate the Viewer depth image: " +
                                 vk::to_string(static_cast<vk::Result>(result)));
    }

    try
    {
        vk::ImageViewCreateInfo viewInformation;
        viewInformation.setImage(Image)
            .setViewType(vk::ImageViewType::e2D)
            .setFormat(format)
            .setSubresourceRange(kDepthRange);
        View = vk::raii::ImageView(context.Device(), viewInformation);
    }
    catch (...)
    {
        vmaDestroyImage(Allocator, Image, Allocation);
        throw;
    }
}

Renderer::DepthAttachment::~DepthAttachment() noexcept
{
    View.clear();
    vmaDestroyImage(Allocator, Image, Allocation);
}

Renderer::Renderer(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory,
                   const Scene &scene)
    : m_context(context), m_vertexShader(context, shaderDirectory / "viewer" / "MeshVertex.spv"),
      m_fragmentShader(context, shaderDirectory / "viewer" / "MeshFragment.spv"),
      m_lidarMarker(context, kLidarMarkerPositions, kLidarMarkerIndices, kLidarMarkerColors),
      m_scanSensor(simulation::LidarSensorDescription{}),
      m_simulator(context,
                  {.Mesh = shaderDirectory / "LidarTrace.spv",
                   .Gaussian = scene.ScanGeometry().Gaussians() ? shaderDirectory / "GaussianTrace.spv"
                                                                : std::filesystem::path{}},
                  m_scanSensor.RayCount()),
      m_depthFormat(SelectDepthFormat(context))
{
    m_simulator.EnableGpuRayGeneration(shaderDirectory / "LidarRayGen.spv", m_scanSensor);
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

void Renderer::RequestScan(ScanMode mode, const simulation::Transform &localFromSensor)
{
    m_scanRequest = ScanRequest{mode, localFromSensor};
}

bool Renderer::DrawFrame(vk::Extent2D framebufferExtent, const Camera &camera, const Scene &scene)
{
    WaitForFrame();
    if (!m_swapchain || m_recreateSwapchain || framebufferExtent != m_framebufferExtent)
    {
        RecreateSwapchain(framebufferExtent);
    }

    const auto image = m_swapchain->Acquire(*m_imageAvailable);
    if (image.Result == vk::Result::eErrorOutOfDateKHR)
    {
        m_recreateSwapchain = true;
        return false;
    }

    m_commandPool.reset();
    const auto scan = RecordFrame(image, camera, scene);
    Submit(image);
    if (scan)
    {
        m_latestScan = scan;
        m_scanRequest.reset();
    }
    const auto presentResult = m_swapchain->Present(image.ImageIndex);
    m_recreateSwapchain = image.Result == vk::Result::eSuboptimalKHR || presentResult == vk::Result::eSuboptimalKHR ||
                          presentResult == vk::Result::eErrorOutOfDateKHR;
    return scan.has_value();
}

void Renderer::RecreateSwapchain(vk::Extent2D framebufferExtent)
{
    auto previousColorFormat = vk::Format::eUndefined;
    if (m_swapchain)
    {
        previousColorFormat = m_swapchain->ColorFormat();
        m_swapchain->WaitForPresentations();
    }
    m_swapchain.emplace(m_context, framebufferExtent);
    m_depth.emplace(m_context, m_swapchain->Extent(), m_depthFormat);

    const auto colorFormat = m_swapchain->ColorFormat();
    if (!m_pipeline || colorFormat != previousColorFormat)
    {
        constexpr std::array bindings{
            vk::VertexInputBindingDescription(0, sizeof(std::array<float, 3>), vk::VertexInputRate::eVertex),
            vk::VertexInputBindingDescription(1, sizeof(std::array<std::uint8_t, 4>), vk::VertexInputRate::eVertex),
        };
        constexpr std::array attributes{
            vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, 0),
            vk::VertexInputAttributeDescription(1, 1, vk::Format::eR8G8B8A8Unorm, 0),
        };
        const vulkan::GraphicsPipelineDescription description{
            bindings, attributes, colorFormat, m_depthFormat, {vk::ShaderStageFlagBits::eVertex, 0, sizeof(glm::mat4)}};
        m_pipeline.emplace(m_context, m_vertexShader, m_fragmentShader, description);
    }
    m_framebufferExtent = framebufferExtent;
    m_recreateSwapchain = false;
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

std::optional<ScanFrame> Renderer::RecordFrame(const AcquireResult &image, const Camera &camera, const Scene &scene)
{
    m_commandBuffer.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));

    std::optional<ScanFrame> scan;
    if (m_scanRequest)
    {
        const auto &request = *m_scanRequest;
        const auto &geometry = scene.ScanGeometry();
        const auto result =
            request.Mode == ScanMode::Mesh
                ? m_simulator.RecordScan(m_commandBuffer, *geometry.Mesh(), m_scanSensor, request.LocalFromSensor)
                : m_simulator.RecordScan(m_commandBuffer, *geometry.Gaussians(),
                                         {m_scanSensor, request.LocalFromSensor}, kGaussianAlphaThreshold);
        const auto &sensor = m_scanSensor.Description();
        scan.emplace(ScanFrame{result, request.Mode, sensor.BeamCount, sensor.AzimuthCount, request.LocalFromSensor});
        vulkan::RecordMemoryBarrier(
            m_commandBuffer, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageWrite,
            vk::PipelineStageFlagBits2::eVertexShader | vk::PipelineStageFlagBits2::eFragmentShader,
            vk::AccessFlagBits2::eShaderStorageRead);
    }

    vk::ImageMemoryBarrier2 colorBarrier;
    colorBarrier.setSrcStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput)
        .setDstStageMask(vk::PipelineStageFlagBits2::eColorAttachmentOutput)
        .setDstAccessMask(vk::AccessFlagBits2::eColorAttachmentWrite)
        .setOldLayout(vk::ImageLayout::eUndefined)
        .setNewLayout(vk::ImageLayout::eColorAttachmentOptimal)
        .setSrcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setDstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
        .setImage(image.Image)
        .setSubresourceRange({vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});
    auto depthBarrier = colorBarrier;
    depthBarrier.setSrcStageMask(kDepthStages)
        .setDstStageMask(kDepthStages)
        .setDstAccessMask(vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                          vk::AccessFlagBits2::eDepthStencilAttachmentWrite)
        .setNewLayout(vk::ImageLayout::eDepthStencilAttachmentOptimal)
        .setImage(m_depth->Image)
        .setSubresourceRange(kDepthRange);

    const std::array attachmentBarriers{colorBarrier, depthBarrier};
    vk::DependencyInfo dependency;
    dependency.setImageMemoryBarriers(attachmentBarriers);
    m_commandBuffer.pipelineBarrier2(dependency);

    vk::RenderingAttachmentInfo color;
    color.setImageView(image.View)
        .setImageLayout(vk::ImageLayout::eColorAttachmentOptimal)
        .setLoadOp(vk::AttachmentLoadOp::eClear)
        .setStoreOp(vk::AttachmentStoreOp::eStore)
        .setClearValue(vk::ClearValue(vk::ClearColorValue(kClearColor)));
    vk::RenderingAttachmentInfo depth;
    depth.setImageView(*m_depth->View)
        .setImageLayout(vk::ImageLayout::eDepthStencilAttachmentOptimal)
        .setLoadOp(vk::AttachmentLoadOp::eClear)
        .setStoreOp(vk::AttachmentStoreOp::eDontCare)
        .setClearValue(vk::ClearValue(vk::ClearDepthStencilValue(1.0f, 0)));
    const auto extent = m_swapchain->Extent();
    const vk::Rect2D renderArea({0, 0}, extent);
    vk::RenderingInfo rendering;
    rendering.setRenderArea(renderArea).setLayerCount(1).setColorAttachments(color).setPDepthAttachment(&depth);
    m_commandBuffer.beginRendering(rendering);

    const auto width = static_cast<float>(extent.width);
    const auto height = static_cast<float>(extent.height);
    const vk::Viewport viewport(0.0f, 0.0f, width, height, 0.0f, 1.0f);
    m_commandBuffer.setViewport(0, viewport);
    m_commandBuffer.setScissor(0, renderArea);
    m_commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, m_pipeline->Handle());
    const auto viewProjection = camera.ViewProjectionMatrix(width / height);
    const auto drawMesh = [this](const Mesh &mesh, const glm::mat4 &transform) {
        m_commandBuffer.pushConstants<glm::mat4>(m_pipeline->Layout(), vk::ShaderStageFlagBits::eVertex, 0, transform);
        mesh.RecordDraw(m_commandBuffer);
    };
    drawMesh(scene.Geometry(), viewProjection);

    const auto [x, y, z] = scene.LocalFromSensor();
    const glm::mat4 sensorModel{
        {x[0], y[0], z[0], 0.0f},
        {x[1], y[1], z[1], 0.0f},
        {x[2], y[2], z[2], 0.0f},
        {x[3], y[3], z[3], 1.0f},
    };
    drawMesh(m_lidarMarker, viewProjection * sensorModel);
    m_commandBuffer.endRendering();

    colorBarrier.setSrcAccessMask(vk::AccessFlagBits2::eColorAttachmentWrite)
        .setDstStageMask(vk::PipelineStageFlagBits2::eNone)
        .setDstAccessMask({})
        .setOldLayout(vk::ImageLayout::eColorAttachmentOptimal)
        .setNewLayout(vk::ImageLayout::ePresentSrcKHR);
    dependency.setImageMemoryBarriers(colorBarrier);
    m_commandBuffer.pipelineBarrier2(dependency);
    m_commandBuffer.end();
    return scan;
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
