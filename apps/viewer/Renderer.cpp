#include "Renderer.h"

#include "Camera.h"
#include "vulkan/CommandContext.h"
#include "vulkan/Synchronization.h"
#include "vulkan/VulkanContext.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace raylidar::viewer
{
namespace
{
constexpr std::array kClearColor{0.0f, 0.0f, 0.0f, 1.0f};
constexpr std::array<std::uint8_t, 4> kDefaultMeshColor{140, 140, 140, 255};
constexpr std::array<std::array<float, 3>, 4> kLidarMarkerPositions{{
    {5.0f, 0.0f, 0.0f},
    {-2.0f, 2.0f, 0.0f},
    {-2.0f, -2.0f, 0.0f},
    {-2.0f, 0.0f, 2.0f},
}};
constexpr std::array<std::uint32_t, 12> kLidarMarkerIndices{0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2};
constexpr std::array<std::uint8_t, 4> kLidarMarkerColor{255, 102, 14, 255};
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

vulkan::Buffer MakeUploadBuffer(const vulkan::VulkanContext &context, std::span<const std::byte> bytes)
{
    vulkan::Buffer staging(context,
                           {bytes.size(), vk::BufferUsageFlagBits::eTransferSrc, vulkan::BufferMemoryUsage::Upload});
    staging.Write(bytes);
    return staging;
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

Renderer::Renderer(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory)
    : m_context(context), m_vertexShader(context, shaderDirectory / "MeshVertex.spv"),
      m_fragmentShader(context, shaderDirectory / "MeshFragment.spv"),
      m_lidarMarker(UploadMesh(kLidarMarkerPositions, kLidarMarkerIndices, kLidarMarkerColors)),
      m_depthFormat(SelectDepthFormat(context))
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

void Renderer::SetMesh(std::span<const std::array<float, 3>> positions, std::span<const std::uint32_t> indices,
                       std::span<const std::array<std::uint8_t, 3>> vertexColors)
{
    std::vector<std::array<std::uint8_t, 4>> colors(positions.size(), kDefaultMeshColor);
    for (std::size_t index = 0; index < vertexColors.size(); ++index)
    {
        const auto &rgb = vertexColors[index];
        colors[index] = {rgb[0], rgb[1], rgb[2], 255};
    }

    WaitForFrame();
    m_mesh.emplace(UploadMesh(positions, indices, colors));
}

Renderer::MeshBuffers Renderer::UploadMesh(std::span<const std::array<float, 3>> positions,
                                           std::span<const std::uint32_t> indices,
                                           std::span<const std::array<std::uint8_t, 4>> colors)
{
    const auto positionBytes = std::as_bytes(positions);
    const auto colorBytes = std::as_bytes(colors);
    const auto indexBytes = std::as_bytes(indices);
    constexpr auto vertexUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eVertexBuffer;
    constexpr auto indexUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer;
    MeshBuffers mesh{vulkan::Buffer(m_context, {positionBytes.size(), vertexUsage}),
                     vulkan::Buffer(m_context, {colorBytes.size(), vertexUsage}),
                     vulkan::Buffer(m_context, {indexBytes.size(), indexUsage}),
                     static_cast<std::uint32_t>(indices.size())};

    const std::array staging{
        MakeUploadBuffer(m_context, positionBytes),
        MakeUploadBuffer(m_context, colorBytes),
        MakeUploadBuffer(m_context, indexBytes),
    };
    vulkan::CommandContext upload(m_context);
    const auto &commands = upload.Begin();
    commands.copyBuffer(staging[0].Handle(), mesh.Positions.Handle(), vk::BufferCopy(0, 0, positionBytes.size()));
    commands.copyBuffer(staging[1].Handle(), mesh.Colors.Handle(), vk::BufferCopy(0, 0, colorBytes.size()));
    commands.copyBuffer(staging[2].Handle(), mesh.Indices.Handle(), vk::BufferCopy(0, 0, indexBytes.size()));
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eVertexAttributeInput |
                                    vk::PipelineStageFlagBits2::eIndexInput,
                                vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eIndexRead);
    upload.End();
    upload.SubmitAndWait();
    return mesh;
}

void Renderer::DrawFrame(vk::Extent2D framebufferExtent, const Camera &camera,
                         const simulation::Transform &localFromSensor)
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
        return;
    }

    m_commandPool.reset();
    RecordFrame(image, camera, localFromSensor);
    Submit(image);
    const auto presentResult = m_swapchain->Present(image.ImageIndex);
    m_recreateSwapchain = image.Result == vk::Result::eSuboptimalKHR || presentResult == vk::Result::eSuboptimalKHR ||
                          presentResult == vk::Result::eErrorOutOfDateKHR;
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

void Renderer::RecordFrame(const AcquireResult &image, const Camera &camera,
                           const simulation::Transform &localFromSensor)
{
    m_commandBuffer.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));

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
    const auto drawMesh = [this](const MeshBuffers &mesh, const glm::mat4 &transform) {
        m_commandBuffer.pushConstants<glm::mat4>(m_pipeline->Layout(), vk::ShaderStageFlagBits::eVertex, 0, transform);
        const std::array vertexBuffers{mesh.Positions.Handle(), mesh.Colors.Handle()};
        constexpr std::array<vk::DeviceSize, 2> offsets{};
        m_commandBuffer.bindVertexBuffers(0, vertexBuffers, offsets);
        m_commandBuffer.bindIndexBuffer(mesh.Indices.Handle(), 0, vk::IndexType::eUint32);
        m_commandBuffer.drawIndexed(mesh.IndexCount, 1, 0, 0, 0);
    };
    drawMesh(*m_mesh, viewProjection);

    const auto &x = localFromSensor[0];
    const auto &y = localFromSensor[1];
    const auto &z = localFromSensor[2];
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
