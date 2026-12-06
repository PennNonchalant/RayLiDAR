#include "Renderer.h"

#include "Camera.h"
#include "Scene.h"
#include "vulkan/Synchronization.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <glm/ext/matrix_transform.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <vulkan/vulkan_format_traits.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace raylidar::viewer
{
namespace
{
constexpr std::array kClearColor{0.012f, 0.015f, 0.022f, 1.0f};
constexpr std::uint32_t kScanPointVertexCount = 6;
constexpr float kScanPointSize = 2.5f;
constexpr float kRangeImageMargin = 8.0f;
constexpr float kRangeImageStretch = 4.0f;
constexpr float kRangeImageMaxHeightFraction = 0.3f;
constexpr std::array<std::array<float, 3>, 4> kLidarMarkerPositions{{
    {5.0f, 0.0f, 0.0f},
    {-2.0f, 2.0f, 0.0f},
    {-2.0f, -2.0f, 0.0f},
    {-2.0f, 0.0f, 2.0f},
}};
constexpr std::array<std::uint32_t, 12> kLidarMarkerIndices{0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2};
constexpr std::array<std::uint8_t, 3> kLidarMarkerColor{8, 176, 44};
constexpr std::array kLidarMarkerColors{kLidarMarkerColor, kLidarMarkerColor, kLidarMarkerColor, kLidarMarkerColor};
constexpr std::uint32_t kFrameStartTimestamp = 0;
constexpr std::uint32_t kSortEndTimestamp = 1;
constexpr std::uint32_t kFrameEndTimestamp = 2;
constexpr std::uint32_t kScanStartTimestamp = 3;
constexpr std::uint32_t kScanEndTimestamp = 4;
constexpr std::uint32_t kFrameTimestampCount = 3;
constexpr std::uint32_t kScanTimestampCount = 2;
constexpr std::uint32_t kTimestampCount = kFrameTimestampCount + kScanTimestampCount;
constexpr double kNanosecondsPerMillisecond = 1.0e6;
constexpr vk::ImageSubresourceRange kDepthRange(vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1);
constexpr auto kDepthStages =
    vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests;

struct MeshPushConstants
{
    glm::mat4 ViewProjection;
    std::uint32_t ApplyLighting;
    std::uint32_t DecodeSrgb;
};

struct SplatPushConstants
{
    glm::mat4 ViewProjection;
    glm::vec2 ViewportSize;
};

struct ScanPointPushConstants
{
    glm::mat4 ViewProjection;
    glm::vec3 CameraPosition;
    float PointSize;
    glm::vec2 ViewportSize;
    float RangeMax;
};

struct RangeImagePushConstants
{
    glm::vec2 PanelOrigin;
    glm::vec2 CellSize;
    std::uint32_t BeamCount;
    std::uint32_t AzimuthCount;
};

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
                   Simulator &simulator, const SensorConfig &sensor)
    : m_context(context), m_vertexShader(context, shaderDirectory / "viewer" / "MeshVertex.spv"),
      m_fragmentShader(context, shaderDirectory / "viewer" / "MeshFragment.spv"),
      m_pointVertexShader(context, shaderDirectory / "viewer" / "ScanPointVertex.spv"),
      m_pointFragmentShader(context, shaderDirectory / "viewer" / "ScanPointFragment.spv"),
      m_splatVertexShader(context, shaderDirectory / "viewer" / "SplatVertex.spv"),
      m_splatFragmentShader(context, shaderDirectory / "viewer" / "SplatFragment.spv"),
      m_rangeImageVertexShader(context, shaderDirectory / "viewer" / "RangeImageVertex.spv"),
      m_lidarMarker(context, kLidarMarkerPositions, kLidarMarkerIndices, kLidarMarkerColors), m_simulator(simulator),
      m_beamCount(sensor.BeamCount), m_azimuthCount(sensor.AzimuthCount), m_rangeMax(sensor.RangeMax),
      m_depthFormat(SelectDepthFormat(context)),
      m_timestampPeriod(context.PhysicalDeviceProperties().limits.timestampPeriod)
{
    const auto &device = context.Device();
    m_commandPool = vk::raii::CommandPool(device, vk::CommandPoolCreateInfo({}, context.ComputeQueueFamilyIndex()));
    auto commandBuffers = device.allocateCommandBuffers({*m_commandPool, vk::CommandBufferLevel::ePrimary, 1});
    m_commandBuffer = std::move(commandBuffers.front());
    m_frameFence = vk::raii::Fence(device, vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled));
    m_imageAvailable = vk::raii::Semaphore(device, vk::SemaphoreCreateInfo{});
    m_timestamps = vk::raii::QueryPool(device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, kTimestampCount));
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

void Renderer::RequestScan(SceneMode mode, const Pose &worldFromSensor)
{
    m_scanRequest = ScanRequest{mode, worldFromSensor};
}

void Renderer::ResetScans()
{
    WaitForFrame();
    m_scanRequest.reset();
    m_latestScan.reset();
}

bool Renderer::DrawFrame(vk::Extent2D framebufferExtent, const Camera &camera, const Scene &scene,
                         const ViewLayers &layers)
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
    const auto scan = RecordFrame(image, camera, scene, layers);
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
            bindings,
            attributes,
            colorFormat,
            m_depthFormat,
            {vk::ShaderStageFlagBits::eVertex, 0, sizeof(MeshPushConstants)}};
        m_pipeline.emplace(m_context, m_vertexShader, m_fragmentShader, description);

        constexpr std::array pointBindings{
            vk::VertexInputBindingDescription(0, sizeof(LocalRay), vk::VertexInputRate::eInstance),
            vk::VertexInputBindingDescription(1, sizeof(TraceHit), vk::VertexInputRate::eInstance),
        };
        constexpr std::array pointAttributes{
            vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, offsetof(LocalRay, Origin)),
            vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32G32B32Sfloat, offsetof(LocalRay, Direction)),
            vk::VertexInputAttributeDescription(2, 1, vk::Format::eR32Sfloat, offsetof(TraceHit, T)),
            vk::VertexInputAttributeDescription(3, 1, vk::Format::eR32Uint, offsetof(TraceHit, Source)),
        };
        const vulkan::GraphicsPipelineDescription pointDescription{
            pointBindings,
            pointAttributes,
            colorFormat,
            m_depthFormat,
            {vk::ShaderStageFlagBits::eVertex, 0, sizeof(ScanPointPushConstants)}};
        m_pointPipeline.emplace(m_context, m_pointVertexShader, m_pointFragmentShader, pointDescription);

        constexpr std::array splatBindings{
            vk::VertexInputBindingDescription(0, sizeof(GaussianSplat), vk::VertexInputRate::eInstance),
            vk::VertexInputBindingDescription(1, sizeof(std::uint32_t), vk::VertexInputRate::eInstance),
        };
        constexpr std::array splatAttributes{
            vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, offsetof(GaussianSplat, Center)),
            vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32Sfloat, offsetof(GaussianSplat, Opacity)),
            vk::VertexInputAttributeDescription(2, 0, vk::Format::eR32G32B32A32Sfloat, offsetof(GaussianSplat, AxisU)),
            vk::VertexInputAttributeDescription(3, 0, vk::Format::eR32G32B32A32Sfloat, offsetof(GaussianSplat, AxisV)),
            vk::VertexInputAttributeDescription(4, 1, vk::Format::eR8G8B8A8Unorm, 0),
        };
        const vulkan::GraphicsPipelineDescription splatDescription{
            splatBindings,
            splatAttributes,
            colorFormat,
            m_depthFormat,
            {vk::ShaderStageFlagBits::eVertex, 0, sizeof(SplatPushConstants)},
            true};
        m_splatPipeline.emplace(m_context, m_splatVertexShader, m_splatFragmentShader, splatDescription);

        constexpr std::array rangeImageBindings{
            vk::VertexInputBindingDescription(0, sizeof(TraceHit), vk::VertexInputRate::eInstance),
        };
        constexpr std::array rangeImageAttributes{
            vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32Sfloat, offsetof(TraceHit, T)),
            vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32Uint, offsetof(TraceHit, Source)),
        };
        const vulkan::GraphicsPipelineDescription rangeImageDescription{
            rangeImageBindings,
            rangeImageAttributes,
            colorFormat,
            m_depthFormat,
            {vk::ShaderStageFlagBits::eVertex, 0, sizeof(RangeImagePushConstants)}};
        m_rangeImagePipeline.emplace(m_context, m_rangeImageVertexShader, m_pointFragmentShader, rangeImageDescription);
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

        const auto toMilliseconds = [this](std::uint64_t ticks) {
            return static_cast<double>(ticks) * m_timestampPeriod / kNanosecondsPerMillisecond;
        };
        const auto [frameResult, ticks] = m_timestamps.getResults<std::uint64_t>(
            kFrameStartTimestamp, kFrameTimestampCount, kFrameTimestampCount * sizeof(std::uint64_t),
            sizeof(std::uint64_t), vk::QueryResultFlagBits::e64);
        const auto milliseconds = [&](std::uint32_t begin, std::uint32_t end) {
            return toMilliseconds(ticks[end] - ticks[begin]);
        };
        if (m_scanTimedInFrame)
        {
            const auto [scanResult, scanTicks] = m_timestamps.getResults<std::uint64_t>(
                kScanStartTimestamp, kScanTimestampCount, kScanTimestampCount * sizeof(std::uint64_t),
                sizeof(std::uint64_t), vk::QueryResultFlagBits::e64);
            m_frameTimings.ScanMilliseconds = toMilliseconds(scanTicks[1] - scanTicks[0]);
        }
        if (m_splatsSortedInFrame)
        {
            m_frameTimings.SplatSortMilliseconds = milliseconds(kFrameStartTimestamp, kSortEndTimestamp);
        }
        m_frameTimings.DrawMilliseconds = milliseconds(kSortEndTimestamp, kFrameEndTimestamp);
        m_frameTimings.FrameMilliseconds = milliseconds(kFrameStartTimestamp, kFrameEndTimestamp);
    }
}

std::optional<ScanFrame> Renderer::RecordFrame(const AcquireResult &image, const Camera &camera, const Scene &scene,
                                               const ViewLayers &layers)
{
    m_commandBuffer.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));

    const auto extent = m_swapchain->Extent();
    const auto width = static_cast<float>(extent.width);
    const auto height = static_cast<float>(extent.height);
    const auto viewProjection = camera.ViewProjectionMatrix(width / height);

    m_commandBuffer.resetQueryPool(*m_timestamps, 0, kTimestampCount);
    std::optional<ScanFrame> scan;
    m_scanTimedInFrame = m_scanRequest.has_value();
    if (m_scanRequest)
    {
        const auto &request = *m_scanRequest;
        const auto &geometry = scene.ScanGeometry();
        m_commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *m_timestamps, kScanStartTimestamp);
        const auto result = m_simulator.RecordScan(m_commandBuffer, geometry, request.Mode, request.WorldFromSensor);
        m_commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *m_timestamps, kScanEndTimestamp);
        scan.emplace(ScanFrame{result, request.Mode, m_beamCount, m_azimuthCount, request.WorldFromSensor});
        vulkan::RecordMemoryBarrier(
            m_commandBuffer, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageWrite,
            vk::PipelineStageFlagBits2::eVertexAttributeInput, vk::AccessFlagBits2::eVertexAttributeRead);
    }

    m_commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *m_timestamps, kFrameStartTimestamp);
    const auto &splats = scene.GaussianSplats();
    const bool drawSplats = layers.Splats && splats;
    m_splatsSortedInFrame = drawSplats && splats->RecordSort(m_commandBuffer, viewProjection, camera.Position);
    m_commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *m_timestamps, kSortEndTimestamp);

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
    const vk::Rect2D renderArea({0, 0}, extent);
    vk::RenderingInfo rendering;
    rendering.setRenderArea(renderArea).setLayerCount(1).setColorAttachments(color).setPDepthAttachment(&depth);
    m_commandBuffer.beginRendering(rendering);

    const vk::Viewport viewport(0.0f, 0.0f, width, height, 0.0f, 1.0f);
    m_commandBuffer.setViewport(0, viewport);
    m_commandBuffer.setScissor(0, renderArea);
    m_commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, m_pipeline->Handle());
    const bool srgbAttachment = std::string_view(vk::componentNumericFormat(m_swapchain->ColorFormat(), 0)) == "SRGB";
    const auto drawMesh = [this, srgbAttachment](const Mesh &mesh, const glm::mat4 &transform, bool applyLighting) {
        const MeshPushConstants parameters{transform, applyLighting, srgbAttachment && !applyLighting};
        m_commandBuffer.pushConstants<MeshPushConstants>(m_pipeline->Layout(), vk::ShaderStageFlagBits::eVertex, 0,
                                                         parameters);
        mesh.RecordDraw(m_commandBuffer);
    };
    if (layers.Mesh)
    {
        drawMesh(scene.Geometry(), viewProjection, false);
    }

    if (layers.LidarMarker)
    {
        const auto &pose = scene.WorldFromSensor();
        const auto &origin = scene.ScanGeometry().Info().Origin;
        const glm::dmat4 sensorModel{
            {pose[0][0], pose[1][0], pose[2][0], 0.0},
            {pose[0][1], pose[1][1], pose[2][1], 0.0},
            {pose[0][2], pose[1][2], pose[2][2], 0.0},
            {pose[0][3] - origin[0], pose[1][3] - origin[1], pose[2][3] - origin[2], 1.0},
        };
        drawMesh(m_lidarMarker, viewProjection * glm::mat4(glm::scale(sensorModel, glm::dvec3(scene.LidarScale()))),
                 true);
    }

    if (drawSplats)
    {
        m_commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, m_splatPipeline->Handle());
        const SplatPushConstants parameters{viewProjection, {width, height}};
        m_commandBuffer.pushConstants<SplatPushConstants>(m_splatPipeline->Layout(), vk::ShaderStageFlagBits::eVertex,
                                                          0, parameters);
        splats->RecordDraw(m_commandBuffer);
    }

    const auto &points = scan ? scan : m_latestScan;
    if (points)
    {
        const std::array vertexBuffers{points->Scan.Rays, points->Scan.Hits};
        const std::array<vk::DeviceSize, 2> offsets{0, 0};
        const ScanPointPushConstants parameters{
            viewProjection, camera.Position, kScanPointSize, {width, height}, m_rangeMax};
        m_commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, m_pointPipeline->Handle());
        m_commandBuffer.bindVertexBuffers(0, vertexBuffers, offsets);
        m_commandBuffer.pushConstants<ScanPointPushConstants>(m_pointPipeline->Layout(),
                                                              vk::ShaderStageFlagBits::eVertex, 0, parameters);
        m_commandBuffer.draw(kScanPointVertexCount, points->Scan.RayCount, 0, 0);
        if (layers.RangeImage)
        {
            RecordRangeImage(*points, width, height);
        }
    }
    m_commandBuffer.endRendering();
    m_commandBuffer.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *m_timestamps, kFrameEndTimestamp);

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

void Renderer::RecordRangeImage(const ScanFrame &scan, float width, float height)
{
    const float panelWidth = width - 2.0f * kRangeImageMargin;
    const float panelHeight = std::min(panelWidth * static_cast<float>(scan.BeamCount) /
                                           static_cast<float>(scan.AzimuthCount) * kRangeImageStretch,
                                       height * kRangeImageMaxHeightFraction);
    const glm::vec2 pixelsToClip{2.0f / width, 2.0f / height};
    const RangeImagePushConstants parameters{
        glm::vec2(kRangeImageMargin, height - kRangeImageMargin - panelHeight) * pixelsToClip - 1.0f,
        glm::vec2(panelWidth / static_cast<float>(scan.AzimuthCount),
                  panelHeight / static_cast<float>(scan.BeamCount)) *
            pixelsToClip,
        scan.BeamCount, scan.AzimuthCount};
    const vk::DeviceSize offset = 0;
    m_commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics, m_rangeImagePipeline->Handle());
    m_commandBuffer.bindVertexBuffers(0, scan.Scan.Hits, offset);
    m_commandBuffer.pushConstants<RangeImagePushConstants>(m_rangeImagePipeline->Layout(),
                                                           vk::ShaderStageFlagBits::eVertex, 0, parameters);
    m_commandBuffer.draw(kScanPointVertexCount, scan.Scan.RayCount, 0, 0);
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
