#include "Splats.h"

#include "vulkan/CommandContext.h"
#include "vulkan/Shader.h"
#include "vulkan/Synchronization.h"

#include <raylidar/ScanTypes.h>
#include <raylidar/Vulkan.h>

#include <vk_radix_sort.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace raylidar::viewer
{
namespace
{
constexpr std::uint32_t kWorkgroupSize = 256;
constexpr std::uint32_t kVerticesPerSplat = 6;
constexpr auto kStorageUsage = vk::BufferUsageFlagBits::eStorageBuffer;
constexpr auto kUploadTargetUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;
constexpr auto kSortedUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eVertexBuffer;
constexpr auto kDrawCommandUsage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eIndirectBuffer |
                                   vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst;
constexpr vk::DeviceSize kVisibleCountOffset = offsetof(vk::DrawIndirectCommand, instanceCount);

struct SplatSortParameters
{
    glm::mat4 ViewProjection;
    glm::vec3 CameraPosition;
    std::uint32_t SplatCount;
};

std::uint32_t PackColor(const std::array<float, 3> &rgb)
{
    const auto channel = [](float value) {
        return static_cast<std::uint32_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
    };
    return channel(rgb[0]) | channel(rgb[1]) << 8 | channel(rgb[2]) << 16 | 0xff000000u;
}

vulkan::ComputePipeline MakePipeline(const vulkan::VulkanContext &context, const std::filesystem::path &shaderPath,
                                     std::uint32_t bindingCount)
{
    vulkan::ComputePipelineDescription description;
    description.PushConstantSize = sizeof(SplatSortParameters);
    description.DescriptorSets.resize(1);
    for (std::uint32_t binding = 0; binding < bindingCount; ++binding)
    {
        description.DescriptorSets[0].Bindings.emplace_back(binding, vk::DescriptorType::eStorageBuffer, 1,
                                                            vk::ShaderStageFlagBits::eCompute);
    }
    return {context, vulkan::Shader(context, shaderPath), description};
}

VrdxSorter CreateSorter(const vulkan::VulkanContext &context)
{
    const VrdxSorterCreateInfo description{*context.PhysicalDevice(), *context.Device(), VK_NULL_HANDLE};
    VrdxSorter sorter = VK_NULL_HANDLE;
    const auto result = static_cast<vk::Result>(vrdxCreateSorter(&description, &sorter));
    if (result != vk::Result::eSuccess)
    {
        throw vk::SystemError(vk::make_error_code(result), "vrdxCreateSorter");
    }
    return sorter;
}

vulkan::BufferDescription SortStorageDescription(VrdxSorter sorter, std::uint32_t splatCount)
{
    VrdxSorterStorageRequirements storage{};
    vrdxGetSorterStorageRequirements(sorter, splatCount, VRDX_SORT_MODE_KEY_VALUE, &storage);
    return {storage.size, static_cast<vk::BufferUsageFlags>(storage.usage)};
}
} // namespace

void Splats::SorterDeleter::operator()(VrdxSorter_T *sorter) const noexcept
{
    vrdxDestroySorter(sorter);
}

Splats::Splats(const vulkan::VulkanContext &context, const std::filesystem::path &shaderDirectory,
               const GaussianGeometryView &geometry)
    : m_splatCount(geometry.SplatCount), m_groupCount((geometry.SplatCount - 1) / kWorkgroupSize + 1),
      m_sorter(CreateSorter(context)),
      m_splats(context, {geometry.SplatCount * sizeof(GaussianSplat), kUploadTargetUsage}),
      m_colors(context, {geometry.SplatCount * sizeof(std::uint32_t), kUploadTargetUsage}),
      m_keys(context, {geometry.SplatCount * sizeof(std::uint32_t), kStorageUsage}),
      m_order(context, {geometry.SplatCount * sizeof(std::uint32_t), kStorageUsage}),
      m_sortStorage(context, SortStorageDescription(m_sorter.get(), geometry.SplatCount)),
      m_drawCommand(context, {sizeof(vk::DrawIndirectCommand), kDrawCommandUsage}),
      m_sortedSplats(context, {geometry.SplatCount * sizeof(GaussianSplat), kSortedUsage}),
      m_sortedColors(context, {geometry.SplatCount * sizeof(std::uint32_t), kSortedUsage}),
      m_keyPipeline(MakePipeline(context, shaderDirectory / "SplatSortKeys.spv", 4)),
      m_gatherPipeline(MakePipeline(context, shaderDirectory / "SplatGather.spv", 6)),
      m_keyBindings(context, m_keyPipeline), m_gatherBindings(context, m_gatherPipeline)
{
    std::vector<std::uint32_t> colors(geometry.Colors.size());
    std::ranges::transform(geometry.Colors, colors.begin(), PackColor);
    vulkan::Buffer staging(context,
                           {m_colors.Size(), vk::BufferUsageFlagBits::eTransferSrc, vulkan::BufferMemoryUsage::Upload});
    staging.Write(std::as_bytes(std::span(colors)));

    vulkan::CommandContext upload(context);
    const auto &commands = upload.Begin();
    commands.copyBuffer(geometry.Splats, m_splats.Handle(), vk::BufferCopy(0, 0, m_splats.Size()));
    commands.copyBuffer(staging.Handle(), m_colors.Handle(), vk::BufferCopy(0, 0, m_colors.Size()));
    commands.updateBuffer<vk::DrawIndirectCommand>(m_drawCommand.Handle(), 0,
                                                   vk::DrawIndirectCommand(kVerticesPerSplat, 0, 0, 0));
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageRead);
    upload.End();
    upload.SubmitAndWait();

    m_keyBindings.WriteBuffer(0, 0, m_splats);
    m_keyBindings.WriteBuffer(0, 1, m_keys);
    m_keyBindings.WriteBuffer(0, 2, m_order);
    m_keyBindings.WriteBuffer(0, 3, m_drawCommand);
    m_gatherBindings.WriteBuffer(0, 0, m_splats);
    m_gatherBindings.WriteBuffer(0, 1, m_colors);
    m_gatherBindings.WriteBuffer(0, 2, m_order);
    m_gatherBindings.WriteBuffer(0, 3, m_drawCommand);
    m_gatherBindings.WriteBuffer(0, 4, m_sortedSplats);
    m_gatherBindings.WriteBuffer(0, 5, m_sortedColors);
}

bool Splats::RecordSort(const vk::raii::CommandBuffer &commands, const glm::mat4 &viewProjection,
                        const glm::vec3 &cameraPosition) const
{
    if (m_sortedViewProjection == viewProjection)
    {
        return false;
    }
    m_sortedViewProjection = viewProjection;

    constexpr auto compute = vk::PipelineStageFlagBits2::eComputeShader;
    constexpr auto read = vk::AccessFlagBits2::eShaderStorageRead;
    constexpr auto write = vk::AccessFlagBits2::eShaderStorageWrite;
    const SplatSortParameters parameters{viewProjection, cameraPosition, m_splatCount};

    commands.fillBuffer(m_drawCommand.Handle(), kVisibleCountOffset, sizeof(std::uint32_t), 0);
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite,
                                compute, read | write);

    commands.bindPipeline(vk::PipelineBindPoint::eCompute, m_keyPipeline.Handle());
    commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute, m_keyPipeline.Layout(), 0, m_keyBindings.Handles(),
                                {});
    commands.pushConstants<SplatSortParameters>(m_keyPipeline.Layout(), vk::ShaderStageFlagBits::eCompute, 0,
                                                parameters);
    commands.dispatch(m_groupCount, 1, 1);
    vulkan::RecordMemoryBarrier(commands, compute, write, compute | vk::PipelineStageFlagBits2::eAllTransfer,
                                read | write | vk::AccessFlagBits2::eTransferRead);

    VrdxSortInfo sort{};
    sort.elementCount = m_splatCount;
    sort.elementCountBuffer = m_drawCommand.Handle();
    sort.elementCountOffset = kVisibleCountOffset;
    sort.keysBuffer = m_keys.Handle();
    sort.valuesBuffer = m_order.Handle();
    sort.storageBuffer = m_sortStorage.Handle();
    vrdxCmdSort(*commands, m_sorter.get(), &sort);
    vulkan::RecordMemoryBarrier(commands, compute, write, compute, read);

    commands.bindPipeline(vk::PipelineBindPoint::eCompute, m_gatherPipeline.Handle());
    commands.bindDescriptorSets(vk::PipelineBindPoint::eCompute, m_gatherPipeline.Layout(), 0,
                                m_gatherBindings.Handles(), {});
    commands.pushConstants<SplatSortParameters>(m_gatherPipeline.Layout(), vk::ShaderStageFlagBits::eCompute, 0,
                                                parameters);
    commands.dispatch(m_groupCount, 1, 1);
    vulkan::RecordMemoryBarrier(commands, compute, write,
                                vk::PipelineStageFlagBits2::eVertexAttributeInput |
                                    vk::PipelineStageFlagBits2::eDrawIndirect,
                                vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eIndirectCommandRead);
    return true;
}

void Splats::RecordDraw(const vk::raii::CommandBuffer &commands) const
{
    const std::array vertexBuffers{m_sortedSplats.Handle(), m_sortedColors.Handle()};
    const std::array<vk::DeviceSize, 2> offsets{0, 0};
    commands.bindVertexBuffers(0, vertexBuffers, offsets);
    commands.drawIndirect(m_drawCommand.Handle(), 0, 1, sizeof(vk::DrawIndirectCommand));
}
} // namespace raylidar::viewer
