#include "Mesh.h"

#include "vulkan/CommandContext.h"
#include "vulkan/Synchronization.h"

#include <cstddef>
#include <vector>

namespace raylidar::viewer
{
namespace
{
using VertexColor = std::array<std::uint8_t, 4>;

constexpr VertexColor kDefaultMeshColor{140, 140, 140, 255};
constexpr auto kVertexUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eVertexBuffer;
constexpr auto kIndexUsage = vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eIndexBuffer;

vulkan::Buffer MakeUploadBuffer(const vulkan::VulkanContext &context, std::span<const std::byte> bytes)
{
    vulkan::Buffer staging(context,
                           {bytes.size(), vk::BufferUsageFlagBits::eTransferSrc, vulkan::BufferMemoryUsage::Upload});
    staging.Write(bytes);
    return staging;
}
} // namespace

Mesh::Mesh(const vulkan::VulkanContext &context, std::span<const std::array<float, 3>> positions,
           std::span<const std::uint32_t> indices, std::span<const std::array<std::uint8_t, 3>> vertexColors)
    : m_positions(context, {positions.size_bytes(), kVertexUsage}),
      m_colors(context, {positions.size() * sizeof(VertexColor), kVertexUsage}),
      m_indices(context, {indices.size_bytes(), kIndexUsage}), m_indexCount(static_cast<std::uint32_t>(indices.size()))
{
    std::vector<VertexColor> colors(positions.size(), kDefaultMeshColor);
    for (std::size_t index = 0; index < vertexColors.size(); ++index)
    {
        const auto &rgb = vertexColors[index];
        colors[index] = {rgb[0], rgb[1], rgb[2], 255};
    }

    const std::array staging{
        MakeUploadBuffer(context, std::as_bytes(positions)),
        MakeUploadBuffer(context, std::as_bytes(std::span(colors))),
        MakeUploadBuffer(context, std::as_bytes(indices)),
    };

    vulkan::CommandContext upload(context);
    const auto &commands = upload.Begin();
    commands.copyBuffer(staging[0].Handle(), m_positions.Handle(), vk::BufferCopy(0, 0, m_positions.Size()));
    commands.copyBuffer(staging[1].Handle(), m_colors.Handle(), vk::BufferCopy(0, 0, m_colors.Size()));
    commands.copyBuffer(staging[2].Handle(), m_indices.Handle(), vk::BufferCopy(0, 0, m_indices.Size()));
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eVertexAttributeInput |
                                    vk::PipelineStageFlagBits2::eIndexInput,
                                vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eIndexRead);
    upload.End();
    upload.SubmitAndWait();
}

void Mesh::RecordDraw(const vk::raii::CommandBuffer &commands) const
{
    const std::array vertexBuffers{m_positions.Handle(), m_colors.Handle()};
    constexpr std::array<vk::DeviceSize, 2> offsets{};
    commands.bindVertexBuffers(0, vertexBuffers, offsets);
    commands.bindIndexBuffer(m_indices.Handle(), 0, vk::IndexType::eUint32);
    commands.drawIndexed(m_indexCount, 1, 0, 0, 0);
}
} // namespace raylidar::viewer
