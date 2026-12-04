#include "Mesh.h"

#include "rt/ASBuilder.h"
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

vulkan::Buffer MakeColorUpload(const vulkan::VulkanContext &context, std::size_t vertexCount,
                               std::span<const std::array<std::uint8_t, 3>> vertexColors)
{
    std::vector<VertexColor> colors(vertexCount, kDefaultMeshColor);
    for (std::size_t index = 0; index < vertexColors.size(); ++index)
    {
        const auto &rgb = vertexColors[index];
        colors[index] = {rgb[0], rgb[1], rgb[2], 255};
    }
    return MakeUploadBuffer(context, std::as_bytes(std::span(colors)));
}
} // namespace

Mesh::Mesh(const vulkan::VulkanContext &context, std::span<const std::array<float, 3>> positions,
           std::span<const std::uint32_t> indices, std::span<const std::array<std::uint8_t, 3>> vertexColors)
    : m_ownedGeometry(OwnedGeometry{vulkan::Buffer(context, {positions.size_bytes(), kVertexUsage}),
                                    vulkan::Buffer(context, {indices.size_bytes(), kIndexUsage})}),
      m_positions(m_ownedGeometry->Positions.Handle()), m_indices(m_ownedGeometry->Indices.Handle()),
      m_colors(context, {positions.size() * sizeof(VertexColor), kVertexUsage}),
      m_indexCount(static_cast<std::uint32_t>(indices.size()))
{
    const std::array staging{
        MakeUploadBuffer(context, std::as_bytes(positions)),
        MakeColorUpload(context, positions.size(), vertexColors),
        MakeUploadBuffer(context, std::as_bytes(indices)),
    };

    vulkan::CommandContext upload(context);
    const auto &commands = upload.Begin();
    commands.copyBuffer(staging[0].Handle(), m_positions, vk::BufferCopy(0, 0, positions.size_bytes()));
    commands.copyBuffer(staging[1].Handle(), m_colors.Handle(), vk::BufferCopy(0, 0, m_colors.Size()));
    commands.copyBuffer(staging[2].Handle(), m_indices, vk::BufferCopy(0, 0, indices.size_bytes()));
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eVertexAttributeInput |
                                    vk::PipelineStageFlagBits2::eIndexInput,
                                vk::AccessFlagBits2::eVertexAttributeRead | vk::AccessFlagBits2::eIndexRead);
    upload.End();
    upload.SubmitAndWait();
}

Mesh::Mesh(const vulkan::VulkanContext &context, const rt::TriangleGeometryView &geometry,
           std::span<const std::array<std::uint8_t, 3>> vertexColors)
    : m_positions(geometry.VertexBuffer.Handle()), m_indices(geometry.IndexBuffer.Handle()),
      m_colors(context, {geometry.VertexCount * sizeof(VertexColor), kVertexUsage}),
      m_vertexOffset(geometry.VertexOffset), m_indexOffset(geometry.IndexOffset), m_indexCount(geometry.IndexCount)
{
    const auto staging = MakeColorUpload(context, geometry.VertexCount, vertexColors);
    vulkan::CommandContext upload(context);
    const auto &commands = upload.Begin();
    commands.copyBuffer(staging.Handle(), m_colors.Handle(), vk::BufferCopy(0, 0, m_colors.Size()));
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eVertexAttributeInput,
                                vk::AccessFlagBits2::eVertexAttributeRead);
    upload.End();
    upload.SubmitAndWait();
}

void Mesh::RecordDraw(const vk::raii::CommandBuffer &commands) const
{
    const std::array vertexBuffers{m_positions, m_colors.Handle()};
    const std::array<vk::DeviceSize, 2> offsets{m_vertexOffset, 0};
    commands.bindVertexBuffers(0, vertexBuffers, offsets);
    commands.bindIndexBuffer(m_indices, m_indexOffset, vk::IndexType::eUint32);
    commands.drawIndexed(m_indexCount, 1, 0, 0, 0);
}
} // namespace raylidar::viewer
