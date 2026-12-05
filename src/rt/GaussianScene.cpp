#include "GaussianScene.h"

#include "GaussianMorton.h"
#include "SceneBuffers.h"
#include "vulkan/Shader.h"
#include "vulkan/Synchronization.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <algorithm>
#include <utility>

namespace raylidar::rt
{
namespace
{
using Position = std::array<float, 3>;

constexpr std::uint32_t kVerticesPerGaussian = 4;
constexpr std::uint32_t kTrianglesPerGaussian = 2;
constexpr std::uint32_t kIndicesPerGaussian = 3 * kTrianglesPerGaussian;
constexpr std::uint32_t kMortonAxisBits = 10;
constexpr std::uint32_t kProxyWorkgroupSize = 64;

struct GaussianProxyParameters
{
    float SigmaCutoff;
    std::uint32_t GaussianCount;
    std::uint32_t IndexGaussianCount;
    std::uint32_t GaussianIndexStride;
    std::uint32_t DispatchWidth;
};

struct GaussianProxyGeometry
{
    std::vector<Position> Vertices;
    std::vector<std::uint32_t> Indices;
};

std::uint32_t MortonCode(const Position &center, const Position &minimum, const Position &scale)
{
    std::uint32_t code = 0;
    for (std::uint32_t axis = 0; axis < center.size(); ++axis)
    {
        const auto coordinate = static_cast<std::uint32_t>((center[axis] - minimum[axis]) * scale[axis]);
        for (std::uint32_t bit = 0; bit < kMortonAxisBits; ++bit)
        {
            code |= ((coordinate >> bit) & 1u) << (3 * bit + axis);
        }
    }
    return code;
}

void SortByMortonCode(std::span<const Gaussian> gaussians, std::span<std::uint32_t> indices)
{
    Position minimum = gaussians.front().Center;
    Position maximum = minimum;
    for (const auto &gaussian : gaussians)
    {
        for (std::size_t axis = 0; axis < minimum.size(); ++axis)
        {
            minimum[axis] = std::min(minimum[axis], gaussian.Center[axis]);
            maximum[axis] = std::max(maximum[axis], gaussian.Center[axis]);
        }
    }

    Position scale{};
    for (std::size_t axis = 0; axis < scale.size(); ++axis)
    {
        const float extent = maximum[axis] - minimum[axis];
        scale[axis] = extent > 0.0f ? static_cast<float>((1u << kMortonAxisBits) - 1u) / extent : 0.0f;
    }

    std::vector<std::pair<std::uint32_t, std::uint32_t>> keys;
    keys.reserve(gaussians.size());
    for (std::uint32_t index = 0; index < gaussians.size(); ++index)
    {
        keys.emplace_back(MortonCode(gaussians[index].Center, minimum, scale), index);
    }
    std::sort(keys.begin(), keys.end());
    std::transform(keys.begin(), keys.end(), indices.begin(), [](const auto &key) { return key.second; });
}

GaussianProxyGeometry MakeCpuProxyGeometry(std::span<const Gaussian> gaussians,
                                           std::span<const std::uint32_t> gaussianIndices, float sigmaCutoff,
                                           std::uint32_t gaussiansPerBatch)
{
    GaussianProxyGeometry geometry;
    geometry.Vertices.reserve(gaussians.size() * kVerticesPerGaussian);
    geometry.Indices.reserve(gaussians.size() * kIndicesPerGaussian);
    const bool useMortonOrder = !gaussianIndices.empty();

    for (std::size_t first = 0; first < gaussians.size(); first += gaussiansPerBatch)
    {
        const auto count =
            static_cast<std::uint32_t>(std::min<std::size_t>(gaussians.size() - first, gaussiansPerBatch));
        for (std::uint32_t index = 0; index < count; ++index)
        {
            const auto slot = first + index;
            const auto &gaussian = gaussians[useMortonOrder ? gaussianIndices[slot] : slot];
            const float extentU = sigmaCutoff * gaussian.SigmaU;
            const float extentV = sigmaCutoff * gaussian.SigmaV;
            std::array<Position, kVerticesPerGaussian> corners{};

            for (std::size_t axis = 0; axis < gaussian.Center.size(); ++axis)
            {
                const float center = gaussian.Center[axis];
                const float u = extentU * gaussian.AxisU[axis];
                const float v = extentV * gaussian.AxisV[axis];
                corners[0][axis] = center - u - v;
                corners[1][axis] = center + u - v;
                corners[2][axis] = center + u + v;
                corners[3][axis] = center - u + v;
            }

            const auto base = index * kVerticesPerGaussian;
            geometry.Vertices.insert(geometry.Vertices.end(), corners.begin(), corners.end());
            geometry.Indices.insert(geometry.Indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        }
    }

    return geometry;
}

vulkan::ComputePipelineDescription MakeProxyPipelineDescription()
{
    vulkan::ComputePipelineDescription description;
    description.PushConstantSize = sizeof(GaussianProxyParameters);
    description.DescriptorSets.resize(1);
    description.DescriptorSets[0].Bindings = {
        {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
    };
    return description;
}

void RecordCopy(const vk::raii::CommandBuffer &commandBuffer, const vulkan::Buffer &source,
                const vulkan::Buffer &destination)
{
    commandBuffer.copyBuffer(source.Handle(), destination.Handle(), vk::BufferCopy(0, 0, destination.Size()));
}
} // namespace

GaussianScene::ProxyDispatch::ProxyDispatch(const vulkan::VulkanContext &context,
                                            const std::filesystem::path &shaderPath)
    : Pipeline(context, vulkan::Shader(context, shaderPath), MakeProxyPipelineDescription()),
      Bindings(context, Pipeline), MaxGroupsX(context.PhysicalDeviceProperties().limits.maxComputeWorkGroupCount[0])
{
}

GaussianScene::GaussianScene(const vulkan::VulkanContext &context, const GaussianSceneDescription &description)
    : m_sigmaCutoff(description.SigmaCutoff), m_gaussianCount(static_cast<std::uint32_t>(description.Gaussians.size())),
      m_gaussiansPerBatch(description.BlasGroupSizeLog2 == 0 ? m_gaussianCount : 1u << description.BlasGroupSizeLog2),
      m_gaussianBuffer(context, {description.Gaussians.size_bytes(), vk::BufferUsageFlagBits::eTransferDst |
                                                                         vk::BufferUsageFlagBits::eStorageBuffer |
                                                                         vk::BufferUsageFlagBits::eTransferSrc})
{
    const bool useGpuProxy = !description.ProxyShader.empty();
    const auto geometryUsage =
        useGpuProxy ? vk::BufferUsageFlagBits::eStorageBuffer : vk::BufferUsageFlagBits::eTransferDst;
    const vk::DeviceSize indexGaussianCount =
        useGpuProxy ? std::min(m_gaussianCount, m_gaussiansPerBatch) : m_gaussianCount;
    const vk::DeviceSize vertexBytes = description.Gaussians.size() * kVerticesPerGaussian * sizeof(Position);
    const vk::DeviceSize indexBytes = indexGaussianCount * kIndicesPerGaussian * sizeof(std::uint32_t);

    auto &resources = m_buildResources.emplace(BuildResources{
        MakeTriangleBuildInputBuffer(context, vertexBytes, geometryUsage),
        MakeTriangleBuildInputBuffer(context, indexBytes, geometryUsage),
        MakeStagingBuffer(context, std::as_bytes(description.Gaussians)),
        std::nullopt,
        std::nullopt,
        std::nullopt,
    });

    std::vector<std::uint32_t> gaussianIndices;
    if (description.BlasGroupSizeLog2 != 0)
    {
        constexpr auto usage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
                               vk::BufferUsageFlagBits::eTransferSrc;
        m_gaussianIndexBuffer.emplace(context,
                                      vulkan::BufferDescription{m_gaussianCount * sizeof(std::uint32_t), usage});
        if (description.GpuMorton)
        {
            resources.Morton =
                std::make_unique<GaussianMorton>(context, description.ProxyShader.parent_path(), m_gaussianBuffer,
                                                 *m_gaussianIndexBuffer, m_gaussianCount);
        }
        else
        {
            gaussianIndices.resize(m_gaussianCount);
            SortByMortonCode(description.Gaussians, gaussianIndices);
            resources.GaussianIndexUpload.emplace(
                MakeStagingBuffer(context, std::as_bytes(std::span(gaussianIndices))));
        }
    }

    if (useGpuProxy)
    {
        auto &dispatch = resources.Dispatch.emplace(context, description.ProxyShader);
        dispatch.Bindings.WriteBuffer(0, 0, m_gaussianBuffer);
        dispatch.Bindings.WriteBuffer(0, 1, m_gaussianIndexBuffer ? *m_gaussianIndexBuffer : m_gaussianBuffer);
        dispatch.Bindings.WriteBuffer(0, 2, resources.VertexBuffer);
        dispatch.Bindings.WriteBuffer(0, 3, resources.IndexBuffer);
    }
    else
    {
        const auto geometry =
            MakeCpuProxyGeometry(description.Gaussians, gaussianIndices, m_sigmaCutoff, m_gaussiansPerBatch);
        resources.Uploads.emplace(ProxyUploads{
            MakeStagingBuffer(context, std::as_bytes(std::span(geometry.Vertices))),
            MakeStagingBuffer(context, std::as_bytes(std::span(geometry.Indices))),
        });
    }
}

GaussianScene::~GaussianScene() = default;
GaussianScene::GaussianScene(GaussianScene &&) noexcept = default;

void GaussianScene::RecordProxyBuild(const vk::raii::CommandBuffer &commandBuffer) const
{
    const auto &resources = *m_buildResources;
    RecordCopy(commandBuffer, resources.GaussianUpload, m_gaussianBuffer);
    if (resources.GaussianIndexUpload)
    {
        RecordCopy(commandBuffer, *resources.GaussianIndexUpload, *m_gaussianIndexBuffer);
    }
    if (resources.Dispatch)
    {
        const auto &dispatch = *resources.Dispatch;
        vulkan::RecordMemoryBarrier(commandBuffer, vk::PipelineStageFlagBits2::eCopy,
                                    vk::AccessFlagBits2::eTransferWrite, vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderStorageRead);
        if (resources.Morton)
        {
            resources.Morton->Record(commandBuffer, *m_gaussianIndexBuffer);
        }

        const std::uint32_t groupCount = (m_gaussianCount + kProxyWorkgroupSize - 1) / kProxyWorkgroupSize;
        const auto groupsX = std::min(groupCount, dispatch.MaxGroupsX);
        const GaussianProxyParameters parameters{m_sigmaCutoff, m_gaussianCount,
                                                 std::min(m_gaussianCount, m_gaussiansPerBatch), GaussianIndexStride(),
                                                 groupsX * kProxyWorkgroupSize};

        commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, dispatch.Pipeline.Handle());
        commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, dispatch.Pipeline.Layout(), 0,
                                         dispatch.Bindings.Handles(), {});
        commandBuffer.pushConstants<GaussianProxyParameters>(dispatch.Pipeline.Layout(),
                                                             vk::ShaderStageFlagBits::eCompute, 0, parameters);
        commandBuffer.dispatch(groupsX, (groupCount + groupsX - 1) / groupsX, 1);
        vulkan::RecordMemoryBarrier(
            commandBuffer, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageWrite,
            vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR, vk::AccessFlagBits2::eShaderRead);
    }
    else
    {
        RecordCopy(commandBuffer, resources.Uploads->Vertices, resources.VertexBuffer);
        RecordCopy(commandBuffer, resources.Uploads->Indices, resources.IndexBuffer);
        vulkan::RecordMemoryBarrier(
            commandBuffer, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
            vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR, vk::AccessFlagBits2::eShaderRead);
    }
}

void GaussianScene::RecordBuild(const vk::raii::CommandBuffer &commandBuffer, ASBuilder &builder)
{
    RecordProxyBuild(commandBuffer);
    const auto &resources = *m_buildResources;

    const vk::TransformMatrixKHR transform{std::array<std::array<float, 4>, 3>{{
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f},
    }}};
    const auto flags =
        vk::GeometryInstanceFlagBitsKHR::eTriangleFacingCullDisable | vk::GeometryInstanceFlagBitsKHR::eForceNoOpaque;

    const auto batchCount = (m_gaussianCount - 1) / m_gaussiansPerBatch + 1;
    std::vector<vk::AccelerationStructureInstanceKHR> instances(batchCount);
    m_blas.reserve(batchCount);

    for (std::uint32_t batchIndex = 0; batchIndex < batchCount; ++batchIndex)
    {
        const auto first = batchIndex * m_gaussiansPerBatch;
        const auto count = std::min(m_gaussianCount - first, m_gaussiansPerBatch);
        const auto slotOffset = static_cast<vk::DeviceSize>(first);
        TriangleGeometryView geometry{resources.VertexBuffer, resources.IndexBuffer};
        geometry.VertexCount = count * kVerticesPerGaussian;
        geometry.IndexCount = count * kIndicesPerGaussian;
        geometry.VertexOffset = slotOffset * kVerticesPerGaussian * sizeof(Position);
        geometry.IndexOffset = resources.Dispatch ? 0 : slotOffset * kIndicesPerGaussian * sizeof(std::uint32_t);
        geometry.VertexStride = sizeof(Position);

        const auto &blas = m_blas.emplace_back(builder.RecordBlas(commandBuffer, geometry));
        instances[batchIndex]
            .setTransform(transform)
            .setInstanceCustomIndex(batchIndex)
            .setMask(0xFF)
            .setInstanceShaderBindingTableRecordOffset(0)
            .setFlags(flags)
            .setAccelerationStructureReference(blas.DeviceAddress());
    }

    vulkan::RecordMemoryBarrier(commandBuffer, vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                                vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
                                vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                                vk::AccessFlagBits2::eAccelerationStructureReadKHR);

    m_tlas.emplace(builder.RecordTlas(commandBuffer, instances));

    vulkan::RecordMemoryBarrier(commandBuffer, vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
                                vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
                                vk::PipelineStageFlagBits2::eComputeShader,
                                vk::AccessFlagBits2::eAccelerationStructureReadKHR);
    vulkan::RecordMemoryBarrier(commandBuffer, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageRead);
}

void GaussianScene::ReleaseUploadResources()
{
    m_buildResources.reset();
}
} // namespace raylidar::rt
