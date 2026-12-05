#include "LidarScanReadback.h"

#include "vulkan/Synchronization.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <chrono>
#include <utility>

namespace raylidar::simulation
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr auto kTimestampCount = static_cast<std::uint32_t>(ScanTimestamp::Count);

double MillisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename GetRay> void BuildPoints(ScanResult &result, const GetRay &getRay)
{
    const auto start = Clock::now();
    result.Points.reserve(result.Hits.size());
    for (std::size_t index = 0; index < result.Hits.size(); ++index)
    {
        const auto &hit = result.Hits[index];
        if (hit.Source == rt::HitSource::None)
        {
            continue;
        }

        const auto &ray = getRay(index);
        result.Points.push_back({
            ray.Origin[0] + hit.T * ray.Direction[0],
            ray.Origin[1] + hit.T * ray.Direction[1],
            ray.Origin[2] + hit.T * ray.Direction[2],
        });
    }
    result.Timings.Readback += MillisecondsSince(start);
}
} // namespace

LidarScanReadback::LidarScanReadback(const vulkan::VulkanContext &context, LidarSimulator &simulator,
                                     const LidarSensor &sensor)
    : m_context(context), m_simulator(simulator), m_sensor(sensor),
      m_timestampPeriod(context.PhysicalDeviceProperties().limits.timestampPeriod),
      m_rayBuffer(context, {simulator.RayCapacity() * sizeof(rt::Ray), vk::BufferUsageFlagBits::eStorageBuffer,
                            vulkan::BufferMemoryUsage::Upload}),
      m_readbackBuffer(context, {simulator.RayCapacity() * sizeof(rt::Hit), vk::BufferUsageFlagBits::eTransferDst,
                                 vulkan::BufferMemoryUsage::Readback}),
      m_timestampPool(context.Device(), vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, kTimestampCount)),
      m_commands(context)
{
}

template <typename RecordScan> ScanResult LidarScanReadback::ScanRays(SceneMode mode, const RecordScan &recordScan)
{
    const auto submitStart = Clock::now();
    const auto &commands = m_commands.Begin();
    commands.resetQueryPool(*m_timestampPool, 0, kTimestampCount);
    const auto scan = recordScan(commands, *m_timestampPool);

    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
    commands.copyBuffer(scan.Hits, m_readbackBuffer.Handle(), vk::BufferCopy(0, 0, scan.RayCount * sizeof(rt::Hit)));
    commands.writeTimestamp2(vk::PipelineStageFlagBits2::eCopy, *m_timestampPool,
                             static_cast<std::uint32_t>(ScanTimestamp::HitCopyEnd));
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead);

    m_commands.End();
    m_commands.SubmitAndWait();
    const double submitWait = MillisecondsSince(submitStart);

    auto result = ReadScanResult(scan.RayCount, mode);
    result.Timings.SubmitWait = submitWait;
    return result;
}

ScanResult LidarScanReadback::ReadScanResult(std::uint32_t rayCount, SceneMode mode) const
{
    ScanResult result;
    const auto [queryResult, timestamps] = m_timestampPool.getResults<std::uint64_t>(
        0, kTimestampCount, kTimestampCount * sizeof(std::uint64_t), sizeof(std::uint64_t),
        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);

    if (queryResult == vk::Result::eSuccess)
    {
        const auto elapsed = [&](ScanTimestamp begin, ScanTimestamp end) {
            const auto ticks = timestamps[static_cast<std::size_t>(end)] - timestamps[static_cast<std::size_t>(begin)];
            return static_cast<double>(ticks) * m_timestampPeriod / 1.0e6;
        };
        result.Timings.RayGen = elapsed(ScanTimestamp::RayGenBegin, ScanTimestamp::RayGenEnd);
        if (mode != SceneMode::Gaussian)
        {
            result.Timings.MeshTrace = elapsed(ScanTimestamp::RayGenEnd, ScanTimestamp::MeshTraceEnd);
        }
        if (mode != SceneMode::Mesh)
        {
            result.Timings.GaussianTrace = elapsed(ScanTimestamp::MeshTraceEnd, ScanTimestamp::GaussianTraceEnd);
        }
        result.Timings.Trace = result.Timings.MeshTrace + result.Timings.GaussianTrace;
        result.Timings.CopyHits = elapsed(ScanTimestamp::GaussianTraceEnd, ScanTimestamp::HitCopyEnd);
    }

    const auto readbackStart = Clock::now();
    result.Hits.resize(rayCount);
    m_readbackBuffer.Read(std::as_writable_bytes(std::span(result.Hits)));
    result.Timings.Readback = MillisecondsSince(readbackStart);
    return result;
}

ScanResult LidarScanReadback::Scan(const ScanScene &scene, SceneMode mode, std::span<const rt::Ray> rays)
{
    if (rays.empty())
    {
        return {};
    }

    const auto scanStart = Clock::now();
    const auto rayCount = static_cast<std::uint32_t>(rays.size());
    if (rayCount > m_simulator.RayCapacity())
    {
        vulkan::Buffer upload(m_context, {rayCount * sizeof(rt::Ray), vk::BufferUsageFlagBits::eStorageBuffer,
                                          vulkan::BufferMemoryUsage::Upload});
        vulkan::Buffer readback(m_context, {rayCount * sizeof(rt::Hit), vk::BufferUsageFlagBits::eTransferDst,
                                            vulkan::BufferMemoryUsage::Readback});
        m_simulator.ResizeHitBuffer(m_context, rayCount);
        m_rayBuffer = std::move(upload);
        m_readbackBuffer = std::move(readback);
    }
    const auto uploadStart = Clock::now();
    m_rayBuffer.Write(std::as_bytes(rays));
    const double upload = MillisecondsSince(uploadStart);

    auto result = ScanRays(mode, [&](const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps) {
        return m_simulator.RecordScan(commands, scene, mode, m_rayBuffer, rayCount, timestamps);
    });
    result.Timings.Upload = upload;
    result.Timings.RayGen = 0.0;
    BuildPoints(result, [rays](std::size_t index) -> const rt::Ray & { return rays[index]; });
    result.Timings.Total = MillisecondsSince(scanStart);
    return result;
}

ScanResult LidarScanReadback::Scan(const ScanScene &scene, SceneMode mode, const Transform &localFromSensor)
{
    const auto scanStart = Clock::now();

    auto result = ScanRays(mode, [&](const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps) {
        return m_simulator.RecordScan(commands, scene, mode, localFromSensor, timestamps);
    });
    BuildPoints(result, [&](std::size_t index) { return m_sensor.GenerateRay(index, localFromSensor); });
    result.Timings.Total = MillisecondsSince(scanStart);
    return result;
}

} // namespace raylidar::simulation
