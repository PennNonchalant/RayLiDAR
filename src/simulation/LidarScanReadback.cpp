#include "LidarScanReadback.h"

#include "vulkan/Synchronization.h"
#include "vulkan/VulkanContext.h"

#include <chrono>

namespace raylidar::simulation
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kTimestampCount = 4;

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

ScanTimings &ScanTimings::operator+=(const ScanTimings &other)
{
    Upload += other.Upload;
    RayGen += other.RayGen;
    Trace += other.Trace;
    CopyHits += other.CopyHits;
    SubmitWait += other.SubmitWait;
    Readback += other.Readback;
    Routing += other.Routing;
    Total += other.Total;
    return *this;
}

LidarScanReadback::LidarScanReadback(const vulkan::VulkanContext &context, LidarSimulator &simulator)
    : m_simulator(simulator), m_timestampPeriod(context.PhysicalDeviceProperties().limits.timestampPeriod),
      m_rayBuffer(context, {simulator.RayCapacity() * sizeof(rt::Ray), vk::BufferUsageFlagBits::eStorageBuffer,
                            vulkan::BufferMemoryUsage::Upload}),
      m_readbackBuffer(context, {simulator.RayCapacity() * sizeof(rt::Hit), vk::BufferUsageFlagBits::eTransferDst,
                                 vulkan::BufferMemoryUsage::Readback}),
      m_timestampPool(context.Device(), vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, kTimestampCount)),
      m_commands(context)
{
}

void LidarScanReadback::EnableGpuRayGeneration(const std::filesystem::path &rayGenShaderPath, const LidarSensor &sensor)
{
    m_simulator.EnableGpuRayGeneration(rayGenShaderPath, sensor, &m_rayBuffer);
}

template <typename RecordScan> ScanResult LidarScanReadback::ScanRays(const RecordScan &recordScan)
{
    const auto submitStart = Clock::now();
    const auto &commands = m_commands.Begin();
    commands.resetQueryPool(*m_timestampPool, 0, kTimestampCount);
    const auto scan = recordScan(commands, *m_timestampPool);

    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferRead);
    commands.copyBuffer(scan.Hits, m_readbackBuffer.Handle(), vk::BufferCopy(0, 0, scan.RayCount * sizeof(rt::Hit)));
    commands.writeTimestamp2(vk::PipelineStageFlagBits2::eCopy, *m_timestampPool, 3);
    vulkan::RecordMemoryBarrier(commands, vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead);

    m_commands.End();
    m_commands.SubmitAndWait();
    const double submitWait = MillisecondsSince(submitStart);

    auto result = ReadScanResult(scan.RayCount);
    result.Timings.SubmitWait = submitWait;
    return result;
}

ScanResult LidarScanReadback::ReadScanResult(std::uint32_t rayCount) const
{
    ScanResult result;
    const auto [queryResult, timestamps] = m_timestampPool.getResults<std::uint64_t>(
        0, kTimestampCount, kTimestampCount * sizeof(std::uint64_t), sizeof(std::uint64_t),
        vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);

    if (queryResult == vk::Result::eSuccess)
    {
        result.Timings.RayGen = static_cast<double>(timestamps[1] - timestamps[0]) * m_timestampPeriod / 1.0e6;
        result.Timings.Trace = static_cast<double>(timestamps[2] - timestamps[1]) * m_timestampPeriod / 1.0e6;
        result.Timings.CopyHits = static_cast<double>(timestamps[3] - timestamps[2]) * m_timestampPeriod / 1.0e6;
    }

    const auto readbackStart = Clock::now();
    result.Hits.resize(rayCount);
    m_readbackBuffer.Read(std::as_writable_bytes(std::span(result.Hits)));
    result.Timings.Readback = MillisecondsSince(readbackStart);
    return result;
}

template <typename RecordScan>
ScanResult LidarScanReadback::ScanUploadedRays(std::span<const rt::Ray> rays, const RecordScan &recordScan)
{
    if (rays.empty())
    {
        return {};
    }

    const auto scanStart = Clock::now();
    const auto uploadStart = Clock::now();
    m_rayBuffer.Write(std::as_bytes(rays));
    const double upload = MillisecondsSince(uploadStart);

    auto result = ScanRays(recordScan);
    result.Timings.Upload = upload;
    BuildPoints(result, [rays](std::size_t index) -> const rt::Ray & { return rays[index]; });
    result.Timings.Total = MillisecondsSince(scanStart);
    return result;
}

template <typename RecordScan>
ScanResult LidarScanReadback::ScanGeneratedRays(const SensorRays &rays, std::size_t first, std::size_t count,
                                                const RecordScan &recordScan)
{
    const auto scanStart = Clock::now();
    const bool useRayIndices = !rays.Indices.empty();
    double upload = 0.0;
    if (useRayIndices)
    {
        const auto uploadStart = Clock::now();
        m_rayBuffer.Write(std::as_bytes(rays.Indices.subspan(first, count)));
        upload = MillisecondsSince(uploadStart);
    }

    auto result = ScanRays(recordScan);
    result.Timings.Upload = upload;
    BuildPoints(result, [&](std::size_t index) {
        const auto rayIndex = useRayIndices ? rays.Indices[first + index] : first + index;
        return rays.Sensor.GenerateRay(rayIndex, rays.SensorToWorld);
    });
    result.Timings.Total = MillisecondsSince(scanStart);
    return result;
}

ScanResult LidarScanReadback::Scan(const rt::MeshScene &scene, std::span<const rt::Ray> rays)
{
    return ScanUploadedRays(rays, [&](const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps) {
        return m_simulator.RecordScan(commands, scene, m_rayBuffer, static_cast<std::uint32_t>(rays.size()),
                                      timestamps);
    });
}

ScanResult LidarScanReadback::Scan(const rt::GaussianScene &scene, std::span<const rt::Ray> rays, float alphaThreshold)
{
    return ScanUploadedRays(rays, [&](const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps) {
        return m_simulator.RecordScan(commands, scene, m_rayBuffer, static_cast<std::uint32_t>(rays.size()),
                                      alphaThreshold, timestamps);
    });
}

ScanResult LidarScanReadback::Scan(const rt::MeshScene &scene, const LidarSensor &sensor,
                                   const Transform &localFromSensor)
{
    return ScanGeneratedRays({sensor, localFromSensor}, 0, sensor.RayCount(),
                             [&](const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps) {
                                 return m_simulator.RecordScan(commands, scene, sensor, localFromSensor, timestamps);
                             });
}

ScanResult LidarScanReadback::Scan(const rt::GaussianScene &scene, const SensorRays &rays, float alphaThreshold,
                                   std::size_t first, std::size_t count)
{
    return ScanGeneratedRays(
        rays, first, count, [&](const vk::raii::CommandBuffer &commands, vk::QueryPool timestamps) {
            return m_simulator.RecordScan(commands, scene, rays, alphaThreshold, static_cast<std::uint32_t>(first),
                                          static_cast<std::uint32_t>(count), timestamps);
        });
}
} // namespace raylidar::simulation
