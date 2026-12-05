#pragma once

#include <raylidar/export.h>

#include <vk_mem_alloc.h>
#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace raylidar::vulkan
{
struct VmaAllocatorDeleter
{
    void operator()(VmaAllocator allocator) const noexcept
    {
        if (allocator)
        {
            vmaDestroyAllocator(allocator);
        }
    }
};

using UniqueVmaAllocator = std::unique_ptr<VmaAllocator_T, VmaAllocatorDeleter>;

struct ContextDescription
{
    std::string ApplicationName = "RayLiDAR";
    bool EnableValidationLayers = true;
    std::optional<std::uint32_t> PhysicalDeviceIndex;
    std::vector<std::string> AdditionalInstanceExtensions;
    std::function<vk::raii::SurfaceKHR(const vk::raii::Instance &)> CreateSurface;
};

class VulkanContext
{
  public:
    RAYLIDAR_EXPORT explicit VulkanContext(const ContextDescription &description = {});

    RAYLIDAR_EXPORT ~VulkanContext();

    VulkanContext(const VulkanContext &) = delete;
    VulkanContext &operator=(const VulkanContext &) = delete;

    VulkanContext(VulkanContext &&) = delete;
    VulkanContext &operator=(VulkanContext &&) = delete;

    [[nodiscard]]
    const vk::raii::Device &Device() const noexcept
    {
        return m_device;
    }

    [[nodiscard]]
    const vk::raii::PhysicalDevice &PhysicalDevice() const noexcept
    {
        return m_physicalDevice;
    }

    [[nodiscard]]
    vk::SurfaceKHR Surface() const noexcept
    {
        return *m_surface;
    }

    [[nodiscard]]
    bool SupportsGpuMorton() const noexcept
    {
        return m_supportsGpuMorton;
    }

    [[nodiscard]]
    VmaAllocator Allocator() const noexcept
    {
        return m_allocator.get();
    }

    [[nodiscard]]
    const vk::raii::Queue &ComputeQueue() const noexcept
    {
        return m_computeQueue;
    }

    [[nodiscard]]
    std::uint32_t ComputeQueueFamilyIndex() const noexcept
    {
        return m_computeQueueFamilyIndex;
    }

    [[nodiscard]]
    const vk::PhysicalDeviceProperties &PhysicalDeviceProperties() const noexcept
    {
        return m_physicalDeviceProperties;
    }

    [[nodiscard]]
    const vk::PhysicalDeviceAccelerationStructurePropertiesKHR &AccelerationStructureProperties() const noexcept
    {
        return m_accelerationStructureProperties;
    }

  private:
    void Initialize(const ContextDescription &description);

    void CreateInstance(const ContextDescription &description);
    void SetupDebugMessenger(bool enableValidationLayers);
    void PickPhysicalDevice(std::optional<std::uint32_t> requestedDeviceIndex,
                            const std::vector<const char *> &requiredExtensions);
    void CreateLogicalDevice(const std::vector<const char *> &requiredExtensions);
    void CreateAllocator();

    vk::raii::Context m_context;
    vk::raii::Instance m_instance = nullptr;
    vk::raii::DebugUtilsMessengerEXT m_debugMessenger = nullptr;
    vk::raii::SurfaceKHR m_surface = nullptr;

    vk::raii::PhysicalDevice m_physicalDevice = nullptr;
    vk::PhysicalDeviceProperties m_physicalDeviceProperties{};
    bool m_supportsGpuMorton = false;
    vk::PhysicalDeviceAccelerationStructurePropertiesKHR m_accelerationStructureProperties{};

    std::uint32_t m_computeQueueFamilyIndex = std::numeric_limits<std::uint32_t>::max();

    vk::raii::Device m_device = nullptr;
    vk::raii::Queue m_computeQueue = nullptr;

    UniqueVmaAllocator m_allocator = nullptr;
};
} // namespace raylidar::vulkan
