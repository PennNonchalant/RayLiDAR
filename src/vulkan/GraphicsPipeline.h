#pragma once
#include <vulkan/vulkan_raii.hpp>

#include <span>

namespace raylidar::vulkan
{
class Shader;
class VulkanContext;

struct GraphicsPipelineDescription
{
    std::span<const vk::VertexInputBindingDescription> VertexBindings;
    std::span<const vk::VertexInputAttributeDescription> VertexAttributes;
    vk::Format ColorFormat = vk::Format::eUndefined;
    vk::Format DepthFormat = vk::Format::eUndefined;
    vk::PushConstantRange PushConstantRange{};
    bool PremultipliedAlphaBlending = false;
};

class GraphicsPipeline
{
  public:
    GraphicsPipeline(const VulkanContext &context, const Shader &vertexShader, const Shader &fragmentShader,
                     const GraphicsPipelineDescription &description);

    [[nodiscard]]
    vk::Pipeline Handle() const noexcept
    {
        return *m_pipeline;
    }

    [[nodiscard]]
    vk::PipelineLayout Layout() const noexcept
    {
        return *m_pipelineLayout;
    }

  private:
    vk::raii::PipelineLayout m_pipelineLayout = nullptr;
    vk::raii::Pipeline m_pipeline = nullptr;
};
} // namespace raylidar::vulkan
