#include "GraphicsPipeline.h"

#include "Shader.h"

#include <raylidar/vulkan/VulkanContext.h>

#include <array>

namespace raylidar::vulkan
{
GraphicsPipeline::GraphicsPipeline(const VulkanContext &context, const Shader &vertexShader,
                                   const Shader &fragmentShader, const GraphicsPipelineDescription &description)
{
    vk::PipelineLayoutCreateInfo layoutInformation;
    layoutInformation.setPushConstantRanges(description.PushConstantRange);
    m_pipelineLayout = vk::raii::PipelineLayout(context.Device(), layoutInformation);

    const std::array stages{
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, vertexShader.Handle(), "main"),
        vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, fragmentShader.Handle(), "main"),
    };
    vk::PipelineVertexInputStateCreateInfo vertexInput;
    vertexInput.setVertexBindingDescriptions(description.VertexBindings)
        .setVertexAttributeDescriptions(description.VertexAttributes);
    vk::PipelineInputAssemblyStateCreateInfo inputAssembly;
    inputAssembly.setTopology(vk::PrimitiveTopology::eTriangleList);
    vk::PipelineViewportStateCreateInfo viewport;
    viewport.setViewportCount(1).setScissorCount(1);
    vk::PipelineRasterizationStateCreateInfo rasterization;
    rasterization.setPolygonMode(vk::PolygonMode::eFill).setCullMode(vk::CullModeFlagBits::eNone).setLineWidth(1.0f);
    vk::PipelineMultisampleStateCreateInfo multisample;
    multisample.setRasterizationSamples(vk::SampleCountFlagBits::e1);
    vk::PipelineDepthStencilStateCreateInfo depth;
    depth.setDepthTestEnable(true)
        .setDepthWriteEnable(!description.PremultipliedAlphaBlending)
        .setDepthCompareOp(vk::CompareOp::eLess);
    vk::PipelineColorBlendAttachmentState color;
    color.setColorWriteMask(vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
    if (description.PremultipliedAlphaBlending)
    {
        color.setBlendEnable(true)
            .setSrcColorBlendFactor(vk::BlendFactor::eOne)
            .setDstColorBlendFactor(vk::BlendFactor::eOneMinusSrcAlpha)
            .setColorBlendOp(vk::BlendOp::eAdd)
            .setSrcAlphaBlendFactor(vk::BlendFactor::eOne)
            .setDstAlphaBlendFactor(vk::BlendFactor::eOneMinusSrcAlpha)
            .setAlphaBlendOp(vk::BlendOp::eAdd);
    }
    vk::PipelineColorBlendStateCreateInfo blend;
    blend.setAttachments(color);

    constexpr std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
    vk::PipelineDynamicStateCreateInfo dynamic;
    dynamic.setDynamicStates(dynamicStates);

    vk::PipelineRenderingCreateInfo rendering;
    rendering.setColorAttachmentFormats(description.ColorFormat).setDepthAttachmentFormat(description.DepthFormat);
    vk::GraphicsPipelineCreateInfo information;
    information.setPNext(&rendering)
        .setStages(stages)
        .setPVertexInputState(&vertexInput)
        .setPInputAssemblyState(&inputAssembly)
        .setPViewportState(&viewport)
        .setPRasterizationState(&rasterization)
        .setPMultisampleState(&multisample)
        .setPDepthStencilState(&depth)
        .setPColorBlendState(&blend)
        .setPDynamicState(&dynamic)
        .setLayout(*m_pipelineLayout);
    m_pipeline = vk::raii::Pipeline(context.Device(), nullptr, information);
}
} // namespace raylidar::vulkan
