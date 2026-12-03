struct MeshVertexOutput
{
    float4 ClipPosition : SV_Position;
    [[vk::location(0)]] float3 LocalPosition : TEXCOORD0;
    [[vk::location(1)]] float4 Color : COLOR0;
};

struct MeshPushConstants
{
    float4x4 ViewProjection;
};

[[vk::push_constant]]
ConstantBuffer<MeshPushConstants> parameters;

[shader("vertex")]
MeshVertexOutput main([[vk::location(0)]] float3 position : POSITION, [[vk::location(1)]] float4 color : COLOR0)
{
    MeshVertexOutput output;
    output.ClipPosition = mul(parameters.ViewProjection, float4(position, 1.0f));
    output.LocalPosition = position;
    output.Color = color;
    return output;
}
