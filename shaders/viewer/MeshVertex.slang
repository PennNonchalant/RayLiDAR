struct MeshVertexOutput
{
    float4 ClipPosition : SV_Position;
    [[vk::location(0)]] float3 LocalPosition : TEXCOORD0;
    [[vk::location(1)]] float4 Color : COLOR0;
    [[vk::location(2)]] nointerpolation uint ApplyLighting : TEXCOORD1;
};

struct MeshPushConstants
{
    float4x4 ViewProjection;
    uint ApplyLighting;
    uint DecodeSrgb;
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
    if (parameters.DecodeSrgb != 0)
    {
        const float3 rgb = color.rgb;
        output.Color.rgb = select(rgb <= 0.04045f, rgb / 12.92f, pow((rgb + 0.055f) / 1.055f, 2.4f));
    }
    output.ApplyLighting = parameters.ApplyLighting;
    return output;
}
