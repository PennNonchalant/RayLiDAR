import common.SplatTypes;

struct SplatVertexOutput
{
    float4 ClipPosition : SV_Position;
    [[vk::location(0)]] float2 Ndc : TEXCOORD0;
    [[vk::location(1)]] nointerpolation float4 AxisU : TEXCOORD1;
    [[vk::location(2)]] nointerpolation float4 AxisV : TEXCOORD2;
    [[vk::location(3)]] nointerpolation float4 Center : TEXCOORD3;
    [[vk::location(4)]] nointerpolation float2 CenterPixel : TEXCOORD4;
    [[vk::location(5)]] nointerpolation float4 ColorOpacity : COLOR0;
};

struct SplatPushConstants
{
    float4x4 ViewProjection;
    float2 ViewportSize;
};

[[vk::push_constant]]
ConstantBuffer<SplatPushConstants> parameters;

static const float2 kCorners[6] = {float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
                                   float2(-1.0f, -1.0f), float2(1.0f, 1.0f),  float2(-1.0f, 1.0f)};
static const float kMinimumClipW = 0.05f;
static const float kFilterRadiusPixels = 2.0f;
static const float kDisplayGamma = 2.2f;

[shader("vertex")]
SplatVertexOutput main(uint vertexIndex : SV_VulkanVertexID, [[vk::location(0)]] float3 center : POSITION0,
                       [[vk::location(1)]] float opacity : TEXCOORD0, [[vk::location(2)]] float4 axisU : TEXCOORD1,
                       [[vk::location(3)]] float4 axisV : TEXCOORD2, [[vk::location(4)]] float4 color : COLOR0)
{
    const float4 clipU = mul(parameters.ViewProjection, float4(axisU.xyz * axisU.w, 0.0f));
    const float4 clipV = mul(parameters.ViewProjection, float4(axisV.xyz * axisV.w, 0.0f));
    const float4 clipCenter = mul(parameters.ViewProjection, float4(center, 1.0f));

    SplatVertexOutput output;
    output.AxisU = clipU;
    output.AxisV = clipV;
    output.Center = clipCenter;
    output.ColorOpacity = float4(pow(color.rgb, kDisplayGamma), opacity);

    float2 ndcMinimum = float2(1.0e30f);
    float2 ndcMaximum = float2(-1.0e30f);
    for (uint corner = 0u; corner < 4u; ++corner)
    {
        const float2 sign = float2((corner & 1u) != 0u ? 1.0f : -1.0f, (corner & 2u) != 0u ? 1.0f : -1.0f);
        const float4 clip = clipCenter + kSigmaCutoff * (sign.x * clipU + sign.y * clipV);
        if (clip.w < kMinimumClipW)
        {
            output.ClipPosition = float4(0.0f, 0.0f, 2.0f, 1.0f);
            output.Ndc = float2(0.0f);
            output.CenterPixel = float2(0.0f);
            return output;
        }
        ndcMinimum = min(ndcMinimum, clip.xy / clip.w);
        ndcMaximum = max(ndcMaximum, clip.xy / clip.w);
    }

    const float2 padding = 2.0f * kFilterRadiusPixels / parameters.ViewportSize;
    const float2 ndc = lerp(ndcMinimum - padding, ndcMaximum + padding, kCorners[vertexIndex] * 0.5f + 0.5f);
    const float2 centerNdc = clipCenter.xy / clipCenter.w;
    output.ClipPosition = float4(ndc, saturate(clipCenter.z / clipCenter.w), 1.0f);
    output.Ndc = ndc;
    output.CenterPixel = (centerNdc * 0.5f + 0.5f) * parameters.ViewportSize;
    return output;
}
