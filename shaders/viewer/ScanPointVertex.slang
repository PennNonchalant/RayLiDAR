struct ScanPointVertexOutput
{
    float4 ClipPosition : SV_Position;
    [[vk::location(0)]] float3 Color : COLOR0;
};

struct ScanPointPushConstants
{
    float4x4 ViewProjection;
    float3 CameraPosition;
    float PointSize;
    float2 ViewportSize;
    float RangeMax;
};

[[vk::push_constant]]
ConstantBuffer<ScanPointPushConstants> parameters;

static const float2 kCorners[6] = {float2(-1.0f, -1.0f), float2(1.0f, -1.0f), float2(1.0f, 1.0f),
                                   float2(-1.0f, -1.0f), float2(1.0f, 1.0f),  float2(-1.0f, 1.0f)};
static const uint kHitSourceNone = 0u;
static const uint kHitSourceMesh = 1u;
static const float3 kMeshColor = float3(0.03f, 0.26f, 1.0f);
static const float3 kGaussianColor = float3(1.0f, 0.26f, 0.01f);
static const float kDepthOffset = 0.05f;
static const float kNearBrightness = 0.25f;
static const float kFarWhiteBlend = 0.3f;

[shader("vertex")]
ScanPointVertexOutput main(uint vertexIndex : SV_VulkanVertexID, [[vk::location(0)]] float3 origin : POSITION0,
                           [[vk::location(1)]] float3 direction : POSITION1, [[vk::location(2)]] float t : TEXCOORD0,
                           [[vk::location(3)]] uint source : TEXCOORD1)
{
    ScanPointVertexOutput output;
    if (source == kHitSourceNone)
    {
        output.ClipPosition = float4(0.0f, 0.0f, 2.0f, 1.0f);
        output.Color = float3(0.0f);
        return output;
    }

    const float3 hit = origin + direction * t;
    const float3 position = hit + normalize(parameters.CameraPosition - hit) * kDepthOffset;
    output.ClipPosition = mul(parameters.ViewProjection, float4(position, 1.0f));
    output.ClipPosition.xy +=
        kCorners[vertexIndex] * parameters.PointSize / parameters.ViewportSize * output.ClipPosition.w;

    const float3 baseColor = source == kHitSourceMesh ? kMeshColor : kGaussianColor;
    const float range = sqrt(saturate(t / parameters.RangeMax));
    output.Color = lerp(baseColor * kNearBrightness, lerp(baseColor, float3(1.0f), kFarWhiteBlend), range);
    return output;
}
