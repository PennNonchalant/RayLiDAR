struct RangeImageVertexOutput
{
    float4 ClipPosition : SV_Position;
    [[vk::location(0)]] float3 Color : COLOR0;
};

struct RangeImagePushConstants
{
    float2 PanelOrigin;
    float2 CellSize;
    uint BeamCount;
    uint AzimuthCount;
};

[[vk::push_constant]]
ConstantBuffer<RangeImagePushConstants> parameters;

static const float2 kCorners[6] = {float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f),
                                   float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)};
static const uint kHitSourceNone = 0u;
static const float3 kMissColor = float3(0.0f, 0.0f, 0.0f);
static const float kDisplayGamma = 2.2f;
static const float kNearRange = 1.0f;
static const float kFarRange = 40.0f;
static const float4 kTurboRed = float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
static const float4 kTurboGreen = float4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f);
static const float4 kTurboBlue = float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
static const float2 kTurboRedHigh = float2(-152.94239396f, 59.28637943f);
static const float2 kTurboGreenHigh = float2(4.27729857f, 2.82956604f);
static const float2 kTurboBlueHigh = float2(-89.90310912f, 27.34824973f);

float3 Turbo(float x)
{
    const float4 low = float4(1.0f, x, x * x, x * x * x);
    const float2 high = low.zw * low.z;
    return saturate(float3(dot(low, kTurboRed) + dot(high, kTurboRedHigh),
                           dot(low, kTurboGreen) + dot(high, kTurboGreenHigh),
                           dot(low, kTurboBlue) + dot(high, kTurboBlueHigh)));
}

[shader("vertex")]
RangeImageVertexOutput main(uint vertexIndex : SV_VulkanVertexID, uint instanceIndex : SV_VulkanInstanceID,
                            [[vk::location(0)]] float t : TEXCOORD0, [[vk::location(1)]] uint source : TEXCOORD1)
{
    const uint azimuthCount = parameters.AzimuthCount;
    const uint beam = instanceIndex / azimuthCount;
    const uint step = instanceIndex % azimuthCount;
    const uint column = (azimuthCount + azimuthCount / 2u - step) % azimuthCount;
    const uint row = parameters.BeamCount - 1u - beam;
    const float2 cell = float2(column, row) + kCorners[vertexIndex];

    RangeImageVertexOutput output;
    output.ClipPosition = float4(parameters.PanelOrigin + cell * parameters.CellSize, 0.0f, 1.0f);
    const float nearness =
        1.0f - saturate(log2(max(t, kNearRange) / kNearRange) / log2(kFarRange / kNearRange));
    output.Color = source == kHitSourceNone ? kMissColor : pow(Turbo(nearness), kDisplayGamma);
    return output;
}
