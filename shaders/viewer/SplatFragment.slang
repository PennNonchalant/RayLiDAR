import common.SplatTypes;

[shader("fragment")]
float4 main(float4 fragmentPosition : SV_Position, [[vk::location(0)]] float2 ndc : TEXCOORD0,
            [[vk::location(1)]] nointerpolation float4 clipU : TEXCOORD1,
            [[vk::location(2)]] nointerpolation float4 clipV : TEXCOORD2,
            [[vk::location(3)]] nointerpolation float4 clipCenter : TEXCOORD3,
            [[vk::location(4)]] nointerpolation float2 centerPixel : TEXCOORD4,
            [[vk::location(5)]] nointerpolation float4 colorOpacity : COLOR0) : SV_Target
{
    const float2 a = clipU.xy - ndc * clipU.w;
    const float2 b = clipV.xy - ndc * clipV.w;
    const float2 c = ndc * clipCenter.w - clipCenter.xy;
    const float determinant = a.x * b.y - b.x * a.y;
    const float u = (c.x * b.y - b.x * c.y) / determinant;
    const float v = (a.x * c.y - c.x * a.y) / determinant;
    const float objectRadiusSquared = u * u + v * v;
    const float objectWeight =
        objectRadiusSquared <= kSigmaCutoff * kSigmaCutoff ? exp(-0.5f * objectRadiusSquared) : 0.0f;

    const float2 pixelOffset = fragmentPosition.xy - centerPixel;
    const float screenWeight = exp(-dot(pixelOffset, pixelOffset));

    const float alpha = colorOpacity.a * max(objectWeight, screenWeight);
    return float4(colorOpacity.rgb * alpha, alpha);
}
