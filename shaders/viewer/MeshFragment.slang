[shader("fragment")]
float4 main([[vk::location(0)]] float3 localPosition : TEXCOORD0, [[vk::location(1)]] float4 color : COLOR0,
            [[vk::location(2)]] nointerpolation uint applyLighting : TEXCOORD1) : SV_Target
{
    if (applyLighting == 0)
    {
        return color;
    }

    const float3 normal = normalize(cross(ddx(localPosition), ddy(localPosition)));
    const float3 lightDirection = normalize(float3(0.4f, -0.6f, 1.0f));
    const float light = 0.35f + 0.65f * abs(dot(normal, lightDirection));
    return float4(color.rgb * light, color.a);
}
