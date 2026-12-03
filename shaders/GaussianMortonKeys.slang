import common.Gaussian;
import common.MortonBounds;

static const uint kWorkgroupSize = 128u;

[[vk::binding(0, 0)]]
StructuredBuffer<Gaussian> gaussians;

[[vk::binding(1, 0)]]
StructuredBuffer<MortonBounds> bounds;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> keys;

[[vk::binding(3, 0)]]
RWStructuredBuffer<uint> gaussianIndices;

[[vk::push_constant]]
ConstantBuffer<MortonParameters> parameters;

uint ExpandMortonBits(uint value)
{
    value &= 0x000003ffu;
    value = (value | (value << 16u)) & 0x030000ffu;
    value = (value | (value << 8u)) & 0x0300f00fu;
    value = (value | (value << 4u)) & 0x030c30c3u;
    return (value | (value << 2u)) & 0x09249249u;
}

[shader("compute")]
[numthreads(kWorkgroupSize, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x + id.y * (parameters.GroupsX * kWorkgroupSize);
    if (slot >= parameters.GaussianCount)
    {
        return;
    }

    float3 minimum = bounds[0].Minimum.xyz;
    precise float3 extent = bounds[0].Maximum.xyz - minimum;
    precise float3 scale = float3(extent.x > 0.0f ? 1023.0f / extent.x : 0.0f,
                                  extent.y > 0.0f ? 1023.0f / extent.y : 0.0f,
                                  extent.z > 0.0f ? 1023.0f / extent.z : 0.0f);
    precise float3 coordinate = (gaussians[slot].Center - minimum) * scale;
    uint3 quantized = uint3(coordinate);
    keys[slot] = ExpandMortonBits(quantized.x) | (ExpandMortonBits(quantized.y) << 1u) |
                 (ExpandMortonBits(quantized.z) << 2u);
    gaussianIndices[slot] = slot;
}
