import common.Gaussian;
import common.MortonBounds;

static const uint kWorkgroupSize = 128u;
static const uint kGaussiansPerGroup = 4u * kWorkgroupSize;

[[vk::binding(0, 0)]]
StructuredBuffer<Gaussian> gaussians;

[[vk::binding(1, 0)]]
RWStructuredBuffer<MortonBounds> bounds;

[[vk::push_constant]]
ConstantBuffer<MortonParameters> parameters;

groupshared float3 minimums[kWorkgroupSize];
groupshared float3 maximums[kWorkgroupSize];

[shader("compute")]
[numthreads(kWorkgroupSize, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint groupIndex = group.x + group.y * parameters.GroupsX;
    if (groupIndex >= parameters.GroupCount)
    {
        return;
    }

    float infinity = asfloat(0x7f800000u);
    float3 minimum = float3(infinity);
    float3 maximum = float3(-infinity);
    if (parameters.FinalPass == 0u)
    {
        uint first = groupIndex * kGaussiansPerGroup;
        uint end = min(first + kGaussiansPerGroup, parameters.GaussianCount);
        for (uint slot = first + lane; slot < end; slot += kWorkgroupSize)
        {
            float3 center = gaussians[slot].Center;
            minimum = min(minimum, center);
            maximum = max(maximum, center);
        }
    }
    else
    {
        for (uint index = lane + 1u; index <= parameters.GroupCount; index += kWorkgroupSize)
        {
            minimum = min(minimum, bounds[index].Minimum.xyz);
            maximum = max(maximum, bounds[index].Maximum.xyz);
        }
    }

    minimums[lane] = minimum;
    maximums[lane] = maximum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kWorkgroupSize / 2u; stride != 0u; stride >>= 1u)
    {
        if (lane < stride)
        {
            minimums[lane] = min(minimums[lane], minimums[lane + stride]);
            maximums[lane] = max(maximums[lane], maximums[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane == 0u)
    {
        MortonBounds result;
        result.Minimum = float4(minimums[0], 0.0f);
        result.Maximum = float4(maximums[0], 0.0f);
        bounds[parameters.FinalPass != 0u ? 0u : groupIndex + 1u] = result;
    }
}
