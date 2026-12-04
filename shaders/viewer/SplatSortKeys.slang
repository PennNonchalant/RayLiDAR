import common.SplatTypes;

[[vk::binding(0, 0)]]
StructuredBuffer<Gaussian> splats;

[[vk::binding(1, 0)]]
RWStructuredBuffer<uint> keys;

[[vk::binding(2, 0)]]
RWStructuredBuffer<uint> order;

[[vk::binding(3, 0)]]
RWStructuredBuffer<uint> drawCommand;

[[vk::push_constant]]
ConstantBuffer<SplatSortParameters> parameters;

bool InsideFrustum(float3 center, float radius)
{
    const float4x4 viewProjection = parameters.ViewProjection;
    const float4 planes[6] = {viewProjection[3] + viewProjection[0], viewProjection[3] - viewProjection[0],
                              viewProjection[3] + viewProjection[1], viewProjection[3] - viewProjection[1],
                              viewProjection[2],                     viewProjection[3] - viewProjection[2]};
    for (uint plane = 0u; plane < 6u; ++plane)
    {
        if (dot(planes[plane].xyz, center) + planes[plane].w < -radius * length(planes[plane].xyz))
        {
            return false;
        }
    }
    return true;
}

[shader("compute")]
[numthreads(kSplatWorkgroupSize, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint index = id.x;
    if (index >= parameters.SplatCount)
    {
        return;
    }

    const Gaussian splat = splats[index];
    if (!InsideFrustum(splat.Center, kSigmaCutoff * max(splat.SigmaU, splat.SigmaV)))
    {
        return;
    }

    uint slot;
    InterlockedAdd(drawCommand[kVisibleCountWord], 1u, slot);
    const float3 offset = splat.Center - parameters.CameraPosition;
    keys[slot] = ~asuint(dot(offset, offset));
    order[slot] = index;
}
