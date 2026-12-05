import common.SplatTypes;

[[vk::binding(0, 0)]]
StructuredBuffer<Gaussian> splats;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> colors;

[[vk::binding(2, 0)]]
StructuredBuffer<uint> order;

[[vk::binding(3, 0)]]
StructuredBuffer<uint> drawCommand;

[[vk::binding(4, 0)]]
RWStructuredBuffer<Gaussian> sortedSplats;

[[vk::binding(5, 0)]]
RWStructuredBuffer<uint> sortedColors;

[[vk::push_constant]]
ConstantBuffer<SplatSortParameters> parameters;

[shader("compute")]
[numthreads(kSplatWorkgroupSize, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint index = id.x;
    if (index >= drawCommand[kVisibleCountWord])
    {
        return;
    }

    const uint source = order[index];
    sortedSplats[index] = splats[source];
    sortedColors[index] = colors[source];
}
