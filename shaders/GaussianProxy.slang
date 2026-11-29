import common.Gaussian;

struct GaussianProxyParameters
{
    float SigmaCutoff;
    uint GaussianCount;
    uint IndexGaussianCount;
    uint GaussianIndexStride;
    uint DispatchWidth;
};

[[vk::binding(0, 0)]]
StructuredBuffer<Gaussian> gaussians;

[[vk::binding(1, 0)]]
StructuredBuffer<uint> gaussianIndices;

[[vk::binding(2, 0)]]
RWStructuredBuffer<float> vertices;

[[vk::binding(3, 0)]]
RWStructuredBuffer<uint> indices;

[[vk::push_constant]]
ConstantBuffer<GaussianProxyParameters> parameters;

void WriteVertex(uint offset, float3 position)
{
    vertices[offset] = position.x;
    vertices[offset + 1u] = position.y;
    vertices[offset + 2u] = position.z;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint slot = id.x + id.y * parameters.DispatchWidth;
    if (slot >= parameters.GaussianCount)
    {
        return;
    }

    uint gaussianIndex = slot;
    if (parameters.GaussianIndexStride != 0u)
    {
        gaussianIndex = gaussianIndices[slot];
    }

    Gaussian gaussian = gaussians[gaussianIndex];
    precise float3 u = (parameters.SigmaCutoff * gaussian.SigmaU) * gaussian.AxisU;
    precise float3 v = (parameters.SigmaCutoff * gaussian.SigmaV) * gaussian.AxisV;
    precise float3 corner0 = gaussian.Center - u - v;
    precise float3 corner1 = gaussian.Center + u - v;
    precise float3 corner2 = gaussian.Center + u + v;
    precise float3 corner3 = gaussian.Center - u + v;

    uint vertexOffset = slot * 12u;
    WriteVertex(vertexOffset, corner0);
    WriteVertex(vertexOffset + 3u, corner1);
    WriteVertex(vertexOffset + 6u, corner2);
    WriteVertex(vertexOffset + 9u, corner3);

    if (slot < parameters.IndexGaussianCount)
    {
        uint indexOffset = slot * 6u;
        uint vertex = slot * 4u;
        indices[indexOffset] = vertex;
        indices[indexOffset + 1u] = vertex + 1u;
        indices[indexOffset + 2u] = vertex + 2u;
        indices[indexOffset + 3u] = vertex;
        indices[indexOffset + 4u] = vertex + 2u;
        indices[indexOffset + 5u] = vertex + 3u;
    }
}
