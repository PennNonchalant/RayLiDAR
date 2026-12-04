public struct Ray
{
    public float3 Origin;
    public float TMin;

    public float3 Direction;
    public float TMax;
};

public enum HitSource : uint
{
    None = 0,
    Mesh = 1,
    Gaussian = 2
};

public struct Hit
{
    public float T;
    public HitSource Source;

    public uint InstanceId;
    public uint PrimitiveId;

    public float2 Barycentrics;
};
