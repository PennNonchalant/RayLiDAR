public struct MortonBounds
{
    public float4 Minimum;
    public float4 Maximum;
};

public struct MortonParameters
{
    public uint GaussianCount;
    public uint GroupCount;
    public uint GroupsX;
    public uint FinalPass;
};
