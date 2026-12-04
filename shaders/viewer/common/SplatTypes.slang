public struct Gaussian
{
    public float3 Center;
    public float Opacity;
    public float3 AxisU;
    public float SigmaU;
    public float3 AxisV;
    public float SigmaV;
};

public struct SplatSortParameters
{
    public float4x4 ViewProjection;
    public float3 CameraPosition;
    public uint SplatCount;
};

public static const uint kSplatWorkgroupSize = 256u;
public static const uint kVisibleCountWord = 1u;
public static const float kSigmaCutoff = 3.0f;
