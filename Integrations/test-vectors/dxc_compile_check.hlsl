// dxc_compile_check.hlsl: compile-only check of the HLSL decoders with DXC (no GPU needed).
//   dxc -T cs_6_0 -E main -I ../Unity/Runtime/Shaders -D NTEX_INCLUDE=NTEX.hlsl dxc_compile_check.hlsl
#define STR2(x) #x
#define STR(x) STR2(x)
#include STR(NTEX_INCLUDE)

ByteAddressBuffer NTEXFile : register(t0);
RWStructuredBuffer<float> Result : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    NTEXLayout layout = NTEXReadLayout(NTEXFile);
    float o[NTEX_MAX_OUTPUTS];
    float2 uv = float2((float(id.x) + 0.5f) / 64.0f, (float(id.y) + 0.5f) / 64.0f);
    NTEXSample(NTEXFile, layout, uv, 1.5f, o);
    uint first, components, encoding;
    float r = 0.0f;
    if (NTEXFindChannel(NTEXFile, layout, 0u, first, components, encoding)) r = NTEXSRGBToLinear(saturate(o[first]));
    Result[id.y * 64u + id.x] = r + o[layout.outputs - 1u];
}
