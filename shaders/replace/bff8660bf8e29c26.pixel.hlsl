// Radial depth with dithered coverage and optional alpha masking.
cbuffer UserData : register(b0) {
    uint4 ud[5];
}

cbuffer Material : register(b128, space1) {
    float depthScale : packoffset(c25.w);
    float4 depthAndCoverage : packoffset(c26);
}

ByteAddressBuffer alphaScaleBuffer : register(t128, space1);
ByteAddressBuffer textureIndices : register(t0, space2);

float cappedFrac(float value) {
    float fraction = frac(value);
    return fraction >= 1.0f ? asfloat(0x3f7fffff) : fraction;
}

float main(float4 position : SV_Position, float3 radial : TEXCOORD0, float2 uv : TEXCOORD1) : SV_Depth {
    // Keep the rounding and the two fractional clamps of the original dither.
    precise float2 pixel = position.xy + asfloat(0x42492d33);
    precise float pattern = mad(asfloat(0x3bbf4590), pixel.y, asfloat(0x3d897143) * pixel.x);
    precise float dither = cappedFrac(asfloat(0x4253ee82) * cappedFrac(pattern));
    uint covered = uint(!(saturate(depthAndCoverage.w + depthAndCoverage.w) < dither));

    // This condition is draw-uniform. Keep the sample active for the same
    // pixels as the translation so implicit derivatives see the same quad.
    float alphaCutoff = depthAndCoverage.z;
    [branch]
    if (!(alphaCutoff <= 0.0f)) {
        uint shifts = ud[4].y;
        uint descriptorBias = (shifts >> 28u) & 12u;
        uint textureIndexOffset = min(ud[3].z, 2147483584u - descriptorBias) + descriptorBias;
        uint textureIndex = textureIndices.Load(textureIndexOffset) & 134217727u;
        float alphaScale = alphaScaleBuffer.Load<float>((shifts & 3u) << 2u);
        Texture2D<float4> texture = ResourceDescriptorHeap[textureIndex];
        SamplerState alphaSampler = SamplerDescriptorHeap[82];
        float alpha = texture.Sample(alphaSampler, uv).a;
        covered &= uint(mad(alphaScale, alpha, -alphaCutoff) > 0.0f);
    }

    precise float lengthSquared = mad(radial.z, radial.z, mad(radial.y, radial.y, radial.x * radial.x));
    precise float depth = depthScale * (depthAndCoverage.x + sqrt(lengthSquared));
    // The original reads quad lanes 0, 1 and 2 inside the coverage branch.
    [branch]
    if (covered != 0u) {
        float origin = QuadReadLaneAt(depth, 0);
        precise float dx = QuadReadLaneAt(depth, 1) - origin;
        precise float dy = QuadReadLaneAt(depth, 2) - origin;
        return saturate(mad(max(abs(dx), abs(dy)), abs(depthAndCoverage.y), depth));
    }
    return 1.0f;
}
