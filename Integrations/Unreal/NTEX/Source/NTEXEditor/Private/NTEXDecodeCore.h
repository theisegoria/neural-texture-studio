// NTEXDecodeCore.h: engine-independent part of the .ntex importer. Apache License 2.0.
// Turns a parsed ntex_model into per-channel mip chains of 8/16-bit texels. It has no Unreal
// dependency so Integrations/test-vectors/unreal_helper_check.cpp can build and test it with clang.
//
// ntex_decoder.h must be included (with or without its implementation) before this header.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace NTEXCore
{
enum class EFormat { BGRA8, G8, G16 };

struct FChannelMips
{
	EFormat Format = EFormat::BGRA8;
	int32_t NumMips = 0;
	std::vector<uint8_t> Bytes;   // every mip, largest first, rows top-down, tightly packed
};

inline int32_t FullMipCount(uint32_t Size)
{
	int32_t Levels = 1;
	while ((Size >> (Levels - 1)) > 1) ++Levels;   // log2(Size) + 1
	return Levels;
}

/** Decodes the full import mip chain in the stored domain: the trained levels, then 2 x 2 box
 *  means of the last trained level down to 1 x 1 (the trainer's own reduction, so unit vectors are
 *  not renormalized here). Level L holds (Size >> L)^2 * outputs floats, rows top-down.
 *  RunRows(Count, Body) must call Body(Row) for every Row in [0, Count), in any order or in parallel. */
template <typename RowRunner>
std::vector<std::vector<float>> DecodeChain(const ntex_model& Model, RowRunner&& RunRows)
{
	const int32_t Levels = FullMipCount(Model.size);
	const uint32_t Outputs = Model.outputs;
	std::vector<std::vector<float>> Chain((size_t)Levels);
	for (uint32_t Mip = 0; Mip < Model.mips; ++Mip)
	{
		const uint32_t Extent = Model.size >> Mip;
		std::vector<float>& Level = Chain[Mip];
		Level.resize((size_t)Extent * Extent * Outputs);
		float* Dst = Level.data();
		RunRows((int32_t)Extent, [&Model, Mip, Extent, Outputs, Dst](int32_t Y)
		{
			for (uint32_t X = 0; X < Extent; ++X)
			{
				ntex_decode_texel(&Model, Mip, X, (uint32_t)Y, Dst + ((size_t)Y * Extent + X) * Outputs);
			}
		});
	}
	for (int32_t L = (int32_t)Model.mips; L < Levels; ++L)
	{
		const uint32_t Src = Model.size >> (L - 1), N = Src / 2;
		const std::vector<float>& In = Chain[L - 1];
		std::vector<float>& Out = Chain[L];
		Out.resize((size_t)N * N * Outputs);
		for (uint32_t Y = 0; Y < N; ++Y)
			for (uint32_t X = 0; X < N; ++X)
			{
				const size_t A = ((size_t)2 * Y * Src + 2 * X) * Outputs, B = A + Outputs, C = A + (size_t)Src * Outputs, D = C + Outputs;
				for (uint32_t K = 0; K < Outputs; ++K)
					Out[((size_t)Y * N + X) * Outputs + K] = 0.25f * (In[A + K] + In[B + K] + In[C + K] + In[D + K]);
			}
	}
	return Chain;
}

inline float Clamp01(float V) { return V < 0.0f ? 0.0f : (V > 1.0f ? 1.0f : V); }
inline uint8_t ToU8(float V) { return (uint8_t)std::lround(Clamp01(V) * 255.0f); }
inline uint16_t ToU16(float V) { return (uint16_t)std::lround(Clamp01(V) * 65535.0f); }

/** Converts one channel of a decoded chain to texels:
 *  - sRGB colour (3 components): BGRA8, values as stored (mark the texture sRGB).
 *  - unit vectors: BGRA8, expanded, normalized and re-encoded; with bFlipGreen the Y component is
 *    negated, converting the format's OpenGL (+Y) tangent space to Unreal's DirectX (-Y) convention.
 *  - scalars: G8, or G16 for height (role 4). */
inline FChannelMips BuildChannel(const ntex_model& Model, const std::vector<std::vector<float>>& Chain,
                                 const ntex_channel& Channel, bool bFlipGreen)
{
	FChannelMips Result;
	const bool bVector = Channel.encoding == NTEX_ENCODING_UNIT_VECTOR;
	Result.Format = Channel.components >= 3 ? EFormat::BGRA8 : (Channel.role == NTEX_ROLE_HEIGHT ? EFormat::G16 : EFormat::G8);
	Result.NumMips = (int32_t)Chain.size();
	const uint32_t Outputs = Model.outputs, First = Channel.first_output;
	for (size_t L = 0; L < Chain.size(); ++L)
	{
		const uint32_t Extent = Model.size >> L;
		const float* Src = Chain[L].data();
		for (uint32_t I = 0; I < Extent * Extent; ++I)
		{
			const float* T = Src + (size_t)I * Outputs + First;
			if (Result.Format == EFormat::BGRA8)
			{
				float R = T[0], G = Channel.components > 1 ? T[1] : T[0], B = Channel.components > 2 ? T[2] : T[0];
				if (bVector)
				{
					float NX = 2.0f * R - 1.0f, NY = 2.0f * G - 1.0f, NZ = 2.0f * B - 1.0f;
					const float Len = std::sqrt(NX * NX + NY * NY + NZ * NZ);
					if (Len > 1e-6f) { NX /= Len; NY /= Len; NZ /= Len; } else { NX = 0.0f; NY = 0.0f; NZ = 1.0f; }
					if (bFlipGreen) NY = -NY;
					R = NX * 0.5f + 0.5f; G = NY * 0.5f + 0.5f; B = NZ * 0.5f + 0.5f;
				}
				const uint8_t Texel[4] = {ToU8(B), ToU8(G), ToU8(R), 255};
				Result.Bytes.insert(Result.Bytes.end(), Texel, Texel + 4);
			}
			else if (Result.Format == EFormat::G16)
			{
				const uint16_t V = ToU16(T[0]);
				uint8_t Bytes[2];
				std::memcpy(Bytes, &V, 2);   // little-endian host
				Result.Bytes.insert(Result.Bytes.end(), Bytes, Bytes + 2);
			}
			else
			{
				Result.Bytes.push_back(ToU8(T[0]));
			}
		}
	}
	return Result;
}
} // namespace NTEXCore
