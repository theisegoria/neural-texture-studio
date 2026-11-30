// ntex.gdshaderinc: sample-time decoder for .ntex neural textures (format 1.x), Apache License 2.0.
// Godot 4 shading-language port of ntex_decoder.h / ntex_decode.metal from Neural Texture Studio.
// The normative description is NTEX_FORMAT.md.
//
// Godot spatial shaders cannot bind raw storage buffers, so the file is packed into a texture:
// the importer's `ntex_data` texture (enable "Runtime Data Texture" in the import options) is an
// RGBA8 image whose texel i holds file bytes 4i .. 4i + 3 in R, G, B, A, row-major, with a width of
// 1024 (doubled while the height would exceed 16384) and zero padding after the last byte. Each
// fetch is converted back to bytes with round(v * 255), which is exact for 8-bit UNORM data.
//
//     shader_type spatial;
//     #include "res://addons/ntex/ntex.gdshaderinc"      // declares `uniform sampler2D ntex_data`
//     void fragment() {
//         mat4 o0, o1;                                     // outputs 0..15 and 16..31
//         ntex_sample(UV, 0.0, o0, o1);                    // UV as in Godot: v = 0 is the top row
//         ALBEDO = ntex_srgb_to_linear(vec3(ntex_output(o0, o1, 0), ntex_output(o0, o1, 1), ntex_output(o0, o1, 2)));
//     }
//
// Assign the importer's data texture (NTEXTextures.data_texture) to the `ntex_data` uniform. It must
// not be filtered, mipmapped, compressed or sRGB-converted; the hints below take care of filtering.
//
// Outputs are in each channel's stored domain (see the channel table in the NTEXTextures
// resource): sRGB-encoded colour, (n + 1) / 2 unit vectors in OpenGL (+Y) tangent space, which is
// Godot's convention (expand with 2v - 1 and normalize), linear scalars. Clamp before use.
//
// Cost: about 2.4k multiply-adds per decode at hidden width 32, plus one texel fetch per weight.
// Pick the LOD yourself (for example from derivatives); there is no hardware filtering here.
// Supports hidden widths <= 64 and up to 32 outputs.
//
// Integrations/test-vectors runs this file on the CPU (through a small C++ shim) against
// vectors.json, so keep to plain GLSL-style code.

uniform sampler2D ntex_data : filter_nearest, repeat_disable;

uint ntex_word(uint index) {
	int width = textureSize(ntex_data, 0).x;
	vec4 t = texelFetch(ntex_data, ivec2(int(index) % width, int(index) / width), 0);
	return uint(round(t.r * 255.0)) | (uint(round(t.g * 255.0)) << 8u) | (uint(round(t.b * 255.0)) << 16u) | (uint(round(t.a * 255.0)) << 24u);
}

uint ntex_u32(uint address) { return ntex_word(address >> 2u); }
float ntex_f32(uint address) { return uintBitsToFloat(ntex_word(address >> 2u)); }
uint ntex_u8(uint address) { return (ntex_word(address >> 2u) >> ((address & 3u) * 8u)) & 255u; }
float ntex_f16(uint address) {
	uint w = ntex_word(address >> 2u);
	return unpackHalf2x16((address & 2u) != 0u ? (w >> 16u) : (w & 65535u)).x;
}
uint ntex_pad4(uint n) { return (n + 3u) & 4294967292u; }

// Byte offset of layer `layer`'s weights (part = 0) or biases (part = 1).
uint ntex_layer_offset(uint layer, uint part) {
	uint hidden = ntex_u32(32u);
	uint outputs = ntex_u32(36u);
	uint at = ntex_pad4(64u + 4u * ntex_u32(44u) + ntex_u32(48u));
	for (uint l = 0u; l < 3u; l++) {
		uint ni = l == 0u ? 25u : hidden;
		uint no = l == 2u ? outputs : hidden;
		if (l == layer && part == 0u) { return at; }
		at = ntex_pad4(at + 2u * ni * no);
		if (l == layer) { return at; }
		at += 4u * no;
	}
	return at;
}

// Byte offset of the record of grid `kind` (0 = A, 1 = B) of trained mip `mip`.
uint ntex_grid_offset(uint mip, uint kind) {
	uint size = ntex_u32(8u);
	uint a_div = ntex_u32(20u);
	uint b_div = ntex_u32(24u);
	uint at = ntex_layer_offset(2u, 1u) + 4u * ntex_u32(36u);
	for (uint m = 0u; m < 16u; m++) {
		uint extent = size >> m;
		uint cells_a = max(1u, extent / a_div);
		uint cells_b = max(1u, extent / b_div);
		if (m == mip) { return kind == 0u ? at : at + 68u + cells_a * cells_a * 8u; }
		at += 136u + 8u * (cells_a * cells_a + cells_b * cells_b);
	}
	return at;
}

int ntex_wrap(int i, int n) { return ((i % n) + n) % n; }
float ntex_silu(float x) { return x / (1.0 + exp(-x)); }

float ntex_output(mat4 o0, mat4 o1, int i) {
	return i < 16 ? o0[i / 4][i % 4] : o1[(i - 16) / 4][i % 4];
}

// Decodes trained mip `mip` at `uv` (wrapping; v = 0 is the top row) into outputs 0..31 of o0, o1.
void ntex_decode_uv(int mip, vec2 uv, out mat4 o0, out mat4 o1) {
	float features[25];
	float fx = 0.0;
	float fy = 0.0;
	for (uint kind = 0u; kind < 2u; kind++) {
		uint record = ntex_grid_offset(uint(mip), kind);
		int n = int(ntex_u32(record));
		float gx = uv.x * float(n) - 0.5;
		float gy = uv.y * float(n) - 0.5;
		float x0 = floor(gx);
		float y0 = floor(gy);
		float tx = gx - x0;
		float ty = gy - y0;
		if (kind == 0u) { fx = tx; fy = ty; }
		int xa = ntex_wrap(int(x0), n);
		int xb = ntex_wrap(int(x0) + 1, n);
		int ya = ntex_wrap(int(y0), n);
		int yb = ntex_wrap(int(y0) + 1, n);
		uint cell[4];
		cell[0] = uint(ya * n + xa); cell[1] = uint(ya * n + xb);
		cell[2] = uint(yb * n + xa); cell[3] = uint(yb * n + xb);
		float w[4];
		w[0] = (1.0 - tx) * (1.0 - ty); w[1] = tx * (1.0 - ty);
		w[2] = (1.0 - tx) * ty;         w[3] = tx * ty;
		for (uint c = 0u; c < 8u; c++) {
			float scale = ntex_f32(record + 4u + 4u * c);
			float offset = ntex_f32(record + 36u + 4u * c);
			float s = 0.0;
			for (int j = 0; j < 4; j++) {
				float code = float(ntex_u8(record + 68u + cell[j] * 8u + c));
				s += w[j] * (code * (1.0 / 255.0) * scale + offset);
			}
			features[int(kind * 8u + c)] = s;
		}
	}
	const float tau = 6.28318530717958647692;
	features[16] = float(mip) / 16.0;
	features[17] = sin(tau * fx); features[18] = cos(tau * fx);
	features[19] = sin(2.0 * tau * fx); features[20] = cos(2.0 * tau * fx);
	features[21] = sin(tau * fy); features[22] = cos(tau * fy);
	features[23] = sin(2.0 * tau * fy); features[24] = cos(2.0 * tau * fy);

	uint hidden = ntex_u32(32u);
	uint outputs = ntex_u32(36u);
	float a[64];
	float b[64];
	// Layer 0: features -> a.
	uint weights = ntex_layer_offset(0u, 0u);
	uint bias = ntex_layer_offset(0u, 1u);
	for (uint o = 0u; o < hidden; o++) { a[o] = ntex_f32(bias + 4u * o); }
	for (uint k = 0u; k < 25u; k++) {
		float x = features[k];
		for (uint o = 0u; o < hidden; o++) { a[o] += x * ntex_f16(weights + 2u * (k * hidden + o)); }
	}
	for (uint o = 0u; o < hidden; o++) { a[o] = ntex_silu(a[o]); }
	// Layer 1: a -> b.
	weights = ntex_layer_offset(1u, 0u);
	bias = ntex_layer_offset(1u, 1u);
	for (uint o = 0u; o < hidden; o++) { b[o] = ntex_f32(bias + 4u * o); }
	for (uint k = 0u; k < hidden; k++) {
		float x = a[k];
		for (uint o = 0u; o < hidden; o++) { b[o] += x * ntex_f16(weights + 2u * (k * hidden + o)); }
	}
	for (uint o = 0u; o < hidden; o++) { b[o] = ntex_silu(b[o]); }
	// Layer 2: b -> outputs (no activation). Accumulated in a local array, then copied out.
	weights = ntex_layer_offset(2u, 0u);
	bias = ntex_layer_offset(2u, 1u);
	float r[32];
	for (int z = 0; z < 32; z++) { r[z] = 0.0; }
	for (uint o = 0u; o < outputs; o++) { r[o] = ntex_f32(bias + 4u * o); }
	for (uint k = 0u; k < hidden; k++) {
		float x = b[k];
		for (uint o = 0u; o < outputs; o++) { r[o] += x * ntex_f16(weights + 2u * (k * outputs + o)); }
	}
	o0 = mat4(vec4(r[0], r[1], r[2], r[3]), vec4(r[4], r[5], r[6], r[7]), vec4(r[8], r[9], r[10], r[11]), vec4(r[12], r[13], r[14], r[15]));
	o1 = mat4(vec4(r[16], r[17], r[18], r[19]), vec4(r[20], r[21], r[22], r[23]), vec4(r[24], r[25], r[26], r[27]), vec4(r[28], r[29], r[30], r[31]));
}

// Trilinear: blends the two trained mips around `lod` (clamped to the trained range).
void ntex_sample(vec2 uv, float lod, out mat4 o0, out mat4 o1) {
	float top = float(ntex_u32(12u) - 1u);
	float l = clamp(lod, 0.0, top);
	int m0 = int(floor(l));
	int m1 = min(m0 + 1, int(top));
	float t = l - float(m0);
	ntex_decode_uv(m0, uv, o0, o1);
	if (t > 0.0 && m1 != m0) {
		mat4 p0;
		mat4 p1;
		ntex_decode_uv(m1, uv, p0, p1);
		o0 = o0 + (p0 - o0) * t;
		o1 = o1 + (p1 - o1) * t;
	}
}

vec3 ntex_srgb_to_linear(vec3 c) {
	vec3 lo = c / 12.92;
	vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
	return mix(hi, lo, vec3(lessThanEqual(c, vec3(0.04045))));
}
