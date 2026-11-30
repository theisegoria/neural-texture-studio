// NTEXModel.cs: pure C# parser and CPU decoder for .ntex neural textures (format 1.x). Apache License 2.0.
// A port of ntex_decoder.h from Neural Texture Studio; NTEX_FORMAT.md is the normative description.
// No UnityEngine dependency, so it also runs in plain .NET.
using System;
using System.Threading.Tasks;

namespace NeuralTextureStudio.NTEX
{
    public enum NTEXRole : byte
    {
        Albedo = 0, Normal = 1, Roughness = 2, AmbientOcclusion = 3, Height = 4,
        Metallic = 5, Emissive = 6, BentNormal = 7, Cavity = 8
    }

    public enum NTEXEncoding : byte { Linear = 0, SRGB = 1, UnitVector = 2 }

    [Serializable]
    public struct NTEXChannel
    {
        public NTEXRole role;
        public int components;
        public int firstOutput;
        public NTEXEncoding encoding;
    }

    public sealed class NTEXFormatException : Exception
    {
        public NTEXFormatException(string message) : base(message) { }
    }

    public sealed class NTEXModel
    {
        public const int LatentChannels = 8;
        public const int Features = 25;
        public const int MaxMips = 16;

        public int Size { get; private set; }
        public int Mips { get; private set; }               // trained levels: Size >> m, down to 16
        public int ADivisor { get; private set; }
        public int BDivisor { get; private set; }
        public int Hidden { get; private set; }
        public int Outputs { get; private set; }
        public int VersionMinor { get; private set; }
        public string Name { get; private set; }
        public NTEXChannel[] Channels { get; private set; }

        sealed class Grid
        {
            public int cells;
            public float[] scale = new float[LatentChannels];
            public float[] offset = new float[LatentChannels];
            public byte[] codes;                              // cells * cells * 8, cell-major, channel-minor
        }

        readonly int[] layerInputs = new int[3];
        readonly int[] layerOutputs = new int[3];
        readonly float[][] weights = new float[3][];          // [inputs][outputs] row-major, widened from binary16
        readonly float[][] biases = new float[3][];
        Grid[,] grids;

        NTEXModel() { }

        static uint U32(byte[] b, int at) => (uint)(b[at] | b[at + 1] << 8 | b[at + 2] << 16 | b[at + 3] << 24);
        static ushort U16(byte[] b, int at) => (ushort)(b[at] | b[at + 1] << 8);
        static float F32(byte[] b, int at) => BitConverter.Int32BitsToSingle((int)U32(b, at));
        static int Pad4(int n) => (n + 3) & ~3;

        public static float HalfToFloat(ushort h)
        {
            uint sign = (uint)(h & 0x8000) << 16, exponent = (uint)(h >> 10) & 0x1Fu, mantissa = (uint)h & 0x3FFu, bits;
            if (exponent == 0)
            {
                if (mantissa == 0) bits = sign;
                else
                {
                    exponent = 127 - 15 + 1;
                    while ((mantissa & 0x400u) == 0) { mantissa <<= 1; exponent--; }
                    bits = sign | exponent << 23 | (mantissa & 0x3FFu) << 13;
                }
            }
            else if (exponent == 31) bits = sign | 0x7F800000u | mantissa << 13;
            else bits = sign | (exponent + 127 - 15) << 23 | mantissa << 13;
            return BitConverter.Int32BitsToSingle((int)bits);
        }

        static uint[] crcTable;

        public static uint Crc32(byte[] data, int count)
        {
            if (crcTable == null)
            {
                var table = new uint[256];
                for (uint i = 0; i < 256; ++i)
                {
                    uint c = i;
                    for (int k = 0; k < 8; ++k) c = (c & 1u) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                    table[i] = c;
                }
                crcTable = table;
            }
            uint crc = 0xFFFFFFFFu;
            for (int i = 0; i < count; ++i) crc = crcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
            return crc ^ 0xFFFFFFFFu;
        }

        /// <summary>Parses and validates (including the CRC-32) a whole .ntex file.</summary>
        public static NTEXModel Parse(byte[] b)
        {
            if (b == null || b.Length < 68 || b[0] != 'N' || b[1] != 'T' || b[2] != 'E' || b[3] != 'X')
                throw new NTEXFormatException("Not a .ntex file (bad magic).");
            int major = U16(b, 4);
            if (major != 1) throw new NTEXFormatException($"Unsupported .ntex major version {major} (this reader supports 1).");
            if (Crc32(b, b.Length - 4) != U32(b, b.Length - 4)) throw new NTEXFormatException("CRC-32 mismatch: the file is damaged.");

            var m = new NTEXModel { VersionMinor = U16(b, 6) };
            uint size = U32(b, 8), mips = U32(b, 12), latents = U32(b, 16), aDiv = U32(b, 20), bDiv = U32(b, 24);
            uint features = U32(b, 28), hidden = U32(b, 32), outputs = U32(b, 36), layers = U32(b, 40);
            uint channelCount = U32(b, 44), nameLength = U32(b, 48);
            if (latents != LatentChannels || features != Features || layers != 3) throw new NTEXFormatException("Malformed header.");
            if (size < 16 || size > 8192 || (size & (size - 1)) != 0 || mips == 0 || mips > MaxMips) throw new NTEXFormatException("Bad size or mip count.");
            if (hidden == 0 || hidden > 256 || outputs == 0 || outputs > 64 || channelCount > 16 || aDiv == 0 || bDiv == 0)
                throw new NTEXFormatException("Malformed header.");
            m.Size = (int)size; m.Mips = (int)mips; m.ADivisor = (int)aDiv; m.BDivisor = (int)bDiv;
            m.Hidden = (int)hidden; m.Outputs = (int)outputs;

            int at = 64, end = b.Length - 4;
            if (at + 4 * (int)channelCount > end) throw new NTEXFormatException("Truncated channel table.");
            m.Channels = new NTEXChannel[channelCount];
            for (int c = 0; c < channelCount; ++c, at += 4)
            {
                var ch = new NTEXChannel { role = (NTEXRole)b[at], components = b[at + 1], firstOutput = b[at + 2], encoding = (NTEXEncoding)b[at + 3] };
                if (ch.firstOutput + ch.components > m.Outputs) throw new NTEXFormatException("Channel outside the network outputs.");
                m.Channels[c] = ch;
            }
            if (nameLength > (uint)(end - at)) throw new NTEXFormatException("Truncated name.");
            m.Name = System.Text.Encoding.UTF8.GetString(b, at, (int)nameLength);
            at = Pad4(at + (int)nameLength);

            int[,] shape = { { Features, m.Hidden }, { m.Hidden, m.Hidden }, { m.Hidden, m.Outputs } };
            for (int l = 0; l < 3; ++l)
            {
                int ni = shape[l, 0], no = shape[l, 1];
                if (at + Pad4(ni * no * 2) + 4 * no > end) throw new NTEXFormatException("Truncated network.");
                var w = new float[ni * no];
                for (int i = 0; i < w.Length; ++i) w[i] = HalfToFloat(U16(b, at + 2 * i));
                at = Pad4(at + ni * no * 2);
                var bias = new float[no];
                for (int i = 0; i < no; ++i) bias[i] = F32(b, at + 4 * i);
                at += 4 * no;
                m.layerInputs[l] = ni; m.layerOutputs[l] = no; m.weights[l] = w; m.biases[l] = bias;
            }

            m.grids = new Grid[m.Mips, 2];
            for (int mip = 0; mip < m.Mips; ++mip)
            {
                for (int kind = 0; kind < 2; ++kind)
                {
                    if (at + 68 > end) throw new NTEXFormatException("Truncated latent grid.");
                    var g = new Grid { cells = (int)U32(b, at) };
                    int extent = m.Size >> mip, divisor = kind == 0 ? m.ADivisor : m.BDivisor;
                    if (g.cells != Math.Max(1, extent / divisor)) throw new NTEXFormatException("Unexpected latent grid size.");
                    for (int c = 0; c < LatentChannels; ++c) { g.scale[c] = F32(b, at + 4 + 4 * c); g.offset[c] = F32(b, at + 36 + 4 * c); }
                    at += 68;
                    int count = g.cells * g.cells * LatentChannels;
                    if (at + count > end) throw new NTEXFormatException("Truncated latent codes.");
                    g.codes = new byte[count];
                    Buffer.BlockCopy(b, at, g.codes, 0, count);
                    at = Pad4(at + count);
                    m.grids[mip, kind] = g;
                }
            }
            if (at != end) throw new NTEXFormatException("Unexpected bytes after the latent grids.");
            return m;
        }

        static float Silu(float x) => x / (1.0f + MathF.Exp(-x));

        /// <summary>Decodes trained mip <paramref name="mip"/> at (u, v) in [0, 1), wrapping; v = 0 is the top row.
        /// <paramref name="scratch"/> needs 2 * Hidden + Features floats; <paramref name="result"/> needs Outputs.</summary>
        public void DecodeUV(int mip, float u, float v, float[] result, float[] scratch)
        {
            const int F = Features;
            float fx = 0, fy = 0;
            for (int kind = 0; kind < 2; ++kind)
            {
                Grid g = grids[mip, kind];
                int n = g.cells;
                float gx = u * n - 0.5f, gy = v * n - 0.5f;
                float x0 = MathF.Floor(gx), y0 = MathF.Floor(gy), tx = gx - x0, ty = gy - y0;
                if (kind == 0) { fx = tx; fy = ty; }
                int ix = (int)x0, iy = (int)y0;
                int xa = ((ix % n) + n) % n, xb = (((ix + 1) % n) + n) % n, ya = ((iy % n) + n) % n, yb = (((iy + 1) % n) + n) % n;
                int c0 = (ya * n + xa) * LatentChannels, c1 = (ya * n + xb) * LatentChannels;
                int c2 = (yb * n + xa) * LatentChannels, c3 = (yb * n + xb) * LatentChannels;
                float w0 = (1 - tx) * (1 - ty), w1 = tx * (1 - ty), w2 = (1 - tx) * ty, w3 = tx * ty;
                for (int c = 0; c < LatentChannels; ++c)
                {
                    float s = g.scale[c], o = g.offset[c], k = 1.0f / 255.0f, sum = 0;
                    // Same order of operations as the reference decoders.
                    sum += w0 * (g.codes[c0 + c] * k * s + o);
                    sum += w1 * (g.codes[c1 + c] * k * s + o);
                    sum += w2 * (g.codes[c2 + c] * k * s + o);
                    sum += w3 * (g.codes[c3 + c] * k * s + o);
                    scratch[kind * LatentChannels + c] = sum;
                }
            }
            const float tau = 6.28318530717958647692f;
            scratch[16] = mip / 16.0f;
            scratch[17] = MathF.Sin(tau * fx); scratch[18] = MathF.Cos(tau * fx);
            scratch[19] = MathF.Sin(2 * tau * fx); scratch[20] = MathF.Cos(2 * tau * fx);
            scratch[21] = MathF.Sin(tau * fy); scratch[22] = MathF.Cos(tau * fy);
            scratch[23] = MathF.Sin(2 * tau * fy); scratch[24] = MathF.Cos(2 * tau * fy);

            // scratch layout: [0, F) features, [F, F + H) layer 0 output, [F + H, F + 2H) layer 1 output.
            int inputAt = 0;
            for (int l = 0; l < 3; ++l)
            {
                int ni = layerInputs[l], no = layerOutputs[l];
                float[] w = weights[l], bias = biases[l];
                float[] y = l == 2 ? result : scratch;
                int outputAt = l == 2 ? 0 : (l == 0 ? F : F + Hidden);
                for (int o = 0; o < no; ++o) y[outputAt + o] = bias[o];
                for (int k = 0; k < ni; ++k)
                {
                    float xk = scratch[inputAt + k];
                    int row = k * no;
                    for (int o = 0; o < no; ++o) y[outputAt + o] += xk * w[row + o];
                }
                if (l < 2) for (int o = 0; o < no; ++o) y[outputAt + o] = Silu(y[outputAt + o]);
                inputAt = outputAt;
            }
        }

        public int ScratchLength => Features + 2 * Hidden;

        /// <summary>Decodes texel (x, y) of trained mip <paramref name="mip"/>.</summary>
        public void DecodeTexel(int mip, int x, int y, float[] result, float[] scratch)
        {
            float extent = Size >> mip;
            DecodeUV(mip, (x + 0.5f) / extent, (y + 0.5f) / extent, result, scratch);
        }

        /// <summary>Decodes a whole trained mip into result[(y * extent + x) * Outputs + o], rows in parallel.
        /// Row 0 is the top row of the source image.</summary>
        public float[] DecodeMip(int mip)
        {
            int extent = Size >> mip, outputs = Outputs;
            var texels = new float[extent * extent * outputs];
            Parallel.For(0, extent, () => (new float[outputs], new float[ScratchLength]), (y, state, local) =>
            {
                var (result, scratch) = local;
                for (int x = 0; x < extent; ++x)
                {
                    DecodeTexel(mip, x, y, result, scratch);
                    Array.Copy(result, 0, texels, (y * extent + x) * outputs, outputs);
                }
                return local;
            }, _ => { });
            return texels;
        }

        /// <summary>The full import mip chain, down to 1 x 1, in the stored domain: the trained levels
        /// decoded, then 2 x 2 box means of the last trained level (the same reduction the trainer
        /// uses, so unit vectors are deliberately not renormalized here).</summary>
        public float[][] DecodeMipChain()
        {
            int levels = 1;
            while ((Size >> (levels - 1)) > 1) ++levels;      // log2(Size) + 1
            var chain = new float[levels][];
            for (int mip = 0; mip < Mips; ++mip) chain[mip] = DecodeMip(mip);
            for (int level = Mips; level < levels; ++level) chain[level] = BoxDown(chain[level - 1], Size >> (level - 1), Outputs);
            return chain;
        }

        static float[] BoxDown(float[] src, int extent, int o)
        {
            int n = extent / 2;
            var dst = new float[n * n * o];
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x)
                {
                    int a = (2 * y * extent + 2 * x) * o, b = a + o, c = a + extent * o, d = c + o;
                    for (int k = 0; k < o; ++k) dst[(y * n + x) * o + k] = 0.25f * (src[a + k] + src[b + k] + src[c + k] + src[d + k]);
                }
            return dst;
        }
    }
}
