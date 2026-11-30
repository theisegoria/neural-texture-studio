// NTEXImporter.cs: ScriptedImporter for .ntex neural textures (format 1.x). Apache License 2.0.
// Decodes every texel on import (CPU, all cores) into one ordinary Texture2D per channel, with the
// full mip chain, so materials use them like any other texture.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;

namespace NeuralTextureStudio.NTEX.Editor
{
    [ScriptedImporter(1, "ntex")]
    public sealed class NTEXImporter : ScriptedImporter
    {
        [Tooltip("Compress each texture after decoding (BC7 for colour and normals, BC4 for scalars). " +
                 "Uses EditorUtility.CompressTexture, which needs a desktop target that supports BC formats.")]
        public bool compress = false;

        [Tooltip("Store the unchanged .ntex bytes as a TextAsset sub-asset for sample-time decoding with NTEX.hlsl.")]
        public bool keepRuntimeBytes = false;

        public FilterMode filterMode = FilterMode.Trilinear;
        [Range(0, 16)] public int anisoLevel = 4;

        public override void OnImportAsset(AssetImportContext ctx)
        {
            byte[] bytes = File.ReadAllBytes(ctx.assetPath);
            NTEXModel model;
            try { model = NTEXModel.Parse(bytes); }
            catch (NTEXFormatException e) { ctx.LogImportError($"{ctx.assetPath}: {e.Message}"); return; }

            float[][] chain = model.DecodeMipChain();     // stored domain, row 0 = top of the image

            var asset = ScriptableObject.CreateInstance<NTEXAsset>();
            string baseName = Path.GetFileNameWithoutExtension(ctx.assetPath);
            asset.name = baseName;
            asset.materialName = model.Name;
            asset.size = model.Size;
            asset.trainedMips = model.Mips;
            asset.hidden = model.Hidden;
            asset.outputs = model.Outputs;
            asset.channels = new NTEXAsset.ChannelTexture[model.Channels.Length];

            for (int i = 0; i < model.Channels.Length; ++i)
            {
                NTEXChannel channel = model.Channels[i];
                Texture2D texture = BuildTexture(model, chain, channel);
                texture.name = $"{baseName}_{channel.role}";
                ctx.AddObjectToAsset(channel.role.ToString(), texture);
                asset.channels[i] = new NTEXAsset.ChannelTexture { channel = channel, texture = texture };
            }

            if (keepRuntimeBytes)
            {
                var text = new TextAsset(new ReadOnlySpan<byte>(bytes)) { name = baseName + "_bytes" };
                ctx.AddObjectToAsset("bytes", text);
                asset.runtimeBytes = text;
            }

            ctx.AddObjectToAsset("main", asset);
            ctx.SetMainObject(asset);
        }

        Texture2D BuildTexture(NTEXModel model, float[][] chain, NTEXChannel channel)
        {
            bool colour = channel.encoding == NTEXEncoding.SRGB;
            bool vector = channel.encoding == NTEXEncoding.UnitVector;
            bool wide = channel.role == NTEXRole.Height;                 // 16 bits for height
            TextureFormat format = channel.components >= 3 ? TextureFormat.RGBA32 : (wide ? TextureFormat.R16 : TextureFormat.R8);
            // linear: true for data, false for sRGB colour (the GPU then linearizes on sampling).
            var texture = new Texture2D(model.Size, model.Size, format, chain.Length, !colour)
            {
                wrapMode = TextureWrapMode.Repeat,
                filterMode = filterMode,
                anisoLevel = anisoLevel
            };

            int outputs = model.Outputs, first = channel.firstOutput;
            for (int level = 0; level < chain.Length; ++level)
            {
                int extent = Math.Max(1, model.Size >> level);
                float[] src = chain[level];
                if (format == TextureFormat.RGBA32)
                {
                    var data = new byte[extent * extent * 4];
                    for (int y = 0; y < extent; ++y)
                    {
                        int row = (extent - 1 - y) * extent;              // Unity rows run bottom-up
                        for (int x = 0; x < extent; ++x)
                        {
                            int s = (y * extent + x) * outputs + first, d = (row + x) * 4;
                            float r = src[s], g = src[s + 1], b = src[s + 2];
                            if (vector)
                            {
                                // Expand (n + 1) / 2, normalize, re-encode. Tangent space, OpenGL +Y (Unity's convention).
                                float nx = 2 * r - 1, ny = 2 * g - 1, nz = 2 * b - 1;
                                float len = MathF.Sqrt(nx * nx + ny * ny + nz * nz);
                                if (len > 1e-6f) { nx /= len; ny /= len; nz /= len; } else { nx = 0; ny = 0; nz = 1; }
                                r = nx * 0.5f + 0.5f; g = ny * 0.5f + 0.5f; b = nz * 0.5f + 0.5f;
                            }
                            data[d] = ToByte(r); data[d + 1] = ToByte(g); data[d + 2] = ToByte(b); data[d + 3] = 255;
                        }
                    }
                    texture.SetPixelData(data, level);
                }
                else if (wide)
                {
                    var data = new ushort[extent * extent];
                    for (int y = 0; y < extent; ++y)
                        for (int x = 0; x < extent; ++x)
                            data[(extent - 1 - y) * extent + x] = (ushort)MathF.Round(Clamp01(src[(y * extent + x) * outputs + first]) * 65535f);
                    texture.SetPixelData(data, level);
                }
                else
                {
                    var data = new byte[extent * extent];
                    for (int y = 0; y < extent; ++y)
                        for (int x = 0; x < extent; ++x)
                            data[(extent - 1 - y) * extent + x] = ToByte(src[(y * extent + x) * outputs + first]);
                    texture.SetPixelData(data, level);
                }
            }
            texture.Apply(false, false);
            if (compress)
            {
                TextureFormat target = channel.components >= 3 ? TextureFormat.BC7 : TextureFormat.BC4;
                EditorUtility.CompressTexture(texture, target, TextureCompressionQuality.Normal);
            }
            return texture;
        }

        static float Clamp01(float v) => v < 0 ? 0 : (v > 1 ? 1 : v);
        static byte ToByte(float v) => (byte)MathF.Round(Clamp01(v) * 255f);
    }
}
