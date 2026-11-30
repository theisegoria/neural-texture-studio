// NTEXAsset.cs: the main object of an imported .ntex file. Apache License 2.0.
using System;
using UnityEngine;

namespace NeuralTextureStudio.NTEX
{
    /// <summary>What the .ntex importer produces: one ordinary Texture2D per channel, plus (optionally)
    /// the raw file bytes for sample-time decoding with NTEX.hlsl.</summary>
    public sealed class NTEXAsset : ScriptableObject
    {
        [Serializable]
        public struct ChannelTexture
        {
            public NTEXChannel channel;
            public Texture2D texture;
        }

        public string materialName;
        public int size;
        public int trainedMips;
        public int hidden;
        public int outputs;
        public ChannelTexture[] channels = Array.Empty<ChannelTexture>();

        [Tooltip("The unchanged .ntex bytes, for NTEX.hlsl. Null when the importer's 'Keep Runtime Bytes' is off.")]
        public TextAsset runtimeBytes;

        public Texture2D GetTexture(NTEXRole role)
        {
            foreach (var c in channels) if (c.channel.role == role) return c.texture;
            return null;
        }

        /// <summary>Creates a raw (ByteAddressBuffer) GraphicsBuffer holding the file bytes. The caller
        /// owns it and must Release() it. Bind it with material.SetBuffer("_NTEXFile", buffer).</summary>
        public GraphicsBuffer CreateRuntimeBuffer()
        {
            if (runtimeBytes == null) throw new InvalidOperationException("Re-import with 'Keep Runtime Bytes' enabled.");
            var words = runtimeBytes.GetData<uint>();          // .ntex files are a multiple of 4 bytes long
            var buffer = new GraphicsBuffer(GraphicsBuffer.Target.Raw, words.Length, sizeof(uint));
            buffer.SetData(words);
            return buffer;
        }
    }
}
