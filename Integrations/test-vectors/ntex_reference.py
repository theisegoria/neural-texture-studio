#!/usr/bin/env python3
"""ntex_reference.py: a plain-Python .ntex 1.x decoder (standard library only), Apache License 2.0.

It is a readable port of ntex_decoder.h for checking other ports, not for production use.

    python3 ntex_reference.py check vectors.json ../../Sources/NeuralTextureStudio/Resources/WornPanels.ntex

checks every texel and sample in vectors.json against this decoder and prints the largest
absolute difference.
"""
import json
import math
import struct
import sys
import zlib

LATENT_CHANNELS = 8
FEATURES = 25


def _pad4(n):
    return (n + 3) & ~3


class NTEX:
    def __init__(self, data: bytes):
        if len(data) < 68 or data[:4] != b"NTEX":
            raise ValueError("not a .ntex file")
        major, minor = struct.unpack_from("<HH", data, 4)
        if major != 1:
            raise ValueError(f"unsupported major version {major}")
        if zlib.crc32(data[:-4]) != struct.unpack_from("<I", data, len(data) - 4)[0]:
            raise ValueError("CRC-32 mismatch")
        (self.size, self.mips, latents, self.a_div, self.b_div, features, self.hidden, self.outputs,
         layers, channel_count, name_length, _flags) = struct.unpack_from("<12I", data, 8)
        if latents != LATENT_CHANNELS or features != FEATURES or layers != 3:
            raise ValueError("malformed header")
        at, end = 64, len(data) - 4
        self.channels = []
        for _ in range(channel_count):
            role, comps, first, enc = data[at:at + 4]
            if first + comps > self.outputs:
                raise ValueError("channel outside outputs")
            self.channels.append({"role": role, "components": comps, "firstOutput": first, "encoding": enc})
            at += 4
        self.name = data[at:at + name_length].decode("utf-8")
        at = _pad4(at + name_length)
        self.layers = []
        for ni, no in ((FEATURES, self.hidden), (self.hidden, self.hidden), (self.hidden, self.outputs)):
            w = struct.unpack_from(f"<{ni * no}e", data, at)          # binary16 -> Python float, exact
            at = _pad4(at + 2 * ni * no)
            b = struct.unpack_from(f"<{no}f", data, at)
            at += 4 * no
            self.layers.append((ni, no, w, b))
        self.grids = []
        for mip in range(self.mips):
            pair = []
            for div in (self.a_div, self.b_div):
                cells = struct.unpack_from("<I", data, at)[0]
                if cells != max(1, (self.size >> mip) // div):
                    raise ValueError("unexpected grid size")
                scale = struct.unpack_from("<8f", data, at + 4)
                offset = struct.unpack_from("<8f", data, at + 36)
                at += 68
                count = cells * cells * LATENT_CHANNELS
                pair.append((cells, scale, offset, data[at:at + count]))
                at = _pad4(at + count)
            self.grids.append(pair)
        if at != end:
            raise ValueError("trailing bytes")

    def decode_uv(self, mip, u, v):
        feats = [0.0] * FEATURES
        fx = fy = 0.0
        for kind in range(2):
            n, scale, offset, codes = self.grids[mip][kind]
            gx, gy = u * n - 0.5, v * n - 0.5
            x0, y0 = math.floor(gx), math.floor(gy)
            tx, ty = gx - x0, gy - y0
            if kind == 0:
                fx, fy = tx, ty
            xa, xb, ya, yb = x0 % n, (x0 + 1) % n, y0 % n, (y0 + 1) % n   # Python % is already non-negative
            cells = (ya * n + xa, ya * n + xb, yb * n + xa, yb * n + xb)
            w = ((1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty)
            for c in range(LATENT_CHANNELS):
                feats[kind * 8 + c] = sum(w[j] * (codes[cells[j] * 8 + c] / 255.0 * scale[c] + offset[c]) for j in range(4))
        tau = 2.0 * math.pi
        feats[16] = mip / 16.0
        feats[17:21] = [math.sin(tau * fx), math.cos(tau * fx), math.sin(2 * tau * fx), math.cos(2 * tau * fx)]
        feats[21:25] = [math.sin(tau * fy), math.cos(tau * fy), math.sin(2 * tau * fy), math.cos(2 * tau * fy)]
        x = feats
        for index, (ni, no, w, b) in enumerate(self.layers):
            y = list(b)
            for k in range(ni):
                xk, row = x[k], k * no
                for o in range(no):
                    y[o] += xk * w[row + o]
            if index < 2:
                y = [t / (1.0 + math.exp(-t)) for t in y]
            x = y
        return x

    def decode_texel(self, mip, x, y):
        e = self.size >> mip
        return self.decode_uv(mip, (x + 0.5) / e, (y + 0.5) / e)

    def sample(self, u, v, lod):
        lod = min(max(lod, 0.0), self.mips - 1.0)
        m0 = int(math.floor(lod))
        m1 = min(m0 + 1, self.mips - 1)
        t = lod - m0
        out = self.decode_uv(m0, u, v)
        if t > 0 and m1 != m0:
            other = self.decode_uv(m1, u, v)
            out = [a + (b - a) * t for a, b in zip(out, other)]
        return out


def check(vectors_path, ntex_path):
    vec = json.load(open(vectors_path))
    model = NTEX(open(ntex_path, "rb").read())
    assert model.channels == vec["channels"], "channel table differs"
    worst = 0.0
    for t in vec["texels"]:
        got = model.decode_texel(t["mip"], t["x"], t["y"])
        worst = max(worst, max(abs(a - b) for a, b in zip(got, t["out"])))
    worst_s = 0.0
    for s in vec["samples"]:
        got = model.sample(s["u"], s["v"], s["lod"])
        worst_s = max(worst_s, max(abs(a - b) for a, b in zip(got, s["out"])))
    last = model.mips - 1
    e = model.size >> last
    acc = [0.0] * model.outputs
    for y in range(e):
        for x in range(e):
            acc = [a + b for a, b in zip(acc, model.decode_texel(last, x, y))]
    worst_b = max(abs(a / (e * e) - b) for a, b in zip(acc, vec["box1x1"]))
    print(f"box1x1: max |error| {worst_b:.3g}")
    worst = max(worst, worst_b)
    print(f"{len(vec['texels'])} texels: max |error| {worst:.3g}; "
          f"{len(vec['samples'])} samples: max |error| {worst_s:.3g}")
    return max(worst, worst_s)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "check":
        sys.exit(0 if check(sys.argv[2], sys.argv[3]) < 1e-4 else 1)
    print(__doc__)
    sys.exit(2)
