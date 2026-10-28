#!/usr/bin/env python3
"""check_ports.py: runs a CPU build of a decoder port against vectors.json.

    python3 check_ports.py vectors.json <file.ntex> <executable>

The executable reads queries on stdin ("T mip x y" / "S u v lod") and prints one line of outputs
per query (port_harness.cpp, unreal_helper_check.cpp). Prints the largest absolute difference.
"""
import json
import subprocess
import sys

vec = json.load(open(sys.argv[1]))
queries = [f"T {t['mip']} {t['x']} {t['y']}" for t in vec["texels"]]
queries += [f"S {s['u']!r} {s['v']!r} {s['lod']!r}" for s in vec["samples"]]
expected = [t["out"] for t in vec["texels"]] + [s["out"] for s in vec["samples"]]
run = subprocess.run([sys.argv[3], sys.argv[2]], input="\n".join(queries) + "\n",
                     capture_output=True, text=True, check=True)
lines = run.stdout.strip().splitlines()
assert len(lines) == len(expected), f"expected {len(expected)} lines, got {len(lines)}"
worst = 0.0
for line, want in zip(lines, expected):
    got = [float(t) for t in line.split()]
    assert len(got) == len(want)
    worst = max(worst, max(abs(a - b) for a, b in zip(got, want)))
print(f"{len(expected)} decodes: max |error| {worst:.3g}")
for line in run.stderr.splitlines():
    if "1x1:" in line:   # the importer's 1 x 1 level, from unreal_helper_check
        got = [float(t) for t in line.split("1x1:")[1].split()]
        box = max(abs(a - b) for a, b in zip(got, vec["box1x1"]))
        print(f"1 x 1 import level vs box1x1: max |error| {box:.3g}")
        worst = max(worst, box)
    elif line.strip():
        print(line)
sys.exit(0 if worst < 1e-4 else 1)
