#!/usr/bin/env python3
"""godot_translate.py: mechanically turns ntex.gdshaderinc into C++ for the CPU check.

    python3 godot_translate.py ../Godot/addons/ntex/ntex.gdshaderinc > ntex_godot.inc
    python3 godot_translate.py --glsl ../Godot/addons/ntex/ntex.gdshaderinc > ntex.frag
    glslangValidator ntex.frag        # compile check of the same text as GLSL 4.50

Removes the uniform declaration and the colour helper, turns `out`/`inout` parameters into
references and marks float literals as float. Nothing else changes, so the decode code that runs
is the shader's own text."""
import re
import sys

glsl = sys.argv[1] == "--glsl"
src = open(sys.argv[-1]).read()
if glsl:
    src = re.sub(r"^uniform sampler2D (\w+) : .*?;$", r"layout(binding = 0) uniform sampler2D \1;", src, flags=re.M)
    print("#version 450\nlayout(location = 0) in vec2 uv;\nlayout(location = 0) out vec4 color;\n" + src + """
void main() {
    mat4 o0, o1;
    ntex_sample(uv, 1.5, o0, o1);
    color = vec4(ntex_srgb_to_linear(vec3(ntex_output(o0, o1, 0), ntex_output(o0, o1, 1), ntex_output(o0, o1, 2))), ntex_output(o0, o1, 16));
}""")
    sys.exit(0)
src = re.sub(r"^uniform .*?;$", "", src, flags=re.M)
src = src[: src.index("vec3 ntex_srgb_to_linear")]
src = re.sub(r"\b(?:out|inout) (mat4) (\w+)", r"\1 &\2", src)
src = re.sub(r"(?<![\w.])(\d+\.\d+)(?![\d.eEf])", r"\1f", src)
print(src)
