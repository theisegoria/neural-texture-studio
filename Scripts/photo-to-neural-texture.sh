#!/bin/sh
# Photo to neural texture in one command: Material Lab derives the PBR set, Neural Texture Studio compresses it, and the
# reference decoder is exported for your engine.
#
#   Scripts/photo-to-neural-texture.sh PHOTO OUT_DIR [--preset NAME] [--bc] [--size N]
#
#   PHOTO        a square-ish photo or generated colour map (PNG, JPEG, TIFF, HEIC)
#   OUT_DIR      gets NAME.pbrmaterial (Material Lab's bundle), NAME.ntex, and decoder/ (Metal shader and C header)
#   --preset     a Material Lab preset or relief prior (material-lab --list-presets); default: none (the core's default)
#   --bc         also write NAME.ntexbc (block-compressed latents, BC5)
#   --size N     4096 or 8192 to derive at that size (a smaller photo is enlarged by Material Lab's pinned upscaler);
#                default: the photo's own size
#
# Tools are found on PATH, or set MATERIAL_LAB=/path/to/material-lab and NEURAL_TEXTURE=/path/to/neural-texture.
# Material Lab: https://github.com/theisegoria/material-lab-mac (CLI: material-lab-cli releases).
# Neural Texture Studio: https://github.com/theisegoria/neural-texture-studio.
set -eu

usage() { sed -n '4,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 2 ] || usage
photo=$1; out=$2; shift 2
preset=""; bc=0; size=""
while [ $# -gt 0 ]; do
    case "$1" in
        --preset) preset=$2; shift 2 ;;
        --bc) bc=1; shift ;;
        --size) size=$2; shift 2 ;;
        *) usage ;;
    esac
done

material_lab=${MATERIAL_LAB:-$(command -v material-lab || true)}
neural_texture=${NEURAL_TEXTURE:-$(command -v neural-texture || true)}
[ -n "$material_lab" ] && [ -x "$material_lab" ] || { echo "error: material-lab not found (install it, or set MATERIAL_LAB)" >&2; exit 1; }
[ -n "$neural_texture" ] && [ -x "$neural_texture" ] || { echo "error: neural-texture not found (install it, or set NEURAL_TEXTURE)" >&2; exit 1; }
[ -f "$photo" ] || { echo "error: no such photo: $photo" >&2; exit 1; }

name=$(basename "$photo"); name=${name%.*}
mkdir -p "$out"
bundle="$out/$name.pbrmaterial"
[ -e "$bundle" ] && { echo "error: $bundle already exists" >&2; exit 1; }

echo "1/3 Material Lab: deriving $name${size:+ at ${size}px}"
set -- --input "$photo" --output "$bundle" --label "$name"
[ -n "$size" ] && set -- "$@" --resolution "$size"
[ -n "$preset" ] && set -- "$@" --preset "$preset"
"$material_lab" "$@"
"$material_lab" --validate "$bundle" >/dev/null

echo "2/3 Neural Texture Studio: training $name.ntex (roles from the bundle's manifest)"
"$neural_texture" scan "$bundle"
set -- train "$bundle" -o "$out/$name.ntex" --report "$out/$name.receipt.json"
[ "$bc" = 1 ] && set -- "$@" --bc-latents bc5
"$neural_texture" "$@"

echo "3/3 Reference decoder for your engine"
"$neural_texture" export-decoder "$out/decoder"
echo "Done: $out"
