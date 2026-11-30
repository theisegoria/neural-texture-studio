#!/bin/zsh
# Builds a release of Neural Texture Studio: the app and the neural-texture CLI, signed with a
# Developer ID and the hardened runtime, in a DMG with the reference decoder, the engine integration
# kits and the demo material,
# plus a SHA-256 file.
#   Scripts/release.sh "Developer ID Application: Your Name (TEAMID)" [--notary-profile NAME]
# With --notary-profile (a `xcrun notarytool store-credentials` profile) the DMG is notarized
# and stapled; without it the build is signed only and opens with right-click > Open.
set -euo pipefail
cd "${0:A:h}/.."
IDENTITY="${1:?usage: Scripts/release.sh \"Developer ID Application: NAME (TEAMID)\" [--notary-profile NAME]}"
PROFILE=""; [[ "${2:-}" == "--notary-profile" ]] && PROFILE="${3:?profile name}"
TEAM=$(print -r -- "$IDENTITY" | sed -nE 's/.*\(([A-Z0-9]{10})\)$/\1/p')
VERSION=$(sed -nE 's/^ *MARKETING_VERSION: *([0-9.]+).*/\1/p' project.yml | head -1)
OUT=build/release; STAGE="$OUT/stage"; NAME="NeuralTextureStudio-$VERSION-macOS"
rm -rf "$OUT"; mkdir -p "$STAGE"

xcodegen generate --quiet
xcodebuild -project "Neural Texture Studio.xcodeproj" -scheme "Neural Texture Studio" -configuration Release \
  -derivedDataPath build/ReleaseDerivedData -destination 'generic/platform=macOS' \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY="$IDENTITY" DEVELOPMENT_TEAM="$TEAM" OTHER_CODE_SIGN_FLAGS=--timestamp build > "$OUT/build.log" 2>&1 \
  || { tail -40 "$OUT/build.log"; exit 1; }
PRODUCTS=build/ReleaseDerivedData/Build/Products/Release
ditto "$PRODUCTS/Neural Texture Studio.app" "$STAGE/Neural Texture Studio.app"
# Xcode signs the kit's resource bundle after it is copied into the app, which breaks the app's seal:
# sign the nested bundle, then re-seal the app (keeping its hardened runtime and entitlements).
APPSTAGE="$STAGE/Neural Texture Studio.app"
codesign --force --timestamp --sign "$IDENTITY" "$APPSTAGE/Contents/Resources/NeuralTextureStudio_NeuralTextureKit.bundle"
codesign --force --timestamp --options runtime --preserve-metadata=entitlements,requirements --sign "$IDENTITY" "$APPSTAGE"
mkdir -p "$STAGE/Command Line Tool" "$STAGE/Reference Decoder" "$STAGE/Samples"
ditto "$PRODUCTS/neural-texture" "$STAGE/Command Line Tool/neural-texture"
# The CLI links NeuralTextureKit statically; its resource bundle (the decoder sources) ships beside it.
[[ -d "$PRODUCTS/NeuralTextureStudio_NeuralTextureKit.bundle" ]] && \
  ditto "$PRODUCTS/NeuralTextureStudio_NeuralTextureKit.bundle" "$STAGE/Command Line Tool/NeuralTextureStudio_NeuralTextureKit.bundle"
cp Sources/NeuralTextureKit/Resources/Decoder/* "$STAGE/Reference Decoder/"
ditto Integrations "$STAGE/Engine Integrations"
ditto Sources/NeuralTextureStudio/Resources/WornPanels "$STAGE/Samples/WornPanels"
cp LICENSE "$STAGE/LICENSE.txt"
cp NOTICE "$STAGE/NOTICE.txt"
ln -s /Applications "$STAGE/Applications"

for target in "$STAGE/Neural Texture Studio.app" "$STAGE/Command Line Tool/neural-texture"; do
  codesign --verify --strict --verbose=2 "$target"
  details=$(codesign -dv --verbose=4 "$target" 2>&1)
  [[ "$details" == *"(runtime)"* ]] || { echo "no hardened runtime: $target" >&2; exit 1; }
  [[ "$details" == *"Authority=Developer ID Application"* ]] || { echo "not Developer ID signed: $target" >&2; exit 1; }
done
[[ $(lipo -archs "$STAGE/Neural Texture Studio.app/Contents/MacOS/Neural Texture Studio") == arm64 ]]

hdiutil create -volname "Neural Texture Studio $VERSION" -srcfolder "$STAGE" -format UDZO -ov "$OUT/$NAME.dmg" > /dev/null
codesign --timestamp --sign "$IDENTITY" "$OUT/$NAME.dmg"
if [[ -n "$PROFILE" ]]; then
  xcrun notarytool submit "$OUT/$NAME.dmg" --keychain-profile "$PROFILE" --wait
  xcrun stapler staple "$OUT/$NAME.dmg"
fi
(cd "$OUT" && shasum -a 256 "$NAME.dmg" > "$NAME.dmg.sha256")
rm -rf "$STAGE"
echo "built $OUT/$NAME.dmg ($([[ -n "$PROFILE" ]] && echo notarized || echo "signed, not notarized"))"
