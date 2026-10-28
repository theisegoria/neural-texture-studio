#!/bin/zsh
# Builds Neural Texture Studio.app (release, ad-hoc signed) into ./build/ from the SwiftPM products,
# without Xcode project generation. For signed releases use Scripts/release.sh.
set -euo pipefail
cd "${0:A:h}/.."
swift build -c release ${JOBS:+--jobs=$JOBS} --product NeuralTextureStudio
swift build -c release ${JOBS:+--jobs=$JOBS} --product neural-texture
BIN=$(swift build -c release --show-bin-path)
APP=build/"Neural Texture Studio.app"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/NeuralTextureStudio" "$APP/Contents/MacOS/Neural Texture Studio"
ditto "$BIN/NeuralTextureStudio_NeuralTextureKit.bundle" "$APP/Contents/Resources/NeuralTextureStudio_NeuralTextureKit.bundle"
cp "$BIN/neural-texture" build/neural-texture
ditto "$BIN/NeuralTextureStudio_NeuralTextureKit.bundle" build/NeuralTextureStudio_NeuralTextureKit.bundle
ditto Sources/NeuralTextureStudio/Resources "$APP/Contents/Resources"
# Liquid Glass app icon: Icon Composer document -> asset catalog (layered icon) + Finder .icns.
xcrun actool Resources/NeuralTextureStudio.icon --compile "$APP/Contents/Resources" --platform macosx \
  --minimum-deployment-target 27.0 --app-icon NeuralTextureStudio --target-device mac \
  --output-partial-info-plist build/icon-partial.plist >/dev/null
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Neural Texture Studio</string>
  <key>CFBundleDisplayName</key><string>Neural Texture Studio</string>
  <key>CFBundleIdentifier</key><string>io.github.theisegoria.neuraltexturestudio</string>
  <key>CFBundleIconName</key><string>NeuralTextureStudio</string>
  <key>CFBundleIconFile</key><string>NeuralTextureStudio</string>
  <key>CFBundleExecutable</key><string>Neural Texture Studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>27.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
</dict></plist>
PLIST
codesign --force --sign - "$APP" >/dev/null
echo "built $APP and build/neural-texture"
