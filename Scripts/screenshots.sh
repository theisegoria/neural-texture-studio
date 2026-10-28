#!/bin/zsh
# Runs the UI screenshot tour (the Screenshot Tour scheme, in Release) and copies the PNGs to docs/images (dark
# appearance by default). The screenshots come out of the test result bundle's attachments.
#   [NTS_BATCH_DIR=folder-of-material-folders] Scripts/screenshots.sh [dark|light]
set -euo pipefail
cd "${0:A:h}/.."
APPEARANCE="${1:-dark}"
DIR=$(mktemp -d)
xcodegen generate --quiet
RESULT=build/screenshots.xcresult; rm -rf "$RESULT"
TEST_RUNNER_NTS_APPEARANCE="$APPEARANCE" TEST_RUNNER_NTS_BATCH_DIR="${NTS_BATCH_DIR:-}" xcodebuild -project "Neural Texture Studio.xcodeproj" -scheme "Screenshot Tour" \
  -derivedDataPath build/DerivedData -resultBundlePath "$RESULT" ENABLE_HARDENED_RUNTIME=NO test > build/screenshots.log 2>&1 \
  || { tail -30 build/screenshots.log; exit 1; }
xcrun xcresulttool export attachments --path "$RESULT" --output-path "$DIR" > /dev/null
mkdir -p docs/images
python3 - "$DIR" "$APPEARANCE" <<'PY'
import json, shutil, subprocess, sys
folder, appearance = sys.argv[1], sys.argv[2]
for test in json.load(open(f"{folder}/manifest.json")):
    for a in test["attachments"]:
        name = a["suggestedHumanReadableName"].split(f"-{appearance}_")[0] + ".png"
        shutil.copy(f"{folder}/{a['exportedFileName']}", f"docs/images/{name}")
        subprocess.run(["sips", "-Z", "1800", f"docs/images/{name}"], capture_output=True)
PY
ls docs/images
