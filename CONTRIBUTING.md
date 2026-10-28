# Contributing

Notes for working on the code.

- **Build**: open `Neural Texture Studio.xcodeproj` in Xcode 27 on Apple silicon with macOS 27, or run
  `Scripts/make-app.sh`. After adding files, run `xcodegen generate`; the checked-in project is generated from
  `project.yml`.
- **Test**: `swift test -c release -Xswiftc -enable-testing` runs the library tests (role detection, image I/O, error
  bounds, determinism, the container, and the C and Metal reference decoders against the Swift decoder). Release
  mode keeps the training tests fast. Set `NTEX_SKIP_GPU=1` to skip the GPU tests. The Xcode scheme's tests add a UI
  screenshot tour (`Scripts/screenshots.sh`).
- **Format changes**: the decoding arithmetic is shared by `NeuralTextureModel.swift`, `ntex_decoder.h`,
  `ntex_decode.metal` and `NTEX_FORMAT.md`. Change all four together, and bump the major version for any change to
  the layout or the arithmetic.
- **Style**: Swift 6 language mode, no third-party dependencies, and comments that say why rather than what. Match
  the surrounding code.
