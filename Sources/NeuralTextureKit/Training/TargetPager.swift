import Foundation

/// Where a training step reads its targets for one mip: texels are drawn inside the window
/// `[originX, originX + side) x [originY, originY + side)` of the mip, and texel (x, y) of the window
/// lives at `offset + ((y - originY) * side + (x - originX)) * outputs` in the flat target store.
/// An unpaged mip has the whole mip as its window, so drawing `below(side)` is drawing `below(extent)`.
struct TargetWindow: Equatable {
    var originX: Int, originY: Int, side: Int, offset: Int
}

/// Lays out the training targets (the material's box-filtered mip chain) for the trainer and pages
/// them by tile when the material is large.
///
/// Unpaged: one store holds every mip back to back, exactly the values of `MaterialTarget.mipChain()`,
/// built by streaming 2x2 reductions without materializing the chain.
///
/// Paged (`tile` set): mip 0 is split into `tilesPerSide`² tiles of `tile`² texels, and every mip whose
/// extent exceeds `tile` ("paged mips") is split the same way in UV, so tile (i, j) of mip m covers
/// `tile >> m` texels per side. A slot of the store holds the coarser mips whole ("resident", built once)
/// and one tile's region of every paged mip, refilled from the material's mip 0 when training moves to
/// the next tile. Each region is reduced locally with the same 2x2 arithmetic as `downsampled()`, so
/// every stored value is bit-identical to the unpaged chain. Training draws mip-0..paged texels inside
/// the current tile and coarser mips anywhere; the tile changes every `phaseSteps` steps, in a
/// seeded order that visits every tile once per round.
final class TargetPager {
    let size: Int, outputs: Int, mips: Int
    /// Mip-0 tile extent, nil when unpaged.
    let tile: Int?
    let tilesPerSide: Int
    /// Mips `0 ..< pagedMips` are paged.
    let pagedMips: Int
    /// Floats in one slot of the store.
    let slotFloats: Int
    /// Steps between tile changes. Measured on the 64² fixture with 16 tiles (GPU, 800 steps): a dwell of
    /// 16 steps reaches 29.4 dB, 4 steps 32.9 dB and 1 step 34.5 dB, against 36.3 dB unpaged. A refill of a
    /// 1024² tile costs about one training step, so 4 keeps most of the quality for about a fifth more time.
    let phaseSteps: Int
    private let residentOffsets: [Int]   // per mip, valid for m >= pagedMips
    private let regionOffsets: [Int]     // per mip, valid for m < pagedMips
    private let seed: UInt64

    var tileCount: Int { tilesPerSide * tilesPerSide }
    var isPaged: Bool { tile != nil }
    /// Leading floats of a slot that never change after `fillSlot` (every float when unpaged).
    var residentFloats: Int { isPaged ? regionOffsets[0] : slotFloats }

    /// Mip-0 tile extent for a material of `size`, or nil to keep every mip resident. `requested` is
    /// `TrainingSettings.tiling`: nil is automatic (1024 from 4096² up), 0 never pages.
    static func tileSize(size: Int, requested: Int?) -> Int? {
        let wanted: Int
        switch requested {
        case nil: guard size >= 4096 else { return nil }; wanted = 1024
        case 0?: return nil
        case let t?: wanted = t
        }
        guard wanted < size else { return nil }
        // A power of two, and at most 16 tiles per side so every region of the last mip is at least 1 texel.
        var t = 1 << (Int.bitWidth - 1 - max(wanted, 16).leadingZeroBitCount)
        t = max(t, size / 16, 16)
        return t < size ? t : nil
    }

    /// Floats of one slot for a material of `size` with `outputs` channels and the given tile.
    static func slotFloats(size: Int, outputs: Int, tile: Int?) -> Int {
        let mips = NeuralTextureModel.mipCount(forSize: size)
        var texels = 0
        for m in 0..<mips {
            let extent = size >> m
            if let tile, extent > tile { texels += (tile >> m) * (tile >> m) } else { texels += extent * extent }
        }
        return texels * outputs
    }

    init(size: Int, outputs: Int, tile: Int?, seed: UInt64, tileSteps: TrainingSettings.TileSteps = .four) {
        phaseSteps = tileSteps.rawValue
        self.size = size; self.outputs = outputs; self.tile = tile; self.seed = seed
        let mips = NeuralTextureModel.mipCount(forSize: size)
        self.mips = mips
        tilesPerSide = tile.map { size / $0 } ?? 1
        pagedMips = tile.map { t in (0..<mips).filter { size >> $0 > t }.count } ?? 0
        // Slot layout: resident mips first (fixed), then the paged regions (refilled per tile).
        var cursor = 0, resident = [Int](repeating: 0, count: mips), regions = [Int](repeating: 0, count: mips)
        for m in pagedMips..<mips { resident[m] = cursor; cursor += (size >> m) * (size >> m) * outputs }
        for m in 0..<pagedMips { regions[m] = cursor; let side = (tile ?? size) >> m; cursor += side * side * outputs }
        residentOffsets = resident; regionOffsets = regions; slotFloats = cursor
    }

    /// The windows for tile `tileIndex` (ignored when unpaged).
    func windows(tile tileIndex: Int) -> [TargetWindow] {
        let tx = tileIndex % tilesPerSide, ty = tileIndex / tilesPerSide
        return (0..<mips).map { m in
            if m < pagedMips {
                let side = tile! >> m
                return TargetWindow(originX: tx * side, originY: ty * side, side: side, offset: regionOffsets[m])
            }
            return TargetWindow(originX: 0, originY: 0, side: size >> m, offset: residentOffsets[m])
        }
    }

    /// The tile trained during `step`: tiles change every `phaseSteps` steps and every round visits
    /// each tile once, in an order drawn from the seed.
    func tile(forStep step: Int) -> Int {
        guard isPaged else { return 0 }
        let phase = step / phaseSteps, round = phase / tileCount
        var order = Array(0..<tileCount)
        var rng = SplitMix64(seed: seed ^ 0x7469_6C65_6F72_6465 &+ UInt64(round) &* 0x9E37_79B9_7F4A_7C15)
        for i in stride(from: order.count - 1, to: 0, by: -1) { order.swapAt(i, rng.below(i + 1)) }
        return order[phase % tileCount]
    }

    /// Fills a whole slot: the full chain when unpaged; otherwise the resident mips and tile `tileIndex`.
    func fillSlot(_ slot: UnsafeMutablePointer<Float>, material: [Float], tile tileIndex: Int) {
        if isPaged {
            fillResident(slot, material: material)
            fillTile(slot, material: material, tile: tileIndex)
            return
        }
        material.withUnsafeBufferPointer { slot.update(from: $0.baseAddress!, count: size * size * outputs) }
        for m in 1..<max(mips, 1) {
            Self.reduce(from: slot + residentOffsets[m - 1], side: size >> (m - 1), into: slot + residentOffsets[m], outputs: outputs)
        }
    }

    /// Copies tile `tileIndex`'s region of every paged mip into `slot`.
    func fillTile(_ slot: UnsafeMutablePointer<Float>, material: [Float], tile tileIndex: Int) {
        guard let tile else { return }
        let w = windows(tile: tileIndex), o = outputs
        material.withUnsafeBufferPointer { src in
            let dst = slot + w[0].offset
            for row in 0..<tile {
                (dst + row * tile * o).update(from: src.baseAddress! + ((w[0].originY + row) * size + w[0].originX) * o, count: tile * o)
            }
        }
        for m in 1..<pagedMips { Self.reduce(from: slot + w[m - 1].offset, side: tile >> (m - 1), into: slot + w[m].offset, outputs: o) }
    }

    /// Builds the resident mips by reducing every tile's region down the chain (bounded scratch: one
    /// tile's chain), so the full-resolution chain is never materialized.
    private func fillResident(_ slot: UnsafeMutablePointer<Float>, material: [Float]) {
        guard let tile else { return }
        let o = outputs
        var sides: [Int] = [], offsets: [Int] = [], cursor = 0
        for m in 0..<mips { let s = tile >> m; sides.append(s); offsets.append(cursor); cursor += s * s * o }
        let scratch = UnsafeMutablePointer<Float>.allocate(capacity: cursor)
        defer { scratch.deallocate() }
        for t in 0..<tileCount {
            let tx = t % tilesPerSide, ty = t / tilesPerSide
            material.withUnsafeBufferPointer { src in
                for row in 0..<tile {
                    (scratch + row * tile * o).update(from: src.baseAddress! + ((ty * tile + row) * size + tx * tile) * o, count: tile * o)
                }
            }
            for m in 1..<mips { Self.reduce(from: scratch + offsets[m - 1], side: sides[m - 1], into: scratch + offsets[m], outputs: o) }
            for m in pagedMips..<mips {
                let side = sides[m], extent = size >> m, dst = slot + residentOffsets[m]
                for row in 0..<side {
                    (dst + ((ty * side + row) * extent + tx * side) * o).update(from: scratch + offsets[m] + row * side * o, count: side * o)
                }
            }
        }
    }

    /// The 2x2 box reduction of `MaterialTarget.downsampled()`, with the same arithmetic and order.
    static func reduce(from src: UnsafeMutablePointer<Float>, side: Int, into dst: UnsafeMutablePointer<Float>, outputs o: Int) {
        let n = side / 2
        for y in 0..<n { for x in 0..<n {
            let a = (2 * y * side + 2 * x) * o, b = a + o, c = a + side * o, d = c + o
            for k in 0..<o { dst[(y * n + x) * o + k] = 0.25 * (src[a + k] + src[b + k] + src[c + k] + src[d + k]) }
        } }
    }
}
