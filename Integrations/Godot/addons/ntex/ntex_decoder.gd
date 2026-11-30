@tool
extends RefCounted
## Parser and CPU decoder for .ntex neural textures (format 1.x), Apache License 2.0.
## A GDScript port of ntex_decoder.h from Neural Texture Studio; NTEX_FORMAT.md is the normative
## description. GDScript computes in 64-bit floats, so results differ from the float32 reference
## decoders by float rounding only.

const LATENT_CHANNELS := 8
const FEATURES := 25

var size := 0
var mips := 0              ## trained levels: size >> m, down to 16 x 16
var a_divisor := 0
var b_divisor := 0
var hidden := 0
var outputs := 0
var material_name := ""
## One Dictionary per channel: role, components, first_output, encoding (see NTEX_FORMAT.md).
var channels: Array[Dictionary] = []
var error := ""

var _weights: Array[PackedFloat32Array] = []   # per layer, [inputs][outputs] row-major
var _biases: Array[PackedFloat32Array] = []
var _grid_cells: Array = []                     # [mip] -> [cells_a, cells_b]
var _grid_latents: Array = []                   # [mip] -> [PackedFloat32Array, PackedFloat32Array], dequantized
var _rows: Array = []
var _mutex := Mutex.new()


static func _pad4(n: int) -> int:
	return (n + 3) & ~3


static func crc32(data: PackedByteArray, count: int) -> int:
	var table := PackedInt64Array()
	table.resize(256)
	for i in 256:
		var c := i
		for k in 8:
			c = (0xEDB88320 ^ (c >> 1)) if (c & 1) != 0 else (c >> 1)
		table[i] = c
	var crc := 0xFFFFFFFF
	for i in count:
		crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8)
	return crc ^ 0xFFFFFFFF


func _fail(message: String) -> bool:
	error = message
	return false


## Parses and validates (including the CRC-32) a whole .ntex file. On failure returns false and
## sets `error`.
@warning_ignore("integer_division")
func parse(b: PackedByteArray) -> bool:
	if b.size() < 68 or b.slice(0, 4).get_string_from_ascii() != "NTEX":
		return _fail("not a .ntex file")
	if b.decode_u16(4) != 1:
		return _fail("unsupported major version %d" % b.decode_u16(4))
	if crc32(b, b.size() - 4) != b.decode_u32(b.size() - 4):
		return _fail("CRC-32 mismatch (damaged file)")
	size = b.decode_u32(8)
	mips = b.decode_u32(12)
	var latents := b.decode_u32(16)
	a_divisor = b.decode_u32(20)
	b_divisor = b.decode_u32(24)
	var features := b.decode_u32(28)
	hidden = b.decode_u32(32)
	outputs = b.decode_u32(36)
	var layers := b.decode_u32(40)
	var channel_count := b.decode_u32(44)
	var name_length := b.decode_u32(48)
	if latents != LATENT_CHANNELS or features != FEATURES or layers != 3:
		return _fail("malformed header")
	if size < 16 or size > 8192 or (size & (size - 1)) != 0 or mips == 0 or mips > 16:
		return _fail("bad size or mip count")
	if hidden == 0 or hidden > 256 or outputs == 0 or outputs > 64 or channel_count > 16 or a_divisor == 0 or b_divisor == 0:
		return _fail("malformed header")

	var at := 64
	var end := b.size() - 4
	if at + 4 * channel_count > end:
		return _fail("truncated channel table")
	channels.clear()
	for c in channel_count:
		var channel := {"role": b[at], "components": b[at + 1], "first_output": b[at + 2], "encoding": b[at + 3]}
		if channel.first_output + channel.components > outputs:
			return _fail("channel outside the network outputs")
		channels.append(channel)
		at += 4
	if at + name_length > end:
		return _fail("truncated name")
	material_name = b.slice(at, at + name_length).get_string_from_utf8()
	at = _pad4(at + name_length)

	_weights.clear()
	_biases.clear()
	var shapes := [[FEATURES, hidden], [hidden, hidden], [hidden, outputs]]
	for l in 3:
		var ni: int = shapes[l][0]
		var no: int = shapes[l][1]
		if at + _pad4(ni * no * 2) + 4 * no > end:
			return _fail("truncated network")
		var w := PackedFloat32Array()
		w.resize(ni * no)
		for i in ni * no:
			w[i] = b.decode_half(at + 2 * i)
		at = _pad4(at + ni * no * 2)
		var bias := PackedFloat32Array()
		bias.resize(no)
		for i in no:
			bias[i] = b.decode_float(at + 4 * i)
		at += 4 * no
		_weights.append(w)
		_biases.append(bias)

	_grid_cells.clear()
	_grid_latents.clear()
	for mip in mips:
		var cells_pair := []
		var latent_pair := []
		for kind in 2:
			if at + 68 > end:
				return _fail("truncated latent grid")
			var cells := b.decode_u32(at)
			var divisor := a_divisor if kind == 0 else b_divisor
			if cells != maxi(1, (size >> mip) / divisor):
				return _fail("unexpected latent grid size")
			var scale := PackedFloat32Array()
			var offset := PackedFloat32Array()
			for c in LATENT_CHANNELS:
				scale.append(b.decode_float(at + 4 + 4 * c))
				offset.append(b.decode_float(at + 36 + 4 * c))
			at += 68
			var count := cells * cells * LATENT_CHANNELS
			if at + count > end:
				return _fail("truncated latent codes")
			# Dequantize once: latent = code / 255 * scale[c] + offset[c].
			var latent := PackedFloat32Array()
			latent.resize(count)
			for i in count:
				var lc := i % LATENT_CHANNELS
				latent[i] = b[at + i] * (1.0 / 255.0) * scale[lc] + offset[lc]
			at = _pad4(at + count)
			cells_pair.append(cells)
			latent_pair.append(latent)
		_grid_cells.append(cells_pair)
		_grid_latents.append(latent_pair)
	if at != end:
		return _fail("unexpected bytes after the latent grids")
	return true


## Decodes row `y` (0 = top) of trained mip `mip`: extent * outputs floats, texel-major.
func decode_row(mip: int, y: int) -> PackedFloat32Array:
	var extent := size >> mip
	var row := PackedFloat32Array()
	row.resize(extent * outputs)
	var feats := PackedFloat32Array()
	feats.resize(FEATURES)
	var a := PackedFloat32Array()
	a.resize(hidden)
	var h := PackedFloat32Array()
	h.resize(hidden)
	var w0: PackedFloat32Array = _weights[0]
	var w1: PackedFloat32Array = _weights[1]
	var w2: PackedFloat32Array = _weights[2]
	var b0: PackedFloat32Array = _biases[0]
	var b1: PackedFloat32Array = _biases[1]
	var b2: PackedFloat32Array = _biases[2]
	var cells: Array = _grid_cells[mip]
	var lats: Array = _grid_latents[mip]
	var v := (y + 0.5) / extent
	feats[16] = mip / 16.0

	for x in extent:
		var u := (x + 0.5) / extent
		var fx := 0.0
		var fy := 0.0
		for kind in 2:
			var n: int = cells[kind]
			var lat: PackedFloat32Array = lats[kind]
			var gx := u * n - 0.5
			var gy := v * n - 0.5
			var x0 := floorf(gx)
			var y0 := floorf(gy)
			var tx := gx - x0
			var ty := gy - y0
			if kind == 0:
				fx = tx
				fy = ty
			var ix := int(x0)
			var iy := int(y0)
			var xa := posmod(ix, n)
			var xb := posmod(ix + 1, n)
			var ya := posmod(iy, n)
			var yb := posmod(iy + 1, n)
			var c0 := (ya * n + xa) * LATENT_CHANNELS
			var c1 := (ya * n + xb) * LATENT_CHANNELS
			var c2 := (yb * n + xa) * LATENT_CHANNELS
			var c3 := (yb * n + xb) * LATENT_CHANNELS
			var k0 := (1.0 - tx) * (1.0 - ty)
			var k1 := tx * (1.0 - ty)
			var k2 := (1.0 - tx) * ty
			var k3 := tx * ty
			for c in LATENT_CHANNELS:
				feats[kind * LATENT_CHANNELS + c] = k0 * lat[c0 + c] + k1 * lat[c1 + c] + k2 * lat[c2 + c] + k3 * lat[c3 + c]
		feats[17] = sin(TAU * fx)
		feats[18] = cos(TAU * fx)
		feats[19] = sin(2.0 * TAU * fx)
		feats[20] = cos(2.0 * TAU * fx)
		feats[21] = sin(TAU * fy)
		feats[22] = cos(TAU * fy)
		feats[23] = sin(2.0 * TAU * fy)
		feats[24] = cos(2.0 * TAU * fy)

		# Layer 0: features -> a (SiLU).
		for o in hidden:
			a[o] = b0[o]
		for k in FEATURES:
			var xk: float = feats[k]
			var r := k * hidden
			for o in hidden:
				a[o] += xk * w0[r + o]
		for o in hidden:
			a[o] = a[o] / (1.0 + exp(-a[o]))
		# Layer 1: a -> h (SiLU).
		for o in hidden:
			h[o] = b1[o]
		for k in hidden:
			var xk: float = a[k]
			var r := k * hidden
			for o in hidden:
				h[o] += xk * w1[r + o]
		for o in hidden:
			h[o] = h[o] / (1.0 + exp(-h[o]))
		# Layer 2: h -> outputs (no activation).
		var base := x * outputs
		for o in outputs:
			row[base + o] = b2[o]
		for k in hidden:
			var xk: float = h[k]
			var r := k * outputs
			for o in outputs:
				row[base + o] += xk * w2[r + o]
	return row


func _row_task(y: int, mip: int) -> void:
	var row := decode_row(mip, y)
	_mutex.lock()
	_rows[y] = row
	_mutex.unlock()


## Decodes a whole trained mip, rows spread over WorkerThreadPool. Returns extent * extent * outputs
## floats, rows top-down.
func decode_mip(mip: int) -> PackedFloat32Array:
	var extent := size >> mip
	_rows = []
	_rows.resize(extent)
	var task := WorkerThreadPool.add_group_task(_row_task.bind(mip), extent, -1, true, "NTEX decode")
	WorkerThreadPool.wait_for_group_task_completion(task)
	var level := PackedFloat32Array()
	for y in extent:
		level.append_array(_rows[y])
	_rows = []
	return level


## The full import mip chain, down to 1 x 1, in the stored domain: the trained levels decoded, then
## 2 x 2 box means of the last trained level (the trainer's own reduction; unit vectors are not
## renormalized here).
@warning_ignore("integer_division")
func decode_chain() -> Array[PackedFloat32Array]:
	var chain: Array[PackedFloat32Array] = []
	for mip in mips:
		chain.append(decode_mip(mip))
	var levels := 1
	while (size >> (levels - 1)) > 1:
		levels += 1
	for level in range(mips, levels):
		var src: PackedFloat32Array = chain[level - 1]
		var se := size >> (level - 1)
		var n := se / 2
		var dst := PackedFloat32Array()
		dst.resize(n * n * outputs)
		for yy in n:
			for xx in n:
				var p := (2 * yy * se + 2 * xx) * outputs
				var q := p + outputs
				var r := p + se * outputs
				var s := r + outputs
				var d := (yy * n + xx) * outputs
				for k in outputs:
					dst[d + k] = 0.25 * (src[p + k] + src[q + k] + src[r + k] + src[s + k])
		chain.append(dst)
	return chain


## Packs the file bytes into an RGBA8 image for ntex.gdshaderinc: texel i holds bytes 4i .. 4i + 3,
## row-major, width 1024 (doubled while the height would exceed 16384), zero padded.
@warning_ignore("integer_division")
static func pack_data_image(bytes: PackedByteArray) -> Image:
	var words := (bytes.size() + 3) / 4
	var width := 1024
	while (words + width - 1) / width > 16384:
		width *= 2
	var height := (words + width - 1) / width
	var data := bytes.duplicate()
	var pad := PackedByteArray()
	pad.resize(width * height * 4 - bytes.size())
	pad.fill(0)
	data.append_array(pad)
	return Image.create_from_data(width, height, false, Image.FORMAT_RGBA8, data)
