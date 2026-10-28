@tool
extends EditorImportPlugin
## Imports .ntex neural textures: decodes every texel on the CPU (WorkerThreadPool) into one
## ImageTexture per channel with the full mip chain, saved in an NTEXTextures resource.

const NTEXDecoder := preload("ntex_decoder.gd")
const NTEXTexturesScript := preload("ntex_textures.gd")

enum Encoding { LINEAR = 0, SRGB = 1, UNIT_VECTOR = 2 }
const ROLE_HEIGHT := 4


func _get_importer_name() -> String:
	return "ntex.neural_texture"


func _get_visible_name() -> String:
	return "NTEX Neural Texture"


func _get_recognized_extensions() -> PackedStringArray:
	return PackedStringArray(["ntex"])


func _get_save_extension() -> String:
	return "res"


func _get_resource_type() -> String:
	return "Resource"


func _get_preset_count() -> int:
	return 1


func _get_preset_name(_preset_index: int) -> String:
	return "Default"


func _get_priority() -> float:
	return 1.0


func _get_import_order() -> int:
	return 0


func _can_import_threaded() -> bool:
	return false   # the decoder spreads its own work over WorkerThreadPool


func _get_import_options(_path: String, _preset_index: int) -> Array[Dictionary]:
	return [
		{"name": "compress", "default_value": false},
		{"name": "make_material", "default_value": true},
		{"name": "runtime_data_texture", "default_value": false},
	]


func _get_option_visibility(_path: String, _option_name: StringName, _options: Dictionary) -> bool:
	return true


func _import(source_file: String, save_path: String, options: Dictionary, _platform_variants: Array[String], _gen_files: Array[String]) -> Error:
	var bytes := FileAccess.get_file_as_bytes(source_file)
	if bytes.is_empty():
		push_error("NTEX: cannot read %s" % source_file)
		return ERR_FILE_CANT_READ
	var decoder := NTEXDecoder.new()
	if not decoder.parse(bytes):
		push_error("NTEX: %s: %s" % [source_file, decoder.error])
		return ERR_FILE_CORRUPT

	var chain: Array[PackedFloat32Array] = decoder.decode_chain()

	var result := NTEXTexturesScript.new()
	result.material_name = decoder.material_name
	result.size = decoder.size
	result.trained_mips = decoder.mips
	result.channels = decoder.channels.duplicate(true)
	var textures := {}
	for channel in decoder.channels:
		var image := _build_image(decoder, chain, channel)
		if options.get("compress", false):
			_compress(image, channel)
		var role: int = channel.role
		var role_name: String = NTEXTexturesScript.ROLE_NAMES[role] if role < NTEXTexturesScript.ROLE_NAMES.size() else "role_%d" % role
		var texture := ImageTexture.create_from_image(image)
		texture.resource_name = "%s_%s" % [source_file.get_file().get_basename(), role_name]
		textures[role_name] = texture
	result.textures = textures

	if options.get("make_material", true):
		result.material = _make_material(textures)
	if options.get("runtime_data_texture", false):
		result.data_texture = ImageTexture.create_from_image(NTEXDecoder.pack_data_image(bytes))

	return ResourceSaver.save(result, "%s.%s" % [save_path, _get_save_extension()])


func _build_image(decoder: NTEXDecoder, chain: Array[PackedFloat32Array], channel: Dictionary) -> Image:
	var size: int = decoder.size
	var outputs: int = decoder.outputs
	var first: int = channel.first_output
	var components: int = channel.components
	var encoding: int = channel.encoding
	var vector := encoding == Encoding.UNIT_VECTOR
	var data := PackedByteArray()
	var format: Image.Format
	if components >= 3:
		format = Image.FORMAT_RGB8      # sRGB colour stays sRGB-encoded; Godot decides sRGB per sampler hint
	elif channel.role == ROLE_HEIGHT:
		format = Image.FORMAT_RF        # 32-bit float for height
	else:
		format = Image.FORMAT_L8

	for level in chain.size():
		var src: PackedFloat32Array = chain[level]
		var extent := size >> level
		var count := extent * extent
		var base := data.size()
		if format == Image.FORMAT_RGB8:
			data.resize(base + count * 3)
			for i in count:
				var s := i * outputs + first
				var r: float = src[s]
				var g: float = src[s + 1]
				var b: float = src[s + 2]
				if vector:
					# Expand (n + 1) / 2, normalize, re-encode. OpenGL +Y tangent space, as Godot expects.
					var n := Vector3(2.0 * r - 1.0, 2.0 * g - 1.0, 2.0 * b - 1.0)
					n = n.normalized() if n.length() > 1e-6 else Vector3(0, 0, 1)
					r = n.x * 0.5 + 0.5
					g = n.y * 0.5 + 0.5
					b = n.z * 0.5 + 0.5
				data[base + 3 * i] = roundi(clampf(r, 0.0, 1.0) * 255.0)
				data[base + 3 * i + 1] = roundi(clampf(g, 0.0, 1.0) * 255.0)
				data[base + 3 * i + 2] = roundi(clampf(b, 0.0, 1.0) * 255.0)
		elif format == Image.FORMAT_RF:
			data.resize(base + count * 4)
			for i in count:
				data.encode_float(base + 4 * i, clampf(src[i * outputs + first], 0.0, 1.0))
		else:
			data.resize(base + count)
			for i in count:
				data[base + i] = roundi(clampf(src[i * outputs + first], 0.0, 1.0) * 255.0)
	return Image.create_from_data(size, size, true, format, data)


func _compress(image: Image, channel: Dictionary) -> void:
	var source := Image.COMPRESS_SOURCE_GENERIC
	if channel.encoding == Encoding.SRGB:
		source = Image.COMPRESS_SOURCE_SRGB
	if image.get_format() == Image.FORMAT_RF:
		return   # keep height uncompressed
	var error := image.compress(Image.COMPRESS_BPTC, source)
	if error != OK:
		push_warning("NTEX: texture compression failed (%s); keeping it uncompressed" % error_string(error))


func _make_material(textures: Dictionary) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	if textures.has("albedo"):
		material.albedo_texture = textures["albedo"]
	if textures.has("normal"):
		material.normal_enabled = true
		material.normal_texture = textures["normal"]
	if textures.has("roughness"):
		material.roughness = 1.0
		material.roughness_texture = textures["roughness"]
		material.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	if textures.has("metallic"):
		material.metallic = 1.0
		material.metallic_texture = textures["metallic"]
		material.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	if textures.has("ambient_occlusion"):
		material.ao_enabled = true
		material.ao_texture = textures["ambient_occlusion"]
		material.ao_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	if textures.has("emissive"):
		material.emission_enabled = true
		material.emission = Color.WHITE
		material.emission_texture = textures["emissive"]
	return material
