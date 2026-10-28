@tool
class_name NTEXTextures
extends Resource
## What the .ntex importer produces: one ordinary texture per channel, an optional
## StandardMaterial3D using them, and optionally the packed file bytes for ntex.gdshaderinc.

const ROLE_NAMES := ["albedo", "normal", "roughness", "ambient_occlusion", "height", "metallic", "emissive", "bent_normal", "cavity"]

@export var material_name := ""
@export var size := 0
@export var trained_mips := 0
## One Dictionary per channel: role, components, first_output, encoding (see NTEX_FORMAT.md).
@export var channels: Array[Dictionary] = []
## Role name (see ROLE_NAMES) -> Texture2D.
@export var textures: Dictionary = {}
@export var material: StandardMaterial3D
## RGBA8 texture holding the file bytes, for ntex.gdshaderinc. Null unless enabled on import.
@export var data_texture: Texture2D


func get_texture(role_name: String) -> Texture2D:
	return textures.get(role_name) as Texture2D
