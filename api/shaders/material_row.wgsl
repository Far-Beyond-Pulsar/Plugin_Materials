// The material row in WGSL (helio-mats `MATERIAL_ROW_SNIPPET`,
// `//!use material_row`): one `GpuMaterial` per material in the `materials`
// table (`helio_mats::MATERIALS`), indexed by the material id a kind's own
// rows carry, with its flags and classes, and `MaterialInput`, the point of
// a surface a drawer hands a material's template. Every kind that reads a
// material reads it through this.

// `helio_mats::GpuMaterial` / `MaterialRow` (96 bytes).
struct GpuMaterial {
    // Linear RGBA.
    base_color:         vec4<f32>,
    // Linear RGB and a strength (w).
    emissive:           vec4<f32>,
    // x roughness, y metallic (specular strength in the specular workflow),
    // z index of refraction, w specular tint.
    roughness_metallic: vec4<f32>,
    // Material texture table slots (`MATERIAL_NO_TEXTURE`: none).
    tex_base_color:     u32,
    tex_normal:         u32,
    tex_roughness:      u32,
    tex_emissive:       u32,
    tex_occlusion:      u32,
    // `MATERIAL_WORKFLOW_*`.
    workflow:           u32,
    // `MATERIAL_FLAG_*`.
    flags:              u32,
    // `MATERIAL_CLASS_*`: the Radiant template the surface is shaded with.
    material_class:     u32,
    // What the class's template reads (subsurface colour and radius, ...).
    class_params:       vec4<f32>,
}

// The point of a surface a material shades, as the drawer sees it.
struct MaterialInput {
    clip_position:  vec4<f32>,
    world_position: vec3<f32>,
    // The geometric normal (unit), the tangent along +u and the
    // bitangent's sign: the normal map's frame.
    world_normal:   vec3<f32>,
    world_tangent:  vec3<f32>,
    bitangent_sign: f32,
    tex_coords:     vec2<f32>,
    // The mesh's second UV set (unorm16 over 0..1, as the vertex stores it):
    // what a graph's `frag_uv1` node reads. (0, 0) where the drawer has no
    // second set for the point.
    tex_coords1:    vec2<f32>,
    // Where the view is (world space, as `world_position`): what a
    // view-dependent material (glass, water, opal) looks from.
    view_position:  vec3<f32>,
    // The frame's number, for a material animated by frames.
    frame:          u32,
}

// `MATERIAL_FLAG_GLOW_ONLY` (`helio_mats::FLAG_GLOW_ONLY`): the surface glows
// without lighting the scene.
const MATERIAL_FLAG_GLOW_ONLY: u32 = 1u << 14u;

// Whether a material's emission lights other surfaces: what a diffuse
// consumer's hit (a probe, a radiance cache, a diffuse bounce) counts.
fn material_emission_lights(flags: u32) -> bool {
    return (flags & MATERIAL_FLAG_GLOW_ONLY) == 0u;
}

// The row as words, for a reader that binds the table as `array<u32>`.
const MATERIAL_WORDS: u32 = 24u;
const MATERIAL_FLAGS_WORD: u32 = 18u;
const MATERIAL_CLASS_WORD: u32 = 19u;

// No texture in a `tex_*` slot (`helio_mats::GpuMaterial::NO_TEXTURE`).
const MATERIAL_NO_TEXTURE: u32 = 0xffffffffu;

// `helio_mats::MaterialWorkflow`.
const MATERIAL_WORKFLOW_METALLIC: u32 = 0u;
const MATERIAL_WORKFLOW_SPECULAR: u32 = 1u;

// `helio_mats::FLAG_*`.
const MATERIAL_FLAG_DOUBLE_SIDED: u32 = 1u;
const MATERIAL_FLAG_ALPHA_BLEND: u32 = 2u;
const MATERIAL_FLAG_ALPHA_TEST: u32 = 4u;
const MATERIAL_FLAG_HAS_NORMAL_MAP: u32 = 8u;
const MATERIAL_FLAG_HAS_CLEAR_COAT: u32 = 16u;
const MATERIAL_FLAG_HAS_SUBSURFACE: u32 = 32u;
const MATERIAL_FLAG_HAS_ANISOTROPY: u32 = 64u;
const MATERIAL_FLAG_HAS_CUSTOM_SHADER: u32 = 128u;
const MATERIAL_FLAG_TRANSPARENT_ONLY: u32 = 256u;
const MATERIAL_FLAG_FORWARD_SHADING: u32 = 512u;
// The row's texture slots are its `MaterialTextureData` row (`material_surface`).
const MATERIAL_FLAG_TEXTURE_DATA: u32 = 1024u;
// `helio_mats::FLAG_TRANSMISSIVE`: `class_params.x` is the share of the light a
// thin surface lets through, whatever its class.
const MATERIAL_FLAG_TRANSMISSIVE: u32 = 4096u;
// `helio_mats::FLAG_SPECULAR_TRANSMISSION`: glass (`material_glass`).
const MATERIAL_FLAG_SPECULAR_TRANSMISSION: u32 = 8192u;

// `helio_mats::FLAG_VERTEX_COLOR`: the base colour is multiplied by the
// mesh's vertex colour (`material_vertex_color`).
const MATERIAL_FLAG_VERTEX_COLOR: u32 = 1u << 15u;

// `helio_mats::MATERIAL_CLASS_*`.
const MATERIAL_CLASS_DEFAULT: u32 = 0u;
const MATERIAL_CLASS_CLEAR_COAT: u32 = 1u;
const MATERIAL_CLASS_SUBSURFACE: u32 = 2u;
const MATERIAL_CLASS_ANISOTROPIC: u32 = 3u;
const MATERIAL_CLASS_SKIN: u32 = 4u;
const MATERIAL_CLASS_FOLIAGE: u32 = 5u;
const MATERIAL_CLASS_CUSTOM: u32 = 0xffffu;

// The alpha a cut-out material's texels are cut below, when its texture
// metadata gives none.
const MATERIAL_DEFAULT_ALPHA_CUTOFF: f32 = 0.5;

// The material standing in where no material table is bound (the materials
// plugin absent): default grey PBR, rough and dielectric, no textures.
fn material_stand_in() -> GpuMaterial {
    return GpuMaterial(
        vec4<f32>(0.5, 0.5, 0.5, 1.0),
        vec4<f32>(0.0),
        vec4<f32>(0.5, 0.0, 1.5, 0.5),
        MATERIAL_NO_TEXTURE, MATERIAL_NO_TEXTURE, MATERIAL_NO_TEXTURE,
        MATERIAL_NO_TEXTURE, MATERIAL_NO_TEXTURE,
        MATERIAL_WORKFLOW_METALLIC, 0u, MATERIAL_CLASS_DEFAULT, vec4<f32>(0.0),
    );
}

// The share of the light on one side of `material` that leaves the other
// (two-sided foliage: `MATERIAL_CLASS_FOLIAGE`, or any class with
// `MATERIAL_FLAG_TRANSMISSIVE`, a material graph's `transmission` pin: its
// `class_params.x`, a multiple of its colour up to `MATERIAL_TRANSMISSION_MAX`;
// 0: opaque): what a tracer of the light through a surface reads.
const MATERIAL_TRANSMISSION_MAX: f32 = 8.0;
fn material_transmission(material: GpuMaterial) -> f32 {
    let transmits = material.material_class == MATERIAL_CLASS_FOLIAGE || (material.flags & MATERIAL_FLAG_TRANSMISSIVE) != 0u;
    return select(0.0, clamp(material.class_params.x, 0.0, MATERIAL_TRANSMISSION_MAX), transmits);
}

// What a thin two-sided surface of `material` whose colour at a point is
// `albedo` lets through of the light behind it, by colour: its transmission
// share of its colour, which `surface_with_transmission` bounds by energy
// (`surface_transmission_bound`; the share may exceed one: a dark leaf
// passes several times its colour) (`surface_with_transmission`'s `through`, the frame's
// `SurfaceData::subsurface_color` with `SURFACE_FLAG_TWO_SIDED`). What
// leaves the back of a leaf lit from the front is the light it transmits,
// not its reflectance: a leaf that reflected its full colour from both
// sides would give off up to twice what reaches it. The raster's drawers
// and a tracer's hit both describe the leaf with this, so a G-buffer texel
// and a hit hold one transmission.
fn material_transmitted(material: GpuMaterial, albedo: vec3<f32>) -> vec3<f32> {
    return albedo * material_transmission(material);
}

// How much of that light keeps on toward where it was going instead of glowing
// evenly (`surface_with_directional_transmission`; `class_params.y`, which
// glass uses for itself): 0 unless the material says so.
fn material_transmission_directional(material: GpuMaterial) -> f32 {
    if material_transmission(material) <= 0.0 || (material.flags & MATERIAL_FLAG_SPECULAR_TRANSMISSION) != 0u { return 0.0; }
    return clamp(material.class_params.y, 0.0, 1.0);
}

// What a glass material transmits (`helio_mats::MaterialGlass`, the row's
// `FLAG_SPECULAR_TRANSMISSION`): the share of the light that passes by
// refraction (0: none, an opaque or plainly blended surface), its index of
// refraction, the thickness of the volume under it (metres; 0: a thin wall)
// and what that volume absorbs per metre, by colour. Two words of the row
// hold half floats, each word's high half biased by +1 (normal as a float).
struct MaterialGlass {
    weight:     f32,
    ior:        f32,
    thickness:  f32,
    absorption: vec3<f32>,
}

fn material_glass(material: GpuMaterial) -> MaterialGlass {
    if (material.flags & MATERIAL_FLAG_SPECULAR_TRANSMISSION) == 0u {
        return MaterialGlass(0.0, max(material.roughness_metallic.z, 1.0), 0.0, vec3<f32>(0.0));
    }
    let a = unpack2x16float(bitcast<u32>(material.class_params.z));
    let b = unpack2x16float(bitcast<u32>(material.class_params.w));
    return MaterialGlass(
        clamp(material.class_params.y, 0.0, 1.0),
        max(material.roughness_metallic.z, 1.0),
        max(a.x, 0.0),
        max(vec3<f32>(a.y, b.x, b.y) - vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(0.0)),
    );
}

// What a pane of glass `material` (colour `albedo`) lets through by colour at
// normal incidence when a reader cannot trace into it (a shadow map, a shadow
// ray): its weight tinted by its colour, the light its two faces reflect taken
// out. Not the volume's absorption: the length crossed is not known there (a
// hollow vase is thin, a solid ball thick). `MaterialGlass::shadow_transmittance`.
fn material_glass_transmittance(material: GpuMaterial, albedo: vec3<f32>) -> vec3<f32> {
    let glass = material_glass(material);
    let f0 = pow((glass.ior - 1.0) / (glass.ior + 1.0), 2.0);
    return glass.weight * (1.0 - f0) * (1.0 - f0) * clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
}

// The light a thin sheet of `material` lets through (tinted glass, by
// Beer-Lambert): its base colour is the transmittance of a reference sheet,
// its alpha the sheet's optical thickness (alpha 0.5 transmits the colour,
// 0 is clear). Matches the depth of colour of ray-traced thin-sheet
// transmission far better than the display blend mix(1, c, a), which reads
// as pastel.
fn material_sheet_transmittance(material: GpuMaterial) -> vec3<f32> {
    let c = clamp(material.base_color.rgb, vec3<f32>(0.02), vec3<f32>(1.0));
    let a = clamp(material.base_color.a, 0.0, 1.0);
    return pow(c, vec3<f32>(2.0 * a));
}

// A texture slot's UV transform (`helio_mats::TextureTransform`, glTF's
// `KHR_texture_transform`): the texture is sampled at
// offset + R(rotation) * (scale * uv), R(t)(u, v) = (cos t u + sin t v,
// -sin t u + cos t v), the UV origin at the image's top-left.
// `offset_scale` is offset.xy, scale.zw; `rotation` its sine (x) and cosine (y).
fn material_uv_transform_linear(offset_scale: vec4<f32>, rotation: vec4<f32>, d: vec2<f32>) -> vec2<f32> {
    let scaled = d * offset_scale.zw;
    let s = rotation.x;
    let c = rotation.y;
    return vec2<f32>(c * scaled.x + s * scaled.y, -s * scaled.x + c * scaled.y);
}

fn material_uv_transform(offset_scale: vec4<f32>, rotation: vec4<f32>, uv: vec2<f32>) -> vec2<f32> {
    return material_uv_transform_linear(offset_scale, rotation, uv) + offset_scale.xy;
}
