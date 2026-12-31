//!use helio_prelude
// Material evaluation in WGSL (helio-mats `MATERIAL_SURFACE_SNIPPET`,
// `//!use material_surface`): what a drawer of any kind calls to shade a
// point of its surface with a material. Use it with `//!use material_row`,
// `//!use specular_aa` and `//!use frame_surface` (the
// frame's `SurfaceData` and its `SURFACE_FLAG_*`,
// `helio_frame_api::gbuffer::SURFACE_SNIPPET`).
//
// The drawer hands the material a `MaterialInput` (`material_row`'s: the
// point as a material sees it: where it is, its frame, its texture
// coordinate, the view and the frame),
// and gets the frame's `SurfaceData` back, which it writes to the G-buffer
// (`gbuffer_output`), packs into a ray's hit (`scene_surface_pack`) or
// lights (forward). Templates (`radiant_eval_surface`, a material class's
// shading) and material graphs read only `MaterialInput`'s fields and the
// frame clock (`radiant_graph_time`, which a drawer whose `Globals` carries
// `time` supplies) and what is behind the surface (`material_depth_behind`,
// which a drawer with the scene's depth supplies), so a material shades the
// same on a mesh, a terrain or a portal's view.
//
// The drawer declares the material table's bindings under these names:
//   `materials`, an array of GpuMaterial (`helio_mats::MATERIALS`);
//   `material_textures`, an array of MaterialTextureData
//   (`MaterialTextureBindings::material_textures`);
//   the texture table, by the directive `//!declare scene_texture_table(group, first_binding)`
//   (`MaterialBindingConfig::lower_scene_texture_table` generates `scene_sampler` and
//   `scene_textures` for the device's binding mode).
//
// Every texture read goes through the table's one read API (the `scene_texture_table` snippet,
// `scene_texture_sample*`), which also notes the mip it is read at (the
// `texture_demand` snippet, whose `texture_demand` binding the drawer declares).
//
// Textures are read with implicit derivatives (`textureSample`), as a
// fragment stage reads them. A compute stage (a visibility buffer's shade, a
// ray hit's surface) has none: it lowers its composed program with
// `helio_mats::shader::explicit_gradients`, which reads every texture with
// the gradients it sets (`//!use material_gradients`: the footprint of its
// pixel or its ray cone, `material_duv_dx` / `_dy`, and the geometric
// normal's turn across it, `material_dn_dx` / `_dy`).

// A material texture's slot in the table and its UV transform.
struct MaterialTextureSlot {
    texture_index: u32,
    uv_channel:    u32,
    _pad0:         u32,
    _pad1:         u32,
    offset_scale:  vec4<f32>,
    rotation:      vec4<f32>,
}

// A material's texture slots and parameters (`helio_mats::MaterialTextureData`):
// seven 48-byte slots and 16-byte parameters, 88 words.
struct MaterialTextureData {
    base_color:         MaterialTextureSlot,
    normal:             MaterialTextureSlot,
    roughness_metallic: MaterialTextureSlot,
    emissive:           MaterialTextureSlot,
    occlusion:          MaterialTextureSlot,
    specular_color:     MaterialTextureSlot,
    specular_weight:    MaterialTextureSlot,
    params:             vec3<f32>,  // x=normal_scale, y=occlusion_strength, z=alpha_cutoff
    graph_textures:     u32,        // a graph material's texture list (`material_graph_texture`)
}

// Material `id`'s row, or the stand-in where the table holds none (a
// material not loaded yet, or no material table: the materials absent).
fn material_at(id: u32) -> GpuMaterial {
    if id < arrayLength(&materials) {
        return materials[id];
    }
    return material_stand_in();
}

// A texture slot's UV: UV set 0 (`MaterialInput` carries one) through the
// slot's transform (`material_uv_transform`).
fn select_uv(slot: MaterialTextureSlot, base_uv: vec2<f32>) -> vec2<f32> {
    return material_uv_transform(slot.offset_scale, slot.rotation, base_uv);
}

// A material graph's own texture reads (a compiled graph names a texture of its
// material's list, `material_graph_texture`, and reads it here): the table's one read, which
// notes like `sample_texture`'s, so a user's graph keeps its textures resident like any
// other material's.
fn material_graph_sample(index: u32, uv: vec2<f32>) -> vec4<f32> {
    return scene_texture_sample(index, uv);
}
fn material_graph_sample_level(index: u32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    return scene_texture_sample_level(index, uv, level);
}
fn material_graph_sample_grad(index: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return scene_texture_sample_grad(index, uv, dx, dy);
}

// A material texture slot's read, or `fallback` where it names no texture (`MATERIAL_NO_TEXTURE`)
// or its texels are not here yet (`scene_texture_here`); the read still asks for them
fn sample_texture(slot: MaterialTextureSlot, base_uv: vec2<f32>, fallback: vec4<f32>) -> vec4<f32> {
    if slot.texture_index == MATERIAL_NO_TEXTURE {
        return fallback;
    }
    let uv = select_uv(slot, base_uv);
    let texel = scene_texture_sample(slot.texture_index, uv);
    return select(fallback, texel, scene_texture_here(slot.texture_index));
}

// Whether a slot names a texture whose texels are on their way or were evicted.
fn material_texture_pending(slot: MaterialTextureSlot) -> bool {
    return slot.texture_index != MATERIAL_NO_TEXTURE && !scene_texture_here(slot.texture_index);
}

// The packed roughness and metalness texture: one in every channel where there
// is none (the row's factors stand alone), rough and not metal while its texels
// are not here. A material with such a map has a metalness factor of 1, so
// white there is bare metal: no diffuse light, and none sent back by a ray
// that lands on it.
fn sample_roughness_metallic(slot: MaterialTextureSlot, base_uv: vec2<f32>) -> vec4<f32> {
    let pending = material_texture_pending(slot);
    return sample_texture(slot, base_uv, vec4<f32>(1.0, 1.0, select(1.0, 0.0, pending), 1.0));
}

// A row's `tex_*` slot with identity UVs.
fn material_slot(index: u32) -> MaterialTextureSlot {
    return MaterialTextureSlot(index,0u,0u,0u,vec4<f32>(0.0,0.0,1.0,1.0),vec4<f32>(0.0,1.0,0.0,0.0));
}

// Material `id`'s texture slots: its `MaterialTextureData` row
// (`helio_mats::MATERIAL_TEXTURE_DATA`) when the row says it has one
// (`MATERIAL_FLAG_TEXTURE_DATA`), else its row's `tex_*` slots with identity
// UVs (`helio_mats::MaterialTextureData::derived`).
fn material_texture_data(material: GpuMaterial, id: u32) -> MaterialTextureData {
    if (material.flags & MATERIAL_FLAG_TEXTURE_DATA) != 0u && id < arrayLength(&material_textures) { return material_textures[id]; }
    return MaterialTextureData(material_slot(material.tex_base_color),material_slot(material.tex_normal),
        material_slot(material.tex_roughness),material_slot(material.tex_emissive),material_slot(material.tex_occlusion),
        material_slot(MATERIAL_NO_TEXTURE),material_slot(MATERIAL_NO_TEXTURE),vec3<f32>(1.0,1.0,select(0.0,0.5,(material.flags & MATERIAL_FLAG_ALPHA_TEST) != 0u)),0u);
}

// ── Normal frame, graph state and surface detail ─────────────────────────────

// The mesh's tangent frame at a point as columns (tangent, bitangent, normal):
// `tangent` made perpendicular to `n`, and a frame built from `n` alone where
// the mesh has none (a zero or parallel tangent), so a missing tangent gives
// a flat normal rather than a NaN. The bitangent is `cross(n, t) * sign`
// (glTF's frame).
fn material_normal_frame(n: vec3<f32>, tangent: vec3<f32>, sign: f32) -> mat3x3<f32> {
    var t = tangent - dot(tangent, n) * n;
    if dot(t, t) < 1e-10 {
        t = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
        t = t - dot(t, n) * n;
    }
    t = normalize(t);
    return mat3x3<f32>(t, cross(n, t) * sign, n);
}

// A tangent-space normal map texel (OpenGL convention: green up the image)
// as a world normal on the mesh's frame, its slopes scaled by `scale`. The
// one decode: a material's normal map (`default_pbr_surface`) and a graph's
// `normal_map` node (`material_graph_normal_map`) take the frame from the
// mesh, so they agree in every stage, with or without screen derivatives.
fn material_tangent_space_normal(texel: vec4<f32>, n_geom: vec3<f32>, tangent: vec3<f32>, sign: f32, scale: f32) -> vec3<f32> {
    let frame = material_normal_frame(n_geom, tangent, sign);
    let ts = vec3<f32>((texel.xy * 2.0 - 1.0) * scale, texel.z * 2.0 - 1.0);
    return normalize(frame * ts);
}

// What a material graph's body hands its nodes before the graph runs
// (`helio_mats_component::graph`): the mesh's tangent and bitangent sign (the
// graph function sees them only through these), the mean length of the
// normal maps it read (1: no spread; the specular anti-aliasing's input), and
// the instance's key (0: none) a drawer that knows its instance sets before
// it evaluates the material.
var<private> material_graph_tangent: vec3<f32> = vec3<f32>(1.0, 0.0, 0.0);
var<private> material_graph_sign: f32 = 1.0;
var<private> material_graph_normal_spread: f32 = 1.0;
// Glass's share of the light it lets through, by texel: what a glass graph's
// transmission texture says (`specular_transmission_texture`, its red), 1
// for any other surface. The transparent drawer scales `material_glass`'s
// weight by it after the surface is evaluated.
var<private> material_graph_transmission: f32 = 1.0;
var<private> material_instance_key: u32 = 0u;
// The mesh's vertex colour at the point (linear, with alpha), which a drawer
// whose meshes have one sets before it evaluates the material; white anywhere
// else. A graph's `vertex_color` node reads it, and so does a material with
// `MATERIAL_FLAG_VERTEX_COLOR`.
var<private> material_vertex_color: vec4<f32> = vec4<f32>(1.0);

// What the vertex colour multiplies `material`'s base colour by. Its alpha
// counts only where the surface is blended: an opaque one has no use for it,
// and a cut-out is cut by its texture alone, as every pass that cuts it out
// without its vertices (shadows, rays) does.
fn material_vertex_tint(material: GpuMaterial) -> vec4<f32> {
    if (material.flags & MATERIAL_FLAG_VERTEX_COLOR) == 0u {
        return vec4<f32>(1.0);
    }
    let blended = (material.flags & MATERIAL_FLAG_ALPHA_BLEND) != 0u;
    return vec4<f32>(material_vertex_color.rgb, select(1.0, material_vertex_color.a, blended));
}

// A graph `normal_map` node's decode (PSGC's `pn_normal_map` is replaced by
// this one when the graph is adapted: that one built its frame from screen
// derivatives, which a stage without them (virtual geometry's shade, the
// impostor bake, a ray's hit) turns into zero, leaving the geometric normal).
// `uv` and `p` are unused: the frame is the mesh's. The texel's alpha is the
// map's mean normal length (`helio_mats::texture_mips`), noted for the
// roughness widening; one that is not a length (under 0.05) is ignored.
fn material_graph_normal_map(texel: vec4<f32>, uv: vec2<f32>, n: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    if texel.a > 0.05 {
        material_graph_normal_spread = min(material_graph_normal_spread, texel.a);
    }
    return material_tangent_space_normal(texel, normalize(n), material_graph_tangent, material_graph_sign, 1.0);
}

// A detail normal map's texel (sampled at a tiled UV: `texture_transform`)
// added to the normal `n` (a mapped or geometric normal), in `n`'s own frame:
// the slopes add, "UDN" blending (Barre-Brisebois and Hill 2012), scaled by
// `strength`. The detail's mean length widens the roughness too.
fn material_detail_normal(n: vec3<f32>, detail: vec4<f32>, strength: f32) -> vec3<f32> {
    let frame = material_normal_frame(normalize(n), material_graph_tangent, material_graph_sign);
    let d = detail.xy * 2.0 - 1.0;
    if detail.a > 0.05 {
        material_graph_normal_spread = material_graph_normal_spread * mix(1.0, detail.a, clamp(strength, 0.0, 1.0));
    }
    return normalize(frame[2] + (frame[0] * d.x + frame[1] * d.y) * strength);
}

fn material_hash_unit(v: u32) -> f32 {
    return f32(helio_pcg(v) >> 8u) * (1.0 / 16777216.0);
}

// Value noise in [0, 1] on the integer lattice (hashed corners, smooth blend).
fn material_lattice(x: i32, y: i32) -> f32 {
    return material_hash_unit((bitcast<u32>(x) * 1973u) ^ (bitcast<u32>(y) * 9277u) ^ 26699u);
}
fn material_value_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = material_lattice(i.x, i.y);
    let b = material_lattice(i.x + 1, i.y);
    let c = material_lattice(i.x, i.y + 1);
    let d = material_lattice(i.x + 1, i.y + 1);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// `roughness` varied by two octaves of value noise at `uv * scale`: a
// fraction `amount` of itself either way, so a stone or a bark plate is not
// one roughness across its whole face.
fn material_micro_roughness(roughness: f32, uv: vec2<f32>, amount: f32, scale: f32) -> f32 {
    let p = uv * scale;
    let noise = material_value_noise(p) * 0.65 + material_value_noise(p * 2.7 + vec2<f32>(17.3, 5.1)) * 0.35;
    return clamp(roughness * (1.0 + amount * (noise * 2.0 - 1.0)), 0.045, 1.0);
}

// `color` varied per instance: its value by up to `amount` and its hue turned
// by up to `amount` radians about the grey axis, from a hash of the
// instance's key. Identity where the drawer set no key.
fn material_instance_color(color: vec4<f32>, amount: f32) -> vec4<f32> {
    if material_instance_key == 0u || amount <= 0.0 {
        return color;
    }
    let gain = 1.0 + amount * (material_hash_unit(material_instance_key) * 2.0 - 1.0);
    let angle = amount * (material_hash_unit(material_instance_key ^ 0x9e3779b9u) * 2.0 - 1.0);
    let k = vec3<f32>(0.57735027);
    let c = cos(angle);
    let rotated = color.rgb * c + cross(k, color.rgb) * sin(angle) + k * dot(k, color.rgb) * (1.0 - c);
    return vec4<f32>(max(rotated, vec3<f32>(0.0)) * gain, color.a);
}

// `roughness` varied per instance by up to a fraction `amount` of itself.
fn material_instance_roughness(roughness: f32, amount: f32) -> f32 {
    if material_instance_key == 0u || amount <= 0.0 {
        return roughness;
    }
    let h = material_hash_unit(material_instance_key ^ 0x85ebca6bu);
    return clamp(roughness * (1.0 + amount * (h * 2.0 - 1.0)), 0.045, 1.0);
}

// A waxy leaf or blade's gloss at grazing views: `roughness` lowered by up to
// the fraction `amount` as the view turns edge-on to the normal, so the sun's
// highlight on the leaf strengthens toward the silhouette (a cuticle's
// specular lobe narrows; the Fresnel term itself is the lighting's).
fn material_grazing_gloss(roughness: f32, n: vec3<f32>, v: vec3<f32>, amount: f32) -> f32 {
    let edge = 1.0 - clamp(abs(dot(normalize(n), normalize(v))), 0.0, 1.0);
    return clamp(roughness * (1.0 - amount * edge * edge * edge * edge), 0.045, 1.0);
}

fn resolve_specular_f0(
    material: GpuMaterial,
    material_tex: MaterialTextureData,
    albedo: vec3<f32>,
    metallic: f32,
    uv: vec2<f32>,
) -> vec3<f32> {
    if material.workflow == MATERIAL_WORKFLOW_SPECULAR {
        let specular_color = sample_texture(material_tex.specular_color, uv, vec4<f32>(1.0)).rgb;
        let specular_weight = sample_texture(material_tex.specular_weight, uv, vec4<f32>(1.0)).a;
        let ior = max(material.roughness_metallic.z, 1.0);
        let dielectric_f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
        return material.roughness_metallic.w * specular_weight * specular_color * dielectric_f0;
    }

    // Metallic workflow: F0 = mix(0.04, albedo, metallic)
    return clamp(
        mix(vec3<f32>(0.04), albedo, metallic),
        vec3<f32>(0.0),
        vec3<f32>(0.999),
    );
}

// ── Default PBR material evaluation ──────────────────────────────────────────

// The surface a diffuse consumer needs and nothing else (the ray streams'
// `SurfaceDetail::Diffuse`): base colour, roughness, metalness and emission at
// the point, the geometric (vertex) normal; no normal, occlusion or specular
// textures, no specular anti-aliasing. Metalness is read because what is not
// metal is what scatters: a glTF material with a packed roughness and
// metalness map leaves both factors at 1, so its constants alone say rough
// metal. A pipeline constant: a program compiled once is two pipelines, and
// the compiler drops what the diffuse one does not read. Drawers leave it
// false (the whole material).
override MATERIAL_SURFACE_DIFFUSE: bool = false;

fn default_pbr_surface(material: GpuMaterial, material_tex: MaterialTextureData, input: MaterialInput) -> SurfaceData {
    let uv = input.tex_coords;
    let base_sample = sample_texture(material_tex.base_color, uv, vec4<f32>(1.0));
    let albedo = material.base_color * base_sample * material_vertex_tint(material);
    let alpha = albedo.a;

    let N_geom = normalize(input.world_normal);

    if MATERIAL_SURFACE_DIFFUSE {
        let emissive_sample = sample_texture(material_tex.emissive, uv, vec4<f32>(1.0));
        let orm_sample = sample_roughness_metallic(material_tex.roughness_metallic, uv);
        let metallic = select(0.0, clamp(material.roughness_metallic.y * orm_sample.b, 0.0, 1.0), material.workflow == MATERIAL_WORKFLOW_METALLIC);
        return SurfaceData(albedo, N_geom, 1.0, clamp(material.roughness_metallic.x * orm_sample.g, 0.045, 1.0), metallic,
                           clamp(mix(vec3<f32>(0.04), albedo.rgb, metallic), vec3<f32>(0.0), vec3<f32>(0.999)),
                           material.emissive.rgb * material.emissive.w * emissive_sample.rgb, alpha,
                           0u, vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
    }

    var N: vec3<f32>;
    // The normal map's mean normal length (1: no spread, or no map).
    var normal_spread = 1.0;
    if (material.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u && material_tex.normal.texture_index != MATERIAL_NO_TEXTURE {
        let normal_sample = sample_texture(material_tex.normal, uv, vec4<f32>(0.5, 0.5, 1.0, 1.0));
        normal_spread = normal_sample.a;
        N = material_tangent_space_normal(normal_sample, N_geom, input.world_tangent, input.bitangent_sign, material_tex.params.x);
    } else {
        N = N_geom;
    }

    let orm_sample = sample_roughness_metallic(material_tex.roughness_metallic, uv);
    let occlusion_sample = sample_texture(material_tex.occlusion, uv, vec4<f32>(1.0));
    let emissive_sample = sample_texture(material_tex.emissive, uv, vec4<f32>(1.0));

    var ao: f32 = 1.0 + (occlusion_sample.r - 1.0) * material_tex.params.y;
    var roughness: f32 = clamp(specular_aa_roughness(material.roughness_metallic.x * orm_sample.g, normal_spread, material_tex.params.x, N_geom), 0.045, 1.0);
    var metallic: f32 = clamp(material.roughness_metallic.y * orm_sample.b, 0.0, 1.0);
    var specular_f0: vec3<f32> = resolve_specular_f0(material, material_tex, albedo.rgb, metallic, uv);
    var emissive: vec3<f32> = material.emissive.rgb * material.emissive.w * emissive_sample.rgb;

    return SurfaceData(albedo, N, ao, roughness, metallic, specular_f0, emissive, alpha,
                       0u, vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
}

// Whether material `id`'s surface is cut out at `uv` (a cut-out material,
// or one whose metadata gives an alpha cutoff, whose alpha there is under
// the cutoff): what a depth or shadow drawer discards. Fragment stages only
// (implicit-derivative sampling).
fn material_cut_out(id: u32, uv: vec2<f32>) -> bool {
    let material = material_at(id);
    let tex = material_texture_data(material, id);
    if (material.flags & MATERIAL_FLAG_ALPHA_TEST) != 0u || tex.params.z > 0.0 {
        let alpha = material.base_color.a * sample_texture(tex.base_color, uv, vec4<f32>(1.0)).a;
        return alpha < tex.params.z;
    }
    return false;
}
