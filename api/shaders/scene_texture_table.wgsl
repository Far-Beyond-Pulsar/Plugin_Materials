// The scene texture table's one read API (helio-mats `SCENE_TEXTURE_TABLE_SNIPPET`).
// Every reader of the table, whatever its kind, reads
// a texture through these functions and no other text names `scene_textures`: the
// materials' `sample_texture` and a graph's reads (`material_graph_sample*`), the
// meshes' drawers, the virtual geometry's alpha masks, voxels, sprites, decals,
// cables and the UI. What a texture handle becomes (today the slot it names, so the
// read is an index of the table) is decided here, once.
//
// A reader includes this and the `texture_demand` snippet (the sampling functions note
// what they read there; a shading pass lowers the note to nothing,
// `helio_mats::without_texture_demand`), and declares the table with the directive
//   `//!declare scene_texture_table(group, first_binding)`
// which `MaterialBindingConfig::lower_scene_texture_table` replaces with
// `scene_sampler`, `scene_textures` (a binding array, or one binding per texture on
// a device without them) and `SCENE_TEXTURE_CAPACITY`: the declarations are
// generated, never written by a kind.
//
// Two layers:
//   `scene_texture_sample`, `_sample_level`, `_sample_grad`: read and note the mip
//   read. `scene_texture_extent` and `scene_texture_valid` answer about a handle.
//   `scene_texture_read`, `_read_level`, `_read_grad`: the same read, noting
//   nothing, for a stage that shares a module with a recording stage and must not
//   touch the demand buffer (the voxel terrain's shading entries beside its
//   `scene_demand`). Nothing else reads without noting.
//
// A device without binding arrays gets the table as one binding per texture; the
// four functions below that name `scene_textures` (`scene_texture_read*`,
// `scene_texture_extent`) are then rewritten into a `switch` on the handle by the one
// generator (`lower_scene_texture_table`), which is why they are the only text that
// touches the table and why their bodies are exactly one statement.

// Whether `handle` names a slot of the table (`NONE` and anything past it do not).
fn scene_texture_valid(handle: u32) -> bool {
    return handle < SCENE_TEXTURE_CAPACITY;
}

// Width and height of the texture `handle` names (its bound view's first level; no
// level count: GLES has no `textureQueryLevels`, and the host clamps the level to the
// chain anyway).
fn scene_texture_extent(handle: u32) -> vec2<u32> {
    return textureDimensions(scene_textures[handle]);
}

// ── Reads that note nothing ─────────────────────────────────────────────────

// Implicit derivatives: a fragment stage.
fn scene_texture_read(handle: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSample(scene_textures[handle], scene_sampler, uv);
}

// An explicit level.
fn scene_texture_read_level(handle: u32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    return textureSampleLevel(scene_textures[handle], scene_sampler, uv, level);
}

// Explicit gradients: any stage.
fn scene_texture_read_grad(handle: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(scene_textures[handle], scene_sampler, uv, dx, dy);
}

// ── Reads that note the mip they read (`texture_demand.wgsl`) ───────────────

// Implicit derivatives: a fragment stage. The footprint noted is the one the
// texture unit is given (`dpdx(uv)`, `dpdy(uv)`).
fn scene_texture_sample(handle: u32, uv: vec2<f32>) -> vec4<f32> {
    texture_demand_note(handle, uv, dpdx(uv), dpdy(uv));
    return scene_texture_read(handle, uv);
}

// An explicit level (`textureSampleLevel`).
fn scene_texture_sample_level(handle: u32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    texture_demand_note_level(handle, level);
    return scene_texture_read_level(handle, uv, level);
}

// Explicit gradients (`textureSampleGrad`).
fn scene_texture_sample_grad(handle: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    texture_demand_note(handle, uv, dx, dy);
    return scene_texture_read_grad(handle, uv, dx, dy);
}
