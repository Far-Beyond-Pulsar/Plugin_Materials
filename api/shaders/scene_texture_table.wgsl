// The scene texture table's one read API (helio-mats `SCENE_TEXTURE_TABLE_SNIPPET`).
// Every reader of the table, whatever its kind, reads
// a texture through these functions and no other text names `scene_textures`: the
// materials' `sample_texture` and a graph's reads (`material_graph_sample*`), the
// meshes' drawers, the virtual geometry's alpha masks, voxels, sprites, decals,
// cables and the UI.
//
// What a row holds is a texture HANDLE (SceneDB `texture_entry`: a virtual id of 24
// bits and a generation of 8), never a position in the bound array. This file is the
// only place that turns one into texels, and does it in one extra fetch:
//
//   handle -> entry (`scene_texture_entries`, two words per id: physical slot,
//             generation, first level, sampler class, mode, payload)
//          -> physical slot -> the bound table at that slot.
//
// An id whose entry holds no texture (evicted, or its first upload is not whole), a
// handle whose generation is not the entry's (its id was released and maybe reused)
// and an id past the entry table all read physical slot 0, the white fallback: never
// another texture, never out of bounds. The entry is fetched without a branch, so a
// read stays in uniform control flow.
//
// A reader includes this and the `texture_demand` snippet (the sampling functions note
// what they read there; a shading pass lowers the note to nothing,
// `helio_mats::without_texture_demand`), and declares the table with the directive
//   `//!declare scene_texture_table(group, first_binding)`
// which `MaterialBindingConfig::lower_scene_texture_table` replaces with
// `scene_sampler`, `scene_textures` (a binding array, or one binding per texture on
// a device without them), `scene_texture_entries`, `SCENE_TEXTURE_CAPACITY` and the
// handle and entry constants (SceneDB's `texture_entry::wgsl_constants`, the one copy
// of the layout): the declarations are generated, never written by a kind.
//
// Three layers:
//   `scene_texture_sample`, `_sample_level`, `_sample_grad`: read and note the mip
//   read. `scene_texture_extent` and `scene_texture_valid` answer about a handle.
//   `scene_texture_read`, `_read_level`, `_read_grad`: the same read, noting
//   nothing, for a stage that shares a module with a recording stage and must not
//   touch the demand buffer (the voxel terrain's shading entries beside its
//   `scene_demand`). Nothing else reads without noting.
//   `scene_texture_slot_*`: the four statements that name `scene_textures`, taking
//   the PHYSICAL slot an entry gave.
//
// A device without binding arrays gets the table as one binding per texture; the
// four `scene_texture_slot_*` functions are then rewritten into a `switch` on the
// physical slot by the one generator (`lower_scene_texture_table`), which is why they
// are the only text that touches the table and why their bodies are exactly one
// statement.

// What a handle's entry says now.
struct SceneTextureEntry {
    // The slot of the bound table (0: the fallback).
    physical: u32,
    // The first level of the full chain the bound texture holds: a level counted from
    // the bound view's first level plus this is the level of the whole chain.
    first_level: u32,
    // The handle names the id's current texture identity (not released since, and
    // the id exists). A named id with physical 0 is a texture without video memory.
    named: bool,
    // How the bound texture's texels become the value a read returns (`TEXTURE_MODE_*`).
    // The entry's own field: only meaningful where `physical` is not 0 (the fallback and
    // a texture without video memory are read plain whatever it says).
    mode: u32,
    // The sampler class (`TEXTURE_ENTRY_SAMPLER_SHIFT`): 0 the project's own, 1 to 5 the
    // anisotropy 1, 2, 4, 8, 16 its group asks for. Read only by the `gradient` and `classes`
    // methods (`scene_texture_anisotropy_*.wgsl`); `global` reads every texture alike.
    sampler: u32,
    // A tiled texture's word 1 (`TEXTURE_MODE_TILED`: the page-table texture's physical slot in
    // bits 20..32, the base of its block in bits 0..20, in `TEXTURE_TILED_BASE_UNIT` words); 0 for
    // every other mode. A tiled entry's `physical` is the slot of the page pool.
    tiled_word: u32,
}

// The entry of `handle`.
fn scene_texture_entry(handle: u32) -> SceneTextureEntry {
    let id = handle & TEXTURE_HANDLE_ID_MASK;
    let count = arrayLength(&scene_texture_entries);
    let words = scene_texture_entries[min(id, count - 1u)];
    let physical = words.x & TEXTURE_ENTRY_PHYSICAL_MASK;
    let named = id < count
        && ((words.x >> TEXTURE_ENTRY_GENERATION_SHIFT) & 0xFFu) == (handle >> TEXTURE_HANDLE_GENERATION_SHIFT);
    let mode = (words.x >> TEXTURE_ENTRY_MODE_SHIFT) & 7u;
    // A tiled entry is bound only to a program that has the tiled path (a constant: the test folds
    // away where it does): one that has not reads it as no texture, white, never the page pool's texels.
    let bound = named && physical < SCENE_TEXTURE_CAPACITY && (SCENE_TILED_COMPILED || mode != TEXTURE_MODE_TILED);
    return SceneTextureEntry(
        select(0u, physical, bound),
        select(0u, words.y & TEXTURE_ENTRY_FIRST_LEVEL_MASK, bound),
        named,
        mode,
        select(0u, (words.x >> TEXTURE_ENTRY_SAMPLER_SHIFT) & 7u, bound),
        select(0u, words.y, bound && mode == TEXTURE_MODE_TILED),
    );
}

// What a normal map read from two channels has for the mean normal's length (the alpha
// of a BC7 normal map, which drives specular anti-aliasing): a BC5 group has no such
// channel, so its spread is one (no widening). The one place that says so.
const SCENE_NORMAL_RG_SPREAD: f32 = 1.0;

// A texel read from `entry`'s texture, as the entry says it is read. A normal stored in
// two channels (`TEXTURE_MODE_NORMAL_RG`, BC5) gets its third rebuilt, in the encoding
// every consumer of a normal map decodes (`* 2 - 1`): the same vec4 layout a BC7 normal
// map gives, with the spread constant in alpha. Every other mode is the texel itself.
// Applied to what the texture unit returned, so a read stays in uniform control flow.
fn scene_texture_decode(entry: SceneTextureEntry, texel: vec4<f32>) -> vec4<f32> {
    if entry.mode == TEXTURE_MODE_NORMAL_RG && entry.physical != 0u {
        let xy = texel.rg * 2.0 - 1.0;
        return vec4<f32>(texel.rg, sqrt(max(0.0, 1.0 - dot(xy, xy))) * 0.5 + 0.5, SCENE_NORMAL_RG_SPREAD);
    }
    return texel;
}

// Whether `handle` names an id of the table (`NONE` and anything past the entries do
// not). A released or evicted texture is valid and reads white.
fn scene_texture_valid(handle: u32) -> bool {
    return (handle & TEXTURE_HANDLE_ID_MASK) < arrayLength(&scene_texture_entries);
}

// Whether the texels of the texture `handle` names are here. One on its way or evicted
// reads white: no colour, but as a normal a lean of 55 degrees and as metalness bare
// metal, so a reader of those asks first.
fn scene_texture_here(handle: u32) -> bool {
    return scene_texture_valid(handle) && scene_texture_entry(handle).physical != 0u;
}

// ── The statements that name the table (physical slots) ─────────────────────

// Width and height of the texture bound at physical slot `slot` (its first resident
// level; no level count: GLES has no `textureQueryLevels`, and the host clamps the
// level to the chain anyway).
fn scene_texture_slot_extent(slot: u32) -> vec2<u32> {
    return textureDimensions(scene_textures[slot]);
}

// Scales every screen footprint a texture is read at (`UpscaleOptions`): below
// 1 in an upscaled view, whose entry points set it from `camera.view_info.x`.
var<private> scene_texture_footprint: f32 = 1.0;

// Implicit derivatives: a fragment stage.
fn scene_texture_slot_read(slot: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSample(scene_textures[slot], scene_sampler, uv);
}

// An explicit level.
fn scene_texture_slot_read_level(slot: u32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    return textureSampleLevel(scene_textures[slot], scene_sampler, uv, level);
}

// Explicit gradients: any stage.
fn scene_texture_slot_read_grad(slot: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(scene_textures[slot], scene_sampler, uv, dx, dy);
}

// One texel at integer coordinates of level 0, no filtering: a tiled texture's page table.
fn scene_texture_slot_load(slot: u32, coord: vec2<i32>) -> vec4<f32> {
    return textureLoad(scene_textures[slot], coord, 0);
}

// ── Reads by handle that note nothing ───────────────────────────────────────

// Width and height of the texture `handle` names.
fn scene_texture_extent(handle: u32) -> vec2<u32> {
    let entry = scene_texture_entry(handle);
    if scene_tiled_is(entry) {
        return scene_tiled_extent(entry);
    }
    return scene_texture_slot_extent(entry.physical);
}

// Implicit derivatives: a fragment stage.
fn scene_texture_read(handle: u32, uv: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle);
    let dx = dpdx(uv) * scene_texture_footprint;
    let dy = dpdy(uv) * scene_texture_footprint;
    // The implicit read is taken in uniform control flow whatever the texture is (a derivative
    // may not follow a branch on data); a tiled texture's own read replaces it.
    let texel = scene_texture_slot_read_grad(entry.physical, uv, dx, dy);
    if scene_tiled_is(entry) {
        return scene_tiled_read_grad(entry, uv, dx, dy);
    }
    return scene_texture_decode(entry, texel);
}

// An explicit level.
fn scene_texture_read_level(handle: u32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    let entry = scene_texture_entry(handle);
    if scene_tiled_is(entry) {
        return scene_tiled_read_level(entry, uv, level);
    }
    return scene_texture_decode(entry, scene_texture_slot_read_level(entry.physical, uv, level));
}

// Explicit gradients: any stage.
fn scene_texture_read_grad(handle: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle);
    if scene_tiled_is(entry) {
        return scene_tiled_read_grad(entry, uv, dx, dy);
    }
    return scene_texture_decode(entry, scene_texture_slot_read_grad(entry.physical, uv, dx, dy));
}

// ── Reads that note the mip they read (`texture_demand.wgsl`) ───────────────

// Implicit derivatives: a fragment stage. The footprint noted is the one the
// texture unit is given (`dpdx(uv)`, `dpdy(uv)`).
fn scene_texture_sample(handle: u32, uv: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle);
    let dx = dpdx(uv) * scene_texture_footprint;
    let dy = dpdy(uv) * scene_texture_footprint;
    texture_demand_note(handle, entry, uv, dx, dy);
    let texel = scene_texture_slot_read_grad(entry.physical, uv, dx, dy);
    if scene_tiled_is(entry) {
        return scene_tiled_read_grad(entry, uv, dx, dy);
    }
    return scene_texture_decode(entry, texel);
}

// An explicit level (`textureSampleLevel`).
fn scene_texture_sample_level(handle: u32, uv: vec2<f32>, level: f32) -> vec4<f32> {
    let entry = scene_texture_entry(handle);
    texture_demand_note_level(handle, entry, level);
    if scene_tiled_is(entry) {
        texture_demand_note_tiled_level(entry, uv, level);
        return scene_tiled_read_level(entry, uv, level);
    }
    return scene_texture_decode(entry, scene_texture_slot_read_level(entry.physical, uv, level));
}

// Explicit gradients (`textureSampleGrad`).
fn scene_texture_sample_grad(handle: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle);
    texture_demand_note(handle, entry, uv, dx, dy);
    if scene_tiled_is(entry) {
        return scene_tiled_read_grad(entry, uv, dx, dy);
    }
    return scene_texture_decode(entry, scene_texture_slot_read_grad(entry.physical, uv, dx, dy));
}

// Notes an explicit level without reading (a stage that only records: the voxel
// terrain's demand entry notes what its shading entry reads).
fn scene_texture_note_level(handle: u32, level: f32) {
    texture_demand_note_level(handle, scene_texture_entry(handle), level);
}

// ── The footprint the demand is judged by ───────────────────────────────────
//
// The texel footprint, in texels of the bound view's first level, that
// `texture_demand_note` takes the mip level of: the longer of the two
// derivatives, the level an isotropic read takes. With
// `texture_sampling.anisotropic_demand` on, the lowering puts
// `scene_texture_demand_anisotropic.wgsl` in place of this block.
// <scene_demand_rho>
fn scene_texture_demand_rho(tx: vec2<f32>, ty: vec2<f32>, sampler_class: u32) -> f32 {
    return max(length(tx), length(ty));
}
// </scene_demand_rho>

// ── Tiled textures: the hooks (`scene_texture_tiled.wgsl`) ──────────────────
//
// A tiled texture (`TEXTURE_MODE_TILED`) is read by `scene_texture_tiled.wgsl`, which
// `lower_scene_texture_table` puts in place of the block below only for a program that
// needs it: on a device that cannot bind an array of textures, and in a project where a
// texture group holds its textures tiled (`pulsar_settings::project::residency`). Everywhere
// else this block is what the program has: no texture is tiled, the branches that ask fold away
// at compile time and the read is the one it was before tiled textures existed, which is
// what keeps the default cost nothing. A tiled entry read by a program built without the
// path (a setting flipped after it was built) reads white, as a texture that is not whole yet.
// <scene_tiled_hooks>
const SCENE_TILED_COMPILED: bool = false;

fn scene_tiled_is(entry: SceneTextureEntry) -> bool {
    return false;
}

fn scene_tiled_read_grad(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(1.0);
}

fn scene_tiled_read_level(entry: SceneTextureEntry, uv: vec2<f32>, level: f32) -> vec4<f32> {
    return vec4<f32>(1.0);
}

fn scene_tiled_extent(entry: SceneTextureEntry) -> vec2<u32> {
    return vec2<u32>(1u, 1u);
}

// Where the feedback buffer's tile request bitmap starts, counted back from its end (none: the buffer has
// none where the path is not compiled in), and the note a recording program makes for a tiled read.
const SCENE_TILE_REQUEST_WORDS: u32 = 0u;

fn scene_tiled_note_tiles(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, forced: f32) {}
// </scene_tiled_hooks>
