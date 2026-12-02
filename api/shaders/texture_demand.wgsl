// Texture demand: the mip each texture-table slot is read at, for the host's
// texture residency (helio-mats `TEXTURE_DEMAND_SNIPPET`).
// Every reader of the scene texture table (the materials' `sample_texture` and
// a graph's reads; a kind's own drawer) notes what it reads through this; it
// needs `scene_textures` and `texture_demand` declared by the reader.
//
// Which programs record, and where: a shading pass (the G-buffer, forward,
// transparent, shadow depth) does NOT: a shader with a storage write has side
// effects, which switches off early depth rejection (hidden fragments are
// shaded, and would record demand for surfaces nobody sees), so a shading
// pass's program is `without_texture_demand` and its notes are empty. The
// recording programs are (1) a kind's low-resolution feedback pass, which
// re-draws what is visible with a shader that only notes, behind the guard of
// `texture_feedback.wgsl`, and (2) compute stages (ray hits, the visibility
// buffer's shade, decals), which have no early depth to lose and shade
// visible points only.
//
// What mip each texture-table slot is read at, for the host's texture
// residency (`helio_mats::TEXTURE_DEMAND_*`). The recording reader declares, in
// the table's bind group, right after `scene_textures`:
//   `texture_demand`, a read-write array of atomic u32, one word per slot
//   (`MaterialBindingConfig::append_demand_layout_entry`).
// The host fills every word with `TEXTURE_DEMAND_UNSEEN` before a frame; each
// read of a slot lowers its word to the finest level any pixel read, as
// `level + TEXTURE_DEMAND_BIAS`, where `level` is relative to the bound
// view's first level (the finest the slot holds): negative = the texture is
// too coarse for the footprint. All passes that record write the one buffer,
// so the word is the union.
//
// `TEXTURE_DEMAND_BIAS` is repeated by helio-mats (tested to agree).

// How much larger a pixel of the recording pass is than a pixel of the frame
// on each axis: the feedback pass draws at `1 / D` of the frame's resolution,
// so the UV footprint it sees is `D` times the frame's and the level it
// computes is `log2(D)` too coarse. Its pipelines set this to `1 / D`
// (`helio_mats::feedback`); a compute stage reads at its own footprint.
override TEXTURE_DEMAND_FOOTPRINT: f32 = 1.0;
const TEXTURE_DEMAND_BIAS: i32 = 16;
const TEXTURE_DEMAND_UNSEEN: u32 = 0xFFFFFFFFu;

// Width and height of slot `index`'s bound view (no level count: GLES has no
// `textureQueryLevels`, and the host clamps the level to the chain anyway) (a function of
// its own so the baseline-WebGPU lowering, which has no binding array to
// index, replaces just this one line with a switch).
fn texture_demand_extent(index: u32) -> vec2<u32> {
    return textureDimensions(scene_textures[index]);
}

// Records that slot `index` is read with the UV footprint `duv_dx`, `duv_dy`
// (what the texture unit is given: UV per pixel, along two axes).
fn texture_demand_note(index: u32, uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) {
    if index >= arrayLength(&texture_demand) {
        return;
    }
    // The footprint in texels of the view's first level: WGSL has no
    // textureQueryLod, and the bound view's dimensions are the slot's first
    // resident level, the reference the host adds its first-level offset to.
    let extent = texture_demand_extent(index);
    let size = vec2<f32>(extent) * TEXTURE_DEMAND_FOOTPRINT;
    let rho_x = length(duv_dx * size);
    let rho_y = length(duv_dy * size);
    let rho = max(rho_x, rho_y);
    // A zero or non-finite footprint (a constant UV, a degenerate triangle)
    // says nothing about the texture's size on screen.
    if !(rho > 0.0) || rho > 1.0e30 {
        return;
    }
    // The finest level a trilinear read touches is floor(log2(rho)).
    texture_demand_record(index, log2(rho));
}

// Whether this invocation's reads note. A feedback pass sets it from its guard
// (`texture_feedback_begin`) and still evaluates the material on every lane:
// a lane that returned or was discarded before the material's implicit
// derivatives would leave the quad's other lanes with undefined ones, and a
// silhouette quad would record a footprint far too small. Everything else notes.
var<private> texture_demand_live: bool = true;

// Records that slot `index` is read at level `level` of the view (a footprint's
// log2, or the level a read asks for). The level is clamped to what a word holds,
// not to the view's chain (the host clamps it to the texture's).
fn texture_demand_record(index: u32, level: f32) {
    if !texture_demand_live {
        return;
    }
    let clamped = clamp(floor(level), -f32(TEXTURE_DEMAND_BIAS), 30.0);
    let word = u32(i32(clamped) + TEXTURE_DEMAND_BIAS);
    // Load first: once a slot's word has converged the atomic is never issued,
    // which keeps the contention of every pixel hitting one word off the bus.
    if word < atomicLoad(&texture_demand[index]) {
        atomicMin(&texture_demand[index], word);
    }
}

// A read at an explicit level (`textureSampleLevel`).
fn texture_demand_note_level(index: u32, level: f32) {
    if index >= arrayLength(&texture_demand) {
        return;
    }
    texture_demand_record(index, level);
}

