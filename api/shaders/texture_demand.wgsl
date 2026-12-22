// Texture demand: the mip each texture is read at, by virtual id, for the host's
// texture residency (helio-mats `TEXTURE_DEMAND_SNIPPET`).
// Every read of the scene texture table notes what it reads through this, from
// inside the table's one read API (`scene_texture_table.wgsl`: `scene_texture_sample*`),
// so a kind cannot forget; a reader includes both snippets and declares
// `texture_demand` (`//!declare texture_demand(group, first_binding)`,
// `MaterialBindingConfig::lower_scene_texture_table`). The note takes the handle's
// entry (`scene_texture_entry`) the read already fetched.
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
// visible points only. One that evaluates a screen of points takes turns
// (`texture_demand_take_turn`).
//
// What mip each texture is read at, for the host's texture residency
// (`helio_mats::TEXTURE_DEMAND_*`). The recording reader declares, in
// the table's bind group, right after the table's own bindings:
//   `texture_demand`, a read-write array of atomic u32, one word per VIRTUAL ID
//   (`MaterialBindingConfig::append_demand_layout_entry`).
// The host fills every word with `TEXTURE_DEMAND_UNSEEN` before a frame; each
// read of an id lowers its word to the finest level any pixel read, as
// `level + TEXTURE_DEMAND_BIAS`, where `level` is ABSOLUTE: counted in the texture's
// whole chain (the level relative to the bound view's first level, plus the entry's
// first level), so the host needs no record of what each slot held when the buffer
// was reset. A word may be negative-biased: a level finer than the chain's own 0 means
// the texture is too coarse for the footprint. All passes that record write the one
// buffer, so the word is the union.
//
// An id that is named but holds no texture (evicted, or its first upload is not whole)
// writes `TEXTURE_DEMAND_VACANT_NAMED`: its footprint against the 1 by 1 fallback says
// nothing about a level, only that a view still names the texture, so the host brings
// it back. A handle whose generation is not the entry's writes nothing: it is a stale
// row, and the id may name another texture now.
//
// `TEXTURE_DEMAND_BIAS`, `TEXTURE_DEMAND_UNSEEN` and `TEXTURE_DEMAND_VACANT_NAMED` are
// repeated by helio-mats (tested to agree).

// How much larger a pixel of the recording pass is than a pixel of the frame
// on each axis: the feedback pass draws at `1 / D` of the frame's resolution,
// so the UV footprint it sees is `D` times the frame's and the level it
// computes is `log2(D)` too coarse. Its pipelines set this to `1 / D`
// (`helio_mats::feedback`); a compute stage reads at its own footprint.
override TEXTURE_DEMAND_FOOTPRINT: f32 = 1.0;
const TEXTURE_DEMAND_BIAS: i32 = 16;
const TEXTURE_DEMAND_UNSEEN: u32 = 0xFFFFFFFFu;
const TEXTURE_DEMAND_VACANT_NAMED: u32 = 0xFFFFFFFEu;

// Records that the texture `handle` names (its entry `entry`) is read with the UV
// footprint `duv_dx`, `duv_dy` (what the texture unit is given: UV per pixel, along
// two axes).
fn texture_demand_note(handle: u32, entry: SceneTextureEntry, uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) {
    let id = handle & TEXTURE_HANDLE_ID_MASK;
    // A tiled texture is not a whole texture the host trims or revives: it asks for the tiles its
    // footprint reaches. The footprint is the pass's, scaled to the frame's like the whole texture's.
    if entry.mode == TEXTURE_MODE_TILED {
        scene_tiled_note_tiles(entry, uv, duv_dx * TEXTURE_DEMAND_FOOTPRINT, duv_dy * TEXTURE_DEMAND_FOOTPRINT, -1.0);
        return;
    }
    if !entry.named || id == 0u || id >= texture_demand_ids() {
        return;
    }
    if entry.physical == 0u {
        texture_demand_record_word(id, TEXTURE_DEMAND_VACANT_NAMED);
        return;
    }
    // The footprint in texels of the bound view's first level: WGSL has no
    // textureQueryLod, and the bound view's dimensions are the texture's first
    // resident level, the reference the entry's first level is added to.
    let extent = scene_texture_slot_extent(entry.physical);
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
    texture_demand_record(id, log2(rho) + f32(entry.first_level));
}

// Virtual ids the buffer has a word for: its length less the tile request bitmap at its end (a program
// built without the tiled path has no bitmap: `SCENE_TILE_REQUEST_WORDS` is 0).
fn texture_demand_ids() -> u32 {
    let words = arrayLength(&texture_demand);
    return words - min(words, SCENE_TILE_REQUEST_WORDS);
}

// Records that the tile whose page-table word is `word` is wanted: clears its bit of the request bitmap
// (reset to ones, so no pass needs to know the bitmap's state). Load first, as the id words do: a bit that
// is already clear is never written again.
fn texture_demand_record_tile(word: u32) {
    if !texture_demand_live || SCENE_TILE_REQUEST_WORDS == 0u {
        return;
    }
    let index = word >> 5u;
    if index >= SCENE_TILE_REQUEST_WORDS || arrayLength(&texture_demand) < SCENE_TILE_REQUEST_WORDS {
        return;
    }
    let at = arrayLength(&texture_demand) - SCENE_TILE_REQUEST_WORDS + index;
    let bit = 1u << (word & 31u);
    if (atomicLoad(&texture_demand[at]) & bit) != 0u {
        atomicAnd(&texture_demand[at], ~bit);
    }
}

// A tiled texture read at an explicit level: the tiles of that level at `uv`.
fn texture_demand_note_tiled_level(entry: SceneTextureEntry, uv: vec2<f32>, level: f32) {
    scene_tiled_note_tiles(entry, uv, vec2<f32>(0.0), vec2<f32>(0.0), max(level, 0.0));
}

// Whether this invocation's reads note. A feedback pass sets it from its guard
// (`texture_feedback_begin`) and still evaluates the material on every lane:
// a lane that returned or was discarded before the material's implicit
// derivatives would leave the quad's other lanes with undefined ones, and a
// silhouette quad would record a footprint far too small. A compute stage sets it by
// turns (`texture_demand_take_turn`). Everything else notes.
var<private> texture_demand_live: bool = true;

// A compute stage's points take turns to note: one in this many, each within this
// many frames (plus one).
const TEXTURE_DEMAND_TURNS: u32 = 16u;

// Whether point `point` (a pixel) notes in frame `frame`. Every pixel of a screen
// asking for the same few words waits on them even where nothing is written: on a
// screen of leaves the notes were seven eighths of the shade's time. The host holds
// what was asked for seconds, so a point's turn may be frames away. The frames go
// round in one more than there are turns, so a view drawn every second (or `k`th)
// frame still reaches every point.
fn texture_demand_take_turn(point: u32, frame: u32) {
    texture_demand_live = point % TEXTURE_DEMAND_TURNS
        == (frame % (TEXTURE_DEMAND_TURNS + 1u)) % TEXTURE_DEMAND_TURNS;
}

// Lowers id `id`'s word to `word`. Load first: once an id's word has converged the
// atomic is never issued, which keeps the contention of every pixel hitting one word
// off the bus.
fn texture_demand_record_word(id: u32, word: u32) {
    if !texture_demand_live {
        return;
    }
    if word < atomicLoad(&texture_demand[id]) {
        atomicMin(&texture_demand[id], word);
    }
}

// Records that id `id` is read at the absolute level `level` (a footprint's log2 plus
// the first level, or the level a read asks for). The level is clamped to what a word
// holds, not to the texture's chain (the host clamps it to the texture's).
fn texture_demand_record(id: u32, level: f32) {
    let clamped = clamp(floor(level), -f32(TEXTURE_DEMAND_BIAS), 30.0);
    texture_demand_record_word(id, u32(i32(clamped) + TEXTURE_DEMAND_BIAS));
}

// A read at an explicit level (`textureSampleLevel`), relative to the bound view.
fn texture_demand_note_level(handle: u32, entry: SceneTextureEntry, level: f32) {
    let id = handle & TEXTURE_HANDLE_ID_MASK;
    if entry.mode == TEXTURE_MODE_TILED {
        return;
    }
    if !entry.named || id == 0u || id >= texture_demand_ids() {
        return;
    }
    if entry.physical == 0u {
        texture_demand_record_word(id, TEXTURE_DEMAND_VACANT_NAMED);
        return;
    }
    texture_demand_record(id, level + f32(entry.first_level));
}

