// ── Tiled textures (`TEXTURE_MODE_TILED`) ───────────────────────────────────
//
// The tile and page sizes, the page table's row width and the micro page's rectangles are SceneDB's
// (`tile_pool::wgsl_constants`, put in front of this text by the lowering): never typed here.
// The tiled path is compiled in.
const SCENE_TILED_COMPILED: bool = true;

// A tiled texture holds no GPU texture of its own. Its mip levels are cut into 128 by 128
// texel tiles, each resident (or not) in a 136 by 136 texel PAGE of one shared atlas (the
// tile and a 4 texel border of its neighbours, wrapped at the texture's edge as the sampler
// repeats), and a page table says which. SceneDB's `tile_pool.rs` is the one description of the
// layout; this is its reader, and does the walk `TileLayout::resolve` does.
//
//   entry.physical     the atlas: an ordinary slot of the bound table
//   entry.tiled_word   the page-table texture's slot (bits 20..32) and the texture's block in it
//   block word 0       header: log2 width | log2 height << 5 | last level << 10 | own levels << 15 | srgb << 20
//   block word 1       the micro page (every level of 64 texels or less in one page), or 0
//   block word 2 + l   where own level l's grid of tiles starts; an entry is 0 or page + 1
//
// A header or a micro page that is 0 means the texture is not whole yet: it reads white, as a
// texture whose first upload is not whole does. A tile whose entry is 0 reads its coarsest
// resident ancestor, ending at the micro page, so a read is never garbage and never white
// once the texture is ready.
//
// Filtering. The page border bounds what a page can serve: a bilinear tap needs half a texel
// beyond the sample, an anisotropic one reaches half the ratio along the major axis of the
// footprint. The footprint is conditioned to a ratio of at most SCENE_TILED_MAX_ANISOTROPY by
// widening its minor axis (the 4 texel border holds 4x with a margin; 8x would need exactly all
// of it), then the two levels around the minor axis' texel are read through the table's own
// sampler and blended: a tiled texture is trilinear, with at most 4x anisotropy.
//
// A colour texture's pages hold its sRGB bytes in a linear format (one atlas serves every
// texture), so the sRGB curve is applied after the filter: filtering sees encoded values, as a
// non-sRGB read would.

const SCENE_TILED_MAX_ANISOTROPY: f32 = 4.0;

// Word `index` of the page tables (a texel of the page-table texture at physical slot `table`).
fn scene_tiled_word(table: u32, index: u32) -> u32 {
    let texel = scene_texture_slot_load(table, vec2<i32>(i32(index & SCENE_TILE_TABLE_MASK), i32(index >> SCENE_TILE_TABLE_SHIFT)));
    let bytes = vec4<u32>(texel * 255.0 + vec4<f32>(0.5));
    return bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u);
}

fn scene_tiled_table(entry: SceneTextureEntry) -> u32 {
    return entry.tiled_word >> TEXTURE_TILED_BASE_BITS;
}

fn scene_tiled_base(entry: SceneTextureEntry) -> u32 {
    return (entry.tiled_word & TEXTURE_TILED_BASE_MASK) * TEXTURE_TILED_BASE_UNIT;
}

// The size of the texture in texels (1 by 1 while it is not ready).
fn scene_tiled_extent(entry: SceneTextureEntry) -> vec2<u32> {
    let header = scene_tiled_word(scene_tiled_table(entry), scene_tiled_base(entry));
    if header == 0u {
        return vec2<u32>(1u, 1u);
    }
    return vec2<u32>(1u << (header & 31u), 1u << ((header >> 5u) & 31u));
}

fn scene_tiled_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(c / 12.92, pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), c > vec3<f32>(0.04045));
}

// One level of the texture at `uv` (in 0..1, already wrapped), read through the page that
// holds it or its coarsest resident ancestor. `g0x`, `g0y` are the footprint in texels of
// level 0.
fn scene_tiled_level(
    entry: SceneTextureEntry,
    table: u32,
    base: u32,
    header: u32,
    micro_entry: u32,
    atlas: vec2<f32>,
    level: u32,
    uv: vec2<f32>,
    g0x: vec2<f32>,
    g0y: vec2<f32>,
) -> vec4<f32> {
    let log_w = header & 31u;
    let log_h = (header >> 5u) & 31u;
    let own = (header >> 15u) & 31u;
    let pages_per_row = u32(atlas.x / SCENE_TILE_PAGE);
    var l = level;
    var page = 0u;
    var in_page = vec2<f32>(0.0);
    var found = false;
    // The level's tile, then its parents' while the page is not resident.
    let size0 = vec2<f32>(f32(1u << log_w), f32(1u << log_h));
    var tile = vec2<u32>(0u);
    if level < own {
        let size = max(size0 / f32(1u << level), vec2<f32>(1.0));
        let p = uv * size;
        tile = min(vec2<u32>(p / SCENE_TILE_CONTENT), vec2<u32>(max(size / SCENE_TILE_CONTENT, vec2<f32>(1.0))) - vec2<u32>(1u));
    }
    for (var i = 0u; i < 16u; i = i + 1u) {
        if l >= own {
            break;
        }
        let tiles_x = max(1u, (1u << log_w) >> (l + 7u));
        let start = scene_tiled_word(table, base + 2u + l);
        let value = scene_tiled_word(table, base + start + tile.y * tiles_x + tile.x);
        if value != 0u {
            page = value - 1u;
            found = true;
            break;
        }
        l = l + 1u;
        tile = tile >> vec2<u32>(1u);
    }
    let size_l = max(size0 / f32(1u << l), vec2<f32>(1.0));
    let p_l = uv * size_l;
    if found {
        in_page = vec2<f32>(SCENE_TILE_BORDER) + p_l - vec2<f32>(tile) * SCENE_TILE_CONTENT;
    } else {
        // The micro page: the level the walk reached, or the first micro level.
        page = micro_entry - 1u;
        l = max(l, own);
        let size_m = max(size0 / f32(1u << l), vec2<f32>(1.0));
        let longest = u32(max(size_m.x, size_m.y));
        in_page = scene_tiled_micro_origin(longest) + vec2<f32>(SCENE_TILE_BORDER) + uv * size_m;
    }
    let origin = vec2<f32>(f32(page % pages_per_row), f32(page / pages_per_row)) * SCENE_TILE_PAGE;
    let scale = 1.0 / (f32(1u << l) * atlas);
    return scene_texture_slot_read_grad(entry.physical, (origin + in_page) / atlas, g0x * scale, g0y * scale);
}

// The footprint of a read in texels of level 0 and the level it asks for. Bound the footprint's ratio by
// widening its minor axis, then read where that axis is about one texel; an explicit level (`forced` >= 0)
// has no footprint of its own. One function for the read and for the note a feedback pass makes, so a tile
// is requested at the level it will be read at.
struct SceneTiledFootprint {
    g0x: vec2<f32>,
    g0y: vec2<f32>,
    lod: f32,
}

fn scene_tiled_footprint(size0: vec2<f32>, last: u32, dx: vec2<f32>, dy: vec2<f32>, forced: f32) -> SceneTiledFootprint {
    var g0x = dx * size0;
    var g0y = dy * size0;
    var lod = forced;
    if forced < 0.0 {
        let lx = length(g0x);
        let ly = length(g0y);
        let major = max(lx, ly);
        let minor = min(lx, ly);
        let want = max(minor, major / SCENE_TILED_MAX_ANISOTROPY);
        if minor < want {
            let along = select(g0x, g0y, ly > lx);
            let minor_vec = select(g0y, g0x, ly > lx);
            let perpendicular = vec2<f32>(-along.y, along.x) / max(major, 1.0e-20);
            let widened = select(perpendicular * want, minor_vec * (want / max(minor, 1.0e-20)), minor > 1.0e-12);
            g0x = select(g0x, widened, ly > lx);
            g0y = select(g0y, widened, ly > lx);
        }
        lod = log2(max(want, 1.0e-6));
    } else {
        g0x = vec2<f32>(exp2(forced), 0.0);
        g0y = vec2<f32>(0.0, exp2(forced));
    }
    return SceneTiledFootprint(g0x, g0y, clamp(lod, 0.0, f32(last)));
}

// A tiled texture read with the footprint `dx`, `dy` (uv per pixel along the two screen
// axes), or at the explicit level `forced` (>= 0) with no footprint.
fn scene_tiled_fetch(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, forced: f32) -> vec4<f32> {
    let table = scene_tiled_table(entry);
    let base = scene_tiled_base(entry);
    let header = scene_tiled_word(table, base);
    let micro_entry = scene_tiled_word(table, base + 1u);
    if header == 0u || micro_entry == 0u {
        return vec4<f32>(1.0);
    }
    let last = (header >> 10u) & 31u;
    let size0 = vec2<f32>(f32(1u << (header & 31u)), f32(1u << ((header >> 5u) & 31u)));
    let atlas = vec2<f32>(scene_texture_slot_extent(entry.physical));
    let footprint = scene_tiled_footprint(size0, last, dx, dy, forced);
    let g0x = footprint.g0x;
    let g0y = footprint.g0y;
    let lod = footprint.lod;
    let uv_wrapped = fract(uv);
    let level = u32(floor(lod));
    let upper = min(level + 1u, last);
    var texel = scene_tiled_level(entry, table, base, header, micro_entry, atlas, level, uv_wrapped, g0x, g0y);
    let blend = lod - f32(level);
    if upper != level && blend > 0.004 {
        let coarser = scene_tiled_level(entry, table, base, header, micro_entry, atlas, upper, uv_wrapped, g0x, g0y);
        texel = mix(texel, coarser, blend);
    }
    if ((header >> 20u) & 1u) != 0u {
        return vec4<f32>(scene_tiled_srgb_to_linear(texel.rgb), texel.a);
    }
    return texel;
}

fn scene_tiled_is(entry: SceneTextureEntry) -> bool {
    return entry.mode == TEXTURE_MODE_TILED;
}

fn scene_tiled_read_grad(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return scene_tiled_fetch(entry, uv, dx, dy, -1.0);
}

fn scene_tiled_read_level(entry: SceneTextureEntry, uv: vec2<f32>, level: f32) -> vec4<f32> {
    return scene_tiled_fetch(entry, uv, vec2<f32>(0.0), vec2<f32>(0.0), max(level, 0.0));
}

// ── Tile feedback ───────────────────────────────────────────────────────────
//
// What a recording program (a kind's low resolution feedback pass, a compute stage) says about a tiled
// read: which tiles it wants, as the words of the page table that hold them (`texture_demand_record_tile`
// clears their bits of the request bitmap, `texture_demand.wgsl`). It names what the read asks for, not
// what is resident: the two levels the trilinear read blends (the level the footprint names, and the next
// coarser), at the tiles the sample's footprint box reaches (one pixel of a pass that draws at 1 / D of
// the frame stands for D frame pixels: its footprint box is the whole of what it covers, so a tile only a
// neighbouring frame pixel would have read is wanted too). A level past the own levels is the micro page,
// always resident, and asks for nothing.

// The tile of own level `level` that holds `uv` (in 0..1).
fn scene_tiled_tile_of(log_w: u32, log_h: u32, level: u32, uv: vec2<f32>) -> vec2<u32> {
    let size0 = vec2<f32>(f32(1u << log_w), f32(1u << log_h));
    let size = max(size0 / f32(1u << level), vec2<f32>(1.0));
    let tiles = vec2<u32>(max(size / SCENE_TILE_CONTENT, vec2<f32>(1.0)));
    return min(vec2<u32>(uv * size / SCENE_TILE_CONTENT), tiles - vec2<u32>(1u));
}

fn scene_tiled_note_level(table: u32, base: u32, header: u32, level: u32, lo: vec2<f32>, hi: vec2<f32>) {
    let own = (header >> 15u) & 31u;
    if level >= own {
        return;
    }
    let log_w = header & 31u;
    let log_h = (header >> 5u) & 31u;
    let tiles_x = max(1u, (1u << log_w) >> (level + 7u));
    let start = scene_tiled_word(table, base + 2u + level);
    let a = scene_tiled_tile_of(log_w, log_h, level, lo);
    let b = scene_tiled_tile_of(log_w, log_h, level, hi);
    texture_demand_record_tile(base + start + a.y * tiles_x + a.x);
    if b.x != a.x {
        texture_demand_record_tile(base + start + a.y * tiles_x + b.x);
    }
    if b.y != a.y {
        texture_demand_record_tile(base + start + b.y * tiles_x + a.x);
        if b.x != a.x {
            texture_demand_record_tile(base + start + b.y * tiles_x + b.x);
        }
    }
}

fn scene_tiled_note_tiles(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, forced: f32) {
    let table = scene_tiled_table(entry);
    let base = scene_tiled_base(entry);
    let header = scene_tiled_word(table, base);
    // Not ready (no header, or no micro page yet): it reads white and nothing it asks for would be read.
    if header == 0u || scene_tiled_word(table, base + 1u) == 0u {
        return;
    }
    let last = (header >> 10u) & 31u;
    let size0 = vec2<f32>(f32(1u << (header & 31u)), f32(1u << ((header >> 5u) & 31u)));
    let lod = scene_tiled_footprint(size0, last, dx, dy, forced).lod;
    let level = u32(floor(lod));
    let upper = min(level + 1u, last);
    // The box the sample stands for, wrapped: the sampler repeats, so its corners wrap too (a box over the
    // texture's edge wants the tiles on both sides, which is what two corners that wrap to opposite edges say).
    let half = 0.5 * (abs(dx) + abs(dy));
    let lo = fract(uv - half);
    let hi = fract(uv + half);
    scene_tiled_note_level(table, base, header, level, lo, hi);
    if upper != level {
        scene_tiled_note_level(table, base, header, upper, lo, hi);
    }
}
