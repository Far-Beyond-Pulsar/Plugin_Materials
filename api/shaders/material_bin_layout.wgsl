// The layout of a material evaluation's program bins (`helio_mats::compute`,
// which its Rust constants match).
const MATERIAL_BINS: u32 = 256u;
// A bin's words: dispatch x, y, z, list offset, count, three unused.
const MATERIAL_BIN_WORDS: u32 = 8u;
// A bin's workgroups wrap at this many along x.
const MATERIAL_ROW_GROUPS: u32 = 32768u;
// The bin of a dispatch over every point.
const MATERIAL_UNBINNED: u32 = 0xffffffffu;
// No point, no program: nothing for the invocation to evaluate.
const MATERIAL_POINT_NONE: u32 = 0xffffffffu;
