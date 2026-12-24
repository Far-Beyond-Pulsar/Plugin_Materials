// Points binned by the program that evaluates their material
// (`helio_mats::compute`), so each program's kernel runs over its own
// points only: the wavefront renderers' sort by material (Laine, Karras and
// Aila 2013), what shader execution reordering does in hardware. Three
// passes over the points, no sort:
//
//   material_bin_count    each point takes its bin (`remap` of its program)
//                         and a rank in it: a workgroup counts its own
//                         points a bin in shared memory and adds them to the
//                         bin once (one global atomic a bin a workgroup, not
//                         a point). A program with no bin whose point it meets
//                         is marked as wanted
//   material_bin_offsets  one workgroup, an invocation a bin: each bin's
//                         list offset (a prefix sum over the bins in shared
//                         memory), dispatch and count, and the counters
//                         cleared for the next frame
//   material_bin_scatter  each binned point into its bin's list
//
// `bins` (`u32` words, the indirect arguments): bin `k` at
// `k * MATERIAL_BIN_WORDS`. `list`: the points, bin by bin. `counters`: the
// count pass's counter a bin, then a bit a program: wanted. Separate buffers: the arguments are written by
// plain stores, and the list, read by every shading invocation, lives in a
// buffer that is never an indirect argument buffer.
//
// The points are the user's (group 0, composed before this):
//
//   fn material_point_count() -> u32
//   fn material_point_program(i: u32) -> u32   the program of point `i`, an
//                                              index of `remap`;
//                                              MATERIAL_POINT_NONE for none

// Program index to bin; a program past its end is bin 0, the table-driven
// evaluation.
@group(1) @binding(0) var<storage, read> remap: array<u32>;
@group(1) @binding(1) var<storage, read_write> bins: array<u32>;
// Each point's bin (bits 24..32) and rank (0..24).
@group(1) @binding(2) var<storage, read_write> ranks: array<u32>;
@group(1) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> list: array<u32>;

var<workgroup> group_counts: array<atomic<u32>, MATERIAL_BINS>;
var<workgroup> group_bases: array<u32, MATERIAL_BINS>;
var<workgroup> scan: array<u32, MATERIAL_BINS>;

// `program` has points and no bin: the CPU gives it one from the next frames
// on (the load first, so that points sharing a program share the write).
fn want_program(program: u32) {
    let word = MATERIAL_BINS + program / 32u;
    let bit = 1u << (program % 32u);
    if word < arrayLength(&counters) && (atomicLoad(&counters[word]) & bit) == 0u {
        atomicOr(&counters[word], bit);
    }
}

// The point of invocation `lane` of workgroup `group`. The points' dispatch
// wraps at MATERIAL_ROW_GROUPS workgroups along x, as the kernels' does
// (`material_dispatch_point`): past the first row, the global invocation's x
// alone would name the first row's points again.
fn material_bin_point(group: vec3<u32>, lane: u32) -> u32 {
    return (group.y * MATERIAL_ROW_GROUPS + group.x) * 64u + lane;
}

@compute @workgroup_size(64)
fn material_bin_count(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    // An invocation keeps every 64th bin.
    for (var b = lane; b < MATERIAL_BINS; b += 64u) {
        atomicStore(&group_counts[b], 0u);
    }
    workgroupBarrier();
    let point = material_bin_point(group, lane);
    var bin = MATERIAL_POINT_NONE;
    var rank = 0u;
    if point < material_point_count() {
        let program = material_point_program(point);
        if program != MATERIAL_POINT_NONE {
            bin = 0u;
            if program < arrayLength(&remap) {
                bin = min(remap[program], MATERIAL_BINS - 1u);
                if bin == 0u && program != 0u {
                    want_program(program);
                }
            }
            rank = atomicAdd(&group_counts[bin], 1u);
        }
    }
    workgroupBarrier();
    for (var b = lane; b < MATERIAL_BINS; b += 64u) {
        let count = atomicLoad(&group_counts[b]);
        if count > 0u {
            group_bases[b] = atomicAdd(&counters[b], count);
        }
    }
    workgroupBarrier();
    if point < arrayLength(&ranks) {
        ranks[point] = select((bin << 24u) | (group_bases[min(bin, MATERIAL_BINS - 1u)] + rank), MATERIAL_POINT_NONE, bin == MATERIAL_POINT_NONE);
    }
}

@compute @workgroup_size(MATERIAL_BINS)
fn material_bin_offsets(@builtin(local_invocation_index) k: u32) {
    let count = atomicLoad(&counters[k]);
    atomicStore(&counters[k], 0u);
    // An inclusive scan of the counts (Hillis-Steele, 8 steps).
    scan[k] = count;
    workgroupBarrier();
    for (var d = 1u; d < MATERIAL_BINS; d <<= 1u) {
        let before = select(0u, scan[max(k, d) - d], k >= d);
        workgroupBarrier();
        scan[k] += before;
        workgroupBarrier();
    }
    let at = k * MATERIAL_BIN_WORDS;
    let groups = (count + 63u) / 64u;
    bins[at] = min(groups, MATERIAL_ROW_GROUPS);
    bins[at + 1u] = (groups + MATERIAL_ROW_GROUPS - 1u) / MATERIAL_ROW_GROUPS;
    bins[at + 2u] = 1u;
    bins[at + 3u] = scan[k] - count;
    bins[at + 4u] = count;
}

@compute @workgroup_size(64)
fn material_bin_scatter(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let point = material_bin_point(group, lane);
    if point >= material_point_count() || point >= arrayLength(&ranks) { return; }
    let r = ranks[point];
    if r == MATERIAL_POINT_NONE { return; }
    let bin = r >> 24u;
    list[bins[bin * MATERIAL_BIN_WORDS + 3u] + (r & 0xffffffu)] = point;
}
