// Which point an invocation of a material kernel evaluates
// (`helio_mats::compute`; composed with the bins' layout). A kernel runs `@workgroup_size(64)` over one
// bin's list of points, or, unbinned, over the points themselves.

// x: the bin this dispatch evaluates, `MATERIAL_UNBINNED` for every point
// (a dynamic offset into a table of every bin).
@group(2) @binding(0) var<uniform> material_bin: vec4<u32>;
// The bins and the list of points, bin by bin (`material_bins.wgsl`).
@group(2) @binding(1) var<storage, read> material_bins: array<u32>;
@group(2) @binding(2) var<storage, read> material_list: array<u32>;

struct MaterialPoint {
    // The point to evaluate, `MATERIAL_POINT_NONE` past the bin's last.
    index: u32,
    // From a bin's list, so it takes this program. Unbinned, the kernel
    // checks the point is one: it is in range and its own.
    binned: bool,
}

fn material_dispatch_point(group: vec3<u32>, lane: u32) -> MaterialPoint {
    let local = (group.y * MATERIAL_ROW_GROUPS + group.x) * 64u + lane;
    if material_bin.x == MATERIAL_UNBINNED {
        return MaterialPoint(local, false);
    }
    let at = material_bin.x * MATERIAL_BIN_WORDS;
    if local >= material_bins[at + 4u] {
        return MaterialPoint(MATERIAL_POINT_NONE, true);
    }
    return MaterialPoint(material_list[material_bins[at + 3u] + local], true);
}
