// The `gradient` anisotropy method of the scene texture table (`SceneSampling`, appended by
// the lowering after the table snippet; `SCENE_ANISOTROPY_PROJECT` is generated).
//
// The table has ONE sampler and it is 16x. A texture whose group asks for a lower limit L
// (the entry's sampler class: 1 to 5 mean 1, 2, 4, 8, 16; 0 the project's own value) is read
// with its gradients conditioned so the hardware sees a footprint whose major to minor ratio
// is at most L.
//
// The maths. With texel-space footprint axes tx = dx * size and ty = dy * size, the
// hardware (Vulkan "Texel Anisotropic Filtering", and D3D/Metal alike) takes
//     rho_max = max(|tx|, |ty|),  rho_min = min(|tx|, |ty|),
//     N = min(ceil(rho_max / rho_min), maxAniso),  lod = log2(rho_max / N)
// and N probes along the major axis. A sampler whose limit is L is therefore a 16x sampler
// that is given rho_min' = max(rho_min, rho_max / L): the minor axis lengthened (its
// direction kept) to rho_max / L. The shorter of dx, dy is multiplied by
//     s = max(1, ratio / L),  ratio = rho_max / rho_min = sqrt(max_len2 / min_len2),
// which needs one square root and one divide, on squared lengths already at hand.
// Reads whose ratio is within L are untouched (s = 1). A footprint with no minor axis at all
// (an exactly degenerate gradient) has no direction to stretch and reads as the 16x sampler
// would; s is capped at 65536 so the product with a zero vector stays zero, never NaN.

fn scene_texture_aniso_limit(sampler_class: u32) -> f32 {
    return select(SCENE_ANISOTROPY_PROJECT, exp2(f32(sampler_class) - 1.0), sampler_class != 0u);
}

// Explicit gradients: any stage.
fn scene_texture_aniso_read_grad(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    let extent = vec2<f32>(scene_texture_slot_extent(entry.physical));
    let tx = dx * extent;
    let ty = dy * extent;
    let lx = dot(tx, tx);
    let ly = dot(ty, ty);
    let x_is_minor = lx < ly;
    let ratio = sqrt(max(lx, ly) / max(min(lx, ly), 1.0e-30));
    let stretch = min(max(1.0, ratio / scene_texture_aniso_limit(entry.sampler)), 65536.0);
    return scene_texture_slot_read_grad(
        entry.physical,
        uv,
        dx * select(1.0, stretch, x_is_minor),
        dy * select(stretch, 1.0, x_is_minor),
    );
}

// Implicit derivatives: a fragment stage.
fn scene_texture_aniso_read(entry: SceneTextureEntry, uv: vec2<f32>) -> vec4<f32> {
    return scene_texture_aniso_read_grad(entry, uv, dpdx(uv), dpdy(uv));
}
