// The demand footprint under an anisotropic sampler
// (`texture_sampling.anisotropic_demand`; `scene_texture_demand_limit`, the
// limit of the sampler a class is read with, is generated beside this).
//
// A sampler of limit L reads along the major axis of the pixel's footprint and
// takes its level from the minor axis, never lengthening the ratio past L: the
// footprint the level follows is max(minor, longest / L), where `longest` is the
// longer derivative (what an isotropic read takes, so the result is never
// coarser than without this) and `minor` is the minor semi-axis of the ellipse
// the two derivatives span, not the shorter derivative: a surface seen at a
// grazing angle and turned on screen has two long, nearly parallel derivatives.
// `helio_mats::sampling::demand_rho` is the same formula in Rust.

fn scene_texture_demand_rho(tx: vec2<f32>, ty: vec2<f32>, sampler_class: u32) -> f32 {
    let longest = max(length(tx), length(ty));
    // Nothing to divide by; the caller rejects a zero or non-finite footprint.
    if !(longest > 0.0) || longest > 1.0e30 {
        return longest;
    }
    // In units of the longest derivative, so nothing here overflows.
    let u = tx / longest;
    let v = ty / longest;
    let sum = dot(u, u) + dot(v, v);
    let area = abs(u.x * v.y - u.y * v.x);
    let major = sqrt((sum + sqrt(max(sum * sum - 4.0 * area * area, 0.0))) * 0.5);
    return longest * max(area / major, 1.0 / scene_texture_demand_limit(sampler_class));
}
