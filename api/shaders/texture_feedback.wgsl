// The guard of a kind's texture feedback pass (helio-mats
// `TEXTURE_FEEDBACK_SNIPPET`, used with `texture_demand`).
//
// The feedback pass re-draws the frame's geometry at `1 / D` of its resolution
// with a shader that only notes the textures it reads (`texture_demand.wgsl`).
// That shader writes storage, so the hardware cannot reject a hidden fragment
// before it runs; it would note the textures of surfaces nobody sees. The
// guard rejects them first: a fragment notes only where it is the frame's
// visible surface, which it knows from the frame's own depth (what the
// shading passes left), read at the one texel of the frame this low-resolution
// pixel stands for.
//
// The reader declares, after `texture_demand` in the table's bind group
// (`helio_mats::MaterialBindingConfig::feedback_depth_binding`,
// `feedback_params_binding`):
//   `texture_feedback_depth`: texture_depth_2d, the frame's depth, and
//   `texture_feedback`: the frame's `TextureFeedbackParams` (read-only storage: a uniform buffer cannot share a group with the binding array).
//
// Alignment: the pass's viewport (`helio_mats::feedback::viewport_for`) puts the
// centre of low-resolution pixel `i` on the centre of the frame's texel
// `(i - shift) * decimate + origin`, so the fragment's depth and the frame's depth at that
// texel are the same plane evaluated at the same point; they differ by what the
// rasteriser's interpolation rounds. `origin` moves through the `decimate x
// decimate` texels of a block run by run, so every pixel of the frame is
// sampled within `decimate ^ 2 + 1` runs.

// `helio_mats::feedback::TextureFeedbackParams` (32 bytes).
struct TextureFeedbackParams {
    // The texel of each block the pass samples this run.
    origin: vec2<u32>,
    // The block's side: the low-resolution pixel's size in the frame's.
    decimate: u32,
    _pad0: u32,
    // Relative precision of a depth value (a Depth32Float's, after the
    // rasteriser's interpolation): a fragment this close to the frame's depth,
    // as a fraction of it, is the same surface (`FeedbackConfig::depth_epsilon`).
    depth_epsilon: f32,
    // How much of the frame surface's own depth change across a pixel the guard
    // allows on top (`FeedbackConfig::depth_slope_scale`).
    depth_slope_scale: f32,
    _pad1: vec2<u32>,
}

// The texel of the frame the pixel at `position` (a fragment's `@builtin(position)`
// in the feedback pass) stands for. The pass's viewport starts at or after the
// attachment's corner (WebGPU allows nothing else), so the block's texels past
// the middle are reached a pixel later: the pixel's index moves back by one, and
// the texel it names can lie before the frame (a pixel with no texel).
fn texture_feedback_texel(position: vec4<f32>) -> vec2<i32> {
    // A block of one texel has no middle: nothing moves.
    let middle = max(texture_feedback.decimate / 2u, 1u);
    let shift = vec2<i32>(texture_feedback.origin >= vec2<u32>(middle));
    return (vec2<i32>(position.xy) - shift) * i32(texture_feedback.decimate)
        + vec2<i32>(texture_feedback.origin);
}

// Whether the fragment at `position` (the entry's `@builtin(position)`) is the
// frame's visible surface at the texel it stands for. Reversed Z: nearer is
// larger, so a fragment behind the frame's surface has the smaller depth. A
// frame depth of 0 is no surface (the sky): any fragment in front of it is
// visible, which is what a transparent surface over the sky needs.
//
// The tolerance is the visible surface's own: how much the frame's depth
// changes across a pixel there (the smaller one-sided difference on each axis,
// so a silhouette's far side does not widen it), scaled by `depth_slope_scale`,
// plus `depth_epsilon` of the depth. The fragment's own slope is not used: a
// hidden surface seen at a grazing angle has a large one, and would pass.
fn texture_feedback_visible(position: vec4<f32>) -> bool {
    let z = position.z;
    let texel = texture_feedback_texel(position);
    let extent = vec2<i32>(textureDimensions(texture_feedback_depth));
    if texel.x < 0 || texel.y < 0 || texel.x >= extent.x || texel.y >= extent.y {
        return false;
    }
    let last = extent - vec2<i32>(1);
    let frame_depth = textureLoad(texture_feedback_depth, texel, 0);
    let right = textureLoad(texture_feedback_depth, min(texel + vec2<i32>(1, 0), last), 0);
    let left = textureLoad(texture_feedback_depth, max(texel - vec2<i32>(1, 0), vec2<i32>(0)), 0);
    let down = textureLoad(texture_feedback_depth, min(texel + vec2<i32>(0, 1), last), 0);
    let up = textureLoad(texture_feedback_depth, max(texel - vec2<i32>(0, 1), vec2<i32>(0)), 0);
    let slope = max(
        min(abs(right - frame_depth), abs(frame_depth - left)),
        min(abs(down - frame_depth), abs(frame_depth - up)),
    );
    let tolerance = slope * texture_feedback.depth_slope_scale
        + abs(frame_depth) * texture_feedback.depth_epsilon;
    return z >= frame_depth - tolerance;
}

// Starts a feedback entry: whether this fragment's reads note this frame, from
// the guard. The entry goes on to evaluate the material whatever the answer
// (see `texture_demand_live`), so it needs no uniform control flow.
fn texture_feedback_begin(position: vec4<f32>) {
    texture_demand_live = texture_feedback_visible(position);
}
