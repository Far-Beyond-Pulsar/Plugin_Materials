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
// Alignment: the pass's viewport (`helio_mats::feedback::viewport`) puts the
// centre of low-resolution pixel `i` on the centre of the frame's texel
// `i * decimate + origin`, so the fragment's depth and the frame's depth at that
// texel are the same plane evaluated at the same point; they differ by what the
// rasteriser's interpolation rounds. `origin` moves through the `decimate x
// decimate` texels of a block frame by frame, so every pixel of the frame is
// sampled within `decimate ^ 2` frames.

struct TextureFeedbackParams {
    // The texel of each block the pass samples this frame.
    origin: vec2<u32>,
    // The block's side: the low-resolution pixel's size in the frame's.
    decimate: u32,
    _pad: u32,
}

// The relative precision of a depth value (a Depth32Float's, after the
// rasteriser's interpolation): a fragment this close to the frame's depth is
// the same surface.
const TEXTURE_FEEDBACK_DEPTH_EPSILON: f32 = 1.0e-5;

// The texel of the frame the pixel at `position` (a fragment's `@builtin(position)`
// in the feedback pass) stands for. The pass's viewport starts at or after the
// attachment's corner (WebGPU allows nothing else), so the block's texels past
// the middle are reached a pixel later: the pixel's index moves back by one, and
// the texel it names can lie before the frame (a pixel with no texel).
fn texture_feedback_texel(position: vec4<f32>) -> vec2<i32> {
    let shift = vec2<i32>(texture_feedback.origin >= vec2<u32>(texture_feedback.decimate / 2u));
    return (vec2<i32>(position.xy) - shift) * i32(texture_feedback.decimate)
        + vec2<i32>(texture_feedback.origin);
}

// Whether the fragment at `position` (the entry's `@builtin(position)`) is the
// frame's visible surface at the texel it stands for. Reversed Z: nearer is
// larger, so a fragment behind the frame's surface has the smaller depth.
// Called at the start of the entry, in uniform control flow (it takes a
// derivative).
fn texture_feedback_visible(position: vec4<f32>) -> bool {
    let z = position.z;
    // How much the fragment's depth changes across one pixel of this pass: a
    // sloped surface sampled a fraction of a pixel off the frame's texel.
    let slope = fwidth(z);
    let texel = texture_feedback_texel(position);
    let extent = vec2<i32>(textureDimensions(texture_feedback_depth));
    if texel.x < 0 || texel.y < 0 || texel.x >= extent.x || texel.y >= extent.y {
        return false;
    }
    let frame_depth = textureLoad(texture_feedback_depth, texel, 0);
    return z >= frame_depth - (slope * 0.5 + abs(frame_depth) * TEXTURE_FEEDBACK_DEPTH_EPSILON);
}

// Starts a feedback entry: whether this fragment's reads note this frame, from
// the guard. The entry goes on to evaluate the material whatever the answer.
fn texture_feedback_begin(position: vec4<f32>) {
    texture_demand_live = texture_feedback_visible(position);
}
