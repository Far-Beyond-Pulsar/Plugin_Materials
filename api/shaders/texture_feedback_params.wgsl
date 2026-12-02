// `helio_mats::feedback::TextureFeedbackParams` (32 bytes): what a kind's feedback pass
// reads of this run. The one copy of the struct: a reader never writes it, the
// `//!declare texture_feedback(..)` and `//!declare texture_feedback_params(..)` directives
// of `MaterialBindingConfig::lower_scene_texture_table` emit it with the binding.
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
