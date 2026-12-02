//! The texture feedback pass: how a kind measures which mip of each texture its
//! visible surfaces read, without its shading pass paying for it.
//!
//! A shader with a storage write has side effects, and the hardware then
//! cannot reject a fragment by depth before it runs: every hidden fragment is
//! shaded, and would record demand for a surface nobody sees. Measured on an
//! RTX 4090 (`tests/texture_feedback_bench.rs`, 12 layers of 1080p over a depth
//! prepass, four textures a pixel) noting from the shading shader cost 1.43 ms
//! against 0.02 without. So a kind's shading pass never records
//! ([`crate::without_texture_demand`]); the kind registers a **feedback pass**
//! beside it (the frame's `Slot::Feedback`, after the opaque geometry) that
//! re-draws the same geometry with the same material program, at `1 /
//! [`DECIMATE`]` of the frame's resolution on each axis, with a shader that only
//! notes the textures it reads (`texture_demand.wgsl`) and only where its
//! fragment is the frame's visible surface (`texture_feedback.wgsl`).
//!
//! What it costs scales with what is visible: one fragment in [`DECIMATE`]`^2`
//! reaches the notes, and a hidden fragment costs one depth fetch. Every pixel
//! of the frame is sampled within `DECIMATE^2` frames ([`origin`]), so a thin
//! surface is not missed for good; the host's demand logic holds a mip a few
//! seconds, which is what that rotation needs.
//!
//! How others do it: id Tech 5's and the Granite virtual texturing's feedback
//! pass renders the scene at a reduced resolution with a shader that outputs
//! page requests; Unreal's virtual texture feedback writes from the base pass,
//! at one pixel in a block, with early depth forced (`[earlydepthstencil]`),
//! which naga cannot express for HLSL or MSL; Sampler Feedback (D3D12 Ultimate)
//! is the hardware's own and not in WebGPU. This is the first, on every API.

use bytemuck::{Pod, Zeroable};

/// The side, in frame pixels, of the block one pixel of the feedback pass
/// stands for. The pass draws at `1 / DECIMATE` of the frame's resolution.
pub const DECIMATE: u32 = 4;

/// Frames between two feedback passes (1: every frame). The pass re-draws the kind's geometry,
/// so what it costs follows the geometry (the vertex work and the rasteriser
/// of the shading pass it mirrors; measured in `tests/texture_feedback_bench.rs`),
/// not the overdraw: running it on every `PERIOD`th frame divides that by
/// `PERIOD`, and a texture's mip is held for seconds by the host (the demand
/// delays), so a measurement every few frames loses nothing but the time a
/// surface one pixel across takes to be sampled: `DECIMATE^2 * PERIOD` frames.
///
/// It is 1 because skipping frames by parity pins a stream to one parity when a
/// host renders twice a frame through one renderer (an eye each), and spikes
/// the frame time every other frame. A larger value is a pacing and cost
/// decision (see the plan's trade-offs), not a default.
pub const PERIOD: u64 = 1;

/// The origin of a frame the feedback pass does not run in
/// ([`origin_of_frame`]): what [`MaterialTextureBindings::feedback_origin`]
/// holds then, and every pass skips its draws on.
pub const INACTIVE: [u32; 2] = [u32::MAX; 2];

/// Whether the pass runs in the frame whose origin is `origin`.
pub fn is_active(origin: [u32; 2]) -> bool {
    origin != INACTIVE
}

/// The texel of each block the pass samples in frame `frame`, or [`INACTIVE`]
/// where it does not run: every `PERIOD`th frame samples the next texel of the
/// block ([`origin`]).
pub fn origin_of_frame(frame: u64) -> [u32; 2] {
    if frame % PERIOD == 0 {
        origin(frame / PERIOD)
    } else {
        INACTIVE
    }
}

/// The `texture_demand.wgsl` override a feedback pass's fragment stage sets so
/// that the footprint it measures at its coarser pixels is the frame's
/// (`1 / DECIMATE`), and the level it records is exact.
pub const FOOTPRINT_CONSTANT: &str = "TEXTURE_DEMAND_FOOTPRINT";

/// [`FOOTPRINT_CONSTANT`] and its value, for a fragment stage's
/// `compilation_options.constants`.
pub fn fragment_constants() -> [(&'static str, f64); 1] {
    [(FOOTPRINT_CONSTANT, 1.0 / f64::from(DECIMATE))]
}

/// What the feedback pass's guard reads (`TextureFeedbackParams` in
/// `texture_feedback.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct TextureFeedbackParams {
    /// The texel of each block the pass samples this frame.
    pub origin: [u32; 2],
    /// The block's side ([`DECIMATE`]).
    pub decimate: u32,
    pub _pad: u32,
}

impl TextureFeedbackParams {
    /// The parameters of sample `sample` (the `sample`th frame the pass runs in).
    pub fn for_sample(sample: u64) -> Self {
        Self {
            origin: origin(sample),
            decimate: DECIMATE,
            _pad: 0,
        }
    }
}

/// The texel of each block sampled in frame `frame`: a Bayer order over the
/// block's `DECIMATE x DECIMATE` texels, so any run of frames spreads over the
/// block and all `DECIMATE^2` come round.
pub fn origin(frame: u64) -> [u32; 2] {
    // Rank to (x, y) of the 4 x 4 Bayer matrix.
    const BAYER: [[u32; 2]; 16] = [
        [0, 0],
        [2, 2],
        [2, 0],
        [0, 2],
        [1, 1],
        [3, 3],
        [3, 1],
        [1, 3],
        [1, 0],
        [3, 2],
        [3, 0],
        [1, 2],
        [0, 1],
        [2, 3],
        [2, 1],
        [0, 3],
    ];
    const _: () = assert!(DECIMATE == 4, "the order above is for blocks of 4 x 4");
    BAYER[(frame % 16) as usize]
}

/// The viewport (`x, y, width, height`, in pixels of the feedback pass) that
/// puts the centre of pixel `i` of the pass on the centre of the frame's texel
/// `(i - shift) * DECIMATE + origin`, for a frame of `frame_width x frame_height`;
/// `shift` is 1 for the texels of a block past its middle (`origin >= DECIMATE
/// / 2`, `texture_feedback_texel`) and 0 before it. The pass attaches the frame's
/// depth (read-only), so the attachment is the frame's size and the viewport
/// takes the part of it the pass draws in. It never starts before the
/// attachment's corner nor ends past its far edge, which is all WebGPU allows
/// of a viewport (`x, y >= 0`, inside the attachment): the sub-texel offset
/// moves it forward, and a pixel whose texel falls before the frame draws nothing.
pub fn viewport(frame_width: u32, frame_height: u32, origin: [u32; 2]) -> [f32; 4] {
    let block = DECIMATE as f32;
    let offset = |texel: u32| {
        let moved = if texel >= DECIMATE / 2 { DECIMATE } else { 0 };
        0.5 - ((texel as f32 - moved as f32) + 0.5) / block
    };
    [
        offset(origin[0]),
        offset(origin[1]),
        frame_width as f32 / block,
        frame_height as f32 / block,
    ]
}

/// The depth attachment of a feedback pass: the frame's depth, read-only (the
/// pass also samples it, which a read-only attachment allows).
pub fn depth_attachment(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: None,
        stencil_ops: None,
    }
}

/// The depth state of a feedback pipeline: no test and no write. Visibility is
/// the guard's (a test would run after the fragment's side effects), and the
/// attachment is the frame's depth only because a pass needs one.
pub fn depth_stencil_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_texel_of_a_block_is_sampled_within_a_cycle() {
        let mut seen = std::collections::HashSet::new();
        for frame in 0..u64::from(DECIMATE * DECIMATE) {
            let [x, y] = origin(frame);
            assert!(x < DECIMATE && y < DECIMATE);
            assert!(seen.insert((x, y)), "texel ({x}, {y}) twice in a cycle");
        }
        assert_eq!(origin(0), origin(16), "the cycle repeats");
    }

    #[test]
    fn the_viewport_lines_pixel_centres_up_with_texel_centres_and_stays_inside_the_attachment() {
        // Frame sizes: round, odd, tiny and a VR eye's.
        for (width, height) in [(1920u32, 1080u32), (1921, 1079), (7, 5), (3, 3), (2160, 2160), (64, 64)] {
            for frame in 0..16 {
                let origin = origin(frame);
                let [x, y, w, h] = viewport(width, height, origin);
                assert_eq!((w, h), (width as f32 / 4.0, height as f32 / 4.0));
                // WebGPU: x, y >= 0 and the viewport inside the (frame-sized) attachment.
                assert!(x >= 0.0 && y >= 0.0, "{width}x{height} {origin:?}: origin ({x}, {y})");
                assert!(x + w <= width as f32 && y + h <= height as f32, "{width}x{height} {origin:?}: ({x}, {y}, {w}, {h})");
                // Pixel 7's centre, taken back to the frame's pixels, is the centre of its texel.
                let shift = |texel: u32| if texel >= DECIMATE / 2 { 1.0 } else { 0.0 };
                let centre = |offset: f32, texel: u32| (7.5 - offset) * DECIMATE as f32 - ((7.0 - shift(texel)) * DECIMATE as f32 + texel as f32);
                assert!((centre(x, origin[0]) - 0.5).abs() < 1e-5, "x of {origin:?}");
                assert!((centre(y, origin[1]) - 0.5).abs() < 1e-5, "y of {origin:?}");
            }
        }
    }

    #[test]
    fn the_pass_runs_every_period_and_walks_the_block_by_runs() {
        let runs: Vec<u64> = (0..64).filter(|frame| is_active(origin_of_frame(*frame))).collect();
        assert_eq!(runs.len() as u64, 64 / PERIOD);
        for (index, frame) in runs.iter().enumerate() {
            assert_eq!(origin_of_frame(*frame), origin(index as u64));
        }
        assert!(!is_active(INACTIVE));
        // Every texel of the block within `DECIMATE^2` runs.
        let cycle: std::collections::HashSet<[u32; 2]> = (0..u64::from(DECIMATE * DECIMATE))
            .map(|run| origin_of_frame(run * PERIOD))
            .collect();
        assert_eq!(cycle.len() as u32, DECIMATE * DECIMATE);
    }

    #[test]
    fn a_frame_is_measured_only_when_a_pass_drew() {
        let port = crate::TextureDemandPort::default();
        let drawn = port.counter();
        // Frames the passes are active in, whether or not one encoded a draw (no
        // pass registered, nothing to draw, a pipeline still compiling): not a
        // measurement.
        assert_eq!(port.measurements(), 0);
        let frame = FeedbackFrame::new(&drawn);
        frame.note_drawn();
        assert_eq!(port.measurements(), 1);
        frame.note_drawn();
        assert_eq!(port.measurements(), 2);
    }

    #[test]
    fn the_params_are_the_wgsl_struct() {
        assert_eq!(std::mem::size_of::<TextureFeedbackParams>(), 16);
        let params = TextureFeedbackParams::for_sample(1);
        assert_eq!(params.origin, [2, 2]);
        assert_eq!(params.decimate, 4);
    }
}

/// Graph key of the feedback frame ([`FeedbackFrame`]), published beside the
/// material texture table.
pub const FRAME: &str = "texture_feedback_frame";

/// [`FRAME`] as a typed key.
pub const fn frame_key<T>() -> helio_core::ResourceKey<T> {
    helio_core::ResourceKey::new(FRAME)
}

/// What a feedback pass reports to the host: that it encoded draws. A frame is
/// measured only when at least one pass did ([`crate::TextureDemandPort::measurements`]);
/// a pass that returns early (nothing to draw, a pipeline still compiling, not
/// a frame it runs in) does not count, so the host never reads an empty buffer
/// as "nothing is needed".
#[derive(Clone, Copy)]
pub struct FeedbackFrame<'a> {
    drawn: &'a std::sync::atomic::AtomicU64,
}

impl<'a> FeedbackFrame<'a> {
    pub(crate) fn new(drawn: &'a std::sync::atomic::AtomicU64) -> Self {
        Self { drawn }
    }

    /// A pass encoded draws this frame.
    pub fn note_drawn(&self) {
        self.drawn.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Tells the host a feedback pass of `registry`'s frame drew (a no-op where
/// no materials table is published: nothing reads the demand then).
pub fn note_drawn(registry: &helio_core::ResourceRegistry<'_>) {
    if let Some(frame) = registry.get::<FeedbackFrame<'_>>(frame_key()) {
        frame.note_drawn();
    }
}
