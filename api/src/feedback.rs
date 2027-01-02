//! The texture feedback pass: how a kind measures which mip of each texture its
//! visible surfaces read, without its shading pass paying for it.
//!
//! A shader with a storage write has side effects, and the hardware then
//! cannot reject a fragment by depth before it runs: every hidden fragment is
//! shaded, and would record demand for a surface nobody sees. Measured on an
//! RTX 4090 (`benches/texture_feedback_bench.rs`, 12 layers of 1080p over a depth
//! prepass, four textures a pixel) noting from the shading shader cost 1.43 ms
//! against 0.02 without. So a kind's shading pass never records
//! ([`crate::without_texture_demand`]); the kind registers a **feedback pass**
//! beside it (the frame's `Slot::Feedback`, after the opaque geometry) that
//! re-draws the same geometry with the same material program, at `1 /
//! divisor` of the frame's resolution on each axis ([`FeedbackLayout`]), with a
//! shader that only notes the textures it reads (`texture_demand.wgsl`) and
//! only where its fragment is the frame's visible surface
//! (`texture_feedback.wgsl`).
//!
//! What it costs scales with what is visible: one fragment in `divisor^2`
//! reaches the notes, and a hidden fragment costs a few depth fetches. Every
//! pixel of the frame is sampled within `divisor^2 + 1` runs ([`origin`]), so a
//! thin surface is not missed for good; the host's demand logic holds a mip a
//! few seconds, which is what that rotation needs.
//!
//! The guard's depth is the frame's after the opaque geometry (the pass runs in
//! `Slot::Feedback`, before the overlay phase), so a surface that a **later
//! phase's** surface covers (water drawn in `Phase::Overlay`) is judged against
//! the depth without it. That only ever over-asks: the covered texture is noted
//! as visible, so it is held finer than an opaque overlay needs and never
//! coarser than what is seen. It is left so on purpose: the overlay kinds draw
//! translucent surfaces that show what is below them, and a correct guard needs
//! their depth, which means running the slot after the overlay phase (a change
//! of Helio's preset order that also moves the feedback behind lighting) or a
//! second depth read per pass, for a texture or two held finer under an opaque
//! overlay.
//!
//! The settings (`texture_feedback`, `helio_pass_materials::TEXTURE_FEEDBACK_SETTINGS`)
//! become two typed values: [`FeedbackLayout`] (whether the passes exist and
//! the resolution divisor: baked into the graph and the pipelines, a change
//! rebuilds) and [`FeedbackConfig`] (the cadence, the sample order and the
//! guard's tolerances: live, handed to the table through
//! [`crate::TextureDemandPort`]). Their defaults are the constants below.
//!
//! How others do it: id Tech 5's and the Granite virtual texturing's feedback
//! pass renders the scene at a reduced resolution with a shader that outputs
//! page requests; another engine's virtual texture feedback writes from the base pass,
//! at one pixel in a block, with early depth forced (`[earlydepthstencil]`),
//! which naga cannot express for HLSL or MSL; Sampler Feedback (D3D12 Ultimate)
//! is the hardware's own and not in WebGPU. This is the first, on every API.

use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

/// The default side, in frame pixels, of the block one pixel of the feedback
/// pass stands for ([`FeedbackLayout::divisor`]).
pub const DECIMATE: u32 = 4;

/// The divisors a layout may name: powers of two, so the sample order
/// ([`SamplePattern::Bayer`]) is defined at every one.
pub const DIVISORS: [u32; 5] = [1, 2, 4, 8, 16];

/// The default frames between two feedback runs (1: every frame). The pass
/// re-draws the kind's geometry, so what it costs follows the geometry (the
/// vertex work and the rasteriser of the shading pass it mirrors; measured in
/// `benches/texture_feedback_bench.rs`), not the overdraw: running it on every
/// `period`th render divides that by `period`, and a texture's mip is held for
/// seconds by the host (the demand delays), so a measurement every few frames
/// loses nothing but the time a surface one pixel across takes to be sampled.
///
/// It is 1 because a run every `period`th render is a spike every `period`th
/// frame (+0.556 ms in the 2.1 million triangle case of the bench), where 1
/// is the same cost every frame. A larger value is a pacing and cost decision;
/// [`SHARE`] divides the cost without the spike.
pub const PERIOD: u32 = 1;

/// The default number of runs a kind's draws are measured over
/// ([`FeedbackConfig::share`]): each run draws one in `SHARE` of the visible
/// instances, another part each time ([`FeedbackSlice`]), so what the pass
/// costs is a `SHARE`th of the geometry it mirrors, in every frame alike. A
/// texture's demand is the finest of what a few seconds of runs read, so
/// surfaces that take turns are held as if each were measured every run; a
/// surface that has just come into view is measured up to `SHARE` runs
/// later.
pub const SHARE: u32 = 4;

/// The largest [`FeedbackConfig::share`].
pub const MAX_SHARE: u32 = 16;

/// The most frames a [`FeedbackConfig::period`] may name.
pub const MAX_PERIOD: u32 = 64;

/// The default relative depth tolerance of "the same surface"
/// ([`FeedbackConfig::depth_epsilon`]).
pub const DEPTH_EPSILON: f32 = 1.0e-5;

/// The default share of the frame surface's own depth slope the guard allows
/// ([`FeedbackConfig::depth_slope_scale`]).
pub const DEPTH_SLOPE_SCALE: f32 = 0.5;

/// The origin of a render the feedback pass does not run in: what
/// [`MaterialTextureBindings::feedback_origin`](crate::MaterialTextureBindings)
/// holds then, and every pass skips its draws on.
pub const INACTIVE: [u32; 2] = [u32::MAX; 2];

/// Whether the pass runs in the render whose origin is `origin`.
pub fn is_active(origin: [u32; 2]) -> bool {
    origin != INACTIVE
}

/// Which texel of each block a run samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SamplePattern {
    /// A Bayer order over the block: any run of samples spreads over it.
    #[default]
    Bayer,
    /// Row by row: the sweep is easy to follow when debugging.
    Raster,
}

impl SamplePattern {
    /// The setting's value.
    pub fn key(self) -> &'static str {
        match self {
            Self::Bayer => "bayer",
            Self::Raster => "raster",
        }
    }

    /// The pattern a setting's value names (`None`: not one).
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "bayer" => Some(Self::Bayer),
            "raster" => Some(Self::Raster),
            _ => None,
        }
    }
}

/// What a graph is built with: whether the kinds register their feedback
/// pass and at what resolution. A renderer config's feature
/// (`RendererConfig::features`); a drawer reads it when its node builds
/// (`BuildEnv::setting`), the table when it is made. Without one: the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedbackLayout {
    /// Off: no kind registers a feedback pass, nothing is measured and nothing
    /// is submitted, so every texture stays at the level the budget gives it.
    pub enabled: bool,
    /// The pass draws at `1 / divisor` of the frame's resolution on each axis
    /// (one of [`DIVISORS`]).
    pub divisor: u32,
}

impl Default for FeedbackLayout {
    fn default() -> Self {
        Self {
            enabled: true,
            divisor: DECIMATE,
        }
    }
}

impl FeedbackLayout {
    /// A layout with `divisor` taken to the largest supported one it reaches
    /// (1 below the first).
    pub fn new(enabled: bool, divisor: u32) -> Self {
        let divisor = DIVISORS
            .iter()
            .copied()
            .filter(|supported| *supported <= divisor.max(1))
            .max()
            .unwrap_or(1);
        Self { enabled, divisor }
    }

    /// Samples in a block: `divisor^2`.
    pub fn block_texels(&self) -> u32 {
        self.divisor * self.divisor
    }
}

/// What changes while the renderer runs: the pass's cadence, its sample order
/// and the guard's tolerances. Held by the host
/// ([`crate::TextureDemandPort::set_config`]) and read by the table once a
/// render; a drawer never sees it, the guard reads the values from
/// [`TextureFeedbackParams`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedbackConfig {
    /// Renders between two runs (1 to [`MAX_PERIOD`]).
    pub period: u32,
    /// Runs that together draw every visible instance (1 to [`MAX_SHARE`];
    /// 1: each run draws them all). A kind whose draws the GPU lists takes its
    /// part from [`FeedbackSlice`]; one that does not draws everything.
    pub share: u32,
    pub pattern: SamplePattern,
    /// Relative depth tolerance of "the same surface": a fragment this close
    /// to the frame's depth, as a fraction of it, is the visible one.
    pub depth_epsilon: f32,
    /// How much of the frame surface's own depth change across a pixel the
    /// guard allows on top (a sloped surface sampled off its texel's centre).
    pub depth_slope_scale: f32,
}

impl Default for FeedbackConfig {
    fn default() -> Self {
        Self {
            period: PERIOD,
            share: SHARE,
            pattern: SamplePattern::Bayer,
            depth_epsilon: DEPTH_EPSILON,
            depth_slope_scale: DEPTH_SLOPE_SCALE,
        }
    }
}

impl FeedbackConfig {
    /// The values brought into the ranges the settings validate (a hand-built
    /// config, or a stale file, never reaches the shader out of range).
    pub fn clamped(self) -> Self {
        Self {
            period: self.period.clamp(1, MAX_PERIOD),
            share: self.share.clamp(1, MAX_SHARE),
            pattern: self.pattern,
            depth_epsilon: if self.depth_epsilon.is_finite() {
                self.depth_epsilon.clamp(1.0e-7, 1.0e-3)
            } else {
                DEPTH_EPSILON
            },
            depth_slope_scale: if self.depth_slope_scale.is_finite() {
                self.depth_slope_scale.clamp(0.0, 4.0)
            } else {
                DEPTH_SLOPE_SCALE
            },
        }
    }
}

/// The `texture_demand.wgsl` override a feedback pass's fragment stage sets so
/// that the footprint it measures at its coarser pixels is the frame's
/// (`1 / divisor`), and the level it records is exact.
pub const FOOTPRINT_CONSTANT: &str = "TEXTURE_DEMAND_FOOTPRINT";

/// [`FOOTPRINT_CONSTANT`] and its value for `layout`, for a fragment stage's
/// `compilation_options.constants`.
pub fn fragment_constants_for(layout: FeedbackLayout) -> [(&'static str, f64); 1] {
    [(FOOTPRINT_CONSTANT, 1.0 / f64::from(layout.divisor))]
}

/// What the feedback pass's guard reads (`TextureFeedbackParams` in
/// `texture_feedback.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TextureFeedbackParams {
    /// The texel of each block the pass samples this run.
    pub origin: [u32; 2],
    /// The block's side ([`FeedbackLayout::divisor`]).
    pub decimate: u32,
    pub _pad0: u32,
    /// [`FeedbackConfig::depth_epsilon`].
    pub depth_epsilon: f32,
    /// [`FeedbackConfig::depth_slope_scale`].
    pub depth_slope_scale: f32,
    pub _pad1: [u32; 2],
}

impl TextureFeedbackParams {
    /// The parameters of a run that samples `origin`.
    pub fn new(origin: [u32; 2], layout: FeedbackLayout, config: FeedbackConfig) -> Self {
        let config = config.clamped();
        Self {
            origin,
            decimate: layout.divisor,
            _pad0: 0,
            depth_epsilon: config.depth_epsilon,
            depth_slope_scale: config.depth_slope_scale,
            _pad1: [0; 2],
        }
    }
}

/// The texel of each block a run samples: sample `sample` of the sweep
/// ([`FeedbackClock`] hands them out), through `pattern`.
///
/// [`SamplePattern::Bayer`] is the Bayer matrix's order for any power-of-two
/// block: a rank's base-4 digits, lowest first, pick the quadrant at each
/// scale (coarsest first), so a prefix of the order spreads over the block.
pub fn origin(pattern: SamplePattern, divisor: u32, sample: u64) -> [u32; 2] {
    let divisor = divisor.max(1);
    let cell = (sample % u64::from(divisor * divisor)) as u32;
    match pattern {
        SamplePattern::Raster => [cell % divisor, cell / divisor],
        SamplePattern::Bayer => {
            // Quadrant offsets in rank order (the 2 x 2 Bayer matrix).
            const QUADRANT: [[u32; 2]; 4] = [[0, 0], [1, 1], [1, 0], [0, 1]];
            let mut texel = [0u32; 2];
            for level in 0..divisor.trailing_zeros() {
                let digit = (cell >> (2 * level)) & 3;
                let scale = divisor >> (level + 1);
                texel[0] += QUADRANT[digit as usize][0] * scale;
                texel[1] += QUADRANT[digit as usize][1] * scale;
            }
            texel
        }
    }
}

/// The part of its draws a kind's feedback pass measures in one run.
///
/// Of `n` instances one indirect record draws, a run draws the contiguous
/// `[n * k / of, n * (k + 1) / of)` with `k = (index + first_instance) % of`:
/// `of` runs draw each instance once, a record of thousands costs the same in
/// every run, and records of one instance take turns by where their instances
/// lie, so no run draws all of those.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedbackSlice {
    pub index: u32,
    pub of: u32,
}

impl Default for FeedbackSlice {
    /// Everything.
    fn default() -> Self {
        Self { index: 0, of: 1 }
    }
}

/// Which render of the table runs the feedback pass, and which texel it
/// samples: the table's own counter (the feedback's owner decides, not a
/// host's frame number, which a host that renders twice a frame through one
/// renderer (an eye each) or skips frames steps in ways the pass cannot know).
///
/// Both orders are built so that a stream that sees every `k`th render (an
/// eye) still reaches all of them:
/// - the gate cycles over `8 * period + 1` renders (a count with no factor
///   in common with `period`), so no stream is pinned to the renders a
///   parity or a multiple of `period` skips;
/// - the sweep cycles over `divisor^2 + 1` runs, one more than there are texels
///   (the extra one repeats the block's middle texel), so a stream that sees
///   every second, third, or any `k`th run that has no factor in common with
///   `divisor^2 + 1` reaches every texel within `divisor^2 + 1` of its own
///   runs. With one stream every texel is sampled within `divisor^2 + 1` runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeedbackClock {
    renders: u64,
    runs: u64,
}

impl FeedbackClock {
    /// Counts one render and returns the texel the pass samples in it, or
    /// [`INACTIVE`] where it does not run (a frame of one view:
    /// [`Self::advance_eyes`] with one eye).
    pub fn advance(&mut self, layout: FeedbackLayout, config: FeedbackConfig) -> [u32; 2] {
        self.advance_eyes(layout, config, 1).0
    }

    /// [`Self::advance`] for a frame of `eyes` views that share one depth array
    /// (one layer an eye; a single-pass stereo frame): the texel to sample and
    /// the eye (layer) whose depth and camera the run measures, `([INACTIVE], 0)`
    /// where the pass does not run. The eyes are swept the way the texels are,
    /// by the same run counter, so the pass costs what a mono view's does and
    /// the demand buffer (a union: both eyes feed one `atomicMin`) sees every
    /// eye:
    /// - the run counter walks `(divisor^2 + 1) * eyes` positions; position `p`
    ///   samples sweep texel `p / eyes` and names eye `(p % eyes + s + s / eyes + s / eyes^2) % eyes` (`s = p / eyes`),
    ///   so every (eye, texel) pair comes once in that many runs (the eye is a rotation of the group by a function of the texel), each group of
    ///   `eyes` consecutive runs names every eye once (an eye is measured within
    ///   `2 * eyes - 1` runs), and the eye changes with the texel's position too,
    ///   so a consumer that takes every second or fourth run does not see one
    ///   eye only;
    /// - with one eye this is exactly [`Self::advance`]'s sweep.
    pub fn advance_eyes(
        &mut self,
        layout: FeedbackLayout,
        config: FeedbackConfig,
        eyes: u32,
    ) -> ([u32; 2], u32) {
        let render = self.renders;
        self.renders += 1;
        if !layout.enabled {
            return (INACTIVE, 0);
        }
        let period = u64::from(config.period.clamp(1, MAX_PERIOD));
        if !(render % (8 * period + 1)).is_multiple_of(period) {
            return (INACTIVE, 0);
        }
        let run = self.runs;
        self.runs += 1;
        let eyes = u64::from(eyes.max(1));
        let texels = u64::from(layout.block_texels());
        let position = run % ((texels + 1) * eyes);
        let step = position / eyes;
        let eye = (position % eyes + step + step / eyes + step / (eyes * eyes)) % eyes;
        let sample = if step == texels { texels / 2 } else { step };
        (origin(config.pattern, layout.divisor, sample), eye as u32)
    }

    /// The part of the draws the run [`Self::advance_eyes`] last started
    /// measures (`eyes` as given to it). The parts cycle over
    /// [`Self::slice_cycle`] runs, a count with no factor in common with the
    /// sweep of texels and eyes (nor with 2), so every part is measured at
    /// every texel for every eye within the product of the two, by one stream
    /// as by one that sees every second run. The runs past `share` repeat the
    /// first parts.
    pub fn slice(
        &self,
        layout: FeedbackLayout,
        config: FeedbackConfig,
        eyes: u32,
    ) -> FeedbackSlice {
        let of = config.share.clamp(1, MAX_SHARE);
        let run = self.runs.saturating_sub(1);
        let step = run % u64::from(Self::slice_cycle(layout, of, eyes));
        FeedbackSlice {
            index: (step % u64::from(of)) as u32,
            of,
        }
    }

    /// Runs in which `share` parts are each measured: the least odd count of
    /// at least `share` that shares no factor with the sweep's
    /// `(divisor^2 + 1) * eyes` runs.
    pub fn slice_cycle(layout: FeedbackLayout, share: u32, eyes: u32) -> u32 {
        let sweep = (layout.block_texels() + 1) * eyes.max(1);
        let shares_a_factor =
            |cycle: u32| (2..=cycle).any(|f| cycle.is_multiple_of(f) && sweep.is_multiple_of(f));
        (share.max(1)..)
            .find(|&cycle| cycle % 2 == 1 && !shares_a_factor(cycle))
            .expect("an odd number without the sweep's factors")
    }

    /// Renders counted.
    pub fn renders(&self) -> u64 {
        self.renders
    }

    /// Renders that ran the pass.
    pub fn runs(&self) -> u64 {
        self.runs
    }
}

/// The viewport (`x, y, width, height`, in pixels of the feedback pass) that
/// puts the centre of pixel `i` of the pass on the centre of the frame's texel
/// `(i - shift) * divisor + origin`, for a frame of `frame_width x frame_height`;
/// `shift` is 1 for the texels of a block past its middle (`origin >= divisor
/// / 2`, `texture_feedback_texel`) and 0 before it. The pass attaches the frame's
/// depth (read-only), so the attachment is the frame's size and the viewport
/// takes the part of it the pass draws in. It never starts before the
/// attachment's corner nor ends past its far edge, which is all WebGPU allows
/// of a viewport (`x, y >= 0`, inside the attachment): the sub-texel offset
/// moves it forward, and a pixel whose texel falls before the frame draws nothing.
pub fn viewport_for(
    layout: FeedbackLayout,
    frame_width: u32,
    frame_height: u32,
    origin: [u32; 2],
) -> [f32; 4] {
    let block = layout.divisor as f32;
    let (width, height) = (frame_width as f32 / block, frame_height as f32 / block);
    let offset = |texel: u32, frame: f32, size: f32| {
        let moved = if texel >= (layout.divisor / 2).max(1) {
            layout.divisor
        } else {
            0
        };
        let wanted = 0.5 - ((texel as f32 - moved as f32) + 0.5) / block;
        // Inside the attachment, whatever the frame's size (a frame a few
        // pixels across with a large block).
        wanted.clamp(0.0, (frame - size).max(0.0))
    };
    [
        offset(origin[0], frame_width as f32, width),
        offset(origin[1], frame_height as f32, height),
        width,
        height,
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

/// One eye's depth of a frame whose depth is a layer array (single-pass
/// stereo): a plain 2D view of layer `eye`. It is both the pass's attachment
/// (a pass that is not multiview attaches one layer) and the guard's
/// `texture_feedback_depth` (a 2D binding), so the guard needs no array form.
/// A one-layer depth gives its only layer for eye 0.
pub fn eye_depth_view(depth: &wgpu::Texture, eye: u32) -> wgpu::TextureView {
    depth.create_view(&wgpu::TextureViewDescriptor {
        label: Some("Texture feedback eye depth"),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: eye.min(depth.depth_or_array_layers().saturating_sub(1)),
        array_layer_count: Some(1),
        ..Default::default()
    })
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

/// What a feedback pass reports to the host: that it encoded draws. A frame is
/// measured only when at least one pass did ([`crate::TextureDemandPort::measurements`]);
/// a pass that returns early (nothing to draw, a pipeline still compiling, not
/// a frame it runs in) does not count, so the host never reads an empty buffer
/// as "nothing is needed".
#[derive(Clone)]
pub struct FeedbackFrame {
    drawn: Arc<std::sync::atomic::AtomicU64>,
    /// Whether the table's layout mismatch has been logged.
    mismatch_logged: Arc<std::sync::atomic::AtomicBool>,
    layout: FeedbackLayout,
}

impl FeedbackFrame {
    pub(crate) fn new(
        drawn: &Arc<std::sync::atomic::AtomicU64>,
        mismatch_logged: &Arc<std::sync::atomic::AtomicBool>,
        layout: FeedbackLayout,
    ) -> Self {
        Self {
            drawn: drawn.clone(),
            mismatch_logged: mismatch_logged.clone(),
            layout,
        }
    }

    /// A pass encoded draws this frame.
    pub fn note_drawn(&self) {
        self.drawn.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Log, once per table, that a pass drew at 1/`pass` of the frame.
    fn log_mismatch(&self, pass: u32) {
        if !self
            .mismatch_logged
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            let table = self.layout.divisor;
            log::error!(
                "a texture feedback pass drew at 1/{pass} of the frame while the texture feedback \
                 settings ask for 1/{table}: its viewport and footprint do not match the guard, so \
                 it measures wrong levels. A kind's pass takes the resolution from \
                 `helio_mats::FeedbackLayout` (`BuildEnv::setting`)."
            );
        }
    }

    /// The layout the table was made with.
    pub fn layout(&self) -> FeedbackLayout {
        self.layout
    }
}

/// Whether a feedback pass skips this frame, before it opens a render pass: the
/// table says it is not a render the passes run in (the cadence, or the
/// feedback is off), or the frame is a multiview one (a two-layer depth array).
///
/// A multiview frame is skipped because the drawers have no camera for an eye
/// but the first: every shader reads `cameras[0]` (the camera buffer holds
/// both eyes, 400 bytes apart, which a binding cannot offset to) and no pass
/// selects by `view_index`, and Helio's single-pass stereo is not run by any
/// host (`render_xr` draws an eye at a time into a one-layer depth, and the
/// headset session draws each eye with a renderer of its own, so each has its
/// own table, clock and demand: the passes measure there as in a mono frame).
/// What a multiview frame needs once the shading passes pick a camera per view
/// is built: [`FeedbackClock::advance_eyes`] sweeps the eyes and
/// [`eye_depth_view`] reads a layer (`.agents/TEXTURE_STREAMING_PLAN.md`, M-1).
///
/// `depth` is the frame's depth texture where the pass has it. A frame without
/// a table runs (the stand-in table's origin is active).
pub fn skips(depth: Option<&wgpu::Texture>, table: Option<&crate::table::MaterialTable>) -> bool {
    if depth.is_some_and(|depth| depth.depth_or_array_layers() > 1) {
        return true;
    }
    table.is_some_and(|table| !is_active(table.feedback_origin))
}

/// Tells the host a feedback pass of `table`'s frame drew (a no-op where no
/// materials table is published: nothing reads the demand then). `divisor`
/// is the resolution the pass drew at ([`FeedbackLayout::divisor`]): a pass
/// whose resolution is not the table's has a viewport and a footprint that do
/// not match the guard's texel, which measures the wrong levels, so it is
/// logged as an error once.
pub fn note_drawn_at(table: Option<&crate::table::MaterialTable>, divisor: u32) {
    if let Some(table) = table {
        let frame = &table.frame;
        if frame.layout.divisor != divisor {
            frame.log_mismatch(divisor);
        }
        frame.note_drawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layouts() -> impl Iterator<Item = FeedbackLayout> {
        DIVISORS
            .iter()
            .map(|divisor| FeedbackLayout::new(true, *divisor))
    }

    #[test]
    fn the_defaults_are_the_constants() {
        let layout = FeedbackLayout::default();
        assert_eq!((layout.enabled, layout.divisor), (true, 4));
        assert_eq!(DECIMATE, 4);
        let config = FeedbackConfig::default();
        assert_eq!(config.period, PERIOD);
        assert_eq!(PERIOD, 1);
        assert_eq!((config.share, SHARE), (SHARE, 4));
        assert_eq!(config.pattern, SamplePattern::Bayer);
        assert_eq!(config.depth_epsilon, 1.0e-5);
        assert_eq!(config.depth_slope_scale, 0.5);
        assert_eq!(
            config,
            config.clamped(),
            "the defaults are inside the ranges"
        );
        // The shader reads the defaults from the params, not constants of its own.
        assert!(!crate::TEXTURE_FEEDBACK_SNIPPET.source.contains("1.0e-5"));
    }

    #[test]
    fn a_divisor_is_one_the_bayer_order_is_defined_for() {
        for asked in [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100] {
            let layout = FeedbackLayout::new(true, asked);
            assert!(
                DIVISORS.contains(&layout.divisor),
                "{asked} -> {}",
                layout.divisor
            );
            assert!(layout.divisor <= asked.max(1));
        }
    }

    #[test]
    fn the_four_by_four_order_is_the_bayer_matrix_the_pass_always_used() {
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
        for (rank, texel) in BAYER.iter().enumerate() {
            assert_eq!(
                origin(SamplePattern::Bayer, 4, rank as u64),
                *texel,
                "rank {rank}"
            );
        }
    }

    #[test]
    fn every_texel_of_a_block_is_sampled_within_a_cycle_for_every_divisor_and_pattern() {
        for pattern in [SamplePattern::Bayer, SamplePattern::Raster] {
            for layout in layouts() {
                let d = layout.divisor;
                let mut seen = std::collections::HashSet::new();
                for sample in 0..u64::from(d * d) {
                    let [x, y] = origin(pattern, d, sample);
                    assert!(x < d && y < d, "{pattern:?} {d}: ({x}, {y})");
                    assert!(
                        seen.insert((x, y)),
                        "{pattern:?} {d}: texel ({x}, {y}) twice in a cycle"
                    );
                }
                assert_eq!(origin(pattern, d, 0), origin(pattern, d, u64::from(d * d)));
            }
        }
    }

    /// The texels a stream sees: every `stride`th render from `offset`.
    fn stream_texels(
        layout: FeedbackLayout,
        config: FeedbackConfig,
        views: usize,
        view: usize,
        renders: usize,
    ) -> Vec<Option<[u32; 2]>> {
        let mut clock = FeedbackClock::default();
        let mut stream = Vec::new();
        for render in 0..renders {
            let origin = clock.advance(layout, config);
            if render % views == view {
                stream.push(is_active(origin).then_some(origin));
            }
        }
        stream
    }

    #[test]
    fn one_stream_samples_every_texel_within_a_cycle_of_runs() {
        for pattern in [SamplePattern::Bayer, SamplePattern::Raster] {
            for layout in layouts() {
                let config = FeedbackConfig {
                    pattern,
                    ..Default::default()
                };
                let cycle = layout.block_texels() as usize + 1;
                let runs: Vec<[u32; 2]> = stream_texels(layout, config, 1, 0, 4 * cycle)
                    .into_iter()
                    .flatten()
                    .collect();
                // Every window of `cycle` consecutive runs holds every texel.
                for window in runs.windows(cycle) {
                    let seen: std::collections::HashSet<_> = window.iter().collect();
                    assert_eq!(
                        seen.len() as u32,
                        layout.block_texels(),
                        "{pattern:?} {layout:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_host_that_renders_several_times_a_frame_through_one_renderer_pins_no_stream() {
        // Two eyes, three views, four: each stream, alone, reaches every texel.
        for pattern in [SamplePattern::Bayer, SamplePattern::Raster] {
            for layout in layouts() {
                let d = layout.divisor;
                for views in 2..=4usize {
                    // `divisor^2 + 1` is odd and has no factor of 2, 3 or 4 (it
                    // is 2, 5, 17, 65, 257); 65 = 5 * 13 is only pinned by a
                    // stream of every 5th or 13th render, not by an eye count.
                    if (d * d + 1) % views as u32 == 0 {
                        continue;
                    }
                    let config = FeedbackConfig {
                        pattern,
                        ..Default::default()
                    };
                    let cycle = (d * d + 1) as usize;
                    for view in 0..views {
                        let seen: std::collections::HashSet<[u32; 2]> =
                            stream_texels(layout, config, views, view, views * cycle)
                                .into_iter()
                                .flatten()
                                .collect();
                        assert_eq!(
                            seen.len() as u32,
                            d * d,
                            "{pattern:?} d={d} {views} views, view {view} reaches {}",
                            seen.len()
                        );
                    }
                }
            }
        }
    }

    /// The (origin, eye) of every run of a frame of `eyes` views.
    fn eye_runs(
        layout: FeedbackLayout,
        config: FeedbackConfig,
        eyes: u32,
        runs: usize,
    ) -> Vec<([u32; 2], u32)> {
        let mut clock = FeedbackClock::default();
        let mut out = Vec::new();
        while out.len() < runs {
            let (origin, eye) = clock.advance_eyes(layout, config, eyes);
            if is_active(origin) {
                out.push((origin, eye));
            }
        }
        out
    }

    #[test]
    fn one_eye_is_the_sweep_the_clock_always_had() {
        for pattern in [SamplePattern::Bayer, SamplePattern::Raster] {
            for layout in layouts() {
                let config = FeedbackConfig {
                    pattern,
                    ..Default::default()
                };
                let (mut mono, mut eyed) = (FeedbackClock::default(), FeedbackClock::default());
                for _ in 0..200 {
                    let (origin, eye) = eyed.advance_eyes(layout, config, 1);
                    assert_eq!(mono.advance(layout, config), origin);
                    assert_eq!(eye, 0);
                }
                // A count of zero eyes is one.
                assert_eq!(
                    FeedbackClock::default().advance_eyes(layout, config, 0).1,
                    0
                );
            }
        }
    }

    #[test]
    fn every_eye_is_measured_within_a_bounded_number_of_runs_at_every_divisor_and_eye_count() {
        for pattern in [SamplePattern::Bayer, SamplePattern::Raster] {
            for layout in layouts() {
                let config = FeedbackConfig {
                    pattern,
                    ..Default::default()
                };
                for eyes in [2u32, 3, 4, 6, 8] {
                    let cycle = (layout.block_texels() as usize + 1) * eyes as usize;
                    let runs = eye_runs(layout, config, eyes, 3 * cycle);
                    // Each group of `eyes` consecutive runs (from the first) names every eye once.
                    for group in runs.chunks_exact(eyes as usize) {
                        let named: std::collections::HashSet<u32> =
                            group.iter().map(|(_, eye)| *eye).collect();
                        assert_eq!(
                            named.len(),
                            eyes as usize,
                            "{pattern:?} {layout:?} {eyes} eyes: {group:?}"
                        );
                    }
                    // So the wait for an eye never passes `2 * eyes - 1` runs, from any run.
                    for eye in 0..eyes {
                        let mut last = None;
                        for (at, (_, named)) in runs.iter().enumerate() {
                            if *named == eye {
                                if let Some(last) = last {
                                    assert!(
                                        at - last <= 2 * eyes as usize - 1,
                                        "{layout:?} {eyes} eyes: eye {eye} waited {}",
                                        at - last
                                    );
                                }
                                last = Some(at);
                            }
                        }
                    }
                    // And every (eye, texel) pair comes within one cycle of runs, each once
                    // (the block's middle texel twice, the cycle's one repeat).
                    let mut seen = std::collections::HashMap::new();
                    for (origin, eye) in &runs[..cycle] {
                        *seen.entry((*eye, *origin)).or_insert(0u32) += 1;
                    }
                    assert_eq!(
                        seen.len() as u32,
                        eyes * layout.block_texels(),
                        "{pattern:?} {layout:?} {eyes} eyes"
                    );
                    assert!(seen.values().all(|count| *count <= 2));
                }
            }
        }
    }

    #[test]
    fn every_part_of_the_draws_is_measured_at_every_texel_for_every_eye() {
        for layout in layouts() {
            for share in 1..=MAX_SHARE {
                for eyes in [1u32, 2, 3] {
                    let config = FeedbackConfig {
                        share,
                        ..Default::default()
                    };
                    let cycle = FeedbackClock::slice_cycle(layout, share, eyes);
                    let runs = (layout.block_texels() + 1) * eyes * cycle;
                    let all = (layout.block_texels() * eyes * share) as usize;
                    // One stream, and one that sees every second run.
                    for every in [1u32, 2] {
                        if every == 2 && eyes == 2 {
                            // The eyes' own sweep pairs with every second run.
                            continue;
                        }
                        let mut clock = FeedbackClock::default();
                        let mut seen = std::collections::HashSet::new();
                        for run in 0..runs * every {
                            let (texel, eye) = clock.advance_eyes(layout, config, eyes);
                            let slice = clock.slice(layout, config, eyes);
                            assert!(slice.of == share && slice.index < share);
                            if run % every == 0 {
                                seen.insert((texel, eye, slice.index));
                            }
                        }
                        let what = format!("{layout:?}, share {share}, {eyes} eyes, every {every}");
                        // An odd divisor's sweep is even: a stream of every
                        // second run meets half its texels at any share.
                        if every == 1 || (layout.block_texels() + 1) % 2 == 1 {
                            assert_eq!(seen.len(), all, "{what}");
                        }
                    }
                }
            }
        }
        assert_eq!(
            FeedbackClock::slice_cycle(FeedbackLayout::default(), SHARE, 1),
            5
        );
    }

    #[test]
    fn a_consumer_of_every_second_to_fourth_run_is_never_pinned_to_one_eye() {
        for layout in layouts() {
            for eyes in [2u32, 3, 4] {
                let runs = eye_runs(layout, FeedbackConfig::default(), eyes, 64 * eyes as usize);
                for stride in [2usize, 3, 4] {
                    // A consumer whose stride is a multiple of the whole cycle of runs sees one position by
                    // construction (the same limit the texels have): a divisor of 1 with two eyes is 4 runs.
                    if stride % ((layout.block_texels() as usize + 1) * eyes as usize) == 0 {
                        continue;
                    }
                    let named: std::collections::HashSet<u32> = runs
                        .iter()
                        .step_by(stride)
                        .take(4 * eyes as usize)
                        .map(|(_, eye)| *eye)
                        .collect();
                    assert!(
                        named.len() >= 2,
                        "{layout:?} {eyes} eyes, every {stride}th run: {named:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn eyes_follow_the_cadence_like_texels_do() {
        // The eye counter is the run counter: a render the cadence skips moves neither.
        let layout = FeedbackLayout::default();
        let config = FeedbackConfig {
            period: 3,
            ..Default::default()
        };
        let mut clock = FeedbackClock::default();
        let named: Vec<u32> = (0..400)
            .filter_map(|_| {
                let (origin, eye) = clock.advance_eyes(layout, config, 2);
                is_active(origin).then_some(eye)
            })
            .collect();
        let expected: Vec<u32> = eye_runs(layout, FeedbackConfig::default(), 2, named.len())
            .into_iter()
            .map(|(_, eye)| eye)
            .collect();
        assert_eq!(named, expected);
    }

    #[test]
    fn the_pass_runs_every_period_and_a_stream_of_every_kth_render_is_never_starved() {
        for period in [1u32, 2, 3, 4, 5, 8, 16, 64] {
            let config = FeedbackConfig {
                period,
                ..Default::default()
            };
            let layout = FeedbackLayout::default();
            let renders = 20_000usize;
            let mut clock = FeedbackClock::default();
            let active: Vec<bool> = (0..renders)
                .map(|_| is_active(clock.advance(layout, config)))
                .collect();
            let runs = active.iter().filter(|a| **a).count();
            // One run per `period` renders (the gate's wrap adds one in nine cycles).
            let expected = renders as f64 / f64::from(period);
            assert!(
                (runs as f64) >= expected * 0.99 && (runs as f64) <= expected * 1.15,
                "period {period}: {runs} runs of {renders}, expected about {expected}"
            );
            assert_eq!(clock.runs() as usize, runs);
            assert_eq!(clock.renders() as usize, renders);
            // No stream (an eye of two, three or four) is starved.
            for views in 2..=4usize {
                for view in 0..views {
                    let own: usize = active
                        .iter()
                        .skip(view)
                        .step_by(views)
                        .filter(|a| **a)
                        .count();
                    assert!(
                        own as f64 >= runs as f64 / views as f64 * 0.5,
                        "period {period}, {views} views: view {view} ran {own} of {runs}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_clock_does_not_depend_on_a_hosts_frame_number() {
        // A stepped and a skipped host counter: the table counts its own renders.
        let layout = FeedbackLayout::default();
        let config = FeedbackConfig {
            period: 2,
            ..Default::default()
        };
        let (mut stepped, mut skipped) = (FeedbackClock::default(), FeedbackClock::default());
        for _ in 0..100 {
            assert_eq!(
                stepped.advance(layout, config),
                skipped.advance(layout, config)
            );
        }
    }

    #[test]
    fn off_runs_nothing_and_counts_no_run() {
        let mut clock = FeedbackClock::default();
        for _ in 0..40 {
            assert!(!is_active(clock.advance(
                FeedbackLayout::new(false, 4),
                FeedbackConfig::default()
            )));
        }
        assert_eq!(clock.runs(), 0);
        assert!(!is_active(INACTIVE));
    }

    #[test]
    fn the_viewport_lines_pixel_centres_up_with_texel_centres_and_never_leaves_the_attachment() {
        // Frame sizes: round, odd, tiny and a VR eye's.
        for layout in layouts() {
            let d = layout.divisor;
            for (width, height) in [
                (1920u32, 1080u32),
                (1921, 1079),
                (7, 5),
                (3, 3),
                (2160, 2160),
                (64, 64),
                (1, 1),
                (2, 3),
            ] {
                // Every origin of the block, in both axes (all 16 of a block of 4).
                for ox in 0..d {
                    for oy in 0..d {
                        let origin = [ox, oy];
                        let [x, y, w, h] = viewport_for(layout, width, height, origin);
                        assert_eq!((w, h), (width as f32 / d as f32, height as f32 / d as f32));
                        // WebGPU: x, y >= 0 and the viewport inside the (frame-sized) attachment.
                        assert!(
                            x >= 0.0 && y >= 0.0,
                            "{width}x{height} d={d} {origin:?}: origin ({x}, {y})"
                        );
                        assert!(
                            x + w <= width as f32 + 1e-3 && y + h <= height as f32 + 1e-3,
                            "{width}x{height} d={d} {origin:?}: ({x}, {y}, {w}, {h})"
                        );
                        // Where the frame is large enough not to clamp, pixel 7's
                        // centre, taken back to the frame's pixels, is its texel's centre.
                        if width >= 64 && height >= 64 {
                            let shift =
                                |texel: u32| if texel >= (d / 2).max(1) { 1.0 } else { 0.0 };
                            let centre = |offset: f32, texel: u32| {
                                (7.5 - offset) * d as f32
                                    - ((7.0 - shift(texel)) * d as f32 + texel as f32)
                            };
                            assert!((centre(x, ox) - 0.5).abs() < 1e-4, "d={d} x of {origin:?}");
                            assert!((centre(y, oy) - 0.5).abs() < 1e-4, "d={d} y of {origin:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn config_values_outside_their_ranges_are_brought_in_and_what_is_not_a_number_is_the_default() {
        let wild = FeedbackConfig {
            period: 0,
            share: 0,
            pattern: SamplePattern::Raster,
            depth_epsilon: -1.0,
            depth_slope_scale: 99.0,
        }
        .clamped();
        assert_eq!((wild.period, wild.share), (1, 1));
        assert_eq!((wild.depth_epsilon, wild.depth_slope_scale), (1.0e-7, 4.0));
        let nan = FeedbackConfig {
            depth_epsilon: f32::NAN,
            depth_slope_scale: f32::INFINITY,
            period: 1000,
            ..Default::default()
        }
        .clamped();
        assert_eq!(
            (nan.period, nan.depth_epsilon, nan.depth_slope_scale),
            (MAX_PERIOD, DEPTH_EPSILON, DEPTH_SLOPE_SCALE)
        );
    }

    #[test]
    fn a_frame_is_measured_only_when_a_pass_drew() {
        let port = crate::TextureDemandPort::default();
        let drawn = port.counter();
        // Frames the passes are active in, whether or not one encoded a draw (no
        // pass registered, nothing to draw, a pipeline still compiling): not a
        // measurement.
        assert_eq!(port.measurements(), 0);
        let logged = Default::default();
        let frame = FeedbackFrame::new(&drawn, &logged, FeedbackLayout::default());
        frame.note_drawn();
        assert_eq!(port.measurements(), 1);
        frame.note_drawn();
        assert_eq!(port.measurements(), 2);
    }

    #[test]
    fn the_params_are_the_wgsl_struct() {
        assert_eq!(std::mem::size_of::<TextureFeedbackParams>(), 32);
        let params = TextureFeedbackParams::new(
            [2, 2],
            FeedbackLayout::default(),
            FeedbackConfig::default(),
        );
        assert_eq!(params.origin, [2, 2]);
        assert_eq!(params.decimate, 4);
        assert_eq!(
            (params.depth_epsilon, params.depth_slope_scale),
            (1.0e-5, 0.5)
        );
        // The WGSL declares the same fields in the same order.
        let wgsl = include_str!("../shaders/texture_feedback_params.wgsl");
        let fields = [
            "origin: vec2<u32>",
            "decimate: u32",
            "_pad0: u32",
            "depth_epsilon: f32",
            "depth_slope_scale: f32",
            "_pad1: vec2<u32>",
        ];
        let mut at = wgsl
            .find("struct TextureFeedbackParams")
            .expect("the struct");
        for field in fields {
            let found = wgsl[at..]
                .find(field)
                .unwrap_or_else(|| panic!("`{field}` after byte {at}"));
            at += found + field.len();
        }
    }
}

/// The bind groups of a feedback pass (or of any pass that binds the frame's
/// depth beside the table), one per frame depth it was given: a host that
/// renders two views through one pass (an eye each, a reflection) alternates
/// between depths, and a single slot would build a bind group every frame.
/// `epoch` is what every entry shares (the table's version, the material
/// rows' epoch): when it moves the entries are dropped, so a replaced texture
/// is not kept alive by a group nobody will bind again.
#[derive(Debug)]
pub struct DepthGroups<E, K, V> {
    epoch: Option<E>,
    entries: Vec<(K, V)>,
}

impl<E, K, V> Default for DepthGroups<E, K, V> {
    fn default() -> Self {
        Self {
            epoch: None,
            entries: Vec::new(),
        }
    }
}

/// The depths a [`DepthGroups`] remembers: the main view, a mirror, two eyes.
pub const DEPTH_GROUPS: usize = 4;

impl<E: PartialEq, K: PartialEq, V: Clone> DepthGroups<E, K, V> {
    /// The group made for `key` in `epoch`, if there is one.
    pub fn get(&mut self, epoch: E, key: &K) -> Option<V> {
        if self.epoch.as_ref() != Some(&epoch) {
            self.entries.clear();
            self.epoch = Some(epoch);
            return None;
        }
        self.entries
            .iter()
            .find(|(held, _)| held == key)
            .map(|(_, group)| group.clone())
    }

    /// Remembers the group made for `key` (the oldest goes past
    /// [`DEPTH_GROUPS`]).
    pub fn insert(&mut self, epoch: E, key: K, group: V) {
        if self.epoch.as_ref() != Some(&epoch) {
            self.entries.clear();
            self.epoch = Some(epoch);
        }
        if self.entries.len() >= DEPTH_GROUPS {
            self.entries.remove(0);
        }
        self.entries.push((key, group));
    }

    /// Entries held.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod depth_group_tests {
    use super::*;

    #[test]
    fn two_depths_alternating_build_two_groups_and_no_more() {
        let mut groups: DepthGroups<(u64, u64), u32, String> = DepthGroups::default();
        let mut built = 0;
        for frame in 0..20u32 {
            let depth = frame % 2;
            if groups.get((1, 1), &depth).is_none() {
                built += 1;
                groups.insert((1, 1), depth, format!("group {depth}"));
            }
        }
        assert_eq!(built, 2, "one build per depth, not one per frame");
        assert_eq!(groups.get((1, 1), &1).as_deref(), Some("group 1"));
    }

    #[test]
    fn a_new_epoch_drops_every_group_and_the_oldest_goes_past_the_limit() {
        let mut groups: DepthGroups<u64, u32, u32> = DepthGroups::default();
        for depth in 0..=DEPTH_GROUPS as u32 {
            assert!(groups.get(1, &depth).is_none());
            groups.insert(1, depth, depth);
        }
        assert_eq!(groups.len(), DEPTH_GROUPS);
        assert!(groups.get(1, &0).is_none(), "the oldest went");
        assert!(groups.get(1, &(DEPTH_GROUPS as u32)).is_some());
        assert!(groups.get(2, &1).is_none(), "the epoch moved");
        assert!(groups.is_empty(), "and took every group with it");
    }
}
