//! The materials' texture demand, on the host: the per-renderer part that gives
//! a renderer's material texture table a demand port and reads the demand its
//! shaders recorded back (`helio_mats::TextureDemandPort`,
//! `material_surface.wgsl`'s `texture_demand_note`).
//!
//! The Helio feature builds the table (and its demand buffer) inside the
//! renderer's graph; this part makes the port the table publishes the buffer
//! to (a setting of the renderer's config) and keeps the one scene derivation
//! that, each frame, hands the buffer to the engine's kind-agnostic feedback
//! (`engine_backend::scene::texture_demand_feedback`): read back what the last
//! frames measured and submit it to the texture residency, then copy the frame
//! just drawn and reset the buffer for the one about to be.
//!
//! The same part is the reader of the live feedback settings
//! (`materials_component::TEXTURE_FEEDBACK_SETTINGS`): a [`pulsar_settings::project::Watch`]
//! on the group's owner tells the derivation, with one atomic load a frame,
//! that something changed, and only then are the values read and handed to the
//! table through the port ([`FeedbackSettings`]).

use std::any::Any;
use std::sync::Arc;

use engine_backend::scene::texture_demand_feedback::{
    DemandEncoding, TextureDemandFeedback, TileRegion, live_ids,
};
use engine_backend::subsystems::render::helio_renderer::RenderHostPart;
use helio_core::{SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_mats::TextureDemandPort;
use pulsar_scenedb::gpu::GpuMirrorHandle;

/// How the materials' shaders encode an id's demand word.
pub(crate) const ENCODING: DemandEncoding = DemandEncoding {
    unseen: helio_mats::TEXTURE_DEMAND_UNSEEN,
    vacant: helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
    bias: helio_mats::TEXTURE_DEMAND_BIAS,
};

/// The live feedback settings, read when the project changes them.
pub(crate) struct FeedbackSettings {
    watch: pulsar_settings::project::Watch,
    /// How many times the values were read from the database (the first read
    /// and one per change).
    reads: u64,
}

/// What a read of the settings gives: the table's live values and the host's
/// readback ring depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FeedbackValues {
    pub config: helio_mats::FeedbackConfig,
    pub ring_depth: usize,
}

impl FeedbackSettings {
    pub(crate) fn new(config: &engine_state::settings::ConfigManager) -> Self {
        Self {
            watch: pulsar_settings::project::Watch::new(
                config,
                materials_component::TEXTURE_FEEDBACK_SETTINGS.key,
            ),
            reads: 0,
        }
    }

    /// The values, when the project changed them since the last call (and the
    /// first time): one atomic load otherwise.
    pub(crate) fn poll(
        &mut self,
        read: impl FnOnce() -> helio_settings_resolved::Resolved,
    ) -> Option<FeedbackValues> {
        if !self.watch.take() {
            return None;
        }
        self.reads += 1;
        let settings = read();
        Some(FeedbackValues {
            config: materials_component::texture_feedback_config(&settings),
            ring_depth: materials_component::texture_feedback_ring_depth(&settings),
        })
    }

    #[cfg(test)]
    pub(crate) fn reads(&self) -> u64 {
        self.reads
    }
}

use helio::helio_settings as helio_settings_resolved;

/// The project's feedback values now.
fn resolved() -> helio_settings_resolved::Resolved {
    engine_backend::subsystems::render::helio_renderer::project_settings::resolved(
        &materials_component::TEXTURE_FEEDBACK_SETTINGS,
    )
}

/// The tile request bitmap at the end of `demand` (`tile_words` of it, none where the tiled read is not
/// compiled in) and the prefix of it the device's tile pool can have set (`table_words_in_use` page-table
/// words, a bit each). `None` where there is no bitmap; a bitmap with no tiled texture yet is a region of 0 words (the id words still end
/// at its offset, and nothing of it is copied or reset).
fn tile_region(
    demand: &wgpu::Buffer,
    tile_words: u32,
    table_words_in_use: u32,
) -> Option<TileRegion> {
    if tile_words == 0 {
        return None;
    }
    let offset = demand.size().checked_sub(u64::from(tile_words) * 4)?;
    Some(TileRegion {
        offset,
        words: table_words_in_use.div_ceil(32).min(tile_words),
    })
}

/// One renderer's part: its demand port.
pub(crate) struct MaterialsHostPart {
    port: TextureDemandPort,
}

impl MaterialsHostPart {
    pub(crate) fn new() -> Self {
        Self {
            port: TextureDemandPort::default(),
        }
    }
}

impl RenderHostPart for MaterialsHostPart {
    fn configure(&mut self, mut config: helio::RendererConfig) -> helio::RendererConfig {
        // The table the feature builds publishes its demand buffer here.
        config.features.insert(self.port.clone());
        config
    }

    fn derivations(
        &mut self,
        _device: &Arc<wgpu::Device>,
        mirror: &GpuMirrorHandle,
    ) -> Vec<Box<dyn SceneDerivation>> {
        vec![Box::new(TextureDemand {
            copied: 0,
            mirror: mirror.clone(),
            live: LiveFeedback::new(self.port.clone()),
            settings: FeedbackSettings::new(engine_state::settings::global_config()),
        })]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// How many frames an id the scene's texture store released waits before it can name
/// another texture: longer than a word written for the old texture can still be in
/// flight, which is the feedback's period (renders between measurements) and its
/// readback ring, with a margin for the copy and the map. Only ever raised: the store
/// may be shown by other renderers whose rings are deeper.
fn raise_id_quarantine(mirror: &GpuMirrorHandle, values: FeedbackValues) {
    const MARGIN: u32 = 4;
    let wanted = values
        .config
        .period
        .max(1)
        .saturating_add(values.ring_depth as u32)
        .saturating_add(MARGIN);
    if let Some(store) = mirror.texture_store() {
        if let Ok(mut store) = store.write() {
            if store.id_quarantine() < wanted {
                store.set_id_quarantine(wanted);
            }
        }
    }
}

/// The derivation that runs the feedback each frame, before the graph draws.
struct TextureDemand {
    /// The port's measurement count at the last copy: a frame without feedback
    /// passes drawing (not a render they run in, no pass in the preset, a pipeline
    /// still compiling, nothing to draw) wrote nothing, and is not copied.
    copied: u64,
    mirror: GpuMirrorHandle,
    live: LiveFeedback,
    settings: FeedbackSettings,
}

/// What a change of the project's feedback settings reaches: the port (the
/// table's live values) and the readback ring.
struct LiveFeedback {
    port: TextureDemandPort,
    feedback: TextureDemandFeedback,
    /// The readback ring depth `feedback` was made with (`None` until the
    /// settings were read).
    ring_depth: Option<usize>,
}

impl LiveFeedback {
    fn new(port: TextureDemandPort) -> Self {
        Self {
            port,
            feedback: TextureDemandFeedback::new("Material texture demand readback", ENCODING),
            ring_depth: None,
        }
    }

    /// Applies a change: the table's live values through the port, and a ring of
    /// the new depth (the measurements in flight in the old one are dropped:
    /// the next run measures again).
    fn apply(&mut self, values: FeedbackValues) {
        self.port.set_config(values.config);
        if self.ring_depth != Some(values.ring_depth) {
            self.feedback = TextureDemandFeedback::with_ring_depth(
                "Material texture demand readback",
                ENCODING,
                values.ring_depth,
            );
            self.ring_depth = Some(values.ring_depth);
        }
    }
}

impl SceneDerivation for TextureDemand {
    fn name(&self) -> &'static str {
        "materials.texture_demand"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        if let Some(values) = self.settings.poll(resolved) {
            self.live.apply(values);
            raise_id_quarantine(&self.mirror, values);
        }
        // The residency learns first what the last finished copy measured
        // (its report is the residency's own to log). A copy exists only for a
        // frame a feedback pass drew in, so a frame that measured nothing
        // submits nothing and does not tick the feedback clock.
        let _ = self.live.feedback.poll_and_submit(&self.mirror);
        // What the shading frames wanted of the tiled textures (the bitmap copy of a frame some frames ago):
        // the tile residency reads those tiles next.
        let _ = self
            .live
            .feedback
            .poll_tile_requests_and_submit(&self.mirror);
        let Some(demand) = self.live.port.buffer() else {
            return SceneDerivationOutput::default();
        };
        let measured = self.live.port.measurements();
        if measured == self.copied {
            return SceneDerivationOutput::default();
        }
        let ids = live_ids(&self.mirror);
        let tiles = tile_region(
            &demand,
            self.live.port.tile_words(),
            helio_component::texture_tiles::table_words_in_use(&self.mirror),
        );
        let recorded = self
            .live
            .feedback
            .record_with_tiles(ctx.device, encoder, &demand, ids, tiles);
        if recorded {
            self.copied = measured;
        }
        SceneDerivationOutput {
            recorded,
            ..Default::default()
        }
    }

    fn after_submit(&mut self) {
        self.live.feedback.after_submit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_state::settings::{ConfigManager, NS_PROJECT};

    /// The project's `texture_feedback` owner, registered from the group the
    /// way the editor's project settings do (`pulsar_settings::project::rendering`).
    fn config_with_the_owner() -> ConfigManager {
        let config = ConfigManager::new();
        let mut schema = engine_state::settings::NamespaceSchema::new("Texture Feedback", "test");
        for setting in materials_component::TEXTURE_FEEDBACK_SETTINGS.settings {
            let default = pulsar_settings::project::rendering::config_value(&setting.default);
            schema = schema.setting(
                setting.key,
                engine_state::settings::SchemaEntry::new("", default),
            );
        }
        config
            .register(
                NS_PROJECT,
                materials_component::TEXTURE_FEEDBACK_SETTINGS.key,
                schema,
            )
            .expect("registers");
        config
    }

    fn resolved_from(config: &ConfigManager) -> helio_settings_resolved::Resolved {
        materials_component::TEXTURE_FEEDBACK_SETTINGS.resolve(|key| {
            config
                .get(
                    NS_PROJECT,
                    materials_component::TEXTURE_FEEDBACK_SETTINGS.key,
                    key,
                )
                .ok()
                .and_then(pulsar_settings::project::rendering::helio_value)
        })
    }

    #[test]
    fn the_host_ring_depth_default_is_the_hosts() {
        let defaults = materials_component::TEXTURE_FEEDBACK_SETTINGS.defaults();
        assert_eq!(
            materials_component::texture_feedback_ring_depth(&defaults),
            engine_backend::scene::texture_demand_feedback::DEMAND_RING
        );
    }

    /// The hot path: the settings are read when they change, never per frame.
    #[test]
    fn twenty_thousand_frames_read_the_database_once_and_a_change_reads_it_once_more() {
        let config = config_with_the_owner();
        let mut settings = FeedbackSettings::new(&config);
        let first = settings.poll(|| resolved_from(&config));
        assert_eq!(
            first.map(|values| values.config),
            Some(helio_mats::FeedbackConfig::default()),
            "the first frame reads the saved values"
        );
        for _ in 0..20_000 {
            assert!(
                settings
                    .poll(|| panic!("read the database on an idle frame"))
                    .is_none()
            );
        }
        assert_eq!(settings.reads(), 1);
        config
            .owner_handle(
                NS_PROJECT,
                materials_component::TEXTURE_FEEDBACK_SETTINGS.key,
            )
            .expect("registered")
            .set("period_frames", 4.0_f64)
            .expect("set");
        let changed = settings
            .poll(|| resolved_from(&config))
            .expect("a change is read");
        assert_eq!(changed.config.period, 4);
        assert!(settings.poll(|| panic!("read twice")).is_none());
        assert_eq!(settings.reads(), 2);
    }

    #[test]
    fn a_change_of_the_ring_depth_makes_a_ring_of_that_depth_and_the_port_gets_the_live_values() {
        let port = TextureDemandPort::default();
        let mut live = LiveFeedback::new(port.clone());
        let values = FeedbackValues {
            config: helio_mats::FeedbackConfig {
                period: 3,
                share: 2,
                pattern: helio_mats::SamplePattern::Raster,
                depth_epsilon: 1.0e-4,
                depth_slope_scale: 1.0,
            },
            ring_depth: 7,
        };
        live.apply(values);
        assert_eq!(port.config(), values.config);
        assert_eq!(live.ring_depth, Some(7));
        assert_eq!(live.feedback.ring_depth(), 7);
        live.apply(FeedbackValues {
            ring_depth: 2,
            ..values
        });
        assert_eq!((live.ring_depth, live.feedback.ring_depth()), (Some(2), 2));
    }
}
