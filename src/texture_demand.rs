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

use std::any::Any;
use std::sync::Arc;

use engine_backend::scene::texture_demand_feedback::{
    live_slots, DemandEncoding, TextureDemandFeedback,
};
use engine_backend::subsystems::render::helio_renderer::RenderHostPart;
use helio_core::{
    SceneDerivation, SceneDerivationContext, SceneDerivationOutput,
};
use helio_mats::TextureDemandPort;
use pulsar_scenedb::gpu::GpuMirrorHandle;

/// How the materials' shaders encode a slot's demand word.
pub(crate) const ENCODING: DemandEncoding = DemandEncoding {
    unseen: helio_mats::TEXTURE_DEMAND_UNSEEN,
    bias: helio_mats::TEXTURE_DEMAND_BIAS,
};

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
            port: self.port.clone(),
            copied: 0,
            mirror: mirror.clone(),
            feedback: TextureDemandFeedback::new("Material texture demand readback", ENCODING),
        })]
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// The derivation that runs the feedback each frame, before the graph draws.
struct TextureDemand {
    port: TextureDemandPort,
    /// The port's measurement count at the last copy: a frame without feedback passes
    /// (`helio_mats::feedback::PERIOD`) wrote nothing, and is not copied.
    copied: u64,
    mirror: GpuMirrorHandle,
    feedback: TextureDemandFeedback,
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
        // The residency learns first what the last finished copy measured
        // (its report is the residency's own to log).
        let _ = self.feedback.poll_and_submit(&self.mirror);
        let Some(demand) = self.port.buffer() else {
            return SceneDerivationOutput::default();
        };
        let measured = self.port.measurements();
        if measured == self.copied {
            return SceneDerivationOutput::default();
        }
        let slots = live_slots(&self.mirror);
        let recorded = self.feedback.record(
            ctx.device,
            ctx.queue,
            encoder,
            &demand,
            slots,
            &self.mirror,
        );
        if recorded {
            self.copied = measured;
        }
        SceneDerivationOutput {
            recorded,
            ..Default::default()
        }
    }

    fn after_submit(&mut self) {
        self.feedback.after_submit();
    }
}
