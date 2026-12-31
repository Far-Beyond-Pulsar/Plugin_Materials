//! The materials' Helio feature (`pulsar.materials`): the material texture
//! table.
//!
//! Every frame, before any pass runs, the table is refreshed from the
//! scene's texture store (SceneDB owns texture residency) and the materials'
//! texture data rows (`helio_mats::MATERIAL_TEXTURE_DATA`), and published as
//! [`helio_mats::MATERIAL_TABLE`]: one view per physical slot of the texture store
//! (a white texture where a slot is empty), the entry per virtual id, the material sampler and the
//! per-material texture metadata (`helio_mats::MaterialTextureTable`).
//! Every kind's drawers bind it through the materials api
//! (`MaterialBindingConfig`), and beside it the texture-demand buffer the
//! drawers' `sample_texture` writes (`helio_mats::TextureDemandPort`), so a material's texture index means the same
//! texture to a mesh, the voxel terrain, a decal or a sprite.
//!
//! How others do it: Bevy's material plugin prepares its bindless material
//! slabs in the render world before the graph runs; another engine's materials bind
//! their textures through uniform buffers the renderer refreshes per frame.
//! Here the table is the materials plugin's frame input (a
//! [`helio_core::FrameInputPublisher`]): the renderer facade knows no
//! material, and without the plugin a kind's drawer binds the stand-in
//! (`helio_mats::MaterialStandIn`: default grey PBR).
//!
//! It also owns the screen pass of specular anti-aliasing (`screen`, off
//! unless the project turns it on).
//!
//! The same feature owns the shading-cost view ([`cost`]): the one place
//! that knows the materials' light loop, drawn for the frame's
//! shader-complexity overlay mode and as a debug view.

pub mod cost;
mod screen;
mod settings;
pub use settings::{
    screen_specular_aa, specular_aa, texture_feedback_config, texture_feedback_layout,
    texture_feedback_ring_depth, ScreenSpecularAa, SPECULAR_AA_SETTINGS, TEXTURE_FEEDBACK_SETTINGS,
};

use std::sync::{Arc, RwLock};

use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Value};
use helio_core::{FrameInputContext, FrameInputPublisher, PassIo};
use helio_feature_api::{pass_node, Feature, FeatureRegistrar, NodeDescriptor};
use helio_frame_api::diagnostics::PerfOverlayMode;
use helio_frame_api::{FrameNode, Phase, Slot};
use helio_mats::{
    MaterialSampler, MaterialTable, MaterialTextureTable, TextureDemandPort, MATERIAL_TABLE,
    MATERIAL_TEXTURES,
};
use pulsar_scenedb::gpu::{GpuMirrorHandle, TextureStore};

/// The materials' feature: the texture table ([`SceneMaterialTextures`]).
pub struct MaterialsFeature;

/// Marker of [`SURFACE_PROBE`].
pub const SURFACE_PROBE_MARKER: &str = "//!use materials_surface_probe";

/// The materials' surface for the shading-cost view's test patch: the
/// default PBR surface lit through the frame's BSDF (`bsdf_eval`), the
/// reflected radiance per unit light. With the frame's `frame_surface` and
/// `frame_bsdf` snippets.
pub const SURFACE_PROBE: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(SURFACE_PROBE_MARKER, "../shaders/surface_probe.wgsl");

impl Feature for MaterialsFeature {
    fn id(&self) -> &'static str {
        "pulsar.materials"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // The shading-cost view, at the display slot before the overlay. It
        // joins the graph while the overlay mode or the debug view names it,
        // and only where a lighting model offered the tile counts it reads.
        registrar.node(
            pass_node(
                "shading_cost",
                "Output: Shading Cost",
                "Passes: Output",
                "Draws what each lit pixel costs to shade, measured on the materials' test patch.",
                |build| {
                    let counter = helio_frame_api::diagnostics::tile_counter(build.env);
                    let mode = build
                        .env
                        .setting::<PerfOverlayMode>()
                        .copied()
                        .unwrap_or_default();
                    build.graph.add_pass(Box::new(cost::ShadingCostPass::new(
                        counter,
                        mode,
                        build.env.frame.surface_format,
                        build.env.frame.render_size(),
                    )));
                    Ok(())
                },
            )
            .with_ports::<cost::CostPorts>()
            .main_only()
            .in_slot(Slot::Display, 19),
        );
        // Over the G-buffer once every surface and decal is in it.
        registrar.swappable::<screen::ScreenSpecularAaPass>();
        registrar.node(
            pass_node(
                "screen_specular_aa",
                "Geometry: Specular Anti-Aliasing",
                "Passes: Lighting",
                "Widens roughness where the surface turns within a pixel. Off unless the \
                 project's Sub-Pixel Edge Anti-Aliasing is on.",
                |build| {
                    let asked = build.env.setting::<ScreenSpecularAa>().copied();
                    if let Some(aa) = asked.unwrap_or_default().0 {
                        let pass = screen::ScreenSpecularAaPass::new(build.env.device, aa);
                        build.graph.add_pass(Box::new(pass));
                    }
                    Ok(())
                },
            )
            .with_ports::<screen::ScreenSpecularAaPorts>()
            .drawer(Phase::GBuffer, 200)
            .over_the_gbuffer(),
        );
        // The table's publisher: not a pass, the graph runs it before any.
        registrar.node(
            NodeDescriptor::new(
                TABLE_NODE,
                "Host::material_textures",
                "Host",
                "The material texture table: the scene's textures, their sampler and metadata.",
                |build| {
                    let table = SceneMaterialTextures::new(
                        build.env.device,
                        build.env.queue,
                        build.env.setting::<GpuMirrorHandle>(),
                        build.env.setting::<MaterialSampler>(),
                        build.env.setting::<TextureDemandPort>(),
                        build
                            .env
                            .setting::<helio_mats::FeedbackLayout>()
                            .copied()
                            .unwrap_or_default(),
                    );
                    build.graph.add_frame_input_publisher(Box::new(table));
                    Ok(())
                },
            )
            .with_ports::<TablePorts>()
            .once_per_frame()
            .in_slot(Slot::Prepare, -200),
        );
    }
}

/// The node kind of the table's publisher, as graphs name it.
const TABLE_NODE: &str = "host.material_textures";

/// What the publisher fills.
#[derive(Clone, Copy)]
struct TablePorts {
    table: Port<Value<MaterialTable>>,
}

impl Ports for TablePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            table: io.publish(MATERIAL_TEXTURES, MATERIAL_TABLE),
        }
    }
}

/// The material texture table kept in step with the scene from its texture store's
/// change journal: the entry of each virtual id (what turns a row's handle into a
/// physical slot) and the view of each physical slot that changed, so a frame
/// without changes does nothing and one with changes costs what changed,
/// and the materials' texture data rows (`helio_mats::MATERIAL_TEXTURE_DATA`,
/// a SceneDB column: rebound only when SceneDB reallocates it).
pub struct SceneMaterialTextures {
    scene: Option<GpuMirrorHandle>,
    store: Option<Arc<RwLock<TextureStore>>>,
    table: MaterialTextureTable,
    /// This frame's snapshot of the table.
    current: Option<MaterialTable>,
    decls: Vec<PortDecl>,
    ports: TablePorts,
}

impl SceneMaterialTextures {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: Option<&GpuMirrorHandle>,
        sampler: Option<&MaterialSampler>,
        demand: Option<&TextureDemandPort>,
        layout: helio_mats::FeedbackLayout,
    ) -> Self {
        let (decls, ports) = TablePorts::declared(Vec::new());
        Self {
            current: None,
            decls,
            ports,
            scene: scene.cloned(),
            store: scene.and_then(GpuMirrorHandle::texture_store),
            table: MaterialTextureTable::new(device, queue, sampler, demand)
                .with_feedback_layout(layout),
        }
    }
}

impl FrameInputPublisher for SceneMaterialTextures {
    fn name(&self) -> &'static str {
        "Materials: texture table"
    }

    fn update(&mut self, ctx: &FrameInputContext<'_>) -> helio_core::Result<()> {
        // Which texel of each block the kinds' feedback passes sample in this
        // render (the table counts its own renders, not the host's frames).
        self.table.begin_feedback(ctx.queue);
        if let Some(scene) = &self.scene {
            let rows = scene
                .store()
                .buffer_registry()
                .resolve(helio_mats::MATERIAL_TEXTURE_DATA.key());
            self.table
                .set_texture_data(rows.as_ref().map(|rows| (&rows.buffer, rows.epoch)));
            let lists = scene
                .store()
                .buffer_registry()
                .resolve(helio_mats::MATERIAL_GRAPH_TEXTURES.key());
            self.table
                .set_graph_textures(lists.as_ref().map(|lists| (&lists.buffer, lists.epoch)));
        }
        let Some(store) = self.store.clone() else {
            self.current = Some(self.table.snapshot());
            return Ok(());
        };
        let guard = {
            // Shared with SceneDB's texture streaming/upload side, which takes
            // the write half; a long wait here is streaming holding the store.
            helio_core::cpu_scope!("Materials: wait SceneDB texture store lock");
            store.read().map_err(|_| {
                helio_core::Error::InvalidPassConfig("SceneDB texture store lock poisoned".into())
            })?
        };
        // What changed since the last frame, from the store's journal: the entries
        // of the ids that changed and the views of the physical slots that did.
        // A frame in which the store did not change costs one comparison.
        self.table
            .sync(ctx.device, ctx.queue, &guard)
            .map_err(|message| {
                helio_core::Error::InvalidPassConfig(format!("SceneDB {message}"))
            })?;
        drop(guard);
        self.current = Some(self.table.snapshot());
        Ok(())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(table) = &self.current {
            ports.publish(self.ports.table, table.clone());
        }
    }
}
