//! The materials' public contract (`pulsar.materials`): the one crate
//! another kind reads a material concept from.
//!
//! The GPU material row and its table ([`MaterialRow`], [`MATERIALS`]), the
//! material texture table ([`MATERIAL_TEXTURES`], [`MaterialTextureBindings`],
//! the binding mode a device gets: [`MaterialBindingConfig`]) and its sampler
//! setting ([`MaterialSampler`]), the texture uploads and UV transforms
//! ([`texture`]), the PBR/BRDF evaluation and specular anti-aliasing WGSL,
//! and the Radiant material-template system ([`radiant`], [`templates`],
//! [`MaterialTemplates`]). The plugin's feature (`helio-pass-materials`)
//! publishes the texture table; the drawers of every kind read it and the
//! rows through this crate.
//!
//! The scene's material table is SceneDB's: one [`MaterialRow`] under
//! [`MATERIALS`] per material instance entity (`instance`, with the
//! `instances` feature), which kinds that draw with materials acquire; a
//! standalone host may write rows itself ([`host_rows`], `host-rows`).

pub mod asset;
#[cfg(feature = "gpu")]
pub mod compute;
#[cfg(feature = "gpu")]
pub mod cut_out_opacity;
#[cfg(feature = "gpu")]
pub mod depth_behind;
#[cfg(feature = "gpu")]
pub mod feedback;
#[cfg(feature = "host-rows")]
pub mod host_rows;
#[cfg(feature = "instances")]
pub mod instance;
pub mod light_through;
#[cfg(feature = "gpu")]
pub mod material;
#[cfg(feature = "gpu")]
pub mod parallax;
#[cfg(feature = "gpu")]
pub mod radiant;
#[cfg(feature = "gpu")]
pub mod row;
#[cfg(feature = "gpu")]
pub mod sampling;
#[cfg(feature = "gpu")]
pub mod scene_table;
#[cfg(feature = "gpu")]
pub mod shader;
#[cfg(feature = "gpu")]
pub mod table;
#[cfg(feature = "gpu")]
pub mod templates;
#[cfg(feature = "gpu")]
pub mod texture;
#[cfg(feature = "gpu")]
pub mod texture_group;
#[cfg(feature = "gpu")]
pub mod vg_alpha;

#[cfg(feature = "gpu")]
pub use compute::{MaterialProgram, MaterialPrograms};
#[cfg(feature = "gpu")]
pub use cut_out_opacity::{
    cut_out_opacity, CutOutAlpha, CutOutDetail, CutOutOpacity, CutOutPart, CutOutTest,
};
#[cfg(feature = "gpu")]
pub use feedback::{FeedbackConfig, FeedbackLayout, SamplePattern};
#[cfg(feature = "gpu")]
pub use material::{
    emission_flags, texture_demand_bytes, GpuMaterial, MaterialBindingConfig, MaterialBindingMode,
    MaterialTextureBindings, MaterialWorkflow, BINDLESS_MATERIAL_FEATURES,
    FIRST_CUSTOM_MATERIAL_CLASS, FLAG_ALPHA_BLEND, FLAG_ALPHA_TEST, FLAG_DOUBLE_SIDED, FLAG_EMITS,
    FLAG_FORWARD_SHADING, FLAG_GLOW_ONLY, FLAG_HAS_ANISOTROPY, FLAG_HAS_CLEAR_COAT,
    FLAG_HAS_CUSTOM_SHADER, FLAG_HAS_NORMAL_MAP, FLAG_HAS_SUBSURFACE, FLAG_SPECULAR_TRANSMISSION,
    FLAG_TEXTURE_DATA, FLAG_TRANSMISSIVE, FLAG_TRANSPARENT_ONLY, FLAG_VERTEX_COLOR,
    MATERIAL_CLASS_ANISOTROPIC, MATERIAL_CLASS_CLEAR_COAT, MATERIAL_CLASS_CUSTOM,
    MATERIAL_CLASS_DEFAULT, MATERIAL_CLASS_FOLIAGE, MATERIAL_CLASS_SKIN, MATERIAL_CLASS_SUBSURFACE,
    MAX_MATERIAL_TEXTURES, TEXTURE_DEMAND_BIAS, TEXTURE_DEMAND_UNSEEN, TEXTURE_DEMAND_VACANT_NAMED,
    TRANSMISSION_MAX,
};
#[cfg(feature = "gpu")]
pub use parallax::Parallax;
#[cfg(feature = "gpu")]
pub use radiant::{
    compose_program, graph_source, register_graph_source, ProgramRole, RadiantGraphRegistry,
    RadiantShaderKey, RadiantTemplate, RadiantTemplateRegistry, SharedTemplateRegistry,
};
#[cfg(feature = "gpu")]
pub use row::{MaterialGlass, MaterialRow, MATERIALS};
#[cfg(feature = "gpu")]
pub use scene_table::SCENE_TEXTURE_TABLE_SNIPPET;
#[cfg(feature = "gpu")]
pub use shader::{
    declared_demand_binding, inline_texture_demand, route_graph_texture_samples,
    try_explicit_gradients, try_without_texture_demand, without_texture_demand, ShaderPatternError,
    SpecularAa, MATERIAL_ROW_SNIPPET, MATERIAL_SNIPPETS, MATERIAL_SURFACE_SNIPPET, SPECULAR_AA,
    SPECULAR_AA_MARKER, SPECULAR_AA_SNIPPET, TEXTURE_DEMAND_SNIPPET, TEXTURE_FEEDBACK_SNIPPET,
};
#[cfg(feature = "gpu")]
pub use table::{
    create_demand_buffer, create_demand_buffer_with_tiles, create_empty_graph_textures,
    create_entry_buffer, create_feedback_buffer, create_identity_entries, demand_tile_words,
    MaterialStandIn, MaterialTable, MaterialTextureTable, TableSyncReport, TableSyncStats,
    TextureDemandPort, MATERIAL_TEXTURE_DATA_WORDS, MIN_ENTRY_IDS,
};
#[cfg(feature = "gpu")]
pub use texture::{
    MaterialTextureData, MaterialTextureSlot, TextureSamplerDesc, TextureTransform, TextureUpload,
    MATERIAL_GRAPH_TEXTURES, MATERIAL_TEXTURE_DATA,
};
#[cfg(feature = "gpu")]
pub use texture_group::SceneTextureGroup;

/// The material templates surfaces compile from (a renderer config's
/// `features`): the one registry every drawer shades a material with (the
/// G-buffer, the impostor bake and the transparent drawer, which lights the
/// same surface forward). A shared handle: a host registers templates into it
/// whenever it likes (`radiant_demo`). Without the setting the passes use the
/// built-in templates.
#[cfg(feature = "gpu")]
#[derive(Clone)]
pub struct MaterialTemplates {
    pub opaque: SharedTemplateRegistry,
}

#[cfg(feature = "gpu")]
impl Default for MaterialTemplates {
    fn default() -> Self {
        let registry = || {
            std::sync::Arc::new(std::sync::RwLock::new(
                radiant::RadiantTemplateRegistry::new(),
            ))
        };
        Self { opaque: registry() }
    }
}

/// The sampler material texture slots are read with (a renderer config's
/// `features`, read when the graph builds: set it with
/// `Renderer::set_feature`); the default sampler without.
#[cfg(feature = "gpu")]
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialSampler(pub wgpu::SamplerDescriptor<'static>);

/// Graph key of the material texture bindings (`MaterialTextureBindings`)
/// published every frame for the passes that sample material textures.
#[cfg(feature = "gpu")]
pub const MATERIAL_TEXTURES: &str = "material_textures";

/// The frame's material texture table ([`table::MaterialTable`]), filled
/// every frame by the materials plugin's publisher.
#[cfg(feature = "gpu")]
pub const MATERIAL_TABLE: helio_core::graph::ports::Contract<
    helio_core::graph::ports::Value<table::MaterialTable>,
> = helio_core::graph::ports::Contract::<helio_core::graph::ports::Value<table::MaterialTable>>::value(
    MATERIAL_TEXTURES,
    "helio_mats.material_table",
);
