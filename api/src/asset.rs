//! Material assets as other kinds see them: the asset kind, the scalar
//! surface values and their row, the scalar surface document, and the
//! interface a loaded material asset offers whoever draws with it.
//!
//! The materials plugin (`materials_component`) loads material assets (a
//! scalar surface document, or a shader-graph folder it compiles) and
//! registers the kind's SceneDB loader; its payload is a
//! [`MaterialPayload`]. A kind that draws with materials (a mesh's slots)
//! names material assets by id ([`MATERIAL_ASSET_KIND`]), binds the loaded
//! [`MaterialPayload`] and asks it for the row ([`MaterialAsset::resolve`]);
//! it never links the plugin. Without the plugin no loader serves the kind,
//! the asset fails to load, and the drawer keeps its own surface (a mesh's
//! imported one), as the stand-in row is the table's absence.
//!
//! As another engine's mesh components hold `UMaterialInterface`s (the material
//! module's interface, its render proxy) and never `UMaterial`'s compiler.

#[cfg(feature = "gpu")]
mod drawn;
#[cfg(feature = "gpu")]
pub use drawn::*;

use pulsar_scenedb::AssetId;
use serde::{Deserialize, Serialize};

/// The SceneDB asset kind of material assets.
pub const MATERIAL_ASSET_KIND: &str = "material";

/// The file a shader-graph material folder saves its graph in: a folder
/// holding it is a material asset.
pub const SHADER_GRAPH_FILE: &str = "shader_graph_save.json";

/// Scalar PBR surface values: a surface document's, or the surface a model
/// file's import carries (a mesh's imported surface).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceValues {
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub emissive_intensity: f32,
    pub alpha: f32,
    /// Seen from both sides (the source's glTF `doubleSided`): the row is
    /// `FLAG_DOUBLE_SIDED`. A graph material whose output does not say inherits it.
    /// Meshes imported before this field existed read false until re-imported.
    #[serde(default)]
    pub double_sided: bool,
    /// Cut out where the base colour's alpha is below this (the source's glTF
    /// `alphaMode: MASK` and `alphaCutoff`); `None`: not cut out. A graph material
    /// whose output wires no opacity mask inherits it over its base colour texture.
    #[serde(default)]
    pub alpha_cutoff: Option<f32>,
    /// Whether its emission lights the scene. `false`: it glows and is seen
    /// (also in reflections) but is no light and bounces none
    /// ([`crate::FLAG_GLOW_ONLY`]).
    // Not written when true: saved assets and derived-data keys stay as they were.
    #[serde(default = "lights", skip_serializing_if = "is_true")]
    pub emissive_lights_scene: bool,
    /// The base colour is multiplied by the mesh's vertex colours
    /// ([`crate::FLAG_VERTEX_COLOR`]): the source's colours are its look, not
    /// numbers for a material graph.
    // Not written when false, for the same reason.
    #[serde(default, skip_serializing_if = "is_false")]
    pub vertex_colors: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn lights() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

impl Default for SurfaceValues {
    fn default() -> Self {
        Self {
            base_color: [0.22, 0.15, 0.08, 1.0],
            roughness: 0.7,
            metallic: 0.0,
            emissive: [0.0; 3],
            emissive_intensity: 0.0,
            alpha: 1.0,
            double_sided: false,
            alpha_cutoff: None,
            emissive_lights_scene: true,
            vertex_colors: false,
        }
    }
}

impl SurfaceValues {
    /// Whether it gives off light of its own.
    pub fn glows(&self) -> bool {
        self.emissive_intensity > 0.0 && self.emissive.iter().any(|c| *c > 0.0)
    }
}

/// A scalar surface material document (a `.mat` file): the material asset
/// that is not a graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SurfaceMaterialDocument {
    pub version: u32,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive_color: [f32; 3],
    pub emissive_intensity: f32,
    pub alpha: f32,
    /// See [`SurfaceValues::emissive_lights_scene`].
    #[serde(skip_serializing_if = "is_true")]
    pub emissive_lights_scene: bool,
}

impl SurfaceMaterialDocument {
    /// The document version this crate reads and writes.
    pub const VERSION: u32 = 1;

    /// The document's surface values.
    pub fn values(&self) -> SurfaceValues {
        SurfaceValues {
            base_color: self.base_color,
            roughness: self.roughness,
            metallic: self.metallic,
            emissive: self.emissive_color,
            emissive_intensity: self.emissive_intensity,
            alpha: self.alpha,
            emissive_lights_scene: self.emissive_lights_scene,
            ..SurfaceValues::default()
        }
    }
}

impl Default for SurfaceMaterialDocument {
    fn default() -> Self {
        SurfaceValues::default().into()
    }
}

impl From<SurfaceValues> for SurfaceMaterialDocument {
    fn from(value: SurfaceValues) -> Self {
        Self {
            version: Self::VERSION,
            base_color: value.base_color,
            metallic: value.metallic,
            roughness: value.roughness,
            emissive_color: value.emissive,
            emissive_intensity: value.emissive_intensity,
            alpha: value.alpha,
            emissive_lights_scene: value.emissive_lights_scene,
        }
    }
}

/// What a material instance draws.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialSource {
    /// The material asset's SceneDB source (normalised, project-relative),
    /// or empty for none.
    pub asset: String,
    /// An explicit surface, drawn instead of any asset.
    pub surface: Option<SurfaceValues>,
    /// The surface drawn while the asset is not bound (loading, failed, no
    /// materials plugin), and the scalar inputs a graph material leaves to
    /// its user.
    pub fallback: SurfaceValues,
}

impl MaterialSource {
    /// An explicit surface.
    pub fn surface(surface: SurfaceValues) -> Self {
        Self {
            asset: String::new(),
            surface: Some(surface),
            fallback: surface,
        }
    }

    /// The asset this source draws, if it draws one.
    pub fn asset_id(&self) -> AssetId {
        if self.surface.is_some() || self.asset.is_empty() {
            AssetId::ZERO
        } else {
            AssetId::of(MATERIAL_ASSET_KIND, &self.asset)
        }
    }
}
