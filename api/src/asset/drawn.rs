//! What a loaded material asset is to whoever draws with it: the row of a
//! surface, the material resolved for a draw, and the interface a loaded asset
//! offers.

use std::sync::Arc;

use super::*;

use crate::{GpuMaterial, FLAG_ALPHA_BLEND, FLAG_TRANSPARENT_ONLY};
use pulsar_scenedb::gpu::GpuMirrorHandle;

impl SurfaceValues {
    /// The values as a material row, sampling `texture_slots` (base colour,
    /// normal, roughness, emissive, occlusion; [`GpuMaterial::NO_TEXTURE`]
    /// for none). `alpha < 1` selects the blended, transparent-only path
    /// (glass).
    pub fn row(&self, texture_slots: [u32; 5]) -> GpuMaterial {
        let alpha = self.alpha.clamp(0.0, 1.0);
        let mut flags = 0;
        if alpha < 1.0 {
            flags |= FLAG_ALPHA_BLEND | FLAG_TRANSPARENT_ONLY;
        }
        flags |= crate::emission_flags(self.glows(), self.emissive_lights_scene);
        // `alpha_cutoff` is not applied here: a scalar surface has no texture to cut by.
        // A graph's row applies it over the graph's base colour texture.
        if self.double_sided {
            flags |= crate::FLAG_DOUBLE_SIDED;
        }
        if self.vertex_colors {
            flags |= crate::FLAG_VERTEX_COLOR;
        }
        GpuMaterial {
            base_color: [
                self.base_color[0],
                self.base_color[1],
                self.base_color[2],
                alpha,
            ],
            emissive: [
                self.emissive[0],
                self.emissive[1],
                self.emissive[2],
                self.emissive_intensity,
            ],
            roughness_metallic: [self.roughness, self.metallic, 1.5, 0.5],
            tex_base_color: texture_slots[0],
            tex_normal: texture_slots[1],
            tex_roughness: texture_slots[2],
            tex_emissive: texture_slots[3],
            tex_occlusion: texture_slots[4],
            workflow: 0,
            flags,
            material_class: 0,
            class_params: [0.0; 4],
        }
    }
}

/// A material as one draw uses it: its row, its shading class, for a
/// compiled graph the graph's registered source
/// ([`crate::register_graph_source`]; 0 for none), and the texture data
/// ([`crate::MaterialTextureData`]) its row reads when it carries
/// [`crate::FLAG_TEXTURE_DATA`]. Whoever writes the row writes the data
/// beside it, at the same row index of [`crate::MATERIAL_TEXTURE_DATA`].
#[derive(Clone, Debug)]
pub struct ResolvedMaterial {
    pub row: GpuMaterial,
    pub material_class: u32,
    pub graph_hash: u64,
    /// `Some` exactly when `row` carries [`crate::FLAG_TEXTURE_DATA`].
    pub texture_data: Option<crate::MaterialTextureData>,
    /// A graph material's textures, one handle per texture it samples in its
    /// own order (empty for any other material). Whoever writes the row stores
    /// the list in [`crate::MATERIAL_GRAPH_TEXTURES`] and its start in
    /// `texture_data`.
    pub graph_textures: Vec<u32>,
}

impl ResolvedMaterial {
    /// `surface` drawn as the default class.
    pub fn surface(surface: &SurfaceValues) -> Self {
        Self {
            row: surface.row([GpuMaterial::NO_TEXTURE; 5]),
            material_class: crate::MATERIAL_CLASS_DEFAULT,
            graph_hash: 0,
            texture_data: None,
            graph_textures: Vec::new(),
        }
    }
}

/// A material as a still picture made without a scene draws it (a
/// thumbnail): what of it can be shown without running its shader.
#[derive(Clone, Debug, PartialEq)]
pub struct StillSurface {
    /// The image its base colour is read from, `None` for a plain colour.
    pub texture: Option<std::path::PathBuf>,
    /// How the mesh UV reads `texture`.
    pub transform: crate::TextureTransform,
    /// Linear RGB multiplying the texture (the colour itself without one).
    pub tint: [f32; 3],
    /// Cut out where the texture's alpha is below this.
    pub alpha_cutoff: Option<f32>,
}

/// What a loaded material asset offers whoever draws with it.
pub trait MaterialAsset: Send + Sync {
    /// The material for a draw in the scene `mirror` holds (its textures
    /// take slots in that scene's texture store), as asset `id` at content
    /// `version`. `fallback` is the drawer's own surface, for what the
    /// material leaves to it (a graph's scalar inputs). Without a mirror a
    /// material that needs one returns an error, and the drawer keeps its
    /// surface.
    fn resolve(
        &self,
        id: AssetId,
        version: u64,
        mirror: Option<&GpuMirrorHandle>,
        fallback: &SurfaceValues,
    ) -> Result<ResolvedMaterial, String>;

    /// What the material's appearance is made of, for derived data that has
    /// to be redone when it changes (a mesh impostor's atlas).
    fn inputs(&self) -> MaterialInputs;

    /// What a still picture draws it as, where its row alone
    /// ([`Self::resolve`] without a scene) does not say: a graph's. `None`:
    /// the row, or the drawer's own surface. `fallback` as in `resolve`.
    fn still(&self, _fallback: &SurfaceValues) -> Option<StillSurface> {
        None
    }

    /// Whether the material reads the frame clock (its surface animates).
    fn reads_time(&self) -> bool {
        false
    }

    /// Start bringing back what the material reads that a cache dropped
    /// (its textures), ahead of the scene that will upload it.
    fn warm(&self) {}

    /// Bytes the loaded material holds outside SceneDB's residency cache,
    /// for the cache budget.
    fn held_bytes(&self) -> usize {
        0
    }
}

/// See [`MaterialAsset::inputs`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaterialInputs {
    /// The material itself, the same on every machine.
    pub definition: Vec<u8>,
    /// The image files it samples, whose contents are part of it.
    pub files: Vec<std::path::PathBuf>,
    /// It gives off light of its own.
    pub emits: bool,
    /// What is behind it shows through it: it blends, or refracts.
    pub translucent: bool,
}

/// The payload of a [`MATERIAL_ASSET_KIND`] asset, as the plugin's loader
/// produces it ([`pulsar_scenedb::AssetView::payload`]).
#[derive(Clone)]
pub struct MaterialPayload(pub Arc<dyn MaterialAsset>);

impl std::fmt::Debug for MaterialPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MaterialPayload")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_translucent_surface_is_blended_and_transparent_only() {
        let glass = SurfaceValues {
            alpha: 0.4,
            ..Default::default()
        };
        let row = glass.row([GpuMaterial::NO_TEXTURE; 5]);
        assert_eq!(row.base_color[3], 0.4);
        assert_eq!(row.flags, FLAG_ALPHA_BLEND | FLAG_TRANSPARENT_ONLY);
        assert_eq!(SurfaceValues::default().row([0; 5]).flags, 0);
    }

    #[test]
    fn a_surface_that_does_not_light_the_scene_is_no_emitter() {
        let glow = SurfaceValues {
            emissive: [1.0, 0.5, 0.0],
            emissive_intensity: 3.0,
            ..Default::default()
        };
        let textures = [GpuMaterial::NO_TEXTURE; 5];
        assert_eq!(glow.row(textures).flags, crate::FLAG_EMITS);
        let opted_out = SurfaceValues {
            emissive_lights_scene: false,
            ..glow
        };
        let row = opted_out.row(textures);
        assert_eq!(row.flags, crate::FLAG_GLOW_ONLY);
        // It still emits what it did: only who it lights changes.
        assert_eq!(row.emissive, glow.row(textures).emissive);
        // A dark surface says nothing of emission either way.
        let dark = SurfaceValues {
            emissive_lights_scene: false,
            ..Default::default()
        };
        assert_eq!(dark.row(textures).flags, 0);
    }

    #[test]
    fn a_document_saved_without_the_switch_lights_the_scene() {
        let old: SurfaceMaterialDocument = serde_json::from_str(r#"{"version":1}"#).unwrap();
        assert!(old.values().emissive_lights_scene);
        assert!(!serde_json::to_string(&old)
            .unwrap()
            .contains("emissive_lights_scene"));
        let off: SurfaceMaterialDocument =
            serde_json::from_str(r#"{"version":1,"emissive_lights_scene":false}"#).unwrap();
        assert!(!off.values().emissive_lights_scene);
    }

    #[test]
    fn a_two_sided_surface_row_is_double_sided() {
        let leaf = SurfaceValues {
            double_sided: true,
            ..Default::default()
        };
        assert_eq!(
            leaf.row([GpuMaterial::NO_TEXTURE; 5]).flags,
            crate::FLAG_DOUBLE_SIDED
        );
    }

    /// A mesh saved before the switch existed reads as untinted, and one that is
    /// not tinted is saved as it was.
    #[test]
    fn a_surface_tinted_by_its_vertices_says_so_in_its_row() {
        let plain = SurfaceValues::default();
        let saved = serde_json::to_string(&plain).unwrap();
        assert!(!saved.contains("vertex_colors"));
        assert_eq!(
            serde_json::from_str::<SurfaceValues>(&saved).unwrap(),
            plain
        );
        let tinted = SurfaceValues {
            vertex_colors: true,
            ..plain
        };
        assert_eq!(
            tinted.row([GpuMaterial::NO_TEXTURE; 5]).flags,
            crate::FLAG_VERTEX_COLOR
        );
    }

    #[test]
    fn a_document_round_trips_its_values() {
        let values = SurfaceValues {
            base_color: [0.1, 0.2, 0.3, 1.0],
            roughness: 0.25,
            metallic: 1.0,
            emissive: [1.0, 0.5, 0.0],
            emissive_intensity: 3.0,
            alpha: 1.0,
            ..Default::default()
        };
        let document = SurfaceMaterialDocument::from(values);
        assert_eq!(document.version, 1);
        assert_eq!(document.values(), values);
    }
}
