//! Material assets (SceneDB#84): a scalar surface document
//! ([`SurfaceMaterialDocument`] JSON) or a shader-graph folder
//! ([`SHADER_GRAPH_FILE`], with the textures it samples).
//!
//! The plugin owns the kind ([`helio_mats::asset::MATERIAL_ASSET_KIND`]):
//! its loader ([`load_material_asset`], registered by the plugin's root
//! crate) runs on a SceneDB worker thread and reads the document or compiles
//! the graph. A graph's textures are assets it needs
//! ([`material_dependencies`]): SceneDB loads them, coarse first, shared with
//! whatever else shows them, and [`compose_material`] makes the
//! [`MaterialPayload`] from them, again as each sharpens or changes. Whoever
//! draws with materials binds that payload and asks it for rows
//! ([`MaterialAsset::resolve`]), without linking this crate. A graph takes
//! slots in a scene's texture store when a draw in that scene resolves it.
//!
//! A material's source is its path as authored, normalized
//! (`helio_component::asset_source`): the loader resolves it against the
//! project, the working directory and the engine's assets.
//! [`material_sources_for_file`] maps a changed file to the materials it is
//! (a surface document, a graph save, or a texture a loaded graph samples),
//! for the engine's asset reloads.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use helio_component::asset_component::asset_source;
use helio_mats::asset::{
    MaterialAsset, MaterialInputs, MaterialPayload, ResolvedMaterial, SHADER_GRAPH_FILE,
    StillSurface, SurfaceMaterialDocument, SurfaceValues,
};
use helio_textures::cooked_texture::TextureUse;
use helio_textures::texture_assets::LoadedTexture;
use pulsar_scenedb::{AssetDependency, AssetId, AssetPayload};

/// A loaded material.
pub enum LoadedMaterial {
    /// A scalar surface document.
    Surface(SurfaceValues),
    /// A shader graph, compiled per scene (see [`GraphMaterial`]).
    Graph(GraphMaterial),
}

/// A texture a graph samples, as the material was composed with it.
#[derive(Clone)]
struct GraphTexture {
    /// The asset path the graph names it with.
    asset: String,
    id: AssetId,
    /// The texture's content version: its GPU copy follows it, so one
    /// texture sharpening or changing leaves the others' uploads alone.
    version: u64,
    image: Arc<LoadedTexture>,
}

/// A shader-graph material: the graph and the textures it samples.
#[derive(Clone)]
pub struct GraphMaterial {
    graph: psgc::GraphDescription,
    textures: Vec<GraphTexture>,
    /// Compiled while the asset loader parses this material, which runs on a
    /// SceneDB worker. Renderer initialization must only register this source;
    /// compiling here would make the first GPU mirror attach wait on PSGC.
    compiled_snippet: String,
    /// Whether the compiled surface reads the frame clock (a `time` node).
    pub reads_time: bool,
    /// Whether the graph can emit light (`crate::graph::emits`): its rows
    /// carry `FLAG_EMITS`.
    emits: bool,
    /// Whether its emission lights the scene, as the graph's output says
    /// (`crate::graph::emissive_lights_scene`); `None`: the source material's.
    emissive_lights_scene: Option<bool>,
    /// What drives the graph's cut-out coverage (`crate::graph::opacity_mask`).
    mask: crate::graph::GraphMask,
    /// The alpha a translucent graph blends with (`crate::graph::translucency`).
    translucency: Option<f32>,
    /// What a texture-masked graph cuts out under (`crate::graph::alpha_cutoff`).
    alpha_cutoff: f32,
    /// Whether the texture that cuts it out (its base colour role) has no texel that is
    /// not fully opaque: the material is not cut out then, whatever it says, and no pass
    /// pays for a test that rejects nothing. Known once its textures are.
    nothing_to_cut: bool,
    /// The share of the light a thin surface lets through (`crate::graph::transmission`):
    /// the row's `class_params[0]`, which the tracers and the impostor bake read.
    transmission: f32,
    /// How much of it is directional (`crate::graph::transmission_directional`): the
    /// row's `class_params[1]` of a thin surface.
    directional: f32,
    /// What the surface transmits by refraction (`crate::graph::glass`): the
    /// row's glass, which the transparent drawer and the shadows read.
    glass: Option<helio_mats::MaterialGlass>,
    /// Seen from both sides as the graph's output says (`crate::graph::double_sided_set`):
    /// the row's `FLAG_DOUBLE_SIDED`; `None`: the source material's (the fallback's).
    double_sided: Option<bool>,
}

/// Slot-independent compiled source plus the scene-local residency slots it
/// uses. The source is shared by every scene; only this row projection varies.
struct CompiledGraph {
    hash: u64,
    snippet: String,
}

impl MaterialAsset for LoadedMaterial {
    fn still(&self, fallback: &SurfaceValues) -> Option<StillSurface> {
        let Self::Graph(graph) = self else {
            return None;
        };
        crate::graph::still_surface(
            &graph.graph,
            |asset| {
                graph
                    .textures
                    .iter()
                    .find(|texture| texture.asset == asset)
                    .map(|texture| texture.image.source().to_path_buf())
            },
            graph.nothing_to_cut,
            fallback.alpha_cutoff,
        )
    }

    fn inputs(&self) -> MaterialInputs {
        match self {
            Self::Surface(surface) => MaterialInputs {
                definition: serde_json::to_vec(surface).unwrap_or_default(),
                files: Vec::new(),
                emits: surface.glows(),
                translucent: surface.alpha < 1.0,
            },
            Self::Graph(graph) => MaterialInputs {
                // A graph with no transmission is keyed as it was, so the atlases
                // baked from it stay valid.
                // An explicit "off" is its own key: "not set" takes the source material's
                // sidedness.
                definition: if let Some(double_sided) = graph.double_sided {
                    serde_json::to_vec(&(
                        &graph.compiled_snippet,
                        graph.translucency,
                        graph.alpha_cutoff,
                        graph.emits,
                        graph.transmission,
                        graph
                            .glass
                            .map(|g| (g.weight, g.ior, g.thickness, g.absorption)),
                        double_sided,
                    ))
                } else if let Some(glass) = graph.glass {
                    serde_json::to_vec(&(
                        &graph.compiled_snippet,
                        graph.translucency,
                        graph.alpha_cutoff,
                        graph.emits,
                        graph.transmission,
                        (glass.weight, glass.ior, glass.thickness, glass.absorption),
                    ))
                } else if graph.transmission > 0.0 {
                    serde_json::to_vec(&(
                        &graph.compiled_snippet,
                        graph.translucency,
                        graph.alpha_cutoff,
                        graph.emits,
                        graph.transmission,
                    ))
                } else {
                    serde_json::to_vec(&(
                        &graph.compiled_snippet,
                        graph.translucency,
                        graph.alpha_cutoff,
                        graph.emits,
                    ))
                }
                .map(|mut definition| {
                    if graph.directional > 0.0 {
                        definition.extend_from_slice(b"directional");
                        definition.extend_from_slice(&graph.directional.to_le_bytes());
                    }
                    definition
                })
                .unwrap_or_default(),
                files: graph
                    .textures
                    .iter()
                    .map(|texture| texture.image.source().to_path_buf())
                    .collect(),
                emits: graph.emits,
                translucent: graph.translucency.is_some() || graph.glass.is_some(),
            },
        }
    }

    fn resolve(
        &self,
        id: AssetId,
        version: u64,
        mirror: Option<&pulsar_scenedb::gpu::GpuMirrorHandle>,
        fallback: &SurfaceValues,
    ) -> Result<ResolvedMaterial, String> {
        match self {
            Self::Surface(surface) => Ok(ResolvedMaterial::surface(surface)),
            Self::Graph(graph) => {
                let mirror = mirror.ok_or("a material graph draws only in a scene")?;
                let (hash, textures) = compiled_graph(id, version, graph, mirror)?;
                let mut row = fallback.row([helio_mats::GpuMaterial::NO_TEXTURE; 5]);
                row.flags = with_emission(
                    row.flags,
                    graph.emits,
                    graph
                        .emissive_lights_scene
                        .unwrap_or(fallback.emissive_lights_scene),
                );
                // The graph reads its textures from its list. The row's own
                // roles hold the textures that play them, for the readers that
                // do not run the graph.
                let mut data = helio_mats::MaterialTextureData::derived(&row);
                let roles = crate::graph::role_textures(&graph.graph).map(|role| {
                    role.and_then(|role| {
                        let (_, slot) =
                            textures.iter().find(|(asset, _)| *asset == role.texture)?;
                        Some(helio_mats::MaterialTextureSlot::new(
                            *slot,
                            0,
                            &role.transform,
                        ))
                    })
                    .unwrap_or(helio_mats::MaterialTextureSlot::NONE)
                });
                [
                    data.base_color,
                    data.normal,
                    data.roughness_metallic,
                    data.emissive,
                    data.occlusion,
                ] = roles;
                // Those readers multiply a role's texture by the row's factor:
                // one where the graph takes the texture as it is, not what the
                // surface it falls back to says.
                let sampled = crate::graph::roles_as_sampled(&graph.graph);
                let bound = |slot: &helio_mats::MaterialTextureSlot| {
                    slot.texture_index != helio_mats::GpuMaterial::NO_TEXTURE
                };
                if sampled[0] && bound(&data.base_color) {
                    row.base_color[..3].fill(1.0);
                }
                if bound(&data.roughness_metallic) {
                    if sampled[1] {
                        row.roughness_metallic[0] = 1.0;
                    }
                    if sampled[2] {
                        row.roughness_metallic[1] = 1.0;
                    }
                }
                // A texture-masked graph cuts out in every pass at the same
                // cutoff, from its base colour role.
                if graph.nothing_to_cut {
                    row.flags &= !helio_mats::FLAG_ALPHA_TEST;
                    data.params[2] = 0.0;
                } else if matches!(graph.mask, crate::graph::GraphMask::TextureAlpha { .. }) {
                    row.flags |= helio_mats::FLAG_ALPHA_TEST;
                    data.params[2] = graph.alpha_cutoff;
                } else if let Some(cutoff) = inherited_cutoff(graph, fallback, &data) {
                    // A graph that wires no opacity mask covers as its source material did
                    // (glTF `alphaMode: MASK`): cut out by its base colour role's alpha.
                    row.flags |= helio_mats::FLAG_ALPHA_TEST;
                    data.params[2] = cutoff;
                }
                let mut row = data.bind(row);
                // What a reader that cannot run the graph takes the surface
                // to let through (`material_transmission`, a custom class's
                // `class_params.x`).
                row.class_params[0] = graph.transmission;
                if graph.transmission > 0.0 {
                    row.flags |= helio_mats::FLAG_TRANSMISSIVE;
                }
                // Glass: its share, index and volume for every reader of the
                // row (the transparent drawer, shadow maps, shadow rays).
                let mut row: helio_mats::GpuMaterial = helio_mats::MaterialRow::from(row)
                    .with_glass(graph.glass.unwrap_or_default())
                    .with_directional_transmission(graph.directional)
                    .into();
                // Seen from both sides: drawn without back-face culling. A graph whose
                // output does not say takes its source material's sidedness (the fallback
                // row carries it), so a two-sided glTF leaf stays two-sided as a graph.
                row.flags = with_sidedness(row.flags, graph.double_sided);
                // The graph says how it covers: the alpha of the surface it
                // falls back to does not stack on it. A translucent graph is
                // blended and transparent-only, at its alpha (the transparent
                // drawer reads the row's alpha, it does not run the graph).
                let blended = helio_mats::FLAG_ALPHA_BLEND | helio_mats::FLAG_TRANSPARENT_ONLY;
                row.flags &= !blended;
                row.base_color[3] = graph.translucency.unwrap_or(1.0);
                if graph.translucency.is_some() {
                    row.flags |= blended;
                }
                Ok(ResolvedMaterial {
                    row,
                    material_class: helio_mats::MATERIAL_CLASS_CUSTOM,
                    graph_hash: hash,
                    texture_data: Some(data),
                    graph_textures: textures.into_iter().map(|(_, slot)| slot).collect(),
                })
            }
        }
    }

    fn reads_time(&self) -> bool {
        matches!(self, Self::Graph(graph) if graph.reads_time)
    }

    fn held_bytes(&self) -> usize {
        match self {
            Self::Graph(graph) => graph.textures.len() * 64,
            Self::Surface(_) => 0,
        }
    }

    fn warm(&self) {
        // A graph's textures the residency cache dropped start coming back.
        if let Self::Graph(graph) = self {
            for texture in &graph.textures {
                texture.image.warm();
            }
        }
    }
}

/// `flags` (the fallback surface's row) with a graph's emission: it glows where
/// the graph or the fallback does, and `lights_scene` says whether that lights.
fn with_emission(flags: u32, graph_emits: bool, lights_scene: bool) -> u32 {
    let bits = helio_mats::FLAG_EMITS | helio_mats::FLAG_GLOW_ONLY;
    let glows = graph_emits || flags & bits != 0;
    (flags & !bits) | helio_mats::emission_flags(glows, lights_scene)
}

/// Row `flags` with `FLAG_DOUBLE_SIDED` as the graph's output says (`set`), or as they
/// came (the source material's) when it says nothing.
fn with_sidedness(flags: u32, set: Option<bool>) -> u32 {
    match set {
        Some(true) => flags | helio_mats::FLAG_DOUBLE_SIDED,
        Some(false) => flags & !helio_mats::FLAG_DOUBLE_SIDED,
        None => flags,
    }
}

/// The cutoff a graph takes from its source material (`fallback`): only for a graph that
/// wires no opacity mask, is not translucent, and has a base colour role to cut by.
fn inherited_cutoff(
    graph: &GraphMaterial,
    fallback: &SurfaceValues,
    data: &helio_mats::MaterialTextureData,
) -> Option<f32> {
    let cutoff = fallback.alpha_cutoff?;
    (graph.mask == crate::graph::GraphMask::None
        && graph.translucency.is_none()
        && data.base_color != helio_mats::MaterialTextureSlot::NONE)
        .then_some(cutoff.clamp(0.0, 1.0))
}

/// Bytes a loaded material holds outside SceneDB's residency cache: a
/// graph's texture handles (the images are budgeted by the cache, see
/// `LoadedTexture`). The size of the plugin's asset loader (the root crate
/// registers it).
pub fn payload_size(payload: &AssetPayload) -> usize {
    payload
        .downcast_ref::<MaterialPayload>()
        .map_or(0, |material| material.0.held_bytes())
}

/// The file the material at `source` is read from: a graph folder's save,
/// or the document itself.
fn resolve_material_file(source: &str) -> PathBuf {
    let path = match engine_state::get_project_path() {
        Some(root) => helio_component::subsystems::resolve_asset_path(Path::new(&root), source),
        None => PathBuf::from(source),
    };
    if engine_fs::virtual_fs::is_dir(&path) {
        path.join(SHADER_GRAPH_FILE)
    } else {
        path
    }
}

/// What the material loader makes: the material before the textures it needs
/// are in.
enum MaterialSource {
    Surface(SurfaceValues),
    Graph {
        /// Without textures yet.
        material: GraphMaterial,
        /// Each texture it samples: the path the graph names it with, and its
        /// asset.
        needs: Vec<(String, AssetId)>,
    },
}

/// The material kind's loader: runs on a SceneDB worker thread (the root
/// crate registers it for [`helio_mats::asset::MATERIAL_ASSET_KIND`]).
pub fn load_material_asset(source: &str) -> Result<AssetPayload, String> {
    Ok(Arc::new(read_material(source)?))
}

/// The textures a loaded material needs (the root crate registers it with
/// [`compose_material`]).
pub fn material_dependencies(loaded: &AssetPayload) -> Vec<AssetId> {
    match loaded.downcast_ref::<MaterialSource>() {
        Some(MaterialSource::Graph { needs, .. }) => needs.iter().map(|(_, id)| *id).collect(),
        _ => Vec::new(),
    }
}

/// The material, from what the loader made and the textures it needs, in
/// [`material_dependencies`]' order. Runs on a SceneDB worker thread, where
/// it prepares each texture's GPU form for the use the graph makes of it, so
/// the draw that binds it finds it ready.
pub fn compose_material(
    loaded: &AssetPayload,
    needs: &[AssetDependency],
) -> Result<AssetPayload, String> {
    let source = loaded
        .downcast_ref::<MaterialSource>()
        .ok_or("not a material")?;
    let material = match source {
        MaterialSource::Surface(surface) => LoadedMaterial::Surface(*surface),
        MaterialSource::Graph {
            material,
            needs: named,
        } => {
            let uses = crate::graph::texture_uses(&material.graph);
            let mut material = material.clone();
            for ((asset, id), need) in named.iter().zip(needs) {
                let image = need
                    .payload::<LoadedTexture>()
                    .ok_or_else(|| match &need.state {
                        pulsar_scenedb::AssetState::Failed(error) => {
                            format!("texture '{asset}': {error}")
                        }
                        other => format!("texture '{asset}' is unavailable ({other:?})"),
                    })?;
                image
                    .prepare(texture_use(&uses, asset))
                    .map_err(|error| format!("texture '{asset}': {error}"))?;
                material.textures.push(GraphTexture {
                    asset: asset.clone(),
                    id: *id,
                    version: need.version,
                    image,
                });
            }
            material.nothing_to_cut = nothing_to_cut(&material);
            LoadedMaterial::Graph(material)
        }
    };
    Ok(Arc::new(MaterialPayload(Arc::new(material))))
}

/// Whether `graph` could be cut out by its base colour role's alpha
/// ([`GraphMaterial::resolve`]'s rule) and that texture is opaque everywhere.
fn nothing_to_cut(graph: &GraphMaterial) -> bool {
    if graph.mask == crate::graph::GraphMask::Other || graph.translucency.is_some() {
        return false;
    }
    let [Some(role), ..] = crate::graph::role_textures(&graph.graph) else {
        return false;
    };
    graph
        .textures
        .iter()
        .find(|texture| texture.asset == role.texture)
        .is_some_and(|texture| texture.image.is_opaque())
}

/// What `asset` is sampled as: a colour is stored as sRGB, a roughness or
/// normal map is not.
fn texture_use(uses: &HashMap<String, TextureUse>, asset: &str) -> TextureUse {
    uses.get(asset).copied().unwrap_or(TextureUse::Color)
}

/// Load the material at `source` and everything it needs now (for tools that
/// show a material outside a world).
pub fn load_material(source: &str) -> Result<Arc<dyn MaterialAsset>, String> {
    pulsar_scenedb::register_composer(
        helio_mats::asset::MATERIAL_ASSET_KIND,
        material_dependencies,
        compose_material,
    );
    let composed = pulsar_scenedb::compose_asset_now(
        helio_mats::asset::MATERIAL_ASSET_KIND,
        load_material_asset(source)?,
    )?;
    composed
        .downcast_ref::<MaterialPayload>()
        .map(|payload| payload.0.clone())
        .ok_or_else(|| "the material was not composed".to_string())
}

/// Read the material at `source`, without what it needs.
fn read_material(source: &str) -> Result<MaterialSource, String> {
    let file = resolve_material_file(source);
    let bytes = engine_fs::virtual_fs::read_file(&file)
        .map_err(|error| format!("could not read '{}': {error}", file.display()))?;
    if file
        .file_name()
        .is_some_and(|name| name == SHADER_GRAPH_FILE)
    {
        return load_graph(source, &bytes);
    }
    let material: SurfaceMaterialDocument = serde_json::from_slice(&bytes)
        .map_err(|error| format!("'{}' is not a surface material: {error}", file.display()))?;
    if material.version != SurfaceMaterialDocument::VERSION {
        return Err(format!(
            "'{}' has unsupported version {}",
            file.display(),
            material.version
        ));
    }
    Ok(MaterialSource::Surface(material.values()))
}

/// The `main_graph` of a shader graph save.
pub(crate) fn graph_of_document(bytes: &[u8]) -> Result<psgc::GraphDescription, String> {
    let text = std::str::from_utf8(bytes).map_err(|error| error.to_string())?;
    // Shader graph saves may carry a line comment before their JSON body.
    let json_start = text
        .find('{')
        .ok_or_else(|| "shader graph JSON object is missing".to_string())?;
    let document: serde_json::Value = serde_json::from_str(&text[json_start..])
        .map_err(|error| format!("invalid shader graph JSON: {error}"))?;
    let graph_value = document
        .get("main_graph")
        .ok_or_else(|| "shader graph asset has no main_graph".to_string())?;
    serde_json::from_value(graph_value.clone())
        .map_err(|error| format!("invalid main_graph: {error}"))
}

/// The textures the material at `file` (a graph's save, or its folder) samples,
/// as the graph names them, each with its use: for packaging. None for any
/// other file, and for a graph that cannot be read, which its loader reports.
pub fn texture_uses_of_file(file: &Path) -> Vec<(String, TextureUse)> {
    let is_save = file
        .file_name()
        .is_some_and(|name| name == SHADER_GRAPH_FILE);
    let save = if is_save {
        file.to_path_buf()
    } else {
        file.join(SHADER_GRAPH_FILE)
    };
    if !is_save && !engine_fs::virtual_fs::is_file(&save) {
        return Vec::new();
    }
    let graph = engine_fs::virtual_fs::read_file(&save)
        .map_err(|error| error.to_string())
        .and_then(|bytes| graph_of_document(&bytes));
    match graph {
        Ok(graph) => crate::graph::texture_uses(&graph).into_iter().collect(),
        Err(_) => Vec::new(),
    }
}

fn load_graph(source: &str, bytes: &[u8]) -> Result<MaterialSource, String> {
    let graph = graph_of_document(bytes)?;
    let root = engine_state::get_project_path().map(PathBuf::from);
    let graph_textures = crate::graph::texture_assets(&graph)?;
    // The textures are assets of their own: named here with the use the graph
    // makes of each, loaded and shared by SceneDB.
    let uses = crate::graph::texture_uses(&graph);
    // Compile against placeholder slots while the SceneDB asset loader is on
    // a worker. Graph-local ordinals produce the same slot-independent source
    // later used by the renderer, so mirror attachment never runs PSGC.
    let placeholders = graph_textures
        .iter()
        .enumerate()
        .map(|(slot, asset)| (asset.clone(), slot as u32))
        .collect();
    let needs: Vec<(String, AssetId)> = graph_textures
        .into_iter()
        // A live texture (`live:<name>`) is no file: it needs no asset, only
        // its slot when the material is resolved in a scene.
        .filter(|asset| helio_textures::live_textures::name_of(asset).is_none())
        .map(|asset| {
            let path = crate::graph::texture_path(&asset, root.as_deref());
            let texture_source = helio_textures::texture_assets::texture_source_for_file(&path);
            let id = helio_textures::texture_assets::needed_texture(
                &texture_source,
                texture_use(&uses, &asset),
            );
            // Named in the Problems entry should the file not read.
            helio_textures::texture_failures::note_user(&texture_source, source);
            (asset, id)
        })
        .collect();
    let snippet = crate::graph::compile_material_graph(&graph, &placeholders)?;
    let mask = crate::graph::opacity_mask(&graph);
    if mask == crate::graph::GraphMask::Other {
        tracing::warn!(
            "material '{source}': its opacity mask is not a texture's alpha at the mesh UV, so it is not cut out (depth and shadow passes cannot evaluate the graph)"
        );
    }
    let transmission = crate::graph::transmission(&graph);
    if transmission > 0.0 {
        tracing::info!(
            "material '{source}': a thin surface that lets {transmission} of the light through"
        );
    }
    Ok(MaterialSource::Graph {
        material: GraphMaterial {
            mask,
            translucency: crate::graph::translucency(&graph),
            alpha_cutoff: crate::graph::alpha_cutoff(&graph),
            nothing_to_cut: false,
            transmission,
            directional: crate::graph::transmission_directional(&graph),
            glass: crate::graph::glass(&graph),
            double_sided: crate::graph::double_sided_set(&graph),
            reads_time: snippet.contains("radiant_graph_time()"),
            emits: crate::graph::emits(&graph),
            emissive_lights_scene: crate::graph::emissive_lights_scene(&graph),
            graph,
            textures: Vec::new(),
            compiled_snippet: snippet,
        },
        needs,
    })
}

/// The materials the file at `path` (absolute) is: a surface document, or a
/// graph save, which is its folder's material. A texture a material samples
/// is an asset of its own: its change reaches the material through SceneDB.
pub fn material_sources_for_file(path: &Path) -> Vec<String> {
    let mut sources = Vec::new();
    let file = path.to_string_lossy();
    if path
        .file_name()
        .is_some_and(|name| name == SHADER_GRAPH_FILE)
        && let Some(folder) = path.parent().and_then(|folder| folder.to_str())
    {
        sources.extend(asset_source(folder));
    }
    sources.extend(asset_source(&file));
    sources.sort();
    sources.dedup();
    sources
}

/// Compiled graph sources (hash and WGSL), by material and content version.
/// Texture residency belongs to each material row, not the shader identity.
type CompiledGraphs = HashMap<(AssetId, u64), Result<CompiledGraph, String>>;
const MAX_COMPILED_GRAPHS: usize = 1024;

fn compiled_graphs() -> &'static Mutex<CompiledGraphs> {
    static COMPILED: OnceLock<Mutex<CompiledGraphs>> = OnceLock::new();
    COMPILED.get_or_init(Default::default)
}

/// Register `graph`'s textures in `mirror`'s store, register its worker-compiled
/// slot-independent source, and return each texture's scene-local slot in the
/// graph's own order. Register the source on every use because the renderer's graph
/// registry is bounded.
fn compiled_graph(
    id: AssetId,
    version: u64,
    graph: &GraphMaterial,
    mirror: &pulsar_scenedb::gpu::GpuMirrorHandle,
) -> Result<(u64, Vec<(String, u32)>), String> {
    profiling::profile_scope!("Material::bind_graph (textures to slots)");
    let mut bound: Vec<(String, u32)> = crate::graph::texture_assets(&graph.graph)?
        .into_iter()
        .map(|asset| (asset, helio_mats::GpuMaterial::NO_TEXTURE))
        .collect();
    let uses = crate::graph::texture_uses(&graph.graph);
    // A material with several images the store does not hold yet cooks them
    // side by side on the loader threads, not one after another here.
    helio_textures::texture_assets::prefetch_missing(
        graph.textures.iter().map(|texture| {
            (
                texture.id,
                texture.version,
                texture_use(&uses, &texture.asset),
                &*texture.image,
            )
        }),
        mirror,
    );
    for texture in &graph.textures {
        let asset = &texture.asset;
        let slot = helio_textures::texture_assets::resident_slot_staged(
            texture.id,
            texture.version,
            &texture.image,
            texture_use(&uses, asset),
            mirror,
        )
        .map_err(|error| format!("texture '{asset}': {error}"))?;
        bound
            .iter_mut()
            .find(|(name, _)| name == asset)
            .ok_or_else(|| format!("texture '{asset}' is not sampled by the graph"))?
            .1 = slot;
    }
    // What something renders while the game runs.
    for (asset, slot) in &mut bound {
        if let Some(name) = helio_textures::live_textures::name_of(asset) {
            *slot = helio_textures::live_textures::request(mirror, name)
                .ok_or_else(|| format!("texture '{asset}' has no slot in the scene"))?
                .handle;
        }
    }
    if let Some((asset, _)) = bound
        .iter()
        .find(|(_, slot)| *slot == helio_mats::GpuMaterial::NO_TEXTURE)
    {
        return Err(format!(
            "texture '{asset}' was not loaded with the material"
        ));
    }
    let mut compiled = compiled_graphs()
        .lock()
        .map_err(|_| "compiled graph cache poisoned".to_string())?;
    compiled
        .retain(|(cached_id, cached_version), _| *cached_id != id || *cached_version == version);
    if compiled.len() >= MAX_COMPILED_GRAPHS
        && !compiled.contains_key(&(id, version))
        && let Some(victim) = compiled.keys().next().copied()
    {
        compiled.remove(&victim);
    }
    let result = compiled.entry((id, version)).or_insert_with(|| {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        graph.compiled_snippet.hash(&mut hasher);
        Ok(CompiledGraph {
            hash: hasher.finish().max(1),
            snippet: graph.compiled_snippet.clone(),
        })
    });
    let compiled = result.as_ref().map_err(Clone::clone)?;
    helio_mats::register_graph_source(compiled.hash, compiled.snippet.clone());
    Ok((compiled.hash, bound))
}

#[cfg(test)]
mod full_texture_table_tests {
    use super::*;
    use pulsar_scenedb::gpu::{
        EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore, TextureStore,
    };
    use std::sync::RwLock;

    /// A graph material folder in `dir` whose base colour samples `texture`.
    fn write_graph(dir: &Path, texture: &Path) -> PathBuf {
        use psgc::*;
        fn node(id: &str, kind: &str) -> NodeInstance {
            let meta = get_shader_nodes()
                .into_iter()
                .find(|m| m.name == kind)
                .unwrap_or_else(|| panic!("no shader node {kind}"));
            let mut node = NodeInstance::new(id, kind, Position { x: 0.0, y: 0.0 });
            for p in meta.params {
                node.inputs.push(PinInstance::new(
                    &p.name,
                    Pin::new(
                        &p.name,
                        &p.name,
                        DataType::Data(TypeInfo::new(&p.param_type)),
                        PinType::Input,
                    ),
                ));
            }
            node
        }
        let mut graph = GraphDescription::new("full texture table");
        graph.add_node(node("output", "fragment_output"));
        graph.add_node(node("uv", "frag_uv"));
        let mut sample = node("texture", "sample_texture");
        sample.properties.insert(
            "texture".into(),
            serde_json::json!(texture.to_string_lossy()),
        );
        graph.add_node(sample);
        for (from, to, pin) in [("uv", "texture", "uv"), ("texture", "output", "base_color")] {
            graph.add_connection(Connection::new(
                from,
                "result",
                to,
                pin,
                ConnectionType::Data,
            ));
        }
        let folder = dir.join("wood.material");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(
            folder.join(SHADER_GRAPH_FILE),
            serde_json::json!({ "main_graph": graph }).to_string(),
        )
        .unwrap();
        folder
    }

    fn context() -> Option<EngineGpuContext> {
        let instance = wgpu::Instance::new(helio::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        Some(EngineGpuContext::new(Arc::new(device), Arc::new(queue)))
    }

    /// A scene whose texture table holds `textures` textures.
    fn scene_of(ctx: &EngineGpuContext, textures: usize) -> GpuMirrorHandle {
        let store = Arc::new(SceneGpuStore::new(
            ctx,
            SceneGpuConfig {
                classes: vec![],
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        ));
        GpuMirrorHandle::new(store, Arc::clone(ctx.queue()))
            .with_texture_store(Arc::new(RwLock::new(TextureStore::new(textures as _))))
            .expect("a texture store on the mirror's device")
    }

    /// What derived data is keyed on ([`MaterialAsset::inputs`]) must not
    /// differ between two reads of one file, or it is redone every run.
    #[test]
    fn a_graph_reads_the_same_every_time() {
        let dir = std::env::temp_dir().join(format!("materials-reread-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let folder = write_graph(&dir, &dir.join("wood.png"));
        let snippet = || match read_material(&folder.to_string_lossy()).expect("read") {
            MaterialSource::Graph { material, .. } => material.compiled_snippet,
            MaterialSource::Surface(_) => panic!("a graph"),
        };
        let first = snippet();
        for _ in 0..16 {
            assert_eq!(snippet(), first);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A graph whose output says nothing of sidedness or coverage keeps its source
    /// material's (an imported glTF leaf: two-sided, cut out); one that says keeps its own.
    #[test]
    fn a_graph_silent_on_sidedness_and_coverage_inherits_its_source_materials() {
        let dir = std::env::temp_dir().join(format!("materials-inherit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let folder = write_graph(&dir, &dir.join("leaf.png"));
        let graph = match read_material(&folder.to_string_lossy()).expect("read") {
            MaterialSource::Graph { material, .. } => material,
            MaterialSource::Surface(_) => panic!("a graph"),
        };
        assert_eq!(
            graph.double_sided, None,
            "the test graph says nothing of its sides"
        );
        assert_eq!(graph.mask, crate::graph::GraphMask::None);

        let leaf = SurfaceValues {
            double_sided: true,
            alpha_cutoff: Some(0.4),
            ..Default::default()
        };
        let flags = leaf.row([helio_mats::GpuMaterial::NO_TEXTURE; 5]).flags;
        assert_ne!(
            with_sidedness(flags, None) & helio_mats::FLAG_DOUBLE_SIDED,
            0,
            "inherited"
        );
        assert_eq!(
            with_sidedness(flags, Some(false)) & helio_mats::FLAG_DOUBLE_SIDED,
            0,
            "the graph's own"
        );
        assert_ne!(
            with_sidedness(0, Some(true)) & helio_mats::FLAG_DOUBLE_SIDED,
            0
        );

        let mut data = helio_mats::MaterialTextureData::derived(
            &leaf.row([helio_mats::GpuMaterial::NO_TEXTURE; 5]),
        );
        assert_eq!(
            inherited_cutoff(&graph, &leaf, &data),
            None,
            "nothing to cut by without a base colour role"
        );
        data.base_color = helio_mats::MaterialTextureSlot::new(3, 0, &Default::default());
        assert_eq!(inherited_cutoff(&graph, &leaf, &data), Some(0.4));
        assert_eq!(
            inherited_cutoff(&graph, &SurfaceValues::default(), &data),
            None,
            "an opaque source"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The impostor bake keys on the inputs: an explicit "off" is not "not
    /// set", which takes the source material's sidedness.
    #[test]
    fn off_and_unset_sidedness_are_different_inputs() {
        let dir = std::env::temp_dir().join(format!("materials-sides-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let folder = write_graph(&dir, &dir.join("leaf.png"));
        let mut material = match read_material(&folder.to_string_lossy()).expect("read") {
            MaterialSource::Graph { material, .. } => LoadedMaterial::Graph(material),
            MaterialSource::Surface(_) => panic!("a graph"),
        };
        let mut definition = |set: Option<bool>| {
            let LoadedMaterial::Graph(graph) = &mut material else {
                panic!("a graph");
            };
            graph.double_sided = set;
            material.inputs().definition
        };
        let (unset, on, off) = (
            definition(None),
            definition(Some(true)),
            definition(Some(false)),
        );
        assert_ne!(unset, off);
        assert_ne!(unset, on);
        assert_ne!(on, off);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A leaf whose texture has no hole is not cut out, whatever its source material says;
    /// one clear texel and it is.
    #[test]
    fn a_texture_with_no_hole_cuts_nothing_out() {
        let Some(ctx) = context() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!("materials-no-hole-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let scene = scene_of(&ctx, 16);
        let leaf = SurfaceValues {
            double_sided: true,
            alpha_cutoff: Some(0.4),
            ..Default::default()
        };
        let resolved = |name: &str, alpha: u8| {
            let texture = dir.join(name);
            let texels = [60, 90, 20, 255, 60, 90, 20, alpha];
            image::save_buffer(&texture, &texels, 2, 1, image::ColorType::Rgba8).unwrap();
            let folder = write_graph(&dir, &texture);
            let id = AssetId::of(helio_mats::asset::MATERIAL_ASSET_KIND, name);
            load_material(&folder.to_string_lossy())
                .and_then(|material| material.resolve(id, 1, Some(&scene), &leaf))
                .unwrap()
        };
        for (name, alpha, cuts) in [("solid.png", 255, false), ("holed.png", 0, true)] {
            let material = resolved(name, alpha);
            let flags = material.row.flags;
            assert_eq!(flags & helio_mats::FLAG_ALPHA_TEST != 0, cuts, "{name}");
            assert_ne!(flags & helio_mats::FLAG_DOUBLE_SIDED, 0, "{name}");
            let cutoff = material.texture_data.unwrap().params[2];
            assert_eq!(cutoff, if cuts { 0.4 } else { 0.0 }, "{name}");
            // The texture is the colour, not a tint of the leaf's fallback.
            assert_eq!(material.row.base_color[..3], [1.0; 3], "{name}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A graph that says its glow lights nothing carries no `FLAG_EMITS`, the
    /// bit emitter lists read, whatever its source material did.
    #[test]
    fn a_graph_can_glow_without_lighting_the_scene() {
        use helio_mats::{FLAG_EMITS, FLAG_GLOW_ONLY};
        assert_eq!(with_emission(0, true, true), FLAG_EMITS);
        assert_eq!(with_emission(0, true, false), FLAG_GLOW_ONLY);
        assert_eq!(with_emission(FLAG_EMITS, true, false), FLAG_GLOW_ONLY);
        assert_eq!(with_emission(FLAG_GLOW_ONLY, false, true), FLAG_EMITS);
        assert_eq!(with_emission(0, false, false), 0);

        let dir = std::env::temp_dir().join(format!("materials-glow-only-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let folder = write_graph(&dir, &dir.join("lamp.png"));
        let file = folder.join(SHADER_GRAPH_FILE);
        let mut document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
        let output = document["main_graph"]["nodes"]
            .as_object_mut()
            .unwrap()
            .values_mut()
            .find(|node| node["node_type"] == "fragment_output")
            .unwrap();
        output["properties"][crate::graph::EMISSIVE_LIGHTS_SCENE] = serde_json::json!(false);
        std::fs::write(&file, serde_json::to_vec(&document).unwrap()).unwrap();
        match read_material(&folder.to_string_lossy()).expect("read") {
            MaterialSource::Graph { material, .. } => {
                assert_eq!(material.emissive_lights_scene, Some(false))
            }
            MaterialSource::Surface(_) => panic!("a graph"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_graph_whose_texture_gets_no_slot_names_the_texture_and_the_full_table() {
        let Some(ctx) = context() else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "materials-full-texture-table-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let texture = dir.join("wood_albedo.png");
        image::save_buffer(
            &texture,
            &[200, 120, 40, 255],
            1,
            1,
            image::ColorType::Rgba8,
        )
        .unwrap();
        let folder = write_graph(&dir, &texture);
        let material = load_material(&folder.to_string_lossy()).expect("the graph loads");

        let scene = scene_of(&ctx, 0);
        let id = AssetId::of(
            helio_mats::asset::MATERIAL_ASSET_KIND,
            "full-texture-table-test",
        );
        let error = material
            .resolve(id, 1, Some(&scene), &SurfaceValues::default())
            .expect_err("a full table cannot bind the graph's texture");
        assert!(error.contains("wood_albedo.png"), "{error}");
        assert!(
            error.contains("the scene's texture table is full"),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
