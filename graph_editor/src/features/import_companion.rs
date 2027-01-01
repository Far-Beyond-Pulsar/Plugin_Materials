//! Material blueprints from the images that come with an imported model.
//!
//! The editor's import pipeline knows nothing about materials. This module is
//! how the shader plugin tells it "I can help with this": an
//! [`ImportCompanion`] that, when the user accepts the offer, writes one
//! `.material` shader graph per model surface that has images (a base-colour
//! sample wired to the output, and so on), under the surface's constants
//! where the source states them, and offers each as the default material of
//! the mesh slots that draw it.

use std::path::Path;

use materials_component::graph::{
    ALPHA_CUTOFF, ATTENUATION_COLOR, ATTENUATION_DISTANCE, BLEND, DOUBLE_SIDED, IOR,
    SPECULAR_TRANSMISSION, SPECULAR_TRANSMISSION_TEXTURE, THICKNESS, TRANSMISSION,
};
use materials_component::graph_nodes::{
    COLOR_TINT, TEXTURE_TRANSFORM, texture_transform_properties,
};
use plugin_editor_api::{
    CompanionOutput, ImportCompanion, ImportCompanionContext, ImportOffer, ImportProbe,
    SourceAlpha, SourceImageRole, SourceSurface, SourceUvTransform,
};
use psgc::{
    Connection, ConnectionType, GraphDescription, NodeInstance, Pin, PinInstance, PinType, Position,
};

use crate::definitions::NodeDefinitions;
use crate::features::unstated_sidedness;
use crate::io::formats::{ShaderAsset, serialize_shader_with_header};

/// The id stored with an import, so a re-import runs this companion again.
pub const COMPANION_ID: &str = "pulsar.shader.material_from_images";

const GRAPH_FILE: &str = "shader_graph_save.json";

pub struct MaterialFromImages;

/// The companion the plugin's root registers with the import pipeline.
pub static MATERIAL_IMPORT_COMPANION: MaterialFromImages = MaterialFromImages;

impl ImportCompanion for MaterialFromImages {
    fn id(&self) -> &'static str {
        COMPANION_ID
    }

    fn offer(&self, probe: &ImportProbe) -> Option<ImportOffer> {
        // A glTF describes its materials itself, with or without images.
        let described = probe.sources.iter().any(|source| {
            source.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("gltf") || ext.eq_ignore_ascii_case("glb")
            })
        });
        if probe.importer != "mesh" || (probe.nearby_images.is_empty() && !described) {
            return None;
        }
        let count = probe.nearby_images.len();
        Some(ImportOffer {
            label: rust_i18n::t!("MaterialImport.Offer").to_string(),
            description: rust_i18n::t!("MaterialImport.OfferDetail", count = count).to_string(),
            default_enabled: true,
        })
    }

    fn run(&self, context: &ImportCompanionContext) -> Result<Vec<CompanionOutput>, String> {
        // Named for the model, whichever of its meshes came first.
        let stem = context
            .source
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("model");
        // Beside the mesh, wherever the user keeps it: nesting is theirs to do.
        let folder = context
            .native_asset
            .parent()
            .unwrap_or(context.project_root);
        // The name must not depend on how many surfaces have images, or a
        // re-import after adding a texture would make a second set.
        let single = context.surfaces.len() == 1;

        let mut outputs = Vec::new();
        let mut used_names = Vec::<String>::new();
        let mut written = Vec::new();
        // A surface the source states completely (factors) is a material even
        // with no image: glass, lamps.
        for surface in context
            .surfaces
            .iter()
            .filter(|s| !s.images.is_empty() || s.factors.is_some())
        {
            let name = if single {
                stem.to_owned()
            } else {
                format!("{stem}_{}", file_safe_name(surface))
            };
            let name = unique_name(name, &used_names);
            used_names.push(name.clone());
            let material = folder.join(format!("{name}.material"));
            // A material that exists may have been edited: keep it, and still
            // report it so the import keeps owning (and assigning) it.
            if !engine_fs::virtual_fs::exists(&material.join(GRAPH_FILE)).unwrap_or(false) {
                write_material(&material, folder, surface, context.project_root)?;
            }
            written.push(unstated_sidedness::ImportedMaterial {
                surface: surface.name.clone(),
                graph_file: material.join(GRAPH_FILE),
            });
            outputs.push(CompanionOutput {
                path: material,
                kind: "material".into(),
                source_name: Some(surface.name.clone()),
                assign_to_slot: Some(surface.slot),
            });
        }
        unstated_sidedness::report(context.project_root, context.source, &written);
        Ok(outputs)
    }
}

fn file_safe_name(surface: &SourceSurface) -> String {
    let cleaned: String = surface
        .name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim_matches('_');
    if cleaned.is_empty() {
        format!("Material{}", surface.slot + 1)
    } else {
        cleaned.to_owned()
    }
}

fn unique_name(name: String, used: &[String]) -> String {
    let mut candidate = name.clone();
    let mut n = 2;
    while used.iter().any(|u| u.eq_ignore_ascii_case(&candidate)) {
        candidate = format!("{name}_{n}");
        n += 1;
    }
    candidate
}

fn write_material(
    material: &Path,
    folder: &Path,
    surface: &SourceSurface,
    project_root: &Path,
) -> Result<(), String> {
    let mut graph = build_graph(surface, |image| {
        texture_reference(image, folder, project_root)
    })?;
    add_coverage(&mut graph, surface)?;
    let asset = ShaderAsset::with_graph(graph);
    let text = serialize_shader_with_header(&asset)?;
    engine_fs::virtual_fs::create_dir_all(material)
        .and_then(|()| {
            engine_fs::virtual_fs::save_file(&material.join(GRAPH_FILE), text.as_bytes())
        })
        .map_err(|error| format!("write {}: {error}", material.display()))
}

/// How the material covers what is behind it: as the source says where it
/// does, else cut out where its base colour has holes.
fn add_coverage(graph: &mut GraphDescription, surface: &SourceSurface) -> Result<(), String> {
    let base_color = surface
        .images
        .iter()
        .position(|image| image.role == SourceImageRole::BaseColor);
    let Some(factors) = surface.factors else {
        // Said by the source, so the graph states it, as for a glTF. Unsaid,
        // the material takes its mesh's.
        if surface.double_sided {
            set_output(graph, DOUBLE_SIDED, true.into());
        }
        for (row, image) in surface.images.iter().enumerate() {
            if image.role == SourceImageRole::BaseColor && has_cut_out(&image.path) {
                add_cut_out(graph, row)?;
            }
        }
        return Ok(());
    };
    let alpha = factors.base_color[3].clamp(0.0, 1.0);
    if factors.double_sided {
        set_output(graph, DOUBLE_SIDED, true.into());
    }
    if factors.unlit {
        set_output(graph, "unlit", true.into());
    }
    if factors.clearcoat > 0.0 {
        set_output(graph, "clearcoat", factors.clearcoat.clamp(0.0, 1.0).into());
        set_output(
            graph,
            "clearcoat_roughness",
            factors.clearcoat_roughness.clamp(0.0, 1.0).into(),
        );
    }
    if factors.specular_color != [1.0; 3] || factors.specular_weight != 1.0 {
        set_output(
            graph,
            "specular_color",
            serde_json::json!(factors.specular_color),
        );
        set_output(
            graph,
            "specular_weight",
            factors.specular_weight.clamp(0.0, 1.0).into(),
        );
    }
    if factors.sheen_color.iter().any(|c| *c > 0.0) {
        set_output(graph, "sheen_color", serde_json::json!(factors.sheen_color));
        set_output(
            graph,
            "sheen_roughness",
            factors.sheen_roughness.clamp(0.0, 1.0).into(),
        );
    }
    // A thin two-sided surface (a leaf, paper): the graph's `transmission`,
    // tinted by its base colour. A leaf's share is a multiple of its colour
    // (a dark leaf passes several times it), kept to the row's bound
    // (`helio_mats::TRANSMISSION_MAX`; the frame bounds it by energy, not
    // the colour). Glass's weight below stays a share, at most one.
    if factors.transmission > 0.0 {
        set_output(
            graph,
            TRANSMISSION,
            factors
                .transmission
                .clamp(0.0, helio_mats::TRANSMISSION_MAX)
                .into(),
        );
    }
    // Glass (`KHR_materials_transmission`, `_ior`, `_volume`): the scene
    // behind shows through it refracted, tinted and absorbed
    // (`helio_mats::MaterialGlass`), so it is drawn by the transparent drawer,
    // fully covering where the source covers. Not the leaves' scattering pin.
    if factors.specular_transmission > 0.0 {
        set_output(
            graph,
            SPECULAR_TRANSMISSION,
            factors.specular_transmission.clamp(0.0, 1.0).into(),
        );
        set_output(graph, IOR, factors.ior.clamp(1.0, 4.0).into());
        if factors.thickness > 0.0 {
            set_output(graph, THICKNESS, factors.thickness.into());
        }
        if factors.attenuation_distance > 0.0 && factors.attenuation_color != [1.0; 3] {
            set_output(
                graph,
                ATTENUATION_COLOR,
                serde_json::json!(factors.attenuation_color),
            );
            set_output(
                graph,
                ATTENUATION_DISTANCE,
                factors.attenuation_distance.into(),
            );
        }
        set_output(graph, BLEND, true.into());
        if matches!(factors.alpha, SourceAlpha::Opaque) {
            set_output(graph, "opacity", alpha.into());
        }
    }
    match factors.alpha {
        SourceAlpha::Opaque => {}
        SourceAlpha::Mask { cutoff } => {
            if let Some(row) = base_color {
                add_cut_out(graph, row)?;
                // The factor's alpha scales the texel's before the test.
                set_output(
                    graph,
                    ALPHA_CUTOFF,
                    (cutoff / alpha.max(1e-3)).min(1.0).into(),
                );
            }
        }
        // Foliage is often authored as blended with a base colour that is only
        // holes and solid: cut out, it draws the same and is lit, written to
        // depth and shadowed like the solid it is.
        SourceAlpha::Blend => match base_color {
            Some(row) if alpha >= 0.999 && is_stencil(&surface.images[row].path) => {
                add_cut_out(graph, row)?;
                add_foliage_response(graph)?;
            }
            _ => {
                set_output(graph, BLEND, true.into());
                set_output(graph, "opacity", alpha.into());
            }
        },
    }
    Ok(())
}

/// What a cut-out foliage stencil (a leaf card) gets beyond its colour: a
/// waxy gloss at grazing views (`grazing_gloss`, its roughness lowered toward
/// the silhouette) and a modest per-instance colour variation
/// (`instance_color`: a forest of one mesh is not one green). Both at their
/// node defaults, wired in front of the output's roughness and base colour
/// pins; a pin the graph leaves unwired keeps its constant (the roughness
/// moves into the node; a constant base colour is left as it is).
fn add_foliage_response(graph: &mut GraphDescription) -> Result<(), String> {
    let feed_of = |graph: &GraphDescription, pin: &str| {
        graph
            .connections
            .iter()
            .position(|c| c.target_node == "output" && c.target_pin == pin)
    };
    // The surface normal the gloss reads: what feeds the output's normal pin,
    // else the mesh's.
    let (normal_node, normal_pin) = match feed_of(graph, "normal") {
        Some(index) => {
            let c = &graph.connections[index];
            (c.source_node.clone(), c.source_pin.clone())
        }
        None => {
            graph.add_node(node("foliage_normal", "frag_normal", 600.0, 900.0)?);
            ("foliage_normal".to_string(), "result".to_string())
        }
    };
    if let Some(index) = feed_of(graph, "base_color") {
        graph.add_node(node(
            "foliage_instance_color",
            "instance_color",
            800.0,
            40.0,
        )?);
        graph.connections[index].target_node = "foliage_instance_color".into();
        graph.connections[index].target_pin = "color".into();
        connect(graph, "foliage_instance_color", "output", "base_color");
    }
    graph.add_node(node("foliage_view", "camera_vector", 600.0, 960.0)?);
    let mut gloss = node("foliage_gloss", "grazing_gloss", 800.0, 900.0)?;
    match feed_of(graph, "roughness") {
        Some(index) => {
            graph.connections[index].target_node = "foliage_gloss".into();
            graph.connections[index].target_pin = "roughness".into();
        }
        None => {
            let constant = graph.nodes["output"]
                .properties
                .get("roughness")
                .cloned()
                .unwrap_or_else(|| 0.5.into());
            gloss.properties.insert("roughness".into(), constant);
        }
    }
    graph.add_node(gloss);
    graph.add_connection(Connection::new(
        &normal_node,
        &normal_pin,
        "foliage_gloss",
        "normal",
        ConnectionType::Data,
    ));
    connect(graph, "foliage_view", "foliage_gloss", "view");
    connect(graph, "foliage_gloss", "output", "roughness");
    Ok(())
}

/// Texels below this alpha are clear and above [`SOLID_ALPHA`] solid, to
/// within a block format's error.
const CLEAR_ALPHA: u8 = 13;
const SOLID_ALPHA: u8 = 242;

/// Whether the alpha of the image at `path` is a stencil: solid parts, and more
/// clear texels than partly covered ones (a leaf's soft edge, not glass or a
/// stain).
fn is_stencil(path: &Path) -> bool {
    let Ok(decoded) = helio_textures::image_files::open(path) else {
        return false;
    };
    if !decoded.color().has_alpha() {
        return false;
    }
    let (mut clear, mut solid, mut partial) = (0usize, 0usize, 0usize);
    for texel in decoded.to_rgba8().pixels() {
        match texel[3] {
            a if a < CLEAR_ALPHA => clear += 1,
            a if a > SOLID_ALPHA => solid += 1,
            _ => partial += 1,
        }
    }
    solid > 0 && clear > partial
}

/// Store `value` as the output node's property `name`.
fn set_output(graph: &mut GraphDescription, name: &str, value: serde_json::Value) {
    if let Some(output) = graph.nodes.get_mut("output") {
        output.properties.insert(name.into(), value);
    }
}

/// The constants of the surface on the pins no image feeds.
fn add_constants(graph: &mut GraphDescription, surface: &SourceSurface) {
    let Some(factors) = surface.factors else {
        return;
    };
    let fed = |graph: &GraphDescription, pin: &str| {
        graph
            .connections
            .iter()
            .any(|c| c.target_node == "output" && c.target_pin == pin)
    };
    let [r, g, b, _] = factors.base_color;
    if !fed(graph, "base_color") {
        set_output(graph, "base_color", serde_json::json!([r, g, b, 1.0]));
    }
    if !fed(graph, "metallic") {
        set_output(graph, "metallic", factors.metallic.into());
    }
    if !fed(graph, "roughness") {
        set_output(graph, "roughness", factors.roughness.into());
    }
    let [r, g, b] = factors.emissive;
    if !fed(graph, "emissive_color") && factors.emissive.iter().any(|c| *c > 0.0) {
        set_output(graph, "emissive_color", serde_json::json!([r, g, b, 1.0]));
    }
}

/// Multiply the base colour by the mesh's vertex colours where the source does
/// (glTF's `COLOR_0`). Their alpha counts only in a blended surface; the
/// others get it opaque, for a mask painted there is not a hole.
fn add_vertex_colors(graph: &mut GraphDescription, surface: &SourceSurface) -> Result<(), String> {
    let factors = surface.factors.unwrap_or_default();
    if !(factors.vertex_colors || surface.vertex_colors) {
        return Ok(());
    }
    graph.add_node(node("vertex_color", "vertex_color", 450.0, 500.0)?);
    let mut paint = "vertex_color";
    if factors.alpha != SourceAlpha::Blend {
        let mut opaque = node("vertex_color_opaque", "with_alpha", 525.0, 500.0)?;
        opaque.properties.insert("alpha".into(), 1.0.into());
        graph.add_node(opaque);
        connect(graph, paint, "vertex_color_opaque", "color");
        paint = "vertex_color_opaque";
    }
    let mut tint = node("vertex_tint", COLOR_TINT, 750.0, 300.0)?;
    let base = graph
        .connections
        .iter()
        .position(|c| c.target_node == "output" && c.target_pin == "base_color")
        .map(|at| graph.connections.remove(at).source_node);
    if let Some(base) = base {
        graph.add_node(tint);
        connect(graph, &base, "vertex_tint", "color");
        connect(graph, paint, "vertex_tint", "tint");
    } else {
        let [r, g, b, _] = factors.base_color;
        tint.properties
            .insert("tint".into(), serde_json::json!([r, g, b, 1.0]));
        graph.add_node(tint);
        connect(graph, paint, "vertex_tint", "color");
    }
    connect(graph, "vertex_tint", "output", "base_color");
    Ok(())
}

/// The factor an image of `role` is multiplied by on its way to `pin`, where
/// the source states one other than 1.
fn factor_of(surface: &SourceSurface, role: SourceImageRole, pin: &str) -> Option<Factor> {
    let factors = surface.factors?;
    let color =
        |[r, g, b]: [f32; 3]| ([r, g, b] != [1.0; 3]).then_some(Factor::Color([r, g, b, 1.0]));
    let scalar = |value: f32| (value != 1.0).then_some(Factor::Scalar(value));
    match (role, pin) {
        (SourceImageRole::BaseColor, _) => {
            let [r, g, b, _] = factors.base_color;
            color([r, g, b])
        }
        (SourceImageRole::Emissive, _) => color(factors.emissive),
        (SourceImageRole::MetallicRoughness, "roughness") => scalar(factors.roughness),
        (SourceImageRole::MetallicRoughness, "metallic") => scalar(factors.metallic),
        _ => None,
    }
}

/// A constant an image is multiplied by.
#[derive(Clone, Copy)]
enum Factor {
    Color([f32; 4]),
    Scalar(f32),
}

/// A texel below this alpha is a hole rather than a slightly translucent one.
const CUT_OUT_ALPHA: u8 = 128;
/// The part of a base colour (1 in this many) that must be holes before the
/// material cuts out: stray texels of a lossy block format do not count.
const CUT_OUT_SHARE: usize = 200;

/// Whether the base colour at `image` has holes in its alpha, so that the
/// material is a cut-out (decals, grilles, foliage). An image that cannot be
/// read is not one; the material then fails to load it and says why.
fn has_cut_out(image: &Path) -> bool {
    let Ok(decoded) = helio_textures::image_files::open(image) else {
        return false;
    };
    if !decoded.color().has_alpha() {
        return false;
    }
    let texels = decoded.to_rgba8();
    let holes = texels.pixels().filter(|p| p[3] < CUT_OUT_ALPHA).count();
    holes * CUT_OUT_SHARE > texels.pixels().len()
}

/// Cut the material out by the alpha of the sample in row `row`: its alpha
/// channel into `opacity_mask`, the one mask shape every pass cuts out with.
fn add_cut_out(graph: &mut GraphDescription, row: usize) -> Result<(), String> {
    let alpha = format!("component_a_{row}_opacity_mask");
    graph.add_node(node(
        &alpha,
        "component_a",
        600.0,
        row as f64 * 220.0 + 110.0,
    )?);
    connect(graph, &format!("sample_{row}"), &alpha, "vec");
    connect(graph, &alpha, "output", "opacity_mask");
    Ok(())
}

/// How the graph names `image`: project-relative when it is in the project,
/// otherwise a copy in `folder`, beside the mesh (a material can only sample
/// project files). An existing file of that name is left alone.
fn texture_reference(image: &Path, folder: &Path, project_root: &Path) -> Result<String, String> {
    let inside = if image.starts_with(project_root) {
        image.to_path_buf()
    } else {
        let copy = folder.join(image.file_name().ok_or("image has no file name")?);
        if !engine_fs::virtual_fs::exists(&copy).unwrap_or(false) {
            engine_fs::virtual_fs::copy(image, &copy)
                .map_err(|error| format!("copy {}: {error}", image.display()))?;
        }
        copy
    };
    Ok(inside
        .strip_prefix(project_root)
        .unwrap_or(&inside)
        .to_string_lossy()
        .replace('\\', "/"))
}

fn node(id: &str, kind: &str, x: f64, y: f64) -> Result<NodeInstance, String> {
    let definition = NodeDefinitions::load()
        .get_node_definition(kind)
        .ok_or_else(|| format!("shader node '{kind}' is not available"))?;
    let pin_type = |pin: &crate::definitions::PinDefinition| pin.data_type.clone();
    let mut instance = NodeInstance::new(id, kind, Position { x, y });
    for input in &definition.inputs {
        instance.inputs.push(PinInstance::new(
            input.id.clone(),
            Pin::new(
                input.id.clone(),
                input.name.clone(),
                pin_type(input),
                PinType::Input,
            ),
        ));
    }
    for output in &definition.outputs {
        instance.outputs.push(PinInstance::new(
            output.id.clone(),
            Pin::new(
                output.id.clone(),
                output.name.clone(),
                pin_type(output),
                PinType::Output,
            ),
        ));
    }
    Ok(instance)
}

fn connect(graph: &mut GraphDescription, from: &str, to: &str, pin: &str) {
    graph.add_connection(Connection::new(
        from,
        "result",
        to,
        pin,
        ConnectionType::Data,
    ));
}

/// The texture transform node reading the mesh UV through `transform`,
/// added once per distinct transform (the images of a glTF material usually
/// share one, which the user then edits in one place): its id.
fn uv_transform_node(
    graph: &mut GraphDescription,
    transforms: &mut Vec<(SourceUvTransform, String, String)>,
    transform: SourceUvTransform,
    from: &str,
    y: f64,
) -> Result<String, String> {
    if let Some((_, _, id)) = transforms
        .iter()
        .find(|(known, source, _)| *known == transform && source == from)
    {
        return Ok(id.clone());
    }
    let id = format!("uv_transform_{}", transforms.len());
    let mut instance = node(&id, TEXTURE_TRANSFORM, 150.0, y)?;
    let as_materials = helio_mats::TextureTransform {
        offset: transform.offset,
        scale: transform.scale,
        rotation_radians: transform.rotation,
    };
    for (pin, value) in texture_transform_properties(&as_materials) {
        instance.properties.insert(pin.into(), value);
    }
    graph.add_node(instance);
    connect(graph, from, &id, "uv");
    transforms.push((transform, from.to_owned(), id.clone()));
    Ok(id)
}

/// One image sample per image, wired to the output pin its role feeds. A
/// normal map goes through a `normal_map` node first: the output's normal pin
/// takes a world-space `vec3`, and the sample is a tangent-space `vec4`. One
/// whose green points down (DirectX) is flipped by a `flip_green` node ahead
/// of the decode, which reads OpenGL's.
///
/// An image the source reads through a UV transform (glTF
/// `KHR_texture_transform`) is sampled through a texture transform node
/// with that transform, so the material tiles as the source does and the
/// tiling is the material's own, editable in the graph. A normal map's
/// tangent frame stays the mesh UV's, as the material rows' (the vertex
/// tangents) and glTF viewers' do. An image the source reads from UV set 1
/// is sampled at a `frag_uv1` node (`MaterialInput::tex_coords1`, unorm16
/// over 0..1 as the vertex stores it); a higher set reads set 0.
fn build_graph(
    surface: &SourceSurface,
    mut reference: impl FnMut(&Path) -> Result<String, String>,
) -> Result<GraphDescription, String> {
    let mut graph = GraphDescription::new(&surface.name);
    graph.add_node(node("output", "fragment_output", 900.0, 200.0)?);
    graph.add_node(node("uv", "frag_uv", 0.0, 200.0)?);
    let mut transforms = Vec::new();

    for (row, image) in surface.images.iter().enumerate() {
        // Glass's transmission by texel feeds no pin: the graph names it
        // (`specular_transmission_texture`), its share scaled by the red.
        if image.role == SourceImageRole::Transmission {
            graph
                .nodes
                .get_mut("output")
                .expect("added above")
                .properties
                .insert(
                    SPECULAR_TRANSMISSION_TEXTURE.into(),
                    serde_json::json!(reference(&image.path)?),
                );
            continue;
        }
        // An occlusion map that is the colour map itself (an asset that points
        // both slots at one image) is not an occlusion: its red would darken
        // the indirect light by the colour's red, and it is decoded as colour
        // (one image, one encoding) so the darkening is also gamma-wrong.
        if image.role == SourceImageRole::Occlusion
            && surface.images.iter().any(|other| {
                matches!(
                    other.role,
                    SourceImageRole::BaseColor | SourceImageRole::Emissive
                ) && other.path == image.path
            })
        {
            tracing::warn!(
                surface = %surface.name,
                image = %image.path.display(),
                "the occlusion map is the colour map: no ambient occlusion is read from it"
            );
            continue;
        }
        let y = row as f64 * 220.0;
        // UV set 1 is the mesh's second set (`frag_uv1`); a mesh stores two, so a higher
        // set reads set 0 (the converter drops those channels).
        let uv = match image.uv_set {
            0 => "uv",
            1 => {
                if !graph.nodes.contains_key("uv1") {
                    graph.add_node(node("uv1", "frag_uv1", 0.0, 400.0)?);
                }
                "uv1"
            }
            set => {
                tracing::warn!(
                    surface = %surface.name,
                    image = %image.path.display(),
                    uv_set = set,
                    "the image is read from UV set 0: a mesh carries two UV sets"
                );
                "uv"
            }
        };
        let sample = format!("sample_{row}");
        let mut sampler = node(&sample, "sample_texture", 300.0, y)?;
        sampler
            .properties
            .insert("texture".into(), serde_json::json!(reference(&image.path)?));
        graph.add_node(sampler);
        let at = if image.transform.is_identity() {
            uv.to_string()
        } else {
            uv_transform_node(&mut graph, &mut transforms, image.transform, uv, y)?
        };
        connect(&mut graph, &at, &sample, "uv");

        // (channel node, output pin) pairs fed by this image.
        let feeds: &[(Option<&str>, &str)] = match image.role {
            SourceImageRole::BaseColor => &[(None, "base_color")],
            SourceImageRole::Emissive => &[(None, "emissive_color")],
            SourceImageRole::MetallicRoughness => &[
                (Some("component_g"), "roughness"),
                (Some("component_b"), "metallic"),
            ],
            SourceImageRole::Roughness => &[(Some("component_r"), "roughness")],
            SourceImageRole::Metallic => &[(Some("component_r"), "metallic")],
            SourceImageRole::Occlusion => &[(Some("component_r"), "ambient_occlusion")],
            SourceImageRole::Normal => &[(None, "normal")],
            SourceImageRole::Transmission => &[],
        };
        let mut from = sample;
        if image.green_down {
            let flip = format!("flip_green_{row}");
            graph.add_node(node(&flip, "flip_green", 450.0, y)?);
            connect(&mut graph, &from, &flip, "texel");
            from = flip;
        }
        if let Some(Factor::Color(tint)) = factor_of(surface, image.role, "") {
            let tinted = format!("tint_{row}");
            let mut instance = node(&tinted, COLOR_TINT, 450.0, y)?;
            instance
                .properties
                .insert("tint".into(), serde_json::json!(tint));
            graph.add_node(instance);
            connect(&mut graph, &from, &tinted, "color");
            from = tinted;
        }
        if image.role == SourceImageRole::Emissive && image.strength != 1.0 {
            // The output emits `rgb * a`: the strength goes in the alpha.
            let scaled = format!("with_alpha_{row}");
            let mut instance = node(&scaled, "with_alpha", 525.0, y)?;
            instance
                .properties
                .insert("alpha".into(), serde_json::json!(image.strength));
            graph.add_node(instance);
            connect(&mut graph, &from, &scaled, "color");
            from = scaled;
        }
        for (channel, pin) in feeds {
            let factor = match factor_of(surface, image.role, pin) {
                Some(Factor::Scalar(value)) => Some(value),
                _ => None,
            };
            feed_pin(&mut graph, &from, *channel, pin, factor, row, y)?;
        }
    }
    add_constants(&mut graph, surface);
    add_vertex_colors(&mut graph, surface)?;
    Ok(graph)
}

/// The WGSL type of the output pin `pin` of the shader node `kind`.
fn param_type(kind: &str, pin: &str) -> Option<String> {
    psgc::get_shader_nodes()
        .into_iter()
        .find(|meta| meta.name == kind)?
        .params
        .into_iter()
        .find(|param| param.name == pin)
        .map(|param| param.param_type)
}

/// The WGSL type the shader node `kind` returns.
fn return_type(kind: &str) -> Option<String> {
    psgc::get_shader_nodes()
        .into_iter()
        .find(|meta| meta.name == kind)?
        .return_type
        .map(|ty| ty.type_string)
}

/// The conversion node that turns a `from` value into a `to` value, with the
/// name of its input pin.
fn conversion_node(from: &str, to: &str) -> Option<(String, String)> {
    psgc::get_shader_nodes().into_iter().find_map(|meta| {
        let conversion = meta.conversion.as_ref()?;
        (conversion.from_type.type_string == from && conversion.to_type.type_string == to)
            .then(|| Some((meta.name.clone(), meta.params.first()?.name.clone())))
            .flatten()
    })
}

/// Feed an image sample (`sample`, the sample node or a node after it) to the
/// output pin `pin`, adding whatever nodes the pin's type needs. The sample is
/// a `vec4`; the importer reads the type the pin declares and builds the path
/// to it:
///
/// - a channel pick when the role names a channel (`vec4` to `f32`);
/// - a `normal_map` decode for the `normal` pin, which takes a world-space
///   `vec3` and not a tangent-space texel;
/// - the registered conversion node for any other mismatch;
/// - a multiplication by `factor`, for a channel the source scales.
///
/// A pin with no way to get its type from the sample is an error, so the
/// importer never writes a graph whose connection the compiler would reject.
fn feed_pin(
    graph: &mut GraphDescription,
    sample: &str,
    channel: Option<&str>,
    pin: &str,
    factor: Option<f32>,
    row: usize,
    y: f64,
) -> Result<(), String> {
    let target = param_type("fragment_output", pin)
        .ok_or_else(|| format!("the material output has no '{pin}' pin"))?;
    let mut from = sample.to_string();
    let mut current = return_type("sample_texture").ok_or("sample_texture has no type")?;

    if let Some(kind) = channel {
        let id = format!("{kind}_{row}_{pin}");
        graph.add_node(node(&id, kind, 600.0, y)?);
        connect(graph, &from, &id, "vec");
        current = return_type(kind).ok_or_else(|| format!("{kind} has no type"))?;
        from = id;
    }

    if pin == "normal" && current == "vec4<f32>" {
        // The decode builds a tangent frame from the surface normal and world
        // position; every normal map shares those two inputs.
        for (id, kind) in [
            ("normal_in", "frag_normal"),
            ("position_in", "world_position"),
        ] {
            if !graph.nodes.contains_key(id) {
                graph.add_node(node(id, kind, 300.0, y + 110.0)?);
            }
        }
        let decode = format!("normal_map_{row}");
        graph.add_node(node(&decode, "normal_map", 600.0, y)?);
        connect(graph, &from, &decode, "texel");
        connect(graph, "uv", &decode, "uv");
        connect(graph, "normal_in", &decode, "normal");
        connect(graph, "position_in", &decode, "position");
        current = return_type("normal_map").ok_or("normal_map has no type")?;
        from = decode;
    }

    if current != target {
        let (kind, input) = conversion_node(&current, &target)
            .ok_or_else(|| format!("no conversion from {current} to {target} for '{pin}'"))?;
        let id = format!("{kind}_{row}_{pin}");
        graph.add_node(node(&id, &kind, 750.0, y)?);
        connect(graph, &from, &id, &input);
        from = id;
    }
    if let Some(factor) = factor {
        let id = format!("factor_{row}_{pin}");
        let mut instance = node(&id, "multiply", 800.0, y)?;
        instance
            .properties
            .insert("b".into(), serde_json::json!(factor));
        graph.add_node(instance);
        connect(graph, &from, &id, "a");
        from = id;
    }
    connect(graph, &from, "output", pin);
    Ok(())
}

#[cfg(test)]
mod tests {
    /// A scratch directory removed on drop (the crate has no tempfile dependency,
    /// so its tests build from the root workspace too).
    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("shader-import-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    use super::*;
    use crate::io::formats::deserialize_shader;
    use plugin_editor_api::SourceImage;
    use std::path::PathBuf;

    fn surface(roles: &[(SourceImageRole, &str)]) -> SourceSurface {
        SourceSurface {
            slot: 1,
            name: "Rock Wall".into(),
            factors: None,
            images: roles
                .iter()
                .map(|(role, file)| SourceImage::new(*role, PathBuf::from(file)))
                .collect(),
            double_sided: false,
            vertex_colors: false,
        }
    }

    #[test]
    fn roles_feed_their_output_pins() {
        let graph = build_graph(
            &surface(&[
                (SourceImageRole::BaseColor, "a.png"),
                (SourceImageRole::MetallicRoughness, "mr.png"),
                (SourceImageRole::Normal, "n.png"),
            ]),
            |path| Ok(path.to_string_lossy().into_owned()),
        )
        .unwrap();
        let into_output = |pin: &str| {
            graph
                .connections
                .iter()
                .any(|c| c.target_node == "output" && c.target_pin == pin)
        };
        assert!(into_output("base_color") && into_output("roughness") && into_output("metallic"));
        // The normal map is decoded to a world-space vec3 and feeds `normal`.
        assert!(into_output("normal"));
        assert_eq!(graph.nodes["normal_map_2"].node_type, "normal_map");
        let feeds = |from: &str, pin: &str| {
            graph.connections.iter().any(|c| {
                c.source_node == from && c.target_node == "normal_map_2" && c.target_pin == pin
            })
        };
        assert!(feeds("sample_2", "texel") && feeds("uv", "uv"));
        assert!(feeds("normal_in", "normal") && feeds("position_in", "position"));
        assert!(
            graph
                .connections
                .iter()
                .all(|c| !(c.source_node == "sample_2" && c.target_node == "output"))
        );
        assert_eq!(
            graph.nodes["sample_1"].properties["texture"],
            serde_json::json!("mr.png")
        );
    }

    #[test]
    fn an_occlusion_map_that_is_the_colour_map_feeds_no_occlusion() {
        let graph = build_graph(
            &surface(&[
                (SourceImageRole::BaseColor, "a.png"),
                (SourceImageRole::Occlusion, "a.png"),
            ]),
            |path| Ok(path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(
            graph
                .connections
                .iter()
                .all(|c| c.target_pin != "ambient_occlusion")
        );
        assert!(
            graph
                .connections
                .iter()
                .any(|c| c.target_pin == "base_color")
        );
        let separate = build_graph(
            &surface(&[
                (SourceImageRole::BaseColor, "a.png"),
                (SourceImageRole::Occlusion, "o.png"),
            ]),
            |path| Ok(path.to_string_lossy().into_owned()),
        )
        .unwrap();
        assert!(
            separate
                .connections
                .iter()
                .any(|c| c.target_pin == "ambient_occlusion")
        );
    }

    /// An image the source reads from UV set 1 is sampled at a `frag_uv1` node; the others
    /// still read `frag_uv`.
    #[test]
    fn an_image_read_from_the_second_uv_set_is_sampled_at_frag_uv1() {
        let mut surface = surface(&[
            (SourceImageRole::BaseColor, "a.png"),
            (SourceImageRole::Emissive, "e.png"),
        ]);
        surface.images[1].uv_set = 1;
        let graph = build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        let source_of = |sample: &str| {
            let connection = graph
                .connections
                .iter()
                .find(|c| c.target_node == sample && c.target_pin == "uv")
                .expect("the sample's uv is wired");
            graph.nodes[&connection.source_node].node_type.clone()
        };
        assert_eq!(source_of("sample_0"), "frag_uv");
        assert_eq!(source_of("sample_1"), "frag_uv1");
        // The compiled material reads the drawer's second set for that sample only.
        let compiled = materials_component::graph::compile_material_graph(
            &graph,
            &std::collections::HashMap::from([("a.png".to_string(), 0), ("e.png".to_string(), 1)]),
        )
        .unwrap();
        assert!(
            compiled.contains("let uv1 = input.tex_coords1;"),
            "{compiled}"
        );
        assert!(!compiled.contains("let uv1 = uv;"), "{compiled}");
        assert!(
            compiled.contains("let node_uv1_result = uv1;"),
            "{compiled}"
        );
        assert!(compiled.contains("1u), (node_uv1_result))"), "{compiled}");
        assert!(compiled.contains("0u), (node_uv_result))"), "{compiled}");
    }

    #[test]
    fn every_connection_matches_the_type_its_pin_declares() {
        let graph = build_graph(
            &surface(&[
                (SourceImageRole::BaseColor, "a.png"),
                (SourceImageRole::MetallicRoughness, "mr.png"),
                (SourceImageRole::Occlusion, "o.png"),
                (SourceImageRole::Emissive, "e.png"),
                (SourceImageRole::Normal, "n.png"),
            ]),
            |path| Ok(path.to_string_lossy().into_owned()),
        )
        .unwrap();
        for connection in graph
            .connections
            .iter()
            .filter(|c| c.target_node == "output")
        {
            let source = &graph.nodes[&connection.source_node].node_type;
            assert_eq!(
                return_type(source),
                param_type("fragment_output", &connection.target_pin),
                "{} ({source}) into {}",
                connection.source_node,
                connection.target_pin
            );
        }
    }

    #[test]
    fn a_mismatched_pin_gets_the_registered_conversion_and_an_impossible_one_is_an_error() {
        assert_eq!(
            conversion_node("vec4<f32>", "vec3<f32>"),
            Some(("vec4_to_vec3".to_string(), "input".to_string()))
        );
        assert!(conversion_node("vec4<f32>", "TextureSrc").is_none());

        // `normal_in` is a vec3 into a vec4 pin: one conversion node between.
        let mut graph = GraphDescription::new("g");
        graph.add_node(node("output", "fragment_output", 0.0, 0.0).unwrap());
        graph.add_node(node("normal_in", "frag_normal", 0.0, 0.0).unwrap());
        let (kind, input) = conversion_node("vec3<f32>", "vec4<f32>").unwrap();
        assert_eq!(kind, "vec3_to_vec4");
        assert_eq!(input, "input");
        assert!(feed_pin(&mut graph, "sample_0", None, "no_such_pin", None, 0, 0.0).is_err());
    }

    #[test]
    fn run_writes_a_loadable_material_once_and_keeps_edits() {
        let dir = TempDir::new();
        let root = dir.path();
        std::fs::write(root.join("rock.png"), b"png").unwrap();
        let native = root.join("rock.mesh");
        let surfaces = vec![
            surface(&[(
                SourceImageRole::BaseColor,
                root.join("rock.png").to_str().unwrap(),
            )]),
            SourceSurface {
                slot: 0,
                name: "Bare".into(),
                images: vec![],
                factors: None,
                double_sided: false,
                vertex_colors: false,
            },
        ];
        let context = ImportCompanionContext {
            project_root: root,
            source: &root.join("rock.fbx"),
            native_asset: &native,
            surfaces: &surfaces,
        };
        let outputs = MaterialFromImages.run(&context).unwrap();
        assert_eq!(outputs.len(), 1, "only surfaces with images get a material");
        assert_eq!(outputs[0].assign_to_slot, Some(1));
        // Flat: beside the mesh, named for the model and surface.
        assert_eq!(outputs[0].path, root.join("rock_Rock_Wall.material"));
        let graph_file = outputs[0].path.join(GRAPH_FILE);
        let written = std::fs::read_to_string(&graph_file).unwrap();
        let asset = deserialize_shader(&written).unwrap();
        assert_eq!(
            asset.main_graph.nodes["sample_0"].properties["texture"],
            serde_json::json!("rock.png")
        );

        std::fs::write(&graph_file, "edited").unwrap();
        MaterialFromImages.run(&context).unwrap();
        assert_eq!(std::fs::read_to_string(&graph_file).unwrap(), "edited");
    }

    #[test]
    fn a_single_surface_model_gets_one_material_named_for_the_model_and_images_outside_the_project_are_copied_flat()
     {
        let outside = TempDir::new();
        let project = TempDir::new();
        let root = project.path();
        let sub = root.join("props");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(outside.path().join("a_BaseColor.jpg"), b"jpg").unwrap();
        let surfaces = vec![SourceSurface {
            slot: 0,
            name: "Material.001".into(),
            factors: None,
            images: vec![plugin_editor_api::SourceImage::new(
                SourceImageRole::BaseColor,
                outside.path().join("a_BaseColor.jpg"),
            )],
            double_sided: false,
            vertex_colors: false,
        }];
        let context = ImportCompanionContext {
            project_root: root,
            source: &sub.join("crate.fbx"),
            native_asset: &sub.join("crate.mesh"),
            surfaces: &surfaces,
        };
        let outputs = MaterialFromImages.run(&context).unwrap();
        assert_eq!(outputs[0].path, sub.join("crate.material"));
        assert!(sub.join("a_BaseColor.jpg").exists());
        let written = std::fs::read_to_string(sub.join("crate.material").join(GRAPH_FILE)).unwrap();
        assert!(written.contains("props/a_BaseColor.jpg"));
    }

    /// A source that says a surface is two-sided gets the property in the written
    /// graph, which saving keeps (Plugin_Materials#14).
    #[test]
    fn a_double_sided_source_surface_is_written_as_a_two_sided_material() {
        let dir = TempDir::new();
        let root = dir.path();
        std::fs::write(root.join("leaf.png"), b"png").unwrap();
        let mut leaves = surface(&[(
            SourceImageRole::BaseColor,
            root.join("leaf.png").to_str().unwrap(),
        )]);
        leaves.double_sided = true;
        let surfaces = vec![leaves];
        let context = ImportCompanionContext {
            project_root: root,
            source: &root.join("tree.fbx"),
            native_asset: &root.join("tree.mesh"),
            surfaces: &surfaces,
        };
        let outputs = MaterialFromImages.run(&context).unwrap();
        let written = std::fs::read_to_string(outputs[0].path.join(GRAPH_FILE)).unwrap();
        let asset = deserialize_shader(&written).unwrap();
        assert_eq!(
            materials_component::graph::double_sided_set(&asset.main_graph),
            Some(true)
        );
        // Saved again as the editor writes it, the property stays.
        let saved = serialize_shader_with_header(&asset).unwrap();
        assert_eq!(
            materials_component::graph::double_sided_set(
                &deserialize_shader(&saved).unwrap().main_graph
            ),
            Some(true)
        );
    }

    #[test]
    fn offer_needs_the_mesh_importer_and_nearby_images() {
        let sources = [PathBuf::from("a.fbx")];
        let probe = |importer, nearby: &[PathBuf]| {
            MaterialFromImages
                .offer(&ImportProbe {
                    importer,
                    sources: &sources,
                    nearby_images: nearby,
                })
                .is_some()
        };
        assert!(probe("mesh", &[PathBuf::from("x.png")]));
        assert!(!probe("mesh", &[]));
        assert!(!probe("other", &[PathBuf::from("x.png")]));
    }

    #[test]
    fn a_base_colour_with_holes_is_imported_as_a_cut_out() {
        let dir = TempDir::new();
        let root = dir.path();
        let image = |name: &str, alpha: fn(u32) -> u8| {
            let path = root.join(name);
            image::RgbaImage::from_fn(16, 16, |x, _| image::Rgba([200, 100, 50, alpha(x)]))
                .save(&path)
                .unwrap();
            path
        };
        let holes = image("holes.png", |x| if x < 4 { 0 } else { 255 });
        let nearly_opaque = image("solid.png", |_| 247);
        assert!(has_cut_out(&holes));
        assert!(!has_cut_out(&nearly_opaque));

        let surface = SourceSurface {
            slot: 0,
            name: "decal".into(),
            factors: None,
            images: vec![SourceImage::new(SourceImageRole::BaseColor, holes)],
            double_sided: false,
            vertex_colors: false,
        };
        let material = root.join("decal.material");
        write_material(&material, root, &surface, root).unwrap();
        let written = std::fs::read_to_string(material.join(GRAPH_FILE)).unwrap();
        let graph = deserialize_shader(&written).unwrap().main_graph;
        assert_eq!(
            materials_component::graph::opacity_mask(&graph),
            materials_component::graph::GraphMask::TextureAlpha {
                texture: "holes.png".into(),
                transform: helio_mats::TextureTransform::IDENTITY,
            }
        );
    }

    fn factors(alpha: SourceAlpha) -> plugin_editor_api::SourceFactors {
        plugin_editor_api::SourceFactors {
            base_color: [0.5, 0.25, 1.0, 0.35],
            metallic: 1.0,
            roughness: 0.4,
            emissive: [0.0; 3],
            alpha,
            transmission: 0.0,
            specular_transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0; 3],
            attenuation_distance: 0.0,
            double_sided: false,
            sheen_color: [0.0; 3],
            sheen_roughness: 0.0,
            unlit: false,
            specular_color: [1.0; 3],
            specular_weight: 1.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.0,
            vertex_colors: false,
        }
    }

    /// A blended decal keeps its factor as its opacity and is no cut-out,
    /// whatever holes its texture has; the other constants multiply their
    /// images and fill the pins without one.
    #[test]
    fn a_source_with_factors_is_covered_and_scaled_as_it_says() {
        let dir = TempDir::new();
        let root = dir.path();
        let holes = root.join("decal.png");
        image::RgbaImage::from_fn(16, 16, |x, _| image::Rgba([9, 9, 9, (x * 16) as u8]))
            .save(&holes)
            .unwrap();
        let surface = SourceSurface {
            slot: 0,
            name: "decal".into(),
            images: vec![SourceImage::new(SourceImageRole::BaseColor, holes)],
            factors: Some(factors(SourceAlpha::Blend)),
            double_sided: false,
            vertex_colors: false,
        };
        let material = root.join("decal.material");
        write_material(&material, root, &surface, root).unwrap();
        let written = std::fs::read_to_string(material.join(GRAPH_FILE)).unwrap();
        let graph = deserialize_shader(&written).unwrap().main_graph;
        use materials_component::graph;
        assert_eq!(graph::opacity_mask(&graph), graph::GraphMask::None);
        assert_eq!(graph::translucency(&graph), Some(0.35));
        assert_eq!(graph.nodes["tint_0"].node_type, COLOR_TINT);
        assert_eq!(
            graph.nodes["output"].properties["roughness"].as_f64(),
            Some(f64::from(0.4f32))
        );
        assert_eq!(
            graph::role_textures(&graph)[0]
                .as_ref()
                .map(|r| r.texture.as_str()),
            Some("decal.png")
        );
        let preview = materials_component::graph_preview::compile_graph(&graph, root).unwrap();
        let program = materials_component::preview_program::program_source(&preview).unwrap();
        crate::features::compilation::compiler::validate_wgsl(&program).unwrap();

        // An opaque source's alpha is not coverage; a masked one cuts out at
        // its cutoff.
        let opaque = SourceSurface {
            factors: Some(factors(SourceAlpha::Opaque)),
            ..surface.clone()
        };
        let mut graph = build_graph(&opaque, |_| Ok("decal.png".into())).unwrap();
        add_coverage(&mut graph, &opaque).unwrap();
        assert_eq!(materials_component::graph::translucency(&graph), None);
        assert_eq!(
            materials_component::graph::opacity_mask(&graph),
            materials_component::graph::GraphMask::None
        );
        let mut masked = opaque.clone();
        masked.factors = Some(plugin_editor_api::SourceFactors {
            base_color: [1.0; 4],
            ..factors(SourceAlpha::Mask { cutoff: 0.25 })
        });
        let mut graph = build_graph(&masked, |_| Ok("decal.png".into())).unwrap();
        add_coverage(&mut graph, &masked).unwrap();
        assert_eq!(materials_component::graph::alpha_cutoff(&graph), 0.25);
        assert_ne!(
            materials_component::graph::opacity_mask(&graph),
            materials_component::graph::GraphMask::None
        );
    }

    /// A source that multiplies its colour by its mesh's vertex colours gets the
    /// node that reads them, over its image or its constant, and an export of the
    /// graph finds them again. Only a blended surface keeps their alpha.
    #[test]
    fn vertex_colours_multiply_the_base_colour() {
        let dir = TempDir::new();
        let root = dir.path();
        let image = root.join("wall.png");
        image::RgbaImage::from_pixel(4, 4, image::Rgba([9, 9, 9, 255]))
            .save(&image)
            .unwrap();
        for (images, alpha) in [
            (vec![image.clone()], SourceAlpha::Opaque),
            (vec![image], SourceAlpha::Blend),
            (Vec::new(), SourceAlpha::Opaque),
        ] {
            let textured = !images.is_empty();
            let surface = SourceSurface {
                slot: 0,
                name: "wall".into(),
                images: images
                    .into_iter()
                    .map(|image| SourceImage::new(SourceImageRole::BaseColor, image))
                    .collect(),
                factors: Some(plugin_editor_api::SourceFactors {
                    vertex_colors: true,
                    ..factors(alpha)
                }),
                double_sided: false,
                vertex_colors: false,
            };
            let mut graph = build_graph(&surface, |_| Ok("wall.png".into())).unwrap();
            add_coverage(&mut graph, &surface).unwrap();
            assert_eq!(
                graph.nodes.contains_key("vertex_color_opaque"),
                alpha != SourceAlpha::Blend
            );
            let preview = materials_component::graph_preview::compile_graph(&graph, root).unwrap();
            let program = materials_component::preview_program::program_source(&preview).unwrap();
            assert!(program.contains("let vertex_color = material_vertex_color;"));
            crate::features::compilation::compiler::validate_wgsl(&program).unwrap();

            let saved = root.join("wall.material");
            write_material(&saved, root, &surface, root).unwrap();
            use asset_export::SurfaceReader;
            let read = materials_component::export::MaterialSurfaceReader
                .read(root, "wall.material", &Default::default())
                .expect("a material")
                .unwrap();
            let found = read.surface.factors.unwrap();
            assert!(found.vertex_colors);
            assert_eq!(read.surface.images.len(), usize::from(textured));
            std::fs::remove_dir_all(&saved).unwrap();
        }
    }

    /// A foliage stencil gets a grazing gloss on its roughness and a per-instance
    /// colour on its base colour, and the colour's alpha, the textures' roles
    /// and the cut-out are untouched.
    #[test]
    fn a_foliage_stencil_gets_gloss_and_instance_colour() {
        let mut surface = surface(&[
            (SourceImageRole::BaseColor, "leaf.png"),
            (SourceImageRole::MetallicRoughness, "mr.png"),
        ]);
        surface.factors = Some(factors(SourceAlpha::Opaque));
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        let before = materials_component::graph::role_textures(&graph);
        add_foliage_response(&mut graph).unwrap();
        let feeds = |from: &str, to: &str, pin: &str| {
            graph
                .connections
                .iter()
                .any(|c| c.source_node == from && c.target_node == to && c.target_pin == pin)
        };
        assert!(feeds("foliage_instance_color", "output", "base_color"));
        assert!(feeds("foliage_gloss", "output", "roughness"));
        assert!(feeds("foliage_view", "foliage_gloss", "view"));
        assert!(feeds("foliage_normal", "foliage_gloss", "normal"));
        assert!(
            !graph.connections.iter().any(|c| c.target_node == "output"
                && c.target_pin == "roughness"
                && c.source_node != "foliage_gloss"),
            "the output's roughness has one feed"
        );
        assert_eq!(materials_component::graph::role_textures(&graph), before);
    }

    /// Roughness and metalness factors scale their channels, and the packed
    /// map still plays the row's role.
    /// A glTF surface that scatters light through itself becomes a graph with
    /// that transmission, and an opaque one sets none.
    #[test]
    fn a_transmissive_source_sets_the_graphs_transmission() {
        let mut surface = surface(&[(SourceImageRole::BaseColor, "c.png")]);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            transmission: 0.75,
            ..factors(SourceAlpha::Opaque)
        });
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(materials_component::graph::transmission(&graph), 0.75);
        surface.factors = Some(factors(SourceAlpha::Opaque));
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(materials_component::graph::transmission(&graph), 0.0);
    }

    /// A leaf's transmission is a multiple of its colour, not a share: the
    /// reference foliage's 1.1 to 2.8 reach the graph as they are, and only
    /// the row's bound caps them.
    #[test]
    fn a_leaf_transmits_several_times_its_colour() {
        let mut surface = surface(&[(SourceImageRole::BaseColor, "c.png")]);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            transmission: 2.4,
            ..factors(SourceAlpha::Opaque)
        });
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(materials_component::graph::transmission(&graph), 2.4);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            transmission: 70.0,
            ..factors(SourceAlpha::Opaque)
        });
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(
            materials_component::graph::transmission(&graph),
            helio_mats::TRANSMISSION_MAX
        );
    }

    /// An unlit source sets the graph's unlit property.
    #[test]
    fn an_unlit_source_sets_the_graphs_unlit() {
        let mut surface = surface(&[(SourceImageRole::BaseColor, "c.png")]);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            unlit: true,
            ..factors(SourceAlpha::Opaque)
        });
        let mut graph = GraphDescription::new("g");
        let out = node("output", "fragment_output", 0.0, 0.0).unwrap();
        graph.nodes.insert("output".into(), out);
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(
            graph.nodes["output"].properties.get("unlit"),
            Some(&serde_json::json!(true))
        );
    }

    /// A cloth's sheen layer reaches the graph's output properties.
    #[test]
    fn a_sheen_source_sets_the_graphs_sheen() {
        let mut surface = surface(&[(SourceImageRole::BaseColor, "c.png")]);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            sheen_color: [0.05, 0.17, 0.5],
            sheen_roughness: 0.6,
            ..factors(SourceAlpha::Opaque)
        });
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(
            materials_component::graph::sheen(&graph),
            Some(([0.05, 0.17, 0.5], 0.6))
        );
    }

    /// Glass (specular transmission) is drawn blended at the source's own
    /// coverage with its transmission, index and volume as the graph's glass,
    /// and sets no thin-transmission pin.
    #[test]
    fn glass_keeps_its_transmission_index_and_volume_not_leaf_transmission() {
        let mut surface = surface(&[(SourceImageRole::BaseColor, "c.png")]);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            specular_transmission: 1.0,
            ior: 1.33,
            thickness: 0.22,
            attenuation_color: [0.921, 0.64, 0.064],
            attenuation_distance: 0.155,
            ..factors(SourceAlpha::Opaque)
        });
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(materials_component::graph::transmission(&graph), 0.0);
        let output = &graph.nodes["output"];
        assert_eq!(output.properties["blend"], serde_json::Value::Bool(true));
        let opacity = match &output.properties["opacity"] {
            serde_json::Value::Number(n) => n.as_f64().unwrap() as f32,
            other => panic!("{other:?}"),
        };
        assert!((opacity - 0.35).abs() < 1e-5, "opacity {opacity}");
        let glass = materials_component::graph::glass(&graph).expect("glass");
        assert_eq!(glass.weight, 1.0);
        assert!((glass.ior - 1.33).abs() < 1e-6);
        assert!((glass.thickness - 0.22).abs() < 1e-6);
        let expected = helio_mats::MaterialGlass::absorption_of([0.921, 0.64, 0.064], 0.155);
        for (a, b) in glass.absorption.iter().zip(expected) {
            assert!(
                (a - b).abs() < 1e-4,
                "{:?} vs {expected:?}",
                glass.absorption
            );
        }
        // A two-sided source says so; a one-sided one writes nothing.
        assert!(materials_component::graph::double_sided(&graph) == false);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            double_sided: true,
            ..factors(SourceAlpha::Opaque)
        });
        let mut two_sided =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut two_sided, &surface).unwrap();
        assert!(materials_component::graph::double_sided(&two_sided));
        // A plain blended or opaque surface is no glass.
        surface.factors = Some(factors(SourceAlpha::Opaque));
        let mut graph =
            build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        add_coverage(&mut graph, &surface).unwrap();
        assert_eq!(materials_component::graph::glass(&graph), None);
    }

    #[test]
    fn channel_factors_multiply_the_packed_map() {
        let mut surface = surface(&[(SourceImageRole::MetallicRoughness, "mr.png")]);
        surface.factors = Some(plugin_editor_api::SourceFactors {
            metallic: 0.5,
            ..factors(SourceAlpha::Opaque)
        });
        let graph = build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        assert_eq!(graph.nodes["factor_0_roughness"].node_type, "multiply");
        assert_eq!(graph.nodes["factor_0_metallic"].node_type, "multiply");
        assert!(materials_component::graph::role_textures(&graph)[2].is_some());
    }

    #[test]
    fn an_emissive_strength_scales_the_emission() {
        let mut surface = surface(&[(SourceImageRole::Emissive, "e.png")]);
        surface.images[0].strength = 8.0;
        let graph = build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        let feeds = |from: &str, to: &str, pin: &str| {
            graph
                .connections
                .iter()
                .any(|c| c.source_node == from && c.target_node == to && c.target_pin == pin)
        };
        assert!(feeds("sample_0", "with_alpha_0", "color"));
        assert!(feeds("with_alpha_0", "output", "emissive_color"));
        assert_eq!(graph.nodes["with_alpha_0"].properties["alpha"], 8.0);
        let compiled = materials_component::graph::compile_material_graph(
            &graph,
            &std::collections::HashMap::from([("e.png".to_string(), 0)]),
        )
        .unwrap();
        assert!(
            compiled.contains("vec4<f32>((node_sample_0_result).rgb, (f32(8)))"),
            "{compiled}"
        );
        assert!(materials_component::graph::emits(&graph));
    }

    #[test]
    fn a_directx_normal_map_is_flipped_ahead_of_the_decode() {
        let mut surface = surface(&[(SourceImageRole::Normal, "n.png")]);
        surface.images[0].green_down = true;
        let graph = build_graph(&surface, |path| Ok(path.to_string_lossy().into_owned())).unwrap();
        let feeds = |from: &str, to: &str, pin: &str| {
            graph
                .connections
                .iter()
                .any(|c| c.source_node == from && c.target_node == to && c.target_pin == pin)
        };
        assert!(feeds("sample_0", "flip_green_0", "texel"));
        assert!(feeds("flip_green_0", "normal_map_0", "texel"));
        assert!(feeds("normal_map_0", "output", "normal"));
    }

    /// The Poly Haven tree's branches: base colour, normal and ARM read
    /// through `KHR_texture_transform` offset (0, -2.4), scale (15, 3.4);
    /// its occlusion as it is.
    fn branches(root: &Path) -> SourceSurface {
        let tiled = SourceUvTransform {
            offset: [0.0, -2.4],
            scale: [15.0, 3.4],
            rotation: 0.0,
        };
        let image = |role, file: &str, transform| {
            engine_fs::virtual_fs::write_file(&root.join(file), b"png").unwrap();
            SourceImage {
                transform,
                ..SourceImage::new(role, root.join(file))
            }
        };
        SourceSurface {
            slot: 0,
            name: "branches".into(),
            factors: None,
            images: vec![
                image(SourceImageRole::BaseColor, "bark_diff.png", tiled),
                image(SourceImageRole::Normal, "bark_nor.png", tiled),
                image(SourceImageRole::MetallicRoughness, "bark_arm.png", tiled),
                image(
                    SourceImageRole::Occlusion,
                    "bark_ao.png",
                    SourceUvTransform::IDENTITY,
                ),
            ],
            double_sided: false,
            vertex_colors: false,
        }
    }

    /// A transformed slot survives the import: the written `.material`
    /// samples its images through one texture transform node holding the
    /// slot's transform (shared by the images that share it), the untiled
    /// image and the normal map's tangent frame read the mesh UV, the asset
    /// saves and loads back unchanged, and the material compiles to a
    /// program that reads the transformed UV at its chained gradients.
    #[test]
    fn a_transformed_slot_is_sampled_through_a_texture_transform_node() {
        let dir = TempDir::new();
        let root = dir.path();
        let surfaces = vec![branches(root)];
        let context = ImportCompanionContext {
            project_root: root,
            source: &root.join("tree.gltf"),
            native_asset: &root.join("tree.mesh"),
            surfaces: &surfaces,
        };
        let outputs = MaterialFromImages.run(&context).unwrap();
        let written = String::from_utf8(
            engine_fs::virtual_fs::read_file(&outputs[0].path.join(GRAPH_FILE)).unwrap(),
        )
        .unwrap();
        let asset = deserialize_shader(&written).unwrap();
        let graph = &asset.main_graph;

        let transforms: Vec<_> = graph
            .nodes
            .values()
            .filter(|node| node.node_type == TEXTURE_TRANSFORM)
            .collect();
        assert_eq!(transforms.len(), 1, "one node for the shared transform");
        let transform = transforms[0];
        assert_eq!(
            materials_component::graph_nodes::texture_transform_of(transform),
            Some(helio_mats::TextureTransform {
                offset: [0.0, -2.4],
                scale: [15.0, 3.4],
                rotation_radians: 0.0,
            })
        );
        let feeds = |from: &str, to: &str, pin: &str| {
            graph
                .connections
                .iter()
                .any(|c| c.source_node == from && c.target_node == to && c.target_pin == pin)
        };
        assert!(feeds("uv", &transform.id, "uv"));
        for sample in ["sample_0", "sample_1", "sample_2"] {
            assert!(
                feeds(&transform.id, sample, "uv"),
                "{sample} reads the tiled UV"
            );
        }
        assert!(
            feeds("uv", "sample_3", "uv"),
            "the untiled image reads the mesh UV"
        );
        assert!(
            feeds("uv", "normal_map_1", "uv"),
            "the tangent frame is the mesh UV's"
        );

        // Save and load: the transform is part of the asset.
        let saved = serialize_shader_with_header(&asset).unwrap();
        let loaded = deserialize_shader(&saved).unwrap();
        assert_eq!(
            loaded.main_graph.nodes[&transform.id].properties,
            transform.properties
        );
        assert_eq!(loaded.main_graph.connections.len(), graph.connections.len());

        // The material compiles: its tiled samples read through the
        // materials' own transform at the transform's gradients, and the
        // program the editor draws it with validates.
        let preview =
            materials_component::graph_preview::compile_graph(&loaded.main_graph, root).unwrap();
        assert!(preview.snippet.contains("material_uv_transform("));
        // A graph's texture reads go through the materials' helpers (which note
        // the texture's demand): the three tiled samples read at explicit
        // gradients, and no read is left on the raw call.
        assert_eq!(
            preview
                .snippet
                .matches("material_graph_sample_grad(")
                .count(),
            3,
            "{}",
            preview.snippet
        );
        assert_eq!(
            preview.snippet.matches("textureSampleGrad(").count(),
            0,
            "{}",
            preview.snippet
        );
        assert!(preview.snippet.contains("dpdx(input.tex_coords)"));
        let program = materials_component::preview_program::program_source(&preview).unwrap();
        crate::features::compilation::compiler::validate_wgsl(&program).unwrap();
    }

    /// A texture transform node placed from the palette starts at the
    /// identity (unit scale), not at its inputs' zero.
    #[test]
    fn a_placed_texture_transform_starts_at_the_identity() {
        let definition = NodeDefinitions::load()
            .get_node_definition(TEXTURE_TRANSFORM)
            .expect("the materials register the texture transform node");
        let node =
            crate::profile::node_from_definition(definition, "t", Position { x: 0.0, y: 0.0 });
        assert_eq!(
            materials_component::graph_nodes::texture_transform_of(&node),
            Some(helio_mats::TextureTransform::IDENTITY)
        );
        assert_eq!(node.properties["scale"], serde_json::json!([1.0, 1.0]));
    }
}
