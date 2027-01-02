//! Lower compiled PSGC material graphs into Helio surface evaluation.
//!
//! The one material graph compiler: material assets compile their graphs
//! with it ([`crate::assets`]), as do the editors' previews
//! ([`crate::graph_preview`]).

/// Only the output's dependency chain owns runtime texture dependencies.
pub fn texture_assets(graph: &psgc::GraphDescription) -> Result<Vec<String>, String> {
    let mut reachable = std::collections::HashSet::new();
    let mut pending: Vec<_> = graph
        .nodes
        .values()
        .filter(|n| n.node_type == "fragment_output")
        .map(|n| n.id.clone())
        .collect();
    while let Some(id) = pending.pop() {
        if reachable.insert(id.clone()) {
            pending.extend(
                graph
                    .connections
                    .iter()
                    .filter(|c| c.target_node == id)
                    .map(|c| c.source_node.clone()),
            );
        }
    }
    let mut assets = std::collections::BTreeSet::new();
    if let Some(texture) = transmission_texture(graph) {
        assets.insert(texture.to_string());
    }
    for node in graph.nodes.values().filter(|n| reachable.contains(&n.id)) {
        for pin in texture_pins(&node.node_type) {
            let asset = node
                .properties
                .get(*pin)
                .and_then(serde_json::Value::as_str)
                .filter(|a| !a.trim().is_empty())
                .ok_or_else(|| {
                    format!(
                        "Texture read '{}' has no texture asset selected for `{pin}`",
                        node.id
                    )
                })?;
            assets.insert(asset.to_string());
        }
    }
    Ok(assets.into_iter().collect())
}

/// A graph's texture in one of the material row's roles.
#[derive(Clone, Debug, PartialEq)]
pub struct RoleTexture {
    pub texture: String,
    pub transform: helio_mats::TextureTransform,
}

/// The textures of `graph` that play the material row's own roles, in the
/// row's order (base colour, normal, roughness and metalness, emissive,
/// occlusion): what a reader that evaluates the material without running the
/// graph samples (the depth and shadow cut-out, a debug view). A role is
/// filled only by a texture that really plays it, read from the channels the
/// row's evaluation reads; the graph itself reads its textures from its own
/// list, so a role left empty loses nothing there.
///
/// A masked graph's base colour role is its mask texture: the cut-out passes
/// test that slot's alpha (`material_cut_out`).
pub fn role_textures(graph: &psgc::GraphDescription) -> [Option<RoleTexture>; 5] {
    let Some(output) = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")
    else {
        return Default::default();
    };
    // The first texture sample feeding `pin`, with the component node it is
    // read through, if one sits between it and the output side.
    let sample_feeding = |pin: &str| -> Option<(&psgc::NodeInstance, Option<&str>)> {
        let start = graph
            .connections
            .iter()
            .find(|c| c.target_node == output.id && c.target_pin == pin)?;
        let mut seen = std::collections::HashSet::new();
        let mut pending = std::collections::VecDeque::from([(start.source_node.as_str(), None)]);
        while let Some((id, component)) = pending.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            let node = graph.nodes.get(id)?;
            if is_texture_sample(&node.node_type) {
                return Some((node, component));
            }
            let component = node
                .node_type
                .starts_with("component_")
                .then_some(node.node_type.as_str())
                .or(component);
            // A detail normal's overlay is not the material's normal map: only
            // the base normal it adds to fills the row's role.
            let mut feeds: Vec<_> = graph
                .connections
                .iter()
                .filter(|c| c.target_node == id)
                .filter(|c| {
                    node.node_type != crate::graph_nodes::DETAIL_NORMAL
                        || c.target_pin == crate::graph_nodes::DETAIL_NORMAL_BASE_PIN
                })
                // Nor is the colour of the light through a leaf its base colour.
                .filter(|c| {
                    node.node_type != crate::graph_nodes::LIGHT_THROUGH
                        || c.target_pin == crate::graph_nodes::LIGHT_THROUGH_BASE_PIN
                })
                .collect();
            feeds.sort_by(|a, b| a.target_pin.cmp(&b.target_pin));
            pending.extend(
                feeds
                    .into_iter()
                    .map(|c| (c.source_node.as_str(), component)),
            );
        }
        None
    };
    let role = |node: &psgc::NodeInstance| -> Option<RoleTexture> {
        Some(RoleTexture {
            texture: sample_texture_of(node)?.to_string(),
            transform: sample_transform(graph, node)
                .unwrap_or(helio_mats::TextureTransform::IDENTITY),
        })
    };
    let any = |pin: &str| sample_feeding(pin).and_then(|(node, _)| role(node));
    let channel = |pin: &str, wanted: &str| {
        sample_feeding(pin)
            .filter(|(_, component)| *component == Some(wanted))
            .and_then(|(node, _)| role(node))
    };
    let base_color = match opacity_mask(graph) {
        GraphMask::TextureAlpha { texture, transform } => Some(RoleTexture { texture, transform }),
        _ => any("base_color"),
    };
    [
        base_color,
        any("normal"),
        channel("roughness", "component_g").or_else(|| channel("metallic", "component_b")),
        any("emissive_color"),
        channel("ambient_occlusion", "component_r"),
    ]
}

/// `graph` as a still picture draws it ([`helio_mats::asset::StillSurface`]):
/// its base colour role's texture (`path_of` gives the file; the graph's own
/// maths on the sample is not applied), else the constant colour wired into
/// `base_color`, else `None`. Cut out as the material row is: at the graph's
/// cutoff with a mask, at the source's (`source_cutoff`) without one, never
/// where `nothing_to_cut`.
pub fn still_surface(
    graph: &psgc::GraphDescription,
    path_of: impl Fn(&str) -> Option<std::path::PathBuf>,
    nothing_to_cut: bool,
    source_cutoff: Option<f32>,
) -> Option<helio_mats::asset::StillSurface> {
    let [role, ..] = role_textures(graph);
    if let Some((path, transform)) =
        role.and_then(|role| Some((path_of(&role.texture)?, role.transform)))
    {
        let cutoff = match opacity_mask(graph) {
            GraphMask::TextureAlpha { .. } => Some(alpha_cutoff(graph)),
            GraphMask::None if translucency(graph).is_none() => source_cutoff,
            _ => None,
        };
        return Some(helio_mats::asset::StillSurface {
            texture: Some(path),
            transform,
            tint: [1.0; 3],
            alpha_cutoff: cutoff.filter(|_| !nothing_to_cut),
        });
    }
    Some(helio_mats::asset::StillSurface {
        texture: None,
        transform: helio_mats::TextureTransform::IDENTITY,
        tint: constant_base_color(graph)?,
        alpha_cutoff: None,
    })
}

/// Which of a row's factors (base colour, roughness, metalness) `graph` leaves
/// at one: its output takes the role's texture ([`role_textures`]) as it is,
/// with no maths between. A row multiplies its texture by its factor, so any
/// other factor there (the surface the graph falls back to) would draw another
/// surface for the readers of the row than the graph draws.
pub fn roles_as_sampled(graph: &psgc::GraphDescription) -> [bool; 3] {
    let feeding = |node: &str, pin: &str| {
        let mut wires = graph
            .connections
            .iter()
            .filter(|c| c.target_node == node && c.target_pin == pin);
        let source = graph.nodes.get(&wires.next()?.source_node)?;
        wires.next().is_none().then_some(source)
    };
    let Some(output) = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")
    else {
        return [false; 3];
    };
    let channel = |pin: &str, component: &str| {
        feeding(&output.id, pin)
            .filter(|node| node.node_type == component)
            .and_then(|node| feeding(&node.id, "vec"))
            .is_some_and(|node| is_texture_sample(&node.node_type))
    };
    [
        feeding(&output.id, "base_color").is_some_and(|node| is_texture_sample(&node.node_type)),
        channel("roughness", "component_g"),
        channel("metallic", "component_b"),
    ]
}

/// The colour of a constant vector node wired straight into `base_color`.
fn constant_base_color(graph: &psgc::GraphDescription) -> Option<[f32; 3]> {
    let output = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")?;
    let source = graph
        .connections
        .iter()
        .find(|c| c.target_node == output.id && c.target_pin == "base_color")?;
    let node = graph.nodes.get(&source.source_node)?;
    if !matches!(node.node_type.as_str(), "constant_vec3" | "constant_vec4")
        || graph.connections.iter().any(|c| c.target_node == node.id)
    {
        return None;
    }
    let component = |name: &str| -> Option<f32> {
        let value = node.properties.get(name)?;
        value
            .as_f64()
            .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
            .map(|value| value as f32)
    };
    Some([component("x")?, component("y")?, component("z")?])
}

/// The texture asset a sample node names.
pub(crate) fn sample_texture_of(node: &psgc::NodeInstance) -> Option<&str> {
    node.properties
        .get("texture")
        .and_then(serde_json::Value::as_str)
        .filter(|asset| !asset.trim().is_empty())
}

/// The transform `sample` reads the mesh UV through: identity with the UV pin
/// unconnected or fed by the mesh UV, a constant texture transform of it, else
/// `None` (a UV only the graph can compute).
pub(crate) fn sample_transform(
    graph: &psgc::GraphDescription,
    sample: &psgc::NodeInstance,
) -> Option<helio_mats::TextureTransform> {
    let source_of = |node: &str, pin: &str| {
        graph
            .connections
            .iter()
            .find(|c| c.target_node == node && c.target_pin == pin)
            .and_then(|c| graph.nodes.get(&c.source_node))
    };
    match source_of(&sample.id, "uv") {
        None => Some(helio_mats::TextureTransform::IDENTITY),
        Some(uv) if is_mesh_uv(uv) => Some(helio_mats::TextureTransform::IDENTITY),
        Some(node) if node.node_type == crate::graph_nodes::TEXTURE_TRANSFORM => {
            let wired = |pin: &str| source_of(&node.id, pin).is_some();
            let from_mesh_uv = source_of(&node.id, "uv").is_some_and(is_mesh_uv);
            (from_mesh_uv && !wired("offset") && !wired("scale") && !wired("rotation"))
                .then(|| crate::graph_nodes::texture_transform_of(node))
                .flatten()
        }
        Some(_) => None,
    }
}

/// What drives a graph's `opacity_mask` (its cut-out coverage), as the passes
/// that cut out without running the graph see it.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphMask {
    /// Not connected: the material is not masked.
    None,
    /// The alpha of `texture` sampled at the mesh UV through `transform`
    /// (identity unless a constant texture transform node feeds the
    /// sample): the material row cuts out with it in every pass
    /// (`FLAG_ALPHA_TEST`, the base colour role of [`role_textures`], which
    /// `material_cut_out` samples through the row's texture data).
    TextureAlpha {
        texture: String,
        transform: helio_mats::TextureTransform,
    },
    /// Any other expression: only a pass running the graph could evaluate it.
    Other,
}

/// Whether `node` is the mesh UV (UV set 0): a UV input node, or a texture
/// coordinate node reading set 0.
fn is_mesh_uv(node: &psgc::NodeInstance) -> bool {
    match node.node_type.as_str() {
        "frag_uv" | "vertex_uv" => true,
        "texture_coordinate" => node
            .properties
            .get("index")
            .and_then(crate::graph_nodes::numbers)
            .is_none_or(|index| index.first().is_none_or(|index| *index == 0.0)),
        _ => false,
    }
}

/// How `graph`'s output drives `opacity_mask`.
pub fn opacity_mask(graph: &psgc::GraphDescription) -> GraphMask {
    let source_of = |node: &str, pin: &str| {
        graph
            .connections
            .iter()
            .find(|c| c.target_node == node && c.target_pin == pin)
            .and_then(|c| graph.nodes.get(&c.source_node))
    };
    let Some(output) = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")
    else {
        return GraphMask::None;
    };
    let Some(mask) = source_of(&output.id, "opacity_mask") else {
        return GraphMask::None;
    };
    let Some(sample) = (mask.node_type == "component_a")
        .then(|| source_of(&mask.id, "vec"))
        .flatten()
        .filter(|sample| sample.node_type == "sample_texture")
    else {
        return GraphMask::Other;
    };
    // Sampled at the mesh UV, or at the mesh UV through one texture transform
    // of constant inputs.
    match (sample_texture_of(sample), sample_transform(graph, sample)) {
        (Some(texture), Some(transform)) => GraphMask::TextureAlpha {
            texture: texture.to_string(),
            transform,
        },
        _ => GraphMask::Other,
    }
}

/// The constant `opacity` a graph authors on its output (a default on the
/// unconnected pin, number or text), `None` when the pin is connected (the
/// value is per pixel, which the transparent drawer cannot evaluate) or
/// unset. Below 1 the material is translucent: its row takes the blended,
/// transparent-only path with this alpha ([`crate::assets`]).
pub fn constant_opacity(graph: &psgc::GraphDescription) -> Option<f32> {
    let output = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")?;
    if graph
        .connections
        .iter()
        .any(|c| c.target_node == output.id && c.target_pin == "opacity")
    {
        return None;
    }
    let value = output.properties.get("opacity")?;
    let opacity = value
        .as_f64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))?;
    Some((opacity as f32).clamp(0.0, 1.0))
}

/// Output properties an importer or author sets that are no shader pin:
/// `blend` (the surface blends by its base colour's alpha) and `alpha_cutoff`
/// (what a texture-masked surface cuts out under).
pub const BLEND: &str = "blend";
pub const ALPHA_CUTOFF: &str = "alpha_cutoff";

/// The output property a thin surface's transmission is authored in (like
/// [`BLEND`] it is no shader pin, so no existing graph compiles differently):
/// the share of the light on one side that leaves the other, tinted by the
/// base colour, a multiple of it (0 to `helio_mats::TRANSMISSION_MAX`, the
/// surface bounding it by energy; none: an opaque surface).
pub const TRANSMISSION: &str = "transmission";

/// The output property that says how much (0 to 1) of the light [`TRANSMISSION`]
/// lets through is directional: a lobe toward where the light was going, so a
/// leaf glows where one looks toward the sun through it. 0 or unset: an even
/// glow on the far side, as every graph had it.
pub const TRANSMISSION_DIRECTIONAL: &str = "transmission_directional";

/// The output properties a cloth's sheen layer is authored in (no shader pins):
/// the colour (an array of three numbers, or `"r g b"`) and the roughness (0 to
/// 1, 0.5 where none is given).
pub const SHEEN_COLOR: &str = "sheen_color";

/// The output properties of a clear coat (`KHR_materials_clearcoat`): its
/// strength (0 to 1) and roughness (0 to 1, 0 where none is given).
pub const CLEARCOAT: &str = "clearcoat";
pub const CLEARCOAT_ROUGHNESS: &str = "clearcoat_roughness";

/// The clear coat `graph` authors: strength and roughness, `None` for none.
pub fn clearcoat(graph: &psgc::GraphDescription) -> Option<(f32, f32)> {
    let number = |name: &str| {
        output_property(graph, name).and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str().and_then(|t| t.trim().parse().ok()))
        })
    };
    let strength = (number(CLEARCOAT)? as f32).clamp(0.0, 1.0);
    if strength <= 0.0 {
        return None;
    }
    Some((
        strength,
        (number(CLEARCOAT_ROUGHNESS).unwrap_or(0.0) as f32).clamp(0.0, 1.0),
    ))
}

/// The output property of a surface seen from both sides (glTF
/// `doubleSided`): its row is `FLAG_DOUBLE_SIDED`, drawn without back-face
/// culling. None: one-sided.
pub const DOUBLE_SIDED: &str = "double_sided";

/// Whether `graph` is seen from both sides ([`DOUBLE_SIDED`]).
pub fn double_sided(graph: &psgc::GraphDescription) -> bool {
    double_sided_set(graph) == Some(true)
}

/// What `graph`'s output says of its sidedness ([`DOUBLE_SIDED`]); `None` when it says
/// nothing, so the row keeps its source material's.
pub fn double_sided_set(graph: &psgc::GraphDescription) -> Option<bool> {
    output_property(graph, DOUBLE_SIDED).map(double_sided_value)
}

/// What a saved [`DOUBLE_SIDED`] value says.
pub fn double_sided_value(value: &serde_json::Value) -> bool {
    value
        .as_bool()
        .unwrap_or_else(|| value.as_str().is_some_and(|text| text.trim() == "true"))
}

/// The output property that says whether the graph's emission lights the scene
/// (the surface's `emissive_lights_scene`): `false` makes its row
/// `FLAG_GLOW_ONLY`.
pub const EMISSIVE_LIGHTS_SCENE: &str = "emissive_lights_scene";

/// What `graph`'s output says of [`EMISSIVE_LIGHTS_SCENE`]; `None` when it says
/// nothing, so the row keeps its source material's.
pub fn emissive_lights_scene(graph: &psgc::GraphDescription) -> Option<bool> {
    output_property(graph, EMISSIVE_LIGHTS_SCENE).map(|value| {
        value
            .as_bool()
            .unwrap_or_else(|| value.as_str().is_none_or(|text| text.trim() != "false"))
    })
}

/// The output property of a surface drawn unlit (`KHR_materials_unlit`): the
/// base colour is its radiance, with no diffuse or specular response.
pub const UNLIT: &str = "unlit";

/// The output properties of a dielectric's specular colour (an array of three
/// numbers, or `"r g b"`) and weight (0 to 1), the glTF `KHR_materials_specular`.
pub const SPECULAR_COLOR: &str = "specular_color";
pub const SPECULAR_WEIGHT: &str = "specular_weight";

/// The dielectric specular a graph authors: its colour and weight, `None` for
/// the plain 4% white one.
pub fn specular_tint(graph: &psgc::GraphDescription) -> Option<([f32; 3], f32)> {
    let value = output_property(graph, SPECULAR_COLOR)?;
    let channels: Vec<f32> = match value {
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|v| v.as_f64())
            .map(|v| v as f32)
            .collect(),
        serde_json::Value::String(text) => text
            .split_whitespace()
            .filter_map(|t| t.parse().ok())
            .collect(),
        _ => return None,
    };
    let color = [*channels.first()?, *channels.get(1)?, *channels.get(2)?].map(|c| c.max(0.0));
    let weight = output_property(graph, SPECULAR_WEIGHT)
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str().and_then(|t| t.trim().parse().ok()))
        })
        .map_or(1.0, |w| (w as f32).clamp(0.0, 1.0));
    Some((color, weight))
}

/// Whether `graph` draws its base colour as it is ([`UNLIT`]).
pub fn unlit(graph: &psgc::GraphDescription) -> bool {
    output_property(graph, UNLIT).is_some_and(|value| {
        value
            .as_bool()
            .unwrap_or_else(|| value.as_str().is_some_and(|text| text.trim() == "true"))
    })
}
pub const SHEEN_ROUGHNESS: &str = "sheen_roughness";

/// The cutoff of a texture-masked graph that authors none.
pub const DEFAULT_ALPHA_CUTOFF: f32 = 0.5;

/// What a value of an output setting ([`OUTPUT_SETTINGS`]) may be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutputSettingKind {
    /// `true` or `false`.
    Bool,
    /// A number from `min`, to `max` where there is one.
    Number { min: f32, max: Option<f32> },
    /// Three numbers `[r, g, b]`, or the text `"r g b"`, each from 0, to
    /// `max` where there is one.
    Color { max: Option<f32> },
    /// A texture asset.
    Texture,
}

/// A setting of the `fragment_output` node that is a property and no pin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputSetting {
    pub name: &'static str,
    pub kind: OutputSettingKind,
    /// What the material does while the output does not have the property.
    pub unset: &'static str,
}

const fn setting(
    name: &'static str,
    kind: OutputSettingKind,
    unset: &'static str,
) -> OutputSetting {
    OutputSetting { name, kind, unset }
}

const SHARE: OutputSettingKind = OutputSettingKind::Number {
    min: 0.0,
    max: Some(1.0),
};

/// Every output property this module reads that is no shader pin, for the
/// tools that tell which settings a material's output has.
pub const OUTPUT_SETTINGS: &[OutputSetting] = &[
    setting(
        BLEND,
        OutputSettingKind::Bool,
        "opaque, unless the opacity pin holds a number below 1",
    ),
    setting(
        ALPHA_CUTOFF,
        SHARE,
        "0.5, where a texture's alpha masks the surface",
    ),
    setting(
        DOUBLE_SIDED,
        OutputSettingKind::Bool,
        "as the mesh's source material says, else one-sided",
    ),
    setting(UNLIT, OutputSettingKind::Bool, "lit"),
    setting(
        EMISSIVE_LIGHTS_SCENE,
        OutputSettingKind::Bool,
        "as the mesh's source material says, else the emission lights the scene",
    ),
    setting(
        TRANSMISSION,
        OutputSettingKind::Number {
            min: 0.0,
            max: Some(helio_mats::TRANSMISSION_MAX),
        },
        "no light comes through, or 1 with a light_through node on the way to base_color",
    ),
    setting(
        TRANSMISSION_DIRECTIONAL,
        SHARE,
        "0, an even glow on the far side; read only where light comes through and the material is not glass",
    ),
    setting(
        SHEEN_COLOR,
        OutputSettingKind::Color { max: Some(1.0) },
        "no sheen",
    ),
    setting(
        SHEEN_ROUGHNESS,
        SHARE,
        "0.5, read only with a sheen_color that is not black",
    ),
    setting(CLEARCOAT, SHARE, "no clear coat"),
    setting(
        CLEARCOAT_ROUGHNESS,
        SHARE,
        "0, read only with clearcoat above 0",
    ),
    setting(
        SPECULAR_COLOR,
        OutputSettingKind::Color { max: None },
        "the plain white 4% reflection",
    ),
    setting(SPECULAR_WEIGHT, SHARE, "1, read only with specular_color"),
    setting(SPECULAR_TRANSMISSION, SHARE, "not glass"),
    setting(
        IOR,
        OutputSettingKind::Number {
            min: helio_mats::MaterialGlass::MIN_IOR,
            max: Some(helio_mats::MaterialGlass::MAX_IOR),
        },
        "1.5, read only for glass",
    ),
    setting(
        THICKNESS,
        OutputSettingKind::Number {
            min: 0.0,
            max: Some(helio_mats::MaterialGlass::MAX_THICKNESS),
        },
        "0 metres, a thin wall; read only for glass",
    ),
    setting(
        ATTENUATION_COLOR,
        OutputSettingKind::Color { max: Some(1.0) },
        "clear glass; read only for glass, with attenuation_distance above 0",
    ),
    setting(
        ATTENUATION_DISTANCE,
        OutputSettingKind::Number {
            min: 0.0,
            max: None,
        },
        "clear glass; metres, read only for glass, with attenuation_color",
    ),
    setting(
        SPECULAR_TRANSMISSION_TEXTURE,
        OutputSettingKind::Texture,
        "the whole surface transmits alike; read only for glass",
    ),
];

fn output_property<'a>(
    graph: &'a psgc::GraphDescription,
    name: &str,
) -> Option<&'a serde_json::Value> {
    graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")?
        .properties
        .get(name)
}

/// The alpha a translucent graph's row blends with, `None` for an opaque
/// one: its authored constant opacity below 1, or that opacity (1) where it
/// declares [`BLEND`] and blends by its base colour texture alone.
pub fn translucency(graph: &psgc::GraphDescription) -> Option<f32> {
    let opacity = constant_opacity(graph);
    let blends = output_property(graph, BLEND).is_some_and(|value| {
        value.as_bool() == Some(true) || value.as_str().is_some_and(|text| text.trim() == "true")
    });
    if blends {
        Some(opacity.unwrap_or(1.0))
    } else {
        opacity.filter(|opacity| *opacity < 1.0)
    }
}

/// The alpha under which a texture-masked graph is cut out ([`ALPHA_CUTOFF`]).
pub fn alpha_cutoff(graph: &psgc::GraphDescription) -> f32 {
    output_property(graph, ALPHA_CUTOFF)
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        })
        .map_or(DEFAULT_ALPHA_CUTOFF, |cutoff| {
            (cutoff as f32).clamp(0.0, 1.0)
        })
}

/// The sheen layer `graph` authors ([`SHEEN_COLOR`], [`SHEEN_ROUGHNESS`]): its
/// colour and roughness, `None` for a graph with no sheen (or a black one).
pub fn sheen(graph: &psgc::GraphDescription) -> Option<([f32; 3], f32)> {
    let value = output_property(graph, SHEEN_COLOR)?;
    let channels: Vec<f32> = match value {
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|v| v.as_f64())
            .map(|v| v as f32)
            .collect(),
        serde_json::Value::String(text) => text
            .split_whitespace()
            .filter_map(|t| t.parse().ok())
            .collect(),
        _ => return None,
    };
    let color =
        [*channels.first()?, *channels.get(1)?, *channels.get(2)?].map(|c| c.clamp(0.0, 1.0));
    if color.iter().all(|c| *c <= 0.0) {
        return None;
    }
    let roughness = output_property(graph, SHEEN_ROUGHNESS)
        .and_then(|value| {
            value
                .as_f64()
                .or_else(|| value.as_str().and_then(|t| t.trim().parse().ok()))
        })
        .map_or(0.5, |r| (r as f32).clamp(0.0, 1.0));
    Some((color, roughness))
}

/// The output properties of glass and liquids (no shader pins, so no other
/// graph compiles differently): the share of the light transmitted by
/// refraction (0 to 1, glTF `KHR_materials_transmission`; none: not glass),
/// the index of refraction (`KHR_materials_ior`, 1.5 where none is given),
/// and the volume under the surface (`KHR_materials_volume`): its thickness
/// in metres (0: a thin wall), the colour white light keeps after crossing
/// `attenuation_distance` metres of it (an array of three numbers or
/// `"r g b"`; no distance: clear). Not the leaves' [`TRANSMISSION`].
pub const SPECULAR_TRANSMISSION: &str = "specular_transmission";
pub const IOR: &str = "ior";
pub const THICKNESS: &str = "thickness";
pub const ATTENUATION_COLOR: &str = "attenuation_color";
pub const ATTENUATION_DISTANCE: &str = "attenuation_distance";
/// The texture whose red channel scales glass's share by texel (glTF's
/// `KHR_materials_transmission` texture), read at the mesh UV.
pub const SPECULAR_TRANSMISSION_TEXTURE: &str = "specular_transmission_texture";

/// The texture glass's share is scaled by ([`SPECULAR_TRANSMISSION_TEXTURE`]),
/// for a graph that is glass.
pub fn transmission_texture(graph: &psgc::GraphDescription) -> Option<&str> {
    glass(graph)?;
    output_property(graph, SPECULAR_TRANSMISSION_TEXTURE)?
        .as_str()
        .map(str::trim)
        .filter(|asset| !asset.is_empty())
}

/// The glass `graph` authors ([`SPECULAR_TRANSMISSION`] and the volume),
/// `None` for a graph that transmits nothing by refraction.
pub fn glass(graph: &psgc::GraphDescription) -> Option<helio_mats::MaterialGlass> {
    let number = |name: &str| {
        output_property(graph, name)
            .and_then(|value| {
                value
                    .as_f64()
                    .or_else(|| value.as_str().and_then(|t| t.trim().parse().ok()))
            })
            .map(|value| value as f32)
            .filter(|value| value.is_finite())
    };
    let weight = number(SPECULAR_TRANSMISSION)?.clamp(0.0, 1.0);
    if weight <= 0.0 {
        return None;
    }
    let colour = output_property(graph, ATTENUATION_COLOR).and_then(|value| {
        let channels: Vec<f32> = match value {
            serde_json::Value::Array(items) => items
                .iter()
                .filter_map(|v| v.as_f64())
                .map(|v| v as f32)
                .collect(),
            serde_json::Value::String(text) => text
                .split_whitespace()
                .filter_map(|t| t.parse().ok())
                .collect(),
            _ => return None,
        };
        Some([*channels.first()?, *channels.get(1)?, *channels.get(2)?])
    });
    let absorption = match (colour, number(ATTENUATION_DISTANCE)) {
        (Some(colour), Some(distance)) => {
            helio_mats::MaterialGlass::absorption_of(colour, distance)
        }
        _ => [0.0; 3],
    };
    Some(
        helio_mats::MaterialGlass {
            weight,
            ior: number(IOR).unwrap_or(1.5),
            thickness: number(THICKNESS).unwrap_or(0.0),
            absorption,
        }
        .sanitized(),
    )
}

/// The share of light `graph` lets through a thin surface ([`TRANSMISSION`]):
/// 0 for a graph that sets none: an opaque surface, compiled, shaded and
/// baked as it always was. A graph that gives the light a colour of its own
/// ([`colours_light_through`]) and no share lets that colour through whole.
pub fn transmission(graph: &psgc::GraphDescription) -> f32 {
    match output_number(graph, TRANSMISSION) {
        Some(share) => share.clamp(0.0, helio_mats::TRANSMISSION_MAX),
        None if colours_light_through(graph) => 1.0,
        None => 0.0,
    }
}

/// The share of the light `graph` lets through that is directional
/// ([`TRANSMISSION_DIRECTIONAL`]); 0 for a graph that lets none through, and for
/// glass, which the row's field belongs to.
pub fn transmission_directional(graph: &psgc::GraphDescription) -> f32 {
    if transmission(graph) <= 0.0 || glass(graph).is_some() {
        return 0.0;
    }
    output_number(graph, TRANSMISSION_DIRECTIONAL).map_or(0.0, |share| share.clamp(0.0, 1.0))
}

/// Whether a `light_through` node ([`crate::graph_nodes::LIGHT_THROUGH`]) is on
/// the way to the output's base colour.
pub fn colours_light_through(graph: &psgc::GraphDescription) -> bool {
    let Some(output) = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")
    else {
        return false;
    };
    let mut seen = std::collections::HashSet::new();
    let mut pending: Vec<&str> = graph
        .connections
        .iter()
        .filter(|c| c.target_node == output.id && c.target_pin == "base_color")
        .map(|c| c.source_node.as_str())
        .collect();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        if graph
            .nodes
            .get(id)
            .is_some_and(|n| n.node_type == crate::graph_nodes::LIGHT_THROUGH)
        {
            return true;
        }
        pending.extend(
            graph
                .connections
                .iter()
                .filter(|c| c.target_node == id)
                .map(|c| c.source_node.as_str()),
        );
    }
    false
}

/// A number the output holds as `name`, or as text; not a finite one: none.
fn output_number(graph: &psgc::GraphDescription, name: &str) -> Option<f32> {
    let value = output_property(graph, name)?;
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        .map(|number| number as f32)
        .filter(|number| number.is_finite())
}

/// Whether `graph` can emit light: its emissive output is fed by a node, or
/// holds a constant with a non-zero colour times alpha (the strength its
/// surface is evaluated with). A graph that cannot is no emitter whatever its
/// textures hold.
pub fn emits(graph: &psgc::GraphDescription) -> bool {
    let Some(output) = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output")
    else {
        return false;
    };
    if graph
        .connections
        .iter()
        .any(|c| c.target_node == output.id && c.target_pin == "emissive_color")
    {
        return true;
    }
    let Some(value) = output.properties.get("emissive_color") else {
        return false;
    };
    let value = match value {
        serde_json::Value::String(text) => match property_to_psgc_value(text, true) {
            Some(value) => value,
            None => return false,
        },
        value => value.clone(),
    };
    let Some(c) = crate::graph_nodes::numbers(&value) else {
        return false;
    };
    let strength = c.get(3).copied().unwrap_or(1.0);
    strength > 0.0 && c.iter().take(3).any(|channel| *channel > 0.0)
}

/// The image file a graph's texture asset names: a texture reference
/// (`TextureRef`, the asset's id) through the project's file index, else a
/// path, relative to `project_root`. The one place a graph's textures
/// resolve, for the engine's materials and the editors' previews alike.
pub fn texture_path(asset: &str, project_root: Option<&std::path::Path>) -> std::path::PathBuf {
    let Some(root) = project_root else {
        return std::path::PathBuf::from(asset);
    };
    if let Some(reference) = pulsar_reflection::TextureRef::parse(asset)
        && let Some(path) = engine_fs::open_project_file_index(root)
            .ok()
            .flatten()
            .and_then(|index| {
                index
                    .path_for_asset_id_kind("texture", reference.as_str())
                    .ok()
                    .flatten()
            })
    {
        return if path.is_relative() {
            root.join(path)
        } else {
            path
        };
    }
    let path = std::path::Path::new(asset);
    if path.is_relative() {
        root.join(path)
    } else {
        path.to_path_buf()
    }
}

pub(crate) fn is_texture_sample(kind: &str) -> bool {
    matches!(
        kind,
        "sample_texture" | "sample_texture_level" | "sample_texture_grad"
    )
}

/// The pins of a node of `kind` that name a texture asset (in its property of
/// that name): a sample's texture, a parallax node's height maps. Only a
/// sample can fill a row's role ([`role_textures`]); a height map is data
/// ([`texture_uses`]).
fn texture_pins(kind: &str) -> &'static [&'static str] {
    use crate::graph_nodes::{PARALLAX_OCCLUSION_BLEND_UV, PARALLAX_OCCLUSION_UV};
    match kind {
        PARALLAX_OCCLUSION_UV => &["texture"],
        PARALLAX_OCCLUSION_BLEND_UV => &["texture", "texture_b"],
        kind if is_texture_sample(kind) => &["texture"],
        _ => &[],
    }
}

/// A pin that takes a number deciding how much of its node's other inputs show,
/// never a colour itself.
fn is_weight_pin(pin: &str) -> bool {
    matches!(pin, "factor" | "t" | "weight" | "mask" | "blend")
}

/// Whether the channels picked from `source` become a colour again: at least two
/// of its red, green and blue, through whatever math, reach the pins of their own
/// names on one node that builds a vector from numbers. A saturation or a colour
/// curve applied channel by channel does; a mask read for one channel, or spread
/// over three, does not.
fn rebuilds_colour(graph: &psgc::GraphDescription, source: &str) -> bool {
    let mut own_pins: std::collections::HashMap<&str, usize> = Default::default();
    for (pick, pins) in [
        ("component_r", ["r", "x"]),
        ("component_g", ["g", "y"]),
        ("component_b", ["b", "z"]),
    ] {
        let mut pending: Vec<&str> = graph
            .connections
            .iter()
            .filter(|c| c.source_node == source)
            .filter(|c| {
                graph
                    .nodes
                    .get(&c.target_node)
                    .is_some_and(|node| node.node_type == pick)
            })
            .map(|c| c.target_node.as_str())
            .collect();
        let mut seen = std::collections::HashSet::new();
        let mut reached = std::collections::HashSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            for c in graph
                .connections
                .iter()
                .filter(|c| c.source_node == id && !is_weight_pin(&c.target_pin))
            {
                let builds = graph.nodes.get(&c.target_node).is_some_and(|node| {
                    matches!(
                        node.node_type.as_str(),
                        "rgb" | "rgba" | "make_vec3" | "make_vec4"
                    )
                });
                if !builds {
                    pending.push(&c.target_node);
                } else if pins.contains(&c.target_pin.as_str()) {
                    reached.insert(c.target_node.as_str());
                }
            }
        }
        for id in reached {
            *own_pins.entry(id).or_default() += 1;
        }
    }
    own_pins.values().any(|channels| *channels >= 2)
}

/// How each texture the graph samples is used, by the asset path it names:
/// what the output pin it ends up feeding expects.
///
/// A texture feeding `base_color` or `emissive_color` is a colour; one feeding
/// `normal` is a normal map; one feeding `roughness`, `metallic`,
/// `ambient_occlusion`, `opacity` or `opacity_mask` is data, numbers that must
/// not be gamma-decoded. A texture that reaches several pins takes the
/// strongest use ([`helio_textures::cooked_texture::TextureUse::strongest`]: colour
/// wins, which is how every texture was treated before uses existed). Only
/// samples the output depends on are listed, as in [`texture_assets`].
pub fn texture_uses(
    graph: &psgc::GraphDescription,
) -> std::collections::HashMap<String, helio_textures::cooked_texture::TextureUse> {
    use helio_textures::cooked_texture::TextureUse;

    fn pin_use(pin: &str) -> TextureUse {
        match pin {
            "normal" => TextureUse::Normal,
            "metallic" | "roughness" | "ambient_occlusion" | "opacity" | "opacity_mask" => {
                TextureUse::Data
            }
            // base_color, emissive_color, and anything unknown.
            _ => TextureUse::Color,
        }
    }

    let mut uses: std::collections::HashMap<String, TextureUse> = Default::default();
    for output in graph
        .nodes
        .values()
        .filter(|n| n.node_type == "fragment_output")
    {
        for feed in graph
            .connections
            .iter()
            .filter(|c| c.target_node == output.id)
        {
            let mut seen = std::collections::HashSet::new();
            let mut pending = vec![(feed.source_node.clone(), pin_use(&feed.target_pin))];
            while let Some((id, usage)) = pending.pop() {
                if !seen.insert((id.clone(), usage)) {
                    continue;
                }
                // What feeds a scalar pick (one channel) or a blend's weight is
                // a number, not a colour, even on the way to a colour output: a
                // layer mask blending base colours is data. Decoding it as sRGB
                // squashes every weight (0.5 reads as 0.21). Channels picked to be
                // put together again (`rebuilds_colour`) are the colour itself.
                let scalar = graph
                    .nodes
                    .get(&id)
                    .is_some_and(|node| node.node_type.starts_with("component_"));
                if let Some(node) = graph.nodes.get(&id) {
                    // A parallax node's height maps steer UVs: numbers, never a colour.
                    let usage = if is_texture_sample(&node.node_type) {
                        usage
                    } else {
                        TextureUse::Data
                    };
                    for pin in texture_pins(&node.node_type) {
                        if let Some(asset) = node
                            .properties
                            .get(*pin)
                            .and_then(serde_json::Value::as_str)
                            .filter(|a| !a.trim().is_empty())
                        {
                            uses.entry(asset.to_string())
                                .and_modify(|existing| *existing = existing.strongest(usage))
                                .or_insert(usage);
                        }
                    }
                }
                pending.extend(
                    graph
                        .connections
                        .iter()
                        .filter(|c| c.target_node == id)
                        .map(|c| {
                            let number = is_weight_pin(&c.target_pin)
                                || (scalar && !rebuilds_colour(graph, &c.source_node));
                            let upstream = if usage == TextureUse::Color && number {
                                TextureUse::Data
                            } else {
                                usage
                            };
                            (c.source_node.clone(), upstream)
                        }),
                );
            }
        }
    }
    uses
}

/// A copy of `graph` with its input defaults in the shape PSGC reads: numbers
/// and booleans typed as text (what the graph editor's fields and older files
/// store) become numbers and booleans, and a blank default of an input pin is
/// dropped so the pin falls back to the shader type's default (serialized as
/// `""` it would reach the WGSL as a string literal), and an input a node
/// declares a default for ([`crate::graph_nodes::input_defaults`], a texture
/// transform's unit scale) takes it where the graph stores none. The one
/// normalization every compile of a graph goes through.
pub fn prepare(graph: &psgc::GraphDescription) -> psgc::GraphDescription {
    let mut prepared = graph.clone();
    for node in prepared.nodes.values_mut() {
        for (pin, value) in crate::graph_nodes::input_defaults(&node.node_type) {
            let stored = node
                .properties
                .get(*pin)
                .is_some_and(|stored| match stored {
                    serde_json::Value::Null => false,
                    serde_json::Value::String(text) => !text.trim().is_empty(),
                    _ => true,
                });
            if !stored {
                node.properties
                    .insert((*pin).to_string(), crate::graph_nodes::default_value(value));
            }
        }
        let inputs: Vec<String> = node.inputs.iter().map(|pin| pin.id.clone()).collect();
        let keys: Vec<String> = node.properties.keys().cloned().collect();
        for key in keys {
            let Some(serde_json::Value::String(text)) = node.properties.get(&key) else {
                continue;
            };
            match property_to_psgc_value(text, inputs.contains(&key)) {
                Some(value) => {
                    node.properties.insert(key, value);
                }
                None => {
                    node.properties.remove(&key);
                }
            }
        }
    }
    prepared
}

fn property_to_psgc_value(value: &str, is_input_property: bool) -> Option<serde_json::Value> {
    let value = value.trim();
    if is_input_property && value.is_empty() {
        return None;
    }
    Some(if let Ok(number) = value.parse::<f64>() {
        serde_json::json!(number)
    } else if let Some(vector) = number_array(value) {
        vector
    } else if let Ok(boolean) = value.parse::<bool>() {
        serde_json::json!(boolean)
    } else {
        serde_json::json!(value)
    })
}

/// A vector default typed as text, `[x, y]`: the array of numbers PSGC
/// lowers to a WGSL vector.
fn number_array(value: &str) -> Option<serde_json::Value> {
    if !value.starts_with('[') {
        return None;
    }
    let parsed: serde_json::Value = serde_json::from_str(value).ok()?;
    parsed
        .as_array()?
        .iter()
        .all(serde_json::Value::is_number)
        .then_some(parsed)
}

/// Where a compiled graph takes the texture-table index of each texture it
/// samples from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureSource {
    /// A scene: the material's own texture list
    /// (`helio_mats::MATERIAL_GRAPH_TEXTURES`, as long as the graph needs), so
    /// the source holds graph-local ordinals only and stays independent of
    /// which scene slots the textures sit in.
    MaterialList,
    /// A standalone viewer with no material row: its own densely bound table,
    /// each texture at its ordinal.
    Dense,
}

impl TextureSource {
    /// The expression naming the table index of the texture at `ordinal`.
    fn index(self, ordinal: u32) -> String {
        match self {
            Self::MaterialList => {
                format!("material_graph_texture(material_graph_list, {ordinal}u)")
            }
            Self::Dense => format!("{ordinal}u"),
        }
    }

    /// Where the evaluating program finds the material's list.
    fn list(self) -> &'static str {
        match self {
            Self::MaterialList => "material_tex.graph_textures",
            Self::Dense => "0u",
        }
    }
}

/// Bind graph textures through the material's texture list before code generation.
/// The map values are graph-local texture ordinals, not scene texture slots,
/// so the compiled source and its pipeline key stay independent of residency.
pub fn compile_material_graph(
    graph: &psgc::GraphDescription,
    texture_bindings: &std::collections::HashMap<String, u32>,
) -> Result<String, String> {
    compile_material_graph_for(graph, texture_bindings, TextureSource::MaterialList)
}

/// A texture sample wired straight into the output's `normal` pin is a normal
/// map (the pin's texture use is [`helio_textures::cooked_texture::TextureUse::Normal`],
/// [`texture_uses`]), but the sample is a `vec4` texel and the pin a `vec3`
/// direction: put the `normal_map` decode between them.
fn decode_raw_normal_samples(graph: &mut psgc::GraphDescription) {
    let Some(at) = graph.connections.iter().position(|connection| {
        connection.target_pin == "normal"
            && graph
                .nodes
                .get(&connection.target_node)
                .is_some_and(|node| node.node_type == "fragment_output")
            && graph
                .nodes
                .get(&connection.source_node)
                .is_some_and(|node| is_texture_sample(&node.node_type))
    }) else {
        return;
    };
    let raw = graph.connections.remove(at);
    let catalogue = psgc::get_shader_nodes();
    let node = |id: &str, kind: &str| {
        let mut node = psgc::NodeInstance::new(id, kind, psgc::Position { x: 0.0, y: 0.0 });
        for param in catalogue
            .iter()
            .filter(|meta| meta.name == kind)
            .flat_map(|meta| meta.params.iter())
        {
            node.inputs.push(psgc::PinInstance::new(
                &param.name,
                psgc::Pin::new(
                    &param.name,
                    &param.name,
                    psgc::DataType::Data(psgc::TypeInfo::new(&param.param_type)),
                    psgc::PinType::Input,
                ),
            ));
        }
        node
    };
    const DECODE: &str = "raw_normal_decode";
    for (id, kind) in [
        (DECODE, "normal_map"),
        ("raw_normal_uv", "frag_uv"),
        ("raw_normal_surface", "frag_normal"),
        ("raw_normal_position", "world_position"),
    ] {
        graph.add_node(node(id, kind));
    }
    for (from, pin, to, into) in [
        (
            raw.source_node.as_str(),
            raw.source_pin.as_str(),
            DECODE,
            "texel",
        ),
        ("raw_normal_uv", "result", DECODE, "uv"),
        ("raw_normal_surface", "result", DECODE, "normal"),
        ("raw_normal_position", "result", DECODE, "position"),
        (DECODE, "result", raw.target_node.as_str(), "normal"),
    ] {
        graph.add_connection(psgc::Connection::new(
            from,
            pin,
            to,
            into,
            psgc::ConnectionType::Data,
        ));
    }
}

/// [`compile_material_graph`] for the texture indices `source` names: the
/// compiler writes each index expression itself, so nothing patches the
/// generated WGSL afterwards.
pub fn compile_material_graph_for(
    graph: &psgc::GraphDescription,
    texture_bindings: &std::collections::HashMap<String, u32>,
    source: TextureSource,
) -> Result<String, String> {
    let assets = texture_assets(graph)?;
    for asset in &assets {
        if !texture_bindings.contains_key(asset) {
            return Err(format!(
                "Texture asset '{asset}' has no material texture binding"
            ));
        }
    }
    let through = (transmission(graph) > 0.0).then(|| LightThrough {
        coloured: colours_light_through(graph),
        directional: transmission_directional(graph) > 0.0,
    });
    // Glass's share by texel: one read of its texture in the body.
    let glass_texel = transmission_texture(graph)
        .and_then(|asset| texture_bindings.get(asset))
        .map(|ordinal| match source {
            TextureSource::MaterialList => format!(
                "material_graph_transmission = material_graph_sample(material_graph_texture({}, {ordinal}u), input.tex_coords).r;",
                source.list()
            ),
            TextureSource::Dense => format!(
                "material_graph_transmission = material_graph_sample({ordinal}u, input.tex_coords).r;"
            ),
        });
    let sheen_layer = sheen(graph);
    let is_unlit = unlit(graph);
    let tint = specular_tint(graph);
    let coat = clearcoat(graph);
    let masked = opacity_mask(graph) != GraphMask::None;
    let mut graph = prepare(graph);
    decode_raw_normal_samples(&mut graph);
    for node in graph.nodes.values_mut() {
        for pin in texture_pins(&node.node_type) {
            if let Some(ordinal) = node
                .properties
                .get(*pin)
                .and_then(serde_json::Value::as_str)
                .and_then(|asset| texture_bindings.get(asset))
            {
                node.properties.insert(
                    (*pin).into(),
                    serde_json::Value::String(format!(
                        "scene_textures[{}]",
                        source.index(*ordinal)
                    )),
                );
            }
        }
    }
    let generated = psgc::compile_shader(&graph)
        .map_err(|error| format!("shader graph compile failed: {error}"))?;
    let mut adapted = adapt_graph_wgsl(
        &generated,
        source,
        through,
        sheen_layer,
        is_unlit,
        tint,
        coat,
        masked,
    )?;
    if let Some(line) = glass_texel {
        adapted.push('\n');
        adapted.push_str(&line);
    }
    Ok(adapted)
}

/// The alpha a masked graph (`opacity_mask` connected, the row's `FLAG_ALPHA_TEST`) is cut by: its
/// mask, the value the depth and shadow passes cut out with.
const MASKED_CUT_OUT_ALPHA: &str = "// A masked graph covers by its mask.
if (material.flags & MATERIAL_FLAG_ALPHA_TEST) != 0u { alpha = clamp(graph_surface.opacity_mask, 0.0, 1.0); }";

/// The same for a graph that wires no mask, whose row is masked only as its source material was
/// (`inherited_cutoff`): its unwired `opacity_mask` is 1 and would cut nothing, so it covers by the
/// base colour role's alpha, which the depth, shadow and virtual-geometry passes test
/// (`material_cut_out`).
const INHERITED_CUT_OUT_ALPHA: &str = "// A source material's cut-out covers by its base colour texture.
if (material.flags & MATERIAL_FLAG_ALPHA_TEST) != 0u { alpha = material.base_color.a * sample_texture(material_tex.base_color, input.tex_coords, vec4<f32>(1.0)).a; }";

/// UV0's gradients in the graph function, which a texture transform chain's
/// gradients start from ([`helio_mats::shader::uv_transform_gradients`]).
const GRAPH_DUV: [&str; 2] = ["material_graph_duv_dx", "material_graph_duv_dy"];

/// `source` with PSGC's `normal_map` decode (`pn_normal_map`, a tangent frame
/// from screen derivatives, which a stage without them zeroes: the node then
/// returned the geometric normal) replaced by the materials' own
/// (`material_graph_normal_map`: the mesh's tangent frame, the same decode
/// as a material's normal map, working in every stage).
fn use_mesh_normal_frame(source: &str) -> String {
    const HELPER: &str = "fn pn_normal_map(";
    let mut out = source.to_owned();
    if let Some(start) = out.find(HELPER) {
        let mut depth = 0usize;
        let mut end = None;
        for (offset, ch) in out[start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(start + offset + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(end) = end {
            out.replace_range(start..end, "");
        }
    }
    out.replace("pn_normal_map(", "material_graph_normal_map(")
}

/// How a graph that lets light through a thin surface compiles it.
#[derive(Clone, Copy)]
struct LightThrough {
    /// By a colour of its own ([`colours_light_through`]).
    coloured: bool,
    /// With a directional share ([`transmission_directional`]).
    directional: bool,
}

fn adapt_graph_wgsl(
    generated: &str,
    textures: TextureSource,
    through: Option<LightThrough>,
    sheen_layer: Option<([f32; 3], f32)>,
    is_unlit: bool,
    tint: Option<([f32; 3], f32)>,
    coat: Option<(f32, f32)>,
    masked: bool,
) -> Result<String, String> {
    // A sample through texture transforms reads at the transforms' chained
    // gradients, so a stage without derivatives reads it at its own mip.
    let mut source = helio_mats::shader::uv_transform_gradients(generated, "uv", GRAPH_DUV);
    let chains_gradients = source.contains(GRAPH_DUV[0]);
    // The graph's texture reads go through the materials' helpers (`material_graph_sample*`),
    // which read the table through its one read API (the sampler PSGC names is not read:
    // the table has the one) and note their demand like every material's.
    source = helio_mats::route_graph_texture_samples(&source);
    if let Some(start) = source.find("struct Uniforms {") {
        let end = source[start..]
            .find("};")
            .map(|offset| start + offset + 2)
            .ok_or_else(|| "malformed PSGC Uniforms declaration".to_string())?;
        source.replace_range(start..end, "");
    }
    source = source.replace("@group(0) @binding(0) var<uniform> uniforms: Uniforms;", "");
    // Time comes from the host: Radiant defines `radiant_graph_time()` per template.
    source = source.replace("uniforms.time", "radiant_graph_time()");
    source = source.replace("FragmentOutput", "PulsarGraphOutput");
    for location in 0..8 {
        source = source.replace(&format!("@location({location}) "), "");
    }

    let entry = source
        .find("@fragment\nfn fragment_main(")
        .or_else(|| source.find("@fragment\r\nfn fragment_main("))
        .ok_or_else(|| "PSGC output is not a fragment shader".to_string())?;
    let open = source[entry..]
        .find('{')
        .map(|offset| entry + offset)
        .ok_or_else(|| "malformed PSGC fragment entry point".to_string())?;
    // `camera_pos` is the drawer's view position (`MaterialInput::view_position`, as
    // `world_pos` is its world position). `MaterialInput` carries no object transform, so
    // `object_pos` is the world origin until a drawer provides the object's position: see
    // the N-6 issue in `.agents/TEXTURE_STREAMING_PLAN.md`.
    let mut replacement = String::from(
        "fn pulsar_material_graph(material: GpuMaterial, material_graph_list: u32, input: MaterialInput) -> PulsarGraphOutput {\n    let frag_coord = input.clip_position;\n    let uv = input.tex_coords;\n    let normal = input.world_normal;\n    let world_pos = input.world_position;\n    let camera_pos = input.view_position;\n    let object_pos = vec3<f32>(0.0);",
    );
    if chains_gradients {
        // `explicit_gradients` reads these as `material_duv_dx` / `_dy`.
        replacement.push_str(&format!(
            "\n    let {} = dpdx(input.tex_coords);\n    let {} = dpdy(input.tex_coords);",
            GRAPH_DUV[0], GRAPH_DUV[1]
        ));
    }
    source = source.replace(
        "pulsar_material_graph(input)",
        "pulsar_material_graph(material, material_graph_list, input)",
    );
    source.replace_range(entry..=open, &replacement);
    // PSGC's entry binds the second UV set to the first (`let uv1 = uv;`, the standalone
    // shader has one); the drawer has the mesh's own (`MaterialInput::tex_coords1`).
    source = source.replace("let uv1 = uv;", "let uv1 = input.tex_coords1;");
    // And the vertex colour to white: the drawer sets its mesh's.
    source = source.replace(
        "let vertex_color = vec4<f32>(1.0);",
        "let vertex_color = material_vertex_color;",
    );

    source = use_mesh_normal_frame(&source);

    // The graph function sees the mesh's tangent frame only through the
    // materials' graph state (`material_graph_normal_map`, `material_detail_normal`).
    let mut body = format!(
        "material_graph_tangent = input.world_tangent;\nmaterial_graph_sign = input.bitangent_sign;\nmaterial_graph_normal_spread = 1.0;\nlet graph_surface = pulsar_material_graph(material, {}, input);\n",
        textures.list()
    );
    body.push_str(r#"albedo = graph_surface.base_color;
// Preserve the connected RGBA color's alpha. The separate opacity input
// modulates coverage and defaults to 1 when it is not connected.
alpha = clamp(graph_surface.base_color.a, 0.0, 1.0) * clamp(graph_surface.opacity, 0.0, 1.0);
/*CUT_OUT_ALPHA*/
albedo.a = alpha;
// The graph's roughness widened like a mesh material's: by the normal maps'
// spread (Toksvig) and the geometric normal's turn across the pixel
// (Kaplanyan et al.), so graph materials stop sparkling too.
roughness = clamp(specular_aa_roughness(clamp(graph_surface.roughness, 0.045, 1.0), material_graph_normal_spread, material_tex.params.x, normalize(input.world_normal)), 0.045, 1.0);
metallic = clamp(graph_surface.metallic, 0.0, 1.0);
ao = clamp(graph_surface.ambient_occlusion, 0.0, 1.0);
emissive = graph_surface.emissive_color.rgb * graph_surface.emissive_color.a;
let graph_normal_length = length(graph_surface.normal);
if graph_normal_length > 0.0001 { N = graph_surface.normal / graph_normal_length; }
specular_f0 = clamp(mix(vec3<f32>(0.04), albedo.rgb, metallic), vec3<f32>(0.0), vec3<f32>(0.999));"#);
    body = body.replace(
        "/*CUT_OUT_ALPHA*/",
        if masked {
            MASKED_CUT_OUT_ALPHA
        } else {
            INHERITED_CUT_OUT_ALPHA
        },
    );
    if let Some(([r, g, b], weight)) = tint {
        // `KHR_materials_specular`: the dielectric's F0 is the 4% reflectance
        // times the colour (capped at 1) times the weight; a metal keeps its
        // base colour.
        body.push_str(&format!(
            "
specular_f0 = mix(min(vec3<f32>(0.04) * vec3<f32>({r:?}, {g:?}, {b:?}), vec3<f32>(1.0)) * {weight:?}, albedo.rgb, metallic);"
        ));
    }
    if is_unlit {
        // The base colour is the radiance and nothing responds to light: no
        // diffuse, no specular, no metal (an unlit glTF material is still a
        // metallic one by the format's defaults).
        body.push_str(
            "
emissive = albedo.rgb;
albedo = vec4<f32>(0.0, 0.0, 0.0, alpha);
metallic = 0.0;
roughness = 1.0;
specular_f0 = vec3<f32>(0.0);",
        );
    } else if let Some(through) = through {
        // A thin two-sided surface (a leaf): the share of the light behind it
        // that leaves the front, by its colour (`surface_with_transmission`,
        // the frame's two-sided transmission), the share the row holds for
        // every reader (`material_transmission`). Written only by a graph that
        // sets the `transmission` property, so every other graph compiles as it did.
        // The colour is the base colour's, or the graph's own.
        body.push_str(if through.coloured {
            helio_mats::radiant::GRAPH_LIGHT_THROUGH_BODY
        } else {
            helio_mats::radiant::GRAPH_TRANSMISSION_BODY
        });
        if through.directional {
            body.push_str(helio_mats::radiant::GRAPH_DIRECTIONAL_TRANSMISSION_BODY);
        }
    } else if let Some(([r, g, b], roughness)) = sheen_layer {
        // A cloth's sheen layer: the surface carries the sheen colour and
        // roughness in the subsurface fields under `SURFACE_FLAG_SHEEN`, which
        // the lighting reads. The constants are in the source, so two sheens
        // are two compiled materials.
        body.push_str(&format!(
            "
surface_flags = surface_flags | SURFACE_FLAG_SHEEN;
subsurface_color = vec3<f32>({r:?}, {g:?}, {b:?});
subsurface_radius = {roughness:?};"
        ));
    } else if let Some((strength, roughness)) = coat {
        // A clear coat: strength and roughness in the subsurface fields under
        // `SURFACE_FLAG_CLEARCOAT`, which the lighting reads.
        body.push_str(&format!(
            "
surface_flags = surface_flags | SURFACE_FLAG_CLEARCOAT;
subsurface_color = vec3<f32>({strength:?}, 0.0, 0.0);
subsurface_radius = {roughness:?};"
        ));
    }
    Ok(format!(
        "/*RADIANT_GRAPH_DECLARATIONS*/\n{source}\n/*RADIANT_GRAPH_BODY*/\n{body}"
    ))
}

#[cfg(test)]
mod property_conversion_tests {
    use super::property_to_psgc_value;

    #[test]
    fn blank_input_property_uses_shader_default() {
        assert_eq!(property_to_psgc_value("", true), None);
        assert_eq!(property_to_psgc_value("   ", true), None);
    }

    #[test]
    fn blank_non_input_property_is_preserved() {
        assert_eq!(
            property_to_psgc_value("", false),
            Some(serde_json::Value::String(String::new()))
        );
    }

    #[test]
    fn scalar_input_properties_keep_their_types() {
        assert_eq!(
            property_to_psgc_value("0.5", true),
            Some(serde_json::json!(0.5))
        );
        assert_eq!(
            property_to_psgc_value("true", true),
            Some(serde_json::json!(true))
        );
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    use helio_textures::cooked_texture::TextureUse;
    use psgc::{Connection, ConnectionType, GraphDescription, NodeInstance, Position};

    fn node(graph: &mut GraphDescription, id: &str, kind: &str, texture: Option<&str>) {
        let mut node = NodeInstance::new(id, kind, Position { x: 0.0, y: 0.0 });
        if let Some(texture) = texture {
            node.properties
                .insert("texture".into(), serde_json::json!(texture));
        }
        graph.add_node(node);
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

    #[test]
    fn each_texture_takes_the_use_of_the_pin_it_feeds_through_any_chain() {
        let mut graph = GraphDescription::new("uses");
        node(&mut graph, "out", "fragment_output", None);
        // base colour straight from a sample.
        node(&mut graph, "albedo", "sample_texture", Some("albedo.png"));
        connect(&mut graph, "albedo", "out", "base_color");
        // roughness through a channel pick.
        node(&mut graph, "orm", "sample_texture", Some("orm.png"));
        node(&mut graph, "green", "component_g", None);
        connect(&mut graph, "orm", "green", "vec");
        connect(&mut graph, "green", "out", "roughness");
        // normal.
        node(&mut graph, "nrm", "sample_texture", Some("normal.png"));
        connect(&mut graph, "nrm", "out", "normal");
        // a sample the output does not depend on is not listed.
        node(&mut graph, "unused", "sample_texture", Some("unused.png"));

        let uses = texture_uses(&graph);
        assert_eq!(uses["albedo.png"], TextureUse::Color);
        assert_eq!(uses["orm.png"], TextureUse::Data);
        assert_eq!(uses["normal.png"], TextureUse::Normal);
        assert!(!uses.contains_key("unused.png"));
    }

    /// A factor of the row is one only where the graph's output takes the
    /// role's texture as it is; maths on the way, another channel or nothing
    /// wired leaves it the fallback surface's.
    #[test]
    fn a_role_is_as_sampled_only_without_maths_on_the_way() {
        let mut graph = GraphDescription::new("factors");
        node(&mut graph, "out", "fragment_output", None);
        assert_eq!(roles_as_sampled(&graph), [false; 3]);
        node(&mut graph, "albedo", "sample_texture", Some("albedo.png"));
        connect(&mut graph, "albedo", "out", "base_color");
        node(&mut graph, "orm", "sample_texture", Some("orm.png"));
        node(&mut graph, "green", "component_g", None);
        connect(&mut graph, "orm", "green", "vec");
        connect(&mut graph, "green", "out", "roughness");
        assert_eq!(roles_as_sampled(&graph), [true, true, false]);

        let mut tinted = GraphDescription::new("tinted");
        node(&mut tinted, "out", "fragment_output", None);
        node(&mut tinted, "albedo", "sample_texture", Some("albedo.png"));
        node(&mut tinted, "tint", "color_multiply", None);
        connect(&mut tinted, "albedo", "tint", "a");
        connect(&mut tinted, "tint", "out", "base_color");
        node(&mut tinted, "orm", "sample_texture", Some("orm.png"));
        node(&mut tinted, "blue", "component_b", None);
        connect(&mut tinted, "orm", "blue", "vec");
        connect(&mut tinted, "blue", "out", "roughness");
        assert_eq!(roles_as_sampled(&tinted), [false; 3]);
    }

    /// An unwired multiplier with no stored value is 1, not the type's zero,
    /// which is black.
    #[test]
    fn an_unwired_multiplier_is_one() {
        let mut graph = GraphDescription::new("multipliers");
        node(&mut graph, "tint", "color_multiply", None);
        node(&mut graph, "scale", "multiply", None);
        let prepared = super::prepare(&graph);
        assert_eq!(
            prepared.nodes["tint"].properties["factor"],
            serde_json::json!(1.0)
        );
        assert_eq!(
            prepared.nodes["scale"].properties["b"],
            serde_json::json!(1.0)
        );
    }

    /// A parallax node's height map is a texture the graph needs, read as data
    /// though it steers a colour's UV, and never fills a row's role.
    #[test]
    fn a_parallax_height_map_is_needed_data_and_no_role() {
        let mut graph = GraphDescription::new("parallax");
        node(&mut graph, "out", "fragment_output", None);
        node(
            &mut graph,
            "height",
            crate::graph_nodes::PARALLAX_OCCLUSION_UV,
            Some("height.png"),
        );
        node(&mut graph, "albedo", "sample_texture", Some("albedo.png"));
        connect(&mut graph, "height", "albedo", "uv");
        connect(&mut graph, "albedo", "out", "base_color");

        assert_eq!(
            texture_assets(&graph).unwrap(),
            ["albedo.png", "height.png"]
        );
        let uses = texture_uses(&graph);
        assert_eq!(uses["height.png"], TextureUse::Data);
        assert_eq!(uses["albedo.png"], TextureUse::Color);
        let [base, ..] = role_textures(&graph);
        assert_eq!(base.map(|role| role.texture).as_deref(), Some("albedo.png"));

        // Two layers' height maps blended: both needed, both data.
        let height = graph.nodes.get_mut("height").unwrap();
        height.node_type = crate::graph_nodes::PARALLAX_OCCLUSION_BLEND_UV.into();
        height
            .properties
            .insert("texture_b".into(), serde_json::json!("height_b.png"));
        assert_eq!(
            texture_assets(&graph).unwrap(),
            ["albedo.png", "height.png", "height_b.png"]
        );
        assert_eq!(texture_uses(&graph)["height_b.png"], TextureUse::Data);
        // A blended node without its second map is an error, not a missing read.
        graph
            .nodes
            .get_mut("height")
            .unwrap()
            .properties
            .remove("texture_b");
        assert!(texture_assets(&graph).unwrap_err().contains("texture_b"));
    }

    #[test]
    fn a_texture_feeding_colour_and_data_stays_colour() {
        let mut graph = GraphDescription::new("shared");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "tex", "sample_texture", Some("both.png"));
        node(&mut graph, "r", "component_r", None);
        connect(&mut graph, "tex", "out", "base_color");
        connect(&mut graph, "tex", "r", "vec");
        connect(&mut graph, "r", "out", "ambient_occlusion");
        assert_eq!(texture_uses(&graph)["both.png"], TextureUse::Color);
    }

    /// A detail normal's overlay is a normal map (decoded as data, not colour)
    /// but is not the material's normal role: the row's role is the base
    /// normal the detail adds to, however the sample ids sort.
    #[test]
    fn a_detail_normal_overlay_never_fills_the_normal_role() {
        let mut graph = GraphDescription::new("detail");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "base", "sample_texture", Some("z_base_n.png"));
        node(
            &mut graph,
            "overlay",
            "sample_texture",
            Some("a_detail_n.png"),
        );
        node(&mut graph, "decode", "normal_map", None);
        node(
            &mut graph,
            "detail",
            crate::graph_nodes::DETAIL_NORMAL,
            None,
        );
        connect(&mut graph, "base", "decode", "texel");
        connect(&mut graph, "decode", "detail", "normal");
        connect(&mut graph, "overlay", "detail", "overlay");
        connect(&mut graph, "detail", "out", "normal");
        let uses = texture_uses(&graph);
        assert_eq!(uses["a_detail_n.png"], TextureUse::Normal);
        assert_eq!(uses["z_base_n.png"], TextureUse::Normal);
        let roles = role_textures(&graph).map(|role| role.map(|role| role.texture));
        assert_eq!(roles[1].as_deref(), Some("z_base_n.png"));
    }

    /// A layer mask that weights two base colours (through a channel pick and
    /// a lerp's factor) is data: decoded as sRGB its weights would be squashed.
    #[test]
    fn a_mask_blending_colours_is_data() {
        let mut graph = GraphDescription::new("layers");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "a", "sample_texture", Some("a_b.png"));
        node(&mut graph, "b", "sample_texture", Some("b_b.png"));
        node(&mut graph, "mask", "sample_texture", Some("mask.png"));
        node(&mut graph, "r", "component_r", None);
        node(&mut graph, "mix", "color_lerp", None);
        connect(&mut graph, "mask", "r", "vec");
        connect(&mut graph, "a", "mix", "a");
        connect(&mut graph, "b", "mix", "b");
        connect(&mut graph, "r", "mix", "factor");
        connect(&mut graph, "mix", "out", "base_color");
        let uses = texture_uses(&graph);
        assert_eq!(uses["a_b.png"], TextureUse::Color);
        assert_eq!(uses["b_b.png"], TextureUse::Color);
        assert_eq!(uses["mask.png"], TextureUse::Data);
    }

    /// A saturation applied channel by channel (each channel mixed with the
    /// grey of all three, then put together again) keeps its texture a colour;
    /// one channel of a mask spread over the three is still data.
    #[test]
    fn a_colour_taken_apart_and_rebuilt_stays_colour() {
        let mut graph = GraphDescription::new("saturation");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "leaf", "sample_texture", Some("leaf.png"));
        node(&mut graph, "grey", "add", None);
        node(&mut graph, "colour", "rgba", None);
        for (channel, pin) in [("r", "a"), ("g", "b"), ("b", "c")] {
            let (pick, mix) = (format!("pick_{channel}"), format!("mix_{channel}"));
            node(&mut graph, &pick, &format!("component_{channel}"), None);
            node(&mut graph, &mix, "add", None);
            connect(&mut graph, "leaf", &pick, "vec");
            connect(&mut graph, &pick, "grey", pin);
            connect(&mut graph, &pick, &mix, "a");
            connect(&mut graph, "grey", &mix, "b");
            connect(&mut graph, &mix, "colour", channel);
        }
        connect(&mut graph, "colour", "out", "base_color");
        assert_eq!(texture_uses(&graph)["leaf.png"], TextureUse::Color);

        let mut graph = GraphDescription::new("spread mask");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "mask", "sample_texture", Some("mask.png"));
        node(&mut graph, "pick", "component_r", None);
        node(&mut graph, "colour", "rgba", None);
        connect(&mut graph, "mask", "pick", "vec");
        for pin in ["r", "g", "b"] {
            connect(&mut graph, "pick", "colour", pin);
        }
        connect(&mut graph, "colour", "out", "base_color");
        assert_eq!(texture_uses(&graph)["mask.png"], TextureUse::Data);
    }

    #[test]
    fn a_graph_with_no_samples_has_no_uses() {
        let mut graph = GraphDescription::new("empty");
        node(&mut graph, "out", "fragment_output", None);
        assert!(texture_uses(&graph).is_empty());
    }

    /// A foliage graph: base colour and a normal map, cut out by the base
    /// colour's alpha at the mesh UV. `z_leaf.png` sorts after the normal
    /// map, so only the mask rule can put it first.
    fn foliage(uv_through: Option<&str>) -> GraphDescription {
        let mut graph = GraphDescription::new("foliage");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "uv", "frag_uv", None);
        node(&mut graph, "leaf", "sample_texture", Some("z_leaf.png"));
        node(&mut graph, "nrm", "sample_texture", Some("a_normal.png"));
        node(&mut graph, "alpha", "component_a", None);
        match uv_through {
            Some(kind) => {
                node(&mut graph, "warp", kind, None);
                let pin = if kind == crate::graph_nodes::TEXTURE_TRANSFORM {
                    "uv"
                } else {
                    "a"
                };
                connect(&mut graph, "uv", "warp", pin);
                connect(&mut graph, "warp", "leaf", "uv");
            }
            None => connect(&mut graph, "uv", "leaf", "uv"),
        }
        connect(&mut graph, "leaf", "out", "base_color");
        connect(&mut graph, "nrm", "out", "normal");
        connect(&mut graph, "leaf", "alpha", "vec");
        connect(&mut graph, "alpha", "out", "opacity_mask");
        graph
    }

    #[test]
    fn a_texture_alpha_mask_plays_the_base_colour_role() {
        let graph = foliage(None);
        assert_eq!(
            opacity_mask(&graph),
            GraphMask::TextureAlpha {
                texture: "z_leaf.png".into(),
                transform: helio_mats::TextureTransform::IDENTITY,
            }
        );
        let roles = role_textures(&graph).map(|role| role.map(|role| role.texture));
        assert_eq!(
            roles[0].as_deref(),
            Some("z_leaf.png"),
            "the mask texture is the row's base colour slot, which the depth passes cut out with"
        );
        assert_eq!(roles[1].as_deref(), Some("a_normal.png"));
    }

    /// A mask read through a texture transform of constant inputs is still
    /// the texture's alpha, with the transform the cut-out passes sample
    /// through; an input left unset takes the node's identity default.
    #[test]
    fn a_mask_through_a_constant_texture_transform_carries_the_transform() {
        let mut graph = foliage(Some(crate::graph_nodes::TEXTURE_TRANSFORM));
        let warp = graph.nodes.get_mut("warp").unwrap();
        warp.properties
            .insert("offset".into(), serde_json::json!([0.0, -2.4]));
        warp.properties
            .insert("scale".into(), serde_json::json!("[15, 3.4]"));
        assert_eq!(
            opacity_mask(&graph),
            GraphMask::TextureAlpha {
                texture: "z_leaf.png".into(),
                transform: helio_mats::TextureTransform {
                    offset: [0.0, -2.4],
                    scale: [15.0, 3.4],
                    rotation_radians: 0.0,
                },
            }
        );
        assert_eq!(
            role_textures(&graph)[0]
                .as_ref()
                .map(|role| role.texture.as_str()),
            Some("z_leaf.png")
        );

        // A wired input is per pixel: the cut-out passes cannot evaluate it.
        node(&mut graph, "spin", "time", None);
        connect(&mut graph, "spin", "warp", "rotation");
        assert_eq!(opacity_mask(&graph), GraphMask::Other);
    }

    #[test]
    fn a_mask_sampled_off_the_mesh_uv_is_not_a_texture_alpha() {
        let graph = foliage(Some("multiply"));
        assert_eq!(opacity_mask(&graph), GraphMask::Other);
        assert_eq!(
            texture_assets(&graph).unwrap(),
            vec!["a_normal.png".to_string(), "z_leaf.png".to_string()]
        );
    }

    #[test]
    fn a_graph_emits_when_its_emissive_output_is_fed_or_lit() {
        let mut graph = GraphDescription::new("glow");
        node(&mut graph, "out", "fragment_output", None);
        assert!(!emits(&graph));
        let set = |graph: &mut GraphDescription, value: serde_json::Value| {
            graph
                .nodes
                .get_mut("out")
                .unwrap()
                .properties
                .insert("emissive_color".into(), value);
        };
        set(&mut graph, serde_json::json!([0.0, 0.0, 0.0, 1.0]));
        assert!(!emits(&graph), "black emits nothing");
        set(&mut graph, serde_json::json!([1.0, 0.5, 0.0, 0.0]));
        assert!(!emits(&graph), "zero strength emits nothing");
        set(&mut graph, serde_json::json!("[1, 0.5, 0, 2]"));
        assert!(emits(&graph));
        set(&mut graph, serde_json::json!([0.0, 0.0, 0.0, 1.0]));
        node(&mut graph, "tex", "sample_texture", Some("glow.png"));
        connect(&mut graph, "tex", "out", "emissive_color");
        assert!(emits(&graph), "a fed output may emit");
    }

    #[test]
    fn a_graph_without_a_mask_is_not_masked() {
        let mut graph = GraphDescription::new("opaque");
        node(&mut graph, "out", "fragment_output", None);
        node(&mut graph, "tex", "sample_texture", Some("albedo.png"));
        connect(&mut graph, "tex", "out", "base_color");
        assert_eq!(opacity_mask(&graph), GraphMask::None);
    }
}

#[cfg(test)]
mod opacity_tests {
    use super::*;
    use psgc::{Connection, ConnectionType, GraphDescription, NodeInstance, Position};

    fn graph_with_output(opacity: Option<serde_json::Value>) -> GraphDescription {
        let mut graph = GraphDescription::new("opacity");
        let mut output = NodeInstance::new("out", "fragment_output", Position { x: 0.0, y: 0.0 });
        if let Some(value) = opacity {
            output.properties.insert("opacity".into(), value);
        }
        graph.add_node(output);
        graph
    }

    #[test]
    fn a_still_picture_of_a_graph_shows_its_texture_or_constant_colour() {
        let mut graph = graph_with_output(None);
        let none = |_: &str| None;
        assert_eq!(still_surface(&graph, none, false, None), None);

        let mut color = NodeInstance::new("c", "constant_vec3", Position { x: 0.0, y: 0.0 });
        for (name, value) in [("x", 0.5), ("y", 0.25), ("z", 0.0)] {
            color
                .properties
                .insert(name.into(), serde_json::json!(value));
        }
        graph.add_node(color);
        graph.add_connection(psgc::Connection::new(
            "c",
            "result",
            "out",
            "base_color",
            psgc::ConnectionType::Data,
        ));
        let still = still_surface(&graph, none, false, Some(0.5)).unwrap();
        assert_eq!(still.tint, [0.5, 0.25, 0.0]);
        assert_eq!((still.texture, still.alpha_cutoff), (None, None));

        let mut graph = graph_with_output(None);
        let mut sample = NodeInstance::new("t", "sample_texture", Position { x: 0.0, y: 0.0 });
        sample
            .properties
            .insert("texture".into(), serde_json::json!("leaf.png"));
        graph.add_node(sample);
        graph.add_connection(psgc::Connection::new(
            "t",
            "result",
            "out",
            "base_color",
            psgc::ConnectionType::Data,
        ));
        let file = |asset: &str| Some(std::path::PathBuf::from("project").join(asset));
        let still = still_surface(&graph, file, false, Some(0.5)).unwrap();
        assert_eq!(still.texture, file("leaf.png"));
        assert_eq!((still.tint, still.alpha_cutoff), ([1.0; 3], Some(0.5)));
        let opaque = still_surface(&graph, file, true, Some(0.5)).unwrap();
        assert_eq!(opaque.alpha_cutoff, None);
    }

    #[test]
    fn a_constant_opacity_is_read_as_a_number_or_text_and_clamped() {
        assert_eq!(constant_opacity(&graph_with_output(None)), None);
        assert_eq!(
            constant_opacity(&graph_with_output(Some(serde_json::json!(0.25)))),
            Some(0.25)
        );
        assert_eq!(
            constant_opacity(&graph_with_output(Some(serde_json::json!(" 0.5 ")))),
            Some(0.5)
        );
        assert_eq!(
            constant_opacity(&graph_with_output(Some(serde_json::json!(3.0)))),
            Some(1.0)
        );
    }

    #[test]
    fn a_connected_opacity_has_no_constant() {
        let mut graph = graph_with_output(Some(serde_json::json!(0.25)));
        graph.add_node(NodeInstance::new(
            "src",
            "frag_uv",
            Position { x: 0.0, y: 0.0 },
        ));
        graph.add_connection(Connection::new(
            "src",
            "result",
            "out",
            "opacity",
            ConnectionType::Data,
        ));
        assert_eq!(constant_opacity(&graph), None);
    }
}

#[cfg(test)]
mod transmission_tests {
    use super::*;
    use psgc::{GraphDescription, NodeInstance, Position};

    /// A graph is one-sided unless its output says `double_sided`.
    #[test]
    fn only_a_graph_that_says_so_is_two_sided() {
        let mut graph = GraphDescription::new("sides");
        let mut output = NodeInstance::new("out", "fragment_output", Position { x: 0.0, y: 0.0 });
        graph.add_node(output.clone());
        assert!(!double_sided(&graph));
        output
            .properties
            .insert(DOUBLE_SIDED.into(), serde_json::json!(true));
        let mut graph = GraphDescription::new("sides");
        graph.add_node(output);
        assert!(double_sided(&graph));
    }

    /// Glass with a transmission texture lists it among the graph's textures
    /// and compiles one read of it into the body; without the glass share the
    /// property is not read.
    #[test]
    fn a_glass_transmission_texture_is_read_by_texel() {
        let mut graph = GraphDescription::new("glass");
        let mut output = NodeInstance::new("out", "fragment_output", Position { x: 0.0, y: 0.0 });
        output.properties.insert(
            SPECULAR_TRANSMISSION_TEXTURE.into(),
            serde_json::json!("assets/t.png"),
        );
        graph.add_node(output.clone());
        assert_eq!(transmission_texture(&graph), None, "not glass");
        assert!(texture_assets(&graph).unwrap().is_empty());
        output
            .properties
            .insert(SPECULAR_TRANSMISSION.into(), serde_json::json!(1.0));
        let mut graph = GraphDescription::new("glass");
        graph.add_node(output);
        assert_eq!(transmission_texture(&graph), Some("assets/t.png"));
        assert_eq!(
            texture_assets(&graph).unwrap(),
            vec!["assets/t.png".to_string()]
        );
        let bindings = std::collections::HashMap::from([("assets/t.png".to_string(), 0u32)]);
        let source = compile_material_graph(&graph, &bindings).unwrap();
        assert!(
            source.contains("material_graph_transmission = material_graph_sample("),
            "{source}"
        );
    }

    fn graph_with_transmission(value: Option<serde_json::Value>) -> GraphDescription {
        let mut graph = GraphDescription::new("transmission");
        let mut output = NodeInstance::new("out", "fragment_output", Position { x: 0.0, y: 0.0 });
        if let Some(value) = value {
            output.properties.insert(TRANSMISSION.into(), value);
        }
        graph.add_node(output);
        graph
    }

    #[test]
    fn a_graph_transmits_only_where_it_says_so() {
        assert_eq!(transmission(&graph_with_transmission(None)), 0.0);
        assert_eq!(
            transmission(&graph_with_transmission(Some(serde_json::json!(0.4)))),
            0.4
        );
        assert_eq!(
            transmission(&graph_with_transmission(Some(serde_json::json!(" 0.25 ")))),
            0.25
        );
        assert_eq!(
            transmission(&graph_with_transmission(Some(serde_json::json!(2.4)))),
            2.4
        );
        assert_eq!(
            transmission(&graph_with_transmission(Some(serde_json::json!(70.0)))),
            helio_mats::TRANSMISSION_MAX
        );
        assert_eq!(
            transmission(&graph_with_transmission(Some(serde_json::json!(-1.0)))),
            0.0
        );
    }

    /// A graph with a sheen layer compiles the sheen into its surface, and one
    /// without compiles as it did.
    #[test]
    fn a_sheen_layer_is_compiled_into_the_surface() {
        let mut graph = graph_with_transmission(None);
        let none = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(!none.contains("SURFACE_FLAG_SHEEN"));
        if let Some(output) = graph.nodes.get_mut("out") {
            output
                .properties
                .insert(SHEEN_COLOR.into(), serde_json::json!([0.05, 0.17, 0.5]));
            output
                .properties
                .insert(SHEEN_ROUGHNESS.into(), serde_json::json!(0.6));
        }
        assert_eq!(sheen(&graph), Some(([0.05, 0.17, 0.5], 0.6)));
        let some = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(some.contains("SURFACE_FLAG_SHEEN"));
        assert!(some.contains("vec3<f32>(0.05, 0.17, 0.5)"), "{some}");
    }

    /// A graph with a clear coat compiles the coat flag into its surface.
    #[test]
    fn a_clearcoat_is_compiled_into_the_surface() {
        let mut graph = graph_with_transmission(None);
        assert!(clearcoat(&graph).is_none());
        assert!(
            !compile_material_graph(&graph, &Default::default())
                .unwrap()
                .contains("SURFACE_FLAG_CLEARCOAT")
        );
        if let Some(output) = graph.nodes.get_mut("out") {
            output
                .properties
                .insert(CLEARCOAT.into(), serde_json::json!(1.0));
            output
                .properties
                .insert(CLEARCOAT_ROUGHNESS.into(), serde_json::json!(0.1));
        }
        assert_eq!(clearcoat(&graph), Some((1.0, 0.1)));
        let some = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(some.contains("SURFACE_FLAG_CLEARCOAT"), "{some}");
    }

    /// The `depth_behind` node compiles to the materials' call on the graph
    /// function's own pixel (a node PSGC takes for a built-in input would
    /// silently be 0), and only a graph that holds it reads the depth.
    #[test]
    fn a_depth_behind_node_reaches_the_opacity() {
        let mut graph = graph_with_transmission(None);
        let without = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(!without.contains(helio_mats::depth_behind::CALL));
        graph.add_node(NodeInstance::new(
            "behind",
            crate::graph_nodes::DEPTH_BEHIND,
            Position { x: 0.0, y: 0.0 },
        ));
        graph.add_connection(psgc::Connection::new(
            "behind",
            "result",
            "out",
            "opacity",
            psgc::ConnectionType::Data,
        ));
        add_input_pins(&mut graph);
        let with = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(with.contains("material_depth_behind(frag_coord)"), "{with}");
        assert!(with.contains("let frag_coord = input.clip_position;"));
    }

    /// An unlit graph draws its base colour as emission and answers no light.
    #[test]
    fn an_unlit_graph_is_emission_only() {
        let mut graph = graph_with_transmission(None);
        assert!(!unlit(&graph));
        let lit = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(!lit.contains("emissive = albedo.rgb;"));
        if let Some(output) = graph.nodes.get_mut("out") {
            output
                .properties
                .insert(UNLIT.into(), serde_json::json!(true));
        }
        assert!(unlit(&graph));
        let some = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(some.contains("emissive = albedo.rgb;"), "{some}");
        assert!(some.contains("specular_f0 = vec3<f32>(0.0);"));
    }

    /// A graph that sets no transmission compiles to the source it always
    /// did (its atlases and pipelines stay valid); one that sets it reads the
    /// row's share, the one every reader of the material takes.
    #[test]
    fn only_a_transmitting_graph_compiles_the_two_sided_lobe() {
        let none =
            compile_material_graph(&graph_with_transmission(None), &Default::default()).unwrap();
        assert!(!none.contains("SURFACE_FLAG_TWO_SIDED"), "{none}");
        assert!(!none.contains("material_transmission"));
        let some = compile_material_graph(
            &graph_with_transmission(Some(serde_json::json!(0.4))),
            &Default::default(),
        )
        .unwrap();
        assert!(some.contains("SURFACE_FLAG_TWO_SIDED"));
        assert!(some.contains("material_transmission(material)"));
        assert!(
            some.starts_with(
                none.split("/*RADIANT_GRAPH_BODY*/")
                    .next()
                    .unwrap()
                    .trim_end_matches('\n')
            ),
            "the graph's own function is the same"
        );
        assert!(!some.contains("roughness_aniso_x"), "no directional share");
        assert!(!some.contains(helio_mats::light_through::CALL));
    }

    /// A leaf whose base colour is one texture and whose light through is
    /// another's, by way of a `light_through` node.
    /// The input pins a graph from the editor has: code generation finds what
    /// the output depends on through them.
    fn add_input_pins(graph: &mut GraphDescription) {
        for connection in graph.connections.clone() {
            let node = graph
                .nodes
                .get_mut(&connection.target_node)
                .expect("the node");
            let pin = connection.target_pin;
            node.inputs.push(psgc::PinInstance::new(
                &pin,
                psgc::Pin::new(
                    &pin,
                    &pin,
                    psgc::DataType::Data(psgc::TypeInfo::new("f32")),
                    psgc::PinType::Input,
                ),
            ));
        }
    }

    /// A graph that wires no mask over a cut-out source material is cut by the base colour
    /// role's alpha, as the depth passes cut it; a masked graph by its own mask.
    #[test]
    fn an_unwired_mask_cuts_by_the_base_colour_alpha() {
        let mut graph = graph_with_transmission(None);
        let unwired = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(unwired.contains("sample_texture(material_tex.base_color"));
        assert!(!unwired.contains("graph_surface.opacity_mask"));
        graph.add_node(NodeInstance::new(
            "cover",
            "time",
            Position { x: 0.0, y: 0.0 },
        ));
        graph.add_connection(psgc::Connection::new(
            "cover",
            "result",
            "out",
            "opacity_mask",
            psgc::ConnectionType::Data,
        ));
        add_input_pins(&mut graph);
        let masked = compile_material_graph(&graph, &Default::default()).unwrap();
        assert!(masked.contains("alpha = clamp(graph_surface.opacity_mask, 0.0, 1.0); }"));
        assert!(!masked.contains("sample_texture(material_tex.base_color"));
    }

    fn leaf_with_its_own_light() -> GraphDescription {
        let mut graph = graph_with_transmission(None);
        let at = || Position { x: 0.0, y: 0.0 };
        for (id, texture) in [("leaf", "leaf.png"), ("glow", "glow.png")] {
            let mut sample = NodeInstance::new(id, "sample_texture", at());
            sample
                .properties
                .insert("texture".into(), serde_json::json!(texture));
            graph.add_node(sample);
        }
        graph.add_node(NodeInstance::new(
            "through",
            crate::graph_nodes::LIGHT_THROUGH,
            at(),
        ));
        for (from, to, pin) in [
            ("leaf", "through", "base_color"),
            ("glow", "through", "light_through"),
            ("through", "out", "base_color"),
        ] {
            graph.add_connection(psgc::Connection::new(
                from,
                "result",
                to,
                pin,
                psgc::ConnectionType::Data,
            ));
        }
        add_input_pins(&mut graph);
        graph
    }

    fn set_output(graph: &mut GraphDescription, name: &str, value: serde_json::Value) {
        let output = graph.nodes.get_mut("out").expect("the output");
        output.properties.insert(name.into(), value);
    }

    /// The colour of the light through is the graph's own: compiled into the
    /// surface, let through whole where no share is set, a colour among the
    /// textures and never the base colour's role.
    #[test]
    fn a_light_through_node_colours_what_passes() {
        let mut graph = leaf_with_its_own_light();
        assert_eq!(transmission(&graph), 1.0);
        let bindings = std::collections::HashMap::from([
            ("leaf.png".to_string(), 0u32),
            ("glow.png".to_string(), 1u32),
        ]);
        let source = compile_material_graph(&graph, &bindings).unwrap();
        assert!(source.contains(helio_mats::light_through::CALL), "{source}");
        assert!(source.contains("material_graph_light_through * graph_transmission"));
        assert!(!source.contains("material_transmitted("));
        assert!(!source.contains("roughness_aniso_x"));
        let uses = texture_uses(&graph);
        assert_eq!(
            uses["glow.png"],
            helio_textures::cooked_texture::TextureUse::Color
        );
        assert_eq!(
            role_textures(&graph)[0]
                .as_ref()
                .map(|r| r.texture.as_str()),
            Some("leaf.png")
        );
        set_output(&mut graph, TRANSMISSION, serde_json::json!(0.5));
        assert_eq!(transmission(&graph), 0.5);
        set_output(&mut graph, TRANSMISSION, serde_json::json!(0.0));
        assert_eq!(transmission(&graph), 0.0, "a share of nothing is opaque");
    }

    /// The directional share: 0 unless set, within 0 to 1, of a surface that
    /// lets light through, and compiled in only then.
    #[test]
    fn a_directional_share_is_asked_for() {
        let mut graph = graph_with_transmission(None);
        set_output(&mut graph, TRANSMISSION_DIRECTIONAL, serde_json::json!(1.0));
        assert_eq!(transmission_directional(&graph), 0.0, "nothing passes");
        set_output(&mut graph, TRANSMISSION, serde_json::json!(2.0));
        assert_eq!(transmission_directional(&graph), 1.0);
        for (value, share) in [
            (serde_json::json!(" 0.25 "), 0.25),
            (serde_json::json!(4.0), 1.0),
            (serde_json::json!(-1.0), 0.0),
            (serde_json::json!("NaN"), 0.0),
        ] {
            set_output(&mut graph, TRANSMISSION_DIRECTIONAL, value);
            assert_eq!(transmission_directional(&graph), share);
            let source = compile_material_graph(&graph, &Default::default()).unwrap();
            assert_eq!(
                source.contains("roughness_aniso_x = material_transmission_directional(material)"),
                share > 0.0
            );
        }
    }
}

#[cfg(test)]
mod output_setting_tests {
    use super::OUTPUT_SETTINGS;

    /// A property constant added to this module is listed, so that the tools
    /// tell of it.
    #[test]
    fn every_output_property_of_this_module_is_listed() {
        let declared: std::collections::BTreeSet<&str> = include_str!("graph.rs")
            .lines()
            .filter(|line| line.starts_with("pub const "))
            .filter_map(|line| line.split_once(": &str = \"")?.1.split('"').next())
            .collect();
        let listed: std::collections::BTreeSet<&str> =
            OUTPUT_SETTINGS.iter().map(|setting| setting.name).collect();
        assert_eq!(listed, declared);
        assert_eq!(
            listed.len(),
            OUTPUT_SETTINGS.len(),
            "a setting is listed twice"
        );
    }
}
