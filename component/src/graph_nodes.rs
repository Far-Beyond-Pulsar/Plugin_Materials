//! The material graph nodes the materials bring themselves: nodes whose WGSL
//! is the materials' own (`//!use material_row`), so they exist only where a
//! material program composes the graph (every compile of a material graph
//! does: [`crate::graph::compile_material_graph`]).
//!
//! They join PSGC's node catalogue (`wgsl_std::SHADER_REGISTRY`), which the
//! compiler, the graph editor's palette and the import companion all read.

use graphy::core::{NodeMetadata, NodeTypes, ParamInfo};
use helio_mats::TextureTransform;
use linkme::distributed_slice;

/// The texture transform node: a texture slot's UV transform (glTF's
/// `KHR_texture_transform`, [`TextureTransform`]) applied to a UV, for a
/// sample to read at. Its WGSL is the materials' `material_uv_transform`,
/// the function every material row's texture slot is sampled through, so a
/// graph and a row read a transformed texture alike. Its gradients follow
/// it into stages without implicit derivatives
/// (`helio_mats::shader::uv_transform_gradients`).
pub const TEXTURE_TRANSFORM: &str = "texture_transform";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn texture_transform() -> NodeMetadata {
    NodeMetadata::new(TEXTURE_TRANSFORM, NodeTypes::pure, "Texture")
        .with_params(vec![
            ParamInfo::new("uv", "vec2<f32>"),
            ParamInfo::new("offset", "vec2<f32>"),
            ParamInfo::new("scale", "vec2<f32>"),
            // Radians.
            ParamInfo::new("rotation", "f32"),
        ])
        .with_return_type("vec2<f32>")
        .with_source(
            "material_uv_transform(vec4<f32>(offset, scale), vec4<f32>(sin(rotation), cos(rotation), 0.0, 0.0), uv)",
        )
}

/// A colour multiplied channel by channel by a constant or computed tint: a
/// texture under its material's colour factor.
pub const COLOR_TINT: &str = "color_tint";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn color_tint() -> NodeMetadata {
    NodeMetadata::new(COLOR_TINT, NodeTypes::pure, "Color")
        .with_params(vec![
            ParamInfo::new("color", "vec4<f32>"),
            ParamInfo::new("tint", "vec4<f32>"),
        ])
        .with_return_type("vec4<f32>")
        .with_source("color * tint")
}

/// The input a detail normal adds to: the material's base normal, the only
/// input that fills the row's normal role ([`crate::graph::role_textures`]).
pub const DETAIL_NORMAL_BASE_PIN: &str = "normal";

/// A detail normal map layered on a normal (`normal_map`'s result, or the
/// mesh normal): the tiled fine relief of bark, soil and stone a base map's
/// texel density cannot hold. Wire a `sample_texture` of the detail map, read
/// at a `texture_transform`ed UV, to `overlay`. Slopes add (UDN blending,
/// `material_detail_normal`), and the detail's spread widens the roughness.
pub const DETAIL_NORMAL: &str = "detail_normal";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn detail_normal() -> NodeMetadata {
    NodeMetadata::new(DETAIL_NORMAL, NodeTypes::pure, "Texture")
        .with_params(vec![
            ParamInfo::new("normal", "vec3<f32>"),
            ParamInfo::new("overlay", "vec4<f32>"),
            ParamInfo::new("strength", "f32"),
        ])
        .with_return_type("vec3<f32>")
        .with_source("material_detail_normal(normal, overlay, strength)")
}

/// A roughness varied by noise across the surface (a fraction `amount` of
/// itself either way, noise at `uv * scale`): bark plates, soil and stone are
/// not one roughness over a whole face.
pub const MICRO_ROUGHNESS: &str = "micro_roughness";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn micro_roughness() -> NodeMetadata {
    NodeMetadata::new(MICRO_ROUGHNESS, NodeTypes::pure, "Material")
        .with_params(vec![
            ParamInfo::new("roughness", "f32"),
            ParamInfo::new("uv", "vec2<f32>"),
            ParamInfo::new("amount", "f32"),
            ParamInfo::new("scale", "f32"),
        ])
        .with_return_type("f32")
        .with_source("material_micro_roughness(roughness, uv, amount, scale)")
}

/// A colour varied per instance (its value and hue by up to `amount`, from a
/// hash of the instance): trees and grass clumps of one mesh and material
/// are not all one green. Identity where the drawer knows no instance (the
/// classic raster path and the impostor atlases do not yet).
pub const INSTANCE_COLOR: &str = "instance_color";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn instance_color() -> NodeMetadata {
    NodeMetadata::new(INSTANCE_COLOR, NodeTypes::pure, "Color")
        .with_params(vec![
            ParamInfo::new("color", "vec4<f32>"),
            ParamInfo::new("amount", "f32"),
        ])
        .with_return_type("vec4<f32>")
        .with_source("material_instance_color(color, amount)")
}

/// A roughness varied per instance by up to a fraction `amount` of itself.
pub const INSTANCE_ROUGHNESS: &str = "instance_roughness";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn instance_roughness() -> NodeMetadata {
    NodeMetadata::new(INSTANCE_ROUGHNESS, NodeTypes::pure, "Material")
        .with_params(vec![
            ParamInfo::new("roughness", "f32"),
            ParamInfo::new("amount", "f32"),
        ])
        .with_return_type("f32")
        .with_source("material_instance_roughness(roughness, amount)")
}

/// A leaf's or blade's gloss at grazing views: roughness lowered by up to a
/// fraction `amount` as the view turns edge-on (wire `view_dir`, or any
/// direction toward the eye, to `view`).
pub const GRAZING_GLOSS: &str = "grazing_gloss";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn grazing_gloss() -> NodeMetadata {
    NodeMetadata::new(GRAZING_GLOSS, NodeTypes::pure, "Material")
        .with_params(vec![
            ParamInfo::new("roughness", "f32"),
            ParamInfo::new("normal", "vec3<f32>"),
            ParamInfo::new("view", "vec3<f32>"),
            ParamInfo::new("amount", "f32"),
        ])
        .with_return_type("f32")
        .with_source("material_grazing_gloss(roughness, normal, view, amount)")
}

/// Parallax occlusion mapping: the UV at which the eye's ray meets a height
/// map's relief sunk `depth` UV units below the surface (Tatarchuk 2006, with a
/// secant refinement). Wire it to the `uv` of every sample of the relief (its
/// colour, normal and ORM), and the same UV it reads to its own `uv`. `texture`
/// is the height map (red, 1 at the top). It reads the surface's own normal,
/// tangent frame and eye (`material_parallax_uv`); the march's step cap is the
/// project's `texture_sampling.parallax_steps` (0: off, the UV as it is).
pub const PARALLAX_OCCLUSION_UV: &str = "parallax_occlusion_uv";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn parallax_occlusion_uv() -> NodeMetadata {
    NodeMetadata::new(PARALLAX_OCCLUSION_UV, NodeTypes::pure, "Texture")
        .with_params(vec![
            ParamInfo::new("texture", "TextureSrc"),
            ParamInfo::new("uv", "vec2<f32>"),
            // UV units: 5 cm of relief on a 2.5 m tile is 0.02.
            ParamInfo::new("depth", "f32"),
        ])
        .with_return_type("vec2<f32>")
        // `normal`, `camera_pos` and `world_pos` are the graph function's own
        // (the surface's geometric normal, the eye and the point).
        .with_source(
            "material_parallax_uv(texture, uv, normal, normalize(camera_pos - world_pos), depth)",
        )
}

/// [`PARALLAX_OCCLUSION_UV`] over two height maps blended as two layers'
/// colours are (`blend` of the way from `texture`'s relief to `texture_b`'s):
/// a terrain whose soil and grass share a UV.
pub const PARALLAX_OCCLUSION_BLEND_UV: &str = "parallax_occlusion_blend_uv";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn parallax_occlusion_blend_uv() -> NodeMetadata {
    NodeMetadata::new(PARALLAX_OCCLUSION_BLEND_UV, NodeTypes::pure, "Texture")
        .with_params(vec![
            ParamInfo::new("texture", "TextureSrc"),
            ParamInfo::new("texture_b", "TextureSrc"),
            ParamInfo::new("blend", "f32"),
            ParamInfo::new("uv", "vec2<f32>"),
            ParamInfo::new("depth", "f32"),
        ])
        .with_return_type("vec2<f32>")
        .with_source(
            "material_parallax_blend_uv(texture, texture_b, blend, uv, normal, normalize(camera_pos - world_pos), depth)",
        )
}

/// How far behind the surface the opaque scene is, in metres along the view's
/// axis: a blended card (mist, smoke, a light shaft) divides it by the
/// distance it fades over, clamps to 0..1 and multiplies its opacity with it, so
/// it has no hard line where it meets the ground. Where nothing is behind it
/// (the sky), or a pass cannot tell (shadows, reflections, an opaque material),
/// the distance is [`helio_mats::depth_behind::NOTHING_BEHIND`] and the card
/// keeps its opacity.
pub const DEPTH_BEHIND: &str = "depth_behind";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn depth_behind() -> NodeMetadata {
    NodeMetadata::new(DEPTH_BEHIND, NodeTypes::pure, "Material")
        .with_return_type("f32")
        // `frag_coord` is the graph function's own (the pixel and its depth).
        .with_source("material_depth_behind(frag_coord)")
}

/// The input of [`LIGHT_THROUGH`] that is the surface's colour, the only one that
/// fills the row's base colour role ([`crate::graph::role_textures`]).
pub const LIGHT_THROUGH_BASE_PIN: &str = "base_color";

/// The colour of the light a leaf lets through, beside its base colour: wire
/// the base colour through it into the output, and what colours the light (a
/// texture, a constant) to `light_through`. The output's `transmission`
/// multiplies it, 1 where none is set; what the leaf reflects and lets through
/// is kept within what reaches it. Without the node the light takes the base
/// colour.
pub const LIGHT_THROUGH: &str = "light_through";

#[distributed_slice(wgsl_std::SHADER_REGISTRY)]
fn light_through() -> NodeMetadata {
    NodeMetadata::new(LIGHT_THROUGH, NodeTypes::pure, "Material")
        .with_params(vec![
            ParamInfo::new(LIGHT_THROUGH_BASE_PIN, "vec4<f32>"),
            ParamInfo::new("light_through", "vec4<f32>"),
        ])
        .with_return_type("vec4<f32>")
        .with_source("material_light_through(base_color, light_through)")
}

/// The value an unwired input of a node of `kind` takes when the graph
/// stores none, where the type's zero would be wrong (a texture transform's
/// scale is 1): the node's identity. The graph editor places nodes with
/// these, and every compile fills them in ([`crate::graph::prepare`]).
pub fn input_defaults(kind: &str) -> &'static [(&'static str, &'static [f64])] {
    match kind {
        TEXTURE_TRANSFORM => &[
            ("offset", &[0.0, 0.0]),
            ("scale", &[1.0, 1.0]),
            ("rotation", &[0.0]),
        ],
        COLOR_TINT => &[("tint", &[1.0, 1.0, 1.0, 1.0])],
        // Modest defaults: a visible, never a changed material.
        DETAIL_NORMAL => &[("strength", &[0.5])],
        MICRO_ROUGHNESS => &[("amount", &[0.25]), ("scale", &[8.0])],
        INSTANCE_COLOR => &[("amount", &[0.08])],
        INSTANCE_ROUGHNESS => &[("amount", &[0.1])],
        GRAZING_GLOSS => &[("amount", &[0.35])],
        PARALLAX_OCCLUSION_UV | PARALLAX_OCCLUSION_BLEND_UV => &[("depth", &[0.02])],
        // Multiplying by the type's zero is black: the identity is 1.
        "color_multiply" => &[("factor", &[1.0])],
        "multiply" => &[("b", &[1.0])],
        // A division or a remainder by the type's zero is infinite or undefined, and the compiler
        // rejects it where both sides are constants: the neutral operand is 1.
        "divide" | "modulo" => &[("b", &[1.0])],
        // `pow(base, 1)` is the base; the exponent's zero would make every base 1.
        "pow" => &[("exponent", &[1.0])],
        // The zero vector has no direction: the default points along +Z.
        "normalize" => &[("v", &[0.0, 0.0, 1.0])],
        _ => &[],
    }
}

/// `value` as a JSON graph input default: a number for one component, an
/// array of numbers for a vector (what PSGC lowers to `vec2<f32>(...)`).
pub fn default_value(value: &[f64]) -> serde_json::Value {
    match value {
        [single] => serde_json::json!(single),
        many => serde_json::json!(many),
    }
}

/// A texture transform node's inputs for `transform`, as the graph stores
/// them (by input pin).
pub fn texture_transform_properties(
    transform: &TextureTransform,
) -> [(&'static str, serde_json::Value); 3] {
    let float = |value: f32| f64::from(value);
    [
        (
            "offset",
            serde_json::json!([float(transform.offset[0]), float(transform.offset[1])]),
        ),
        (
            "scale",
            serde_json::json!([float(transform.scale[0]), float(transform.scale[1])]),
        ),
        (
            "rotation",
            serde_json::json!(float(transform.rotation_radians)),
        ),
    ]
}

/// The transform a texture transform node's stored inputs describe, its
/// defaults where it stores none; `None` when an input is not a constant
/// of its type (the depth passes cannot evaluate a wired one).
pub fn texture_transform_of(node: &psgc::NodeInstance) -> Option<TextureTransform> {
    let input = |pin: &str| -> Option<Vec<f32>> {
        let default = input_defaults(TEXTURE_TRANSFORM)
            .iter()
            .find(|(name, _)| *name == pin)
            .map(|(_, value)| value.iter().map(|v| *v as f32).collect());
        match node.properties.get(pin) {
            None | Some(serde_json::Value::Null) => default,
            Some(value) => numbers(value),
        }
    };
    let pair = |pin: &str| -> Option<[f32; 2]> {
        match input(pin)?.as_slice() {
            [x, y] => Some([*x, *y]),
            _ => None,
        }
    };
    let rotation = match input("rotation")?.as_slice() {
        [r] => *r,
        _ => return None,
    };
    Some(TextureTransform {
        offset: pair("offset")?,
        scale: pair("scale")?,
        rotation_radians: rotation,
    })
}

/// The numbers a stored input holds: a number, an array of numbers, or
/// either as text (what the graph editor's fields and older files store).
pub fn numbers(value: &serde_json::Value) -> Option<Vec<f32>> {
    match value {
        serde_json::Value::Number(number) => Some(vec![number.as_f64()? as f32]),
        serde_json::Value::Array(items) => items
            .iter()
            .map(|item| item.as_f64().map(|v| v as f32))
            .collect(),
        serde_json::Value::String(text) => {
            let text = text.trim();
            if text.starts_with('[') {
                numbers(&serde_json::from_str(text).ok()?)
            } else {
                Some(vec![text.parse().ok()?])
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_texture_transform_node_joins_the_catalogue() {
        let node = psgc::get_shader_nodes()
            .into_iter()
            .find(|node| node.name == TEXTURE_TRANSFORM)
            .expect("registered");
        let params: Vec<_> = node.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(params, ["uv", "offset", "scale", "rotation"]);
        assert!(node.function_source.contains("material_uv_transform("));
    }

    /// The surface nodes join the catalogue with the materials' own functions, and
    /// an input a graph leaves unset takes the node's modest default.
    #[test]
    fn the_surface_nodes_join_the_catalogue_with_modest_defaults() {
        let nodes = psgc::get_shader_nodes();
        for (kind, call, pins) in [
            (
                DETAIL_NORMAL,
                "material_detail_normal(",
                vec!["normal", "overlay", "strength"],
            ),
            (
                MICRO_ROUGHNESS,
                "material_micro_roughness(",
                vec!["roughness", "uv", "amount", "scale"],
            ),
            (
                INSTANCE_COLOR,
                "material_instance_color(",
                vec!["color", "amount"],
            ),
            (
                INSTANCE_ROUGHNESS,
                "material_instance_roughness(",
                vec!["roughness", "amount"],
            ),
            (
                GRAZING_GLOSS,
                "material_grazing_gloss(",
                vec!["roughness", "normal", "view", "amount"],
            ),
            (DEPTH_BEHIND, helio_mats::depth_behind::CALL, vec![]),
            (
                LIGHT_THROUGH,
                helio_mats::light_through::CALL,
                vec!["base_color", "light_through"],
            ),
            (
                PARALLAX_OCCLUSION_UV,
                helio_mats::parallax::CALL,
                vec!["texture", "uv", "depth"],
            ),
            (
                PARALLAX_OCCLUSION_BLEND_UV,
                helio_mats::parallax::BLEND_CALL,
                vec!["texture", "texture_b", "blend", "uv", "depth"],
            ),
        ] {
            let node = nodes.iter().find(|node| node.name == kind).expect(kind);
            let params: Vec<_> = node.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(params, pins, "{kind}");
            assert!(node.function_source.contains(call), "{kind}");
            let mut graph = psgc::GraphDescription::new("t");
            graph.add_node(psgc::NodeInstance::new(
                "n",
                kind,
                psgc::Position { x: 0.0, y: 0.0 },
            ));
            let prepared = crate::graph::prepare(&graph);
            for (pin, value) in input_defaults(kind) {
                assert_eq!(
                    prepared.nodes["n"].properties[*pin],
                    default_value(value),
                    "{kind}.{pin}"
                );
            }
        }
        // A detail's amount is modest: half a slope, a quarter roughness, 8% colour.
        assert_eq!(input_defaults(DETAIL_NORMAL), &[("strength", &[0.5][..])]);
        assert_eq!(input_defaults(INSTANCE_COLOR), &[("amount", &[0.08][..])]);
    }

    /// An input the graph leaves unset takes the node's identity default
    /// when the graph compiles, and stored values of any form read back.
    #[test]
    fn unset_inputs_take_the_identity_and_stored_ones_read_back() {
        let mut graph = psgc::GraphDescription::new("t");
        let mut node =
            psgc::NodeInstance::new("t", TEXTURE_TRANSFORM, psgc::Position { x: 0.0, y: 0.0 });
        node.properties
            .insert("offset".into(), serde_json::json!("[0.5, -2.4]"));
        graph.add_node(node.clone());
        let prepared = crate::graph::prepare(&graph);
        let prepared = &prepared.nodes["t"];
        assert_eq!(prepared.properties["scale"], serde_json::json!([1.0, 1.0]));
        assert_eq!(prepared.properties["rotation"], serde_json::json!(0.0));
        assert_eq!(
            prepared.properties["offset"],
            serde_json::json!([0.5, -2.4])
        );
        assert_eq!(
            texture_transform_of(&node),
            Some(TextureTransform {
                offset: [0.5, -2.4],
                ..TextureTransform::IDENTITY
            })
        );
        node.properties
            .insert("scale".into(), serde_json::json!(3.0));
        assert_eq!(texture_transform_of(&node), None, "a scale is two numbers");
    }
}
