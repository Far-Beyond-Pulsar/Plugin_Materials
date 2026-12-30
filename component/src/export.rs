//! What the materials export: image files as PNG, and material assets
//! described as neutral surfaces (`asset_export::SurfaceReader`) for another
//! plugin's exporter to carry.
//!
//! A material graph is read for its constants and its textures only: the
//! output pins' values, and the image each pin samples, followed through the
//! nodes that only pick a channel, flip or scale by a constant. Anything else
//! the graph computes is named in the result's `lost`.

use std::path::Path;

use asset_export::{ExportRequest, Exported, Exporter, ReadSurface, SurfaceReader};
use helio_mats::asset::{SHADER_GRAPH_FILE, SurfaceMaterialDocument};
use plugin_editor_api::{
    SourceAlpha, SourceFactors, SourceImage, SourceImageRole, SourceSurface, SourceUvTransform,
};

use crate::graph::{self, GraphMask};

// ── Images as PNG ───────────────────────────────────────────────────────────

pub struct PngExporter;

impl Exporter for PngExporter {
    fn id(&self) -> &'static str {
        "image.png"
    }
    fn format_name(&self) -> &'static str {
        "PNG"
    }
    fn extension(&self) -> &'static str {
        "png"
    }
    fn handles(&self, ext: &str) -> bool {
        matches!(
            ext,
            "png" | "jpg" | "jpeg" | "bmp" | "tga" | "webp" | "gif" | "dds"
        )
    }
    fn export(
        &self,
        request: &ExportRequest<'_>,
        progress: &mut dyn FnMut(f32, &str),
    ) -> Result<Exported, String> {
        progress(0.2, &rust_i18n::t!("MaterialExport.ReadingImage"));
        let bytes = engine_fs::virtual_fs::read_file(request.source)
            .map_err(|error| format!("could not read {}: {error:#}", request.source.display()))?;
        let mut lost = Vec::new();
        let ext = request
            .source
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match ext.as_str() {
            "dds" => lost.push(rust_i18n::t!("MaterialExport.LargestMip").into_owned()),
            "gif" => lost.push(rust_i18n::t!("MaterialExport.FirstFrame").into_owned()),
            _ => {}
        }
        // Already a PNG: the file as it is, metadata and bit depth included.
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            return Ok(Exported { bytes, lost });
        }
        progress(0.5, &rust_i18n::t!("MaterialExport.Encoding"));
        // A TGA file has no magic to know it by.
        let image = if ext == "tga" {
            image::load_from_memory_with_format(&bytes, image::ImageFormat::Tga)
                .map_err(|error| error.to_string())?
        } else {
            helio_component::image_files::decode(&bytes)?
        };
        Ok(Exported {
            bytes: encode_png(&image)?,
            lost,
        })
    }
}

/// `image` as PNG bytes.
pub fn encode_png(image: &image::DynamicImage) -> Result<Vec<u8>, String> {
    use image::DynamicImage as D;
    let mut out = std::io::Cursor::new(Vec::new());
    let written = match image {
        // PNG holds no floating point.
        D::ImageRgb32F(_) => {
            D::ImageRgb8(image.to_rgb8()).write_to(&mut out, image::ImageFormat::Png)
        }
        D::ImageRgba32F(_) => {
            D::ImageRgba8(image.to_rgba8()).write_to(&mut out, image::ImageFormat::Png)
        }
        _ => image.write_to(&mut out, image::ImageFormat::Png),
    };
    written.map_err(|error| format!("could not encode PNG: {error}"))?;
    Ok(out.into_inner())
}

// ── Materials as surfaces ───────────────────────────────────────────────────

pub struct MaterialSurfaceReader;

impl SurfaceReader for MaterialSurfaceReader {
    fn id(&self) -> &'static str {
        "materials"
    }
    fn read(
        &self,
        project_root: &Path,
        asset: &str,
        fallback: &SourceFactors,
    ) -> Option<Result<ReadSurface, String>> {
        let path = helio_component::subsystems::resolve_asset_path(project_root, asset);
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("material")
            .to_string();
        let graph_file = if engine_fs::virtual_fs::is_dir(&path) {
            Some(path.join(SHADER_GRAPH_FILE))
        } else if path.file_name().is_some_and(|n| n == SHADER_GRAPH_FILE) {
            Some(path.clone())
        } else {
            None
        };
        if let Some(file) = graph_file {
            return Some(read(&file).and_then(|bytes| {
                let graph = crate::assets::graph_of_document(&bytes)?;
                Ok(read_graph(&graph, &name, project_root, fallback))
            }));
        }
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mat"))
        {
            return Some(read(&path).and_then(|bytes| {
                let document: SurfaceMaterialDocument = serde_json::from_slice(&bytes)
                    .map_err(|error| format!("not a surface material: {error}"))?;
                Ok(read_document(&document, &name, fallback))
            }));
        }
        None
    }
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    engine_fs::virtual_fs::read_file(path)
        .map_err(|error| format!("could not read {}: {error:#}", path.display()))
}

fn read_document(
    document: &SurfaceMaterialDocument,
    name: &str,
    fallback: &SourceFactors,
) -> ReadSurface {
    let values = document.values();
    let alpha = values.alpha.clamp(0.0, 1.0);
    let [r, g, b, _] = values.base_color;
    let factors = SourceFactors {
        base_color: [r, g, b, alpha],
        metallic: values.metallic,
        roughness: values.roughness,
        emissive: values.emissive.map(|c| c * values.emissive_intensity),
        alpha: if alpha < 1.0 {
            SourceAlpha::Blend
        } else {
            SourceAlpha::Opaque
        },
        double_sided: false,
        vertex_colors: false,
        ..*fallback
    };
    ReadSurface {
        surface: SourceSurface {
            slot: 0,
            name: name.to_string(),
            images: Vec::new(),
            factors: Some(factors),
            double_sided: false,
            vertex_colors: false,
        },
        roughness_channel: 0,
        metallic_channel: 0,
        lost: Vec::new(),
    }
}

/// What one output pin of a graph samples and scales by.
struct Feed {
    /// The texture, how the mesh UVs map onto it and the UV set.
    texture: Option<(String, SourceUvTransform, u32)>,
    /// What the graph multiplies the texture by, where it is a constant.
    factor: [f32; 4],
    /// The channel a scalar pin picks.
    channel: Option<usize>,
    green_down: bool,
    strength: f32,
    /// Whether the mesh's vertex colours multiply it.
    vertex_colors: bool,
    /// Whether the graph does more on the way than is carried.
    computed: bool,
}

fn source_of<'a>(
    graph: &'a psgc::GraphDescription,
    node: &str,
    pin: &str,
) -> Option<&'a psgc::NodeInstance> {
    graph
        .connections
        .iter()
        .find(|c| c.target_node == node && c.target_pin == pin)
        .and_then(|c| graph.nodes.get(&c.source_node))
}

fn number(node: &psgc::NodeInstance, property: &str) -> Option<Vec<f32>> {
    node.properties
        .get(property)
        .and_then(crate::graph_nodes::numbers)
}

/// The graph node that reads the mesh's vertex colour.
const VERTEX_COLOR: &str = "vertex_color";

/// Whether `node` is the vertex colour, its alpha replaced or not.
fn is_vertex_color(graph: &psgc::GraphDescription, node: Option<&psgc::NodeInstance>) -> bool {
    let node = match node {
        Some(node) if node.node_type == "with_alpha" => source_of(graph, &node.id, "color"),
        node => node,
    };
    node.is_some_and(|node| node.node_type == VERTEX_COLOR)
}

/// Follow what feeds `pin` of `output`; `None` when nothing is connected.
fn follow(
    graph: &psgc::GraphDescription,
    output: &str,
    pin: &str,
    lost: &mut Vec<String>,
) -> Option<Feed> {
    let mut node = source_of(graph, output, pin)?;
    let mut feed = Feed {
        texture: None,
        factor: [1.0; 4],
        channel: None,
        green_down: false,
        strength: 1.0,
        vertex_colors: false,
        computed: false,
    };
    let mut seen = std::collections::HashSet::new();
    while seen.insert(node.id.clone()) {
        if graph::is_texture_sample(&node.node_type) {
            let Some(texture) = graph::sample_texture_of(node) else {
                break;
            };
            let (transform, set) = match source_of(graph, &node.id, "uv") {
                Some(uv) if uv.node_type == "frag_uv1" => (SourceUvTransform::IDENTITY, 1),
                _ => match graph::sample_transform(graph, node) {
                    Some(t) => (
                        SourceUvTransform {
                            offset: t.offset,
                            scale: t.scale,
                            rotation: t.rotation_radians,
                        },
                        0,
                    ),
                    None => {
                        feed.computed = true;
                        (SourceUvTransform::IDENTITY, 0)
                    }
                },
            };
            feed.texture = Some((texture.to_string(), transform, set));
            break;
        }
        if node.node_type == VERTEX_COLOR {
            feed.vertex_colors = true;
            break;
        }
        let next = |name: &str| source_of(graph, &node.id, name);
        let followed = match node.node_type.as_str() {
            "component_r" | "component_g" | "component_b" | "component_a" => {
                feed.channel = "rgba".chars().position(|c| node.node_type.ends_with(c));
                next("vec")
            }
            "normal_map" => next("texel"),
            "flip_green" => {
                feed.green_down = !feed.green_down;
                next("texel")
            }
            crate::graph_nodes::COLOR_TINT => {
                match number(node, "tint") {
                    _ if is_vertex_color(graph, next("tint")) => feed.vertex_colors = true,
                    Some(tint) if next("tint").is_none() => {
                        for (factor, value) in feed.factor.iter_mut().zip(tint) {
                            *factor *= value;
                        }
                    }
                    _ => feed.computed = true,
                }
                next("color")
            }
            "color_multiply" => {
                match number(node, "factor").and_then(|v| v.first().copied()) {
                    Some(value) if next("factor").is_none() => {
                        for factor in feed.factor.iter_mut().take(3) {
                            *factor *= value;
                        }
                    }
                    _ => feed.computed = true,
                }
                next("color")
            }
            "multiply" => {
                match number(node, "b").and_then(|v| v.first().copied()) {
                    Some(value) if next("b").is_none() => {
                        for factor in feed.factor.iter_mut() {
                            *factor *= value;
                        }
                    }
                    _ => feed.computed = true,
                }
                next("a")
            }
            "with_alpha" => {
                match number(node, "alpha").and_then(|v| v.first().copied()) {
                    Some(value) if next("alpha").is_none() => feed.strength = value,
                    _ => feed.computed = true,
                }
                next("color")
            }
            other => {
                // Per-instance variation, detail layers and view-dependent
                // gloss: the input underneath is what is carried.
                let through = match other {
                    crate::graph_nodes::INSTANCE_COLOR => Some("color"),
                    crate::graph_nodes::DETAIL_NORMAL => {
                        Some(crate::graph_nodes::DETAIL_NORMAL_BASE_PIN)
                    }
                    crate::graph_nodes::GRAZING_GLOSS
                    | crate::graph_nodes::MICRO_ROUGHNESS
                    | crate::graph_nodes::INSTANCE_ROUGHNESS => Some("roughness"),
                    _ => None,
                };
                feed.computed = true;
                match through {
                    Some(input) => next(input),
                    // Any other node: the first of its inputs that leads
                    // somewhere.
                    None => {
                        let mut inputs: Vec<_> = graph
                            .connections
                            .iter()
                            .filter(|c| c.target_node == node.id)
                            .collect();
                        inputs.sort_by(|a, b| a.target_pin.cmp(&b.target_pin));
                        inputs.first().and_then(|c| graph.nodes.get(&c.source_node))
                    }
                }
            }
        };
        let Some(followed) = followed else {
            break;
        };
        node = followed;
    }
    if feed.texture.is_none() && !feed.vertex_colors {
        feed.computed = true;
    }
    if feed.computed {
        lost.push(rust_i18n::t!("MaterialExport.Computed", pin = pin).into_owned());
    }
    Some(feed)
}

fn read_graph(
    graph: &psgc::GraphDescription,
    name: &str,
    project_root: &Path,
    fallback: &SourceFactors,
) -> ReadSurface {
    let graph = graph::prepare(graph);
    let mut lost = vec![rust_i18n::t!("MaterialExport.ConstantsOnly", name = name).into_owned()];
    let output = graph
        .nodes
        .values()
        .find(|n| n.node_type == "fragment_output");
    let output_id = output.map(|n| n.id.clone()).unwrap_or_default();
    let constant = |pin: &str| output.and_then(|n| number(n, pin));

    let mut images: Vec<SourceImage> = Vec::new();
    let mut roughness_channel = 0;
    let mut metallic_channel = 0;
    // The image `feed` samples, for `role`, on disk.
    let mut image_of = |feed: &Feed, role: SourceImageRole, lost: &mut Vec<String>| -> bool {
        let Some((asset, transform, uv_set)) = &feed.texture else {
            return false;
        };
        let mut path = graph::texture_path(asset, Some(project_root));
        if path.is_relative() {
            path = project_root.join(path);
        }
        if !engine_fs::virtual_fs::is_file(&path) {
            lost.push(rust_i18n::t!("MaterialExport.TextureMissing", asset = asset).into_owned());
            return false;
        }
        images.push(SourceImage {
            role,
            path,
            uv_set: *uv_set,
            transform: *transform,
            green_down: feed.green_down,
            strength: feed.strength,
        });
        true
    };

    // Base colour.
    let mut base_color = constant("base_color")
        .filter(|c| c.len() >= 3)
        .map_or([1.0; 4], |c| [c[0], c[1], c[2], 1.0]);
    let mut base_texture = None;
    let mut vertex_colors = false;
    if let Some(feed) = follow(&graph, &output_id, "base_color", &mut lost) {
        base_color = [1.0; 4];
        vertex_colors = feed.vertex_colors;
        let textured = image_of(&feed, SourceImageRole::BaseColor, &mut lost);
        if textured || vertex_colors {
            base_color = [feed.factor[0], feed.factor[1], feed.factor[2], 1.0];
        }
        if textured {
            base_texture = feed.texture.map(|t| t.0);
        }
    }

    // Roughness and metalness: each may read its own image and channel.
    let mut roughness = constant("roughness")
        .and_then(|v| v.first().copied())
        .unwrap_or(0.5);
    if let Some(feed) = follow(&graph, &output_id, "roughness", &mut lost) {
        if image_of(&feed, SourceImageRole::Roughness, &mut lost) {
            roughness = feed.factor[0];
            roughness_channel = feed.channel.unwrap_or(0);
        }
    }
    let mut metallic = constant("metallic")
        .and_then(|v| v.first().copied())
        .unwrap_or(0.0);
    if let Some(feed) = follow(&graph, &output_id, "metallic", &mut lost) {
        if image_of(&feed, SourceImageRole::Metallic, &mut lost) {
            metallic = feed.factor[0];
            metallic_channel = feed.channel.unwrap_or(0);
        }
    }

    let mut emissive = constant("emissive_color")
        .filter(|c| c.len() >= 3)
        .map_or([0.0; 3], |c| {
            let strength = c.get(3).copied().unwrap_or(1.0);
            [c[0] * strength, c[1] * strength, c[2] * strength]
        });
    if let Some(feed) = follow(&graph, &output_id, "emissive_color", &mut lost) {
        emissive = [0.0; 3];
        if image_of(&feed, SourceImageRole::Emissive, &mut lost) {
            emissive = [feed.factor[0], feed.factor[1], feed.factor[2]];
        }
    }

    if let Some(feed) = follow(&graph, &output_id, "normal", &mut lost) {
        image_of(&feed, SourceImageRole::Normal, &mut lost);
    }
    if let Some(feed) = follow(&graph, &output_id, "ambient_occlusion", &mut lost) {
        if feed.channel.unwrap_or(0) == 0 {
            image_of(&feed, SourceImageRole::Occlusion, &mut lost);
        } else {
            lost.push(rust_i18n::t!("MaterialExport.Occlusion").into_owned());
        }
    }

    // Coverage, as the renderer decides it.
    let alpha = if let Some(opacity) = graph::translucency(&graph) {
        base_color[3] = opacity;
        SourceAlpha::Blend
    } else {
        match graph::opacity_mask(&graph) {
            GraphMask::TextureAlpha { texture, .. } if base_texture.as_ref() == Some(&texture) => {
                SourceAlpha::Mask {
                    cutoff: graph::alpha_cutoff(&graph),
                }
            }
            GraphMask::None => match fallback.alpha {
                SourceAlpha::Mask { cutoff } if base_texture.is_some() => {
                    SourceAlpha::Mask { cutoff }
                }
                _ => SourceAlpha::Opaque,
            },
            _ => {
                lost.push(rust_i18n::t!("MaterialExport.CutOut").into_owned());
                SourceAlpha::Opaque
            }
        }
    };

    for (present, what) in [
        (
            graph::glass(&graph).is_some(),
            rust_i18n::t!("MaterialExport.Glass"),
        ),
        (
            graph::transmission(&graph) > 0.0,
            rust_i18n::t!("MaterialExport.Thin"),
        ),
        (
            graph::colours_light_through(&graph),
            rust_i18n::t!("MaterialExport.LeafColour"),
        ),
        (
            graph::clearcoat(&graph).is_some(),
            rust_i18n::t!("MaterialExport.ClearCoat"),
        ),
        (
            graph::sheen(&graph).is_some(),
            rust_i18n::t!("MaterialExport.Sheen"),
        ),
        (
            graph::specular_tint(&graph).is_some(),
            rust_i18n::t!("MaterialExport.SpecularTint"),
        ),
        (graph::unlit(&graph), rust_i18n::t!("MaterialExport.Unlit")),
        (
            graph.nodes.values().any(|n| n.node_type == "time"),
            rust_i18n::t!("MaterialExport.Animation"),
        ),
    ] {
        if present {
            lost.push(rust_i18n::t!("MaterialExport.NotWritten", what = what).into_owned());
        }
    }

    ReadSurface {
        surface: SourceSurface {
            slot: 0,
            name: name.to_string(),
            images,
            factors: Some(SourceFactors {
                base_color,
                metallic,
                roughness,
                emissive,
                alpha,
                double_sided: graph::double_sided_set(&graph).unwrap_or(fallback.double_sided),
                vertex_colors,
                ..*fallback
            }),
            double_sided: false,
            vertex_colors: false,
        },
        roughness_channel,
        metallic_channel,
        lost,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_surface_document_exports_its_values() {
        let document = SurfaceMaterialDocument {
            base_color: [0.1, 0.2, 0.3, 1.0],
            alpha: 0.5,
            emissive_color: [1.0, 0.0, 0.0],
            emissive_intensity: 2.0,
            ..Default::default()
        };
        let read = read_document(&document, "glass", &SourceFactors::default());
        let factors = read.surface.factors.unwrap();
        assert_eq!(factors.base_color, [0.1, 0.2, 0.3, 0.5]);
        assert_eq!(factors.alpha, SourceAlpha::Blend);
        assert_eq!(factors.emissive, [2.0, 0.0, 0.0]);
    }
}
