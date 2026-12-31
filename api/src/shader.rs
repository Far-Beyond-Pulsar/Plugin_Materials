//! The materials' WGSL: the material row, its evaluation and specular
//! anti-aliasing. (How a surface reflects light is the frame's BSDF,
//! `helio_frame_api::gbuffer::BSDF_SNIPPET`, beside the `SurfaceData` a
//! material returns.)

/// Specular anti-aliasing (`normal_map_roughness`, `geometric_roughness`,
/// `specular_aa_roughness`): roughness widened by the normals a pixel
/// covers, read from normal maps whose mips keep their spread
/// ([`helio_core::texture_mips`]).
pub const SPECULAR_AA: &str = include_str!("../shaders/specular_aa.wgsl");

/// Marker opting a shader into [`SPECULAR_AA`]. Must appear in the source.
pub const SPECULAR_AA_MARKER: &str = "//!use specular_aa";

/// [`helio_core::shader::ShaderSnippet`] for [`SPECULAR_AA`]: every material
/// shader built from a Radiant template gets it
/// ([`crate::RadiantTemplate::build_shader_source`]).
pub const SPECULAR_AA_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(SPECULAR_AA_MARKER, "../shaders/specular_aa.wgsl");

/// The material row in WGSL (`//!use material_row`): `GpuMaterial`, its
/// word layout for raw readers (`MATERIAL_WORDS`, `MATERIAL_FLAGS_WORD`,
/// `MATERIAL_CLASS_WORD`), `MATERIAL_NO_TEXTURE`, the `MATERIAL_FLAG_*`,
/// `MATERIAL_CLASS_*` and `MATERIAL_WORKFLOW_*` constants and
/// `material_stand_in()`, the grey material a missing row draws as. Every
/// kind reading the material table reads it through this.
pub const MATERIAL_ROW_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use material_row", "../shaders/material_row.wgsl");

/// A source rewrite ([`without_texture_demand`], [`explicit_gradients`]) did
/// not find text it rewrites. The rewrites match the text of the snippets
/// they lower; when the text moves a rewrite that quietly did nothing would
/// leave a shading pass recording (and losing early depth rejection), or a
/// compute stage reading a texture at a footprint of zero, so they fail instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderPatternError {
    /// The rewrite.
    pub rewrite: &'static str,
    /// What it expected and did not find.
    pub missing: Vec<String>,
}

impl std::fmt::Display for ShaderPatternError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "`{}` did not find the text it rewrites (the snippet it lowers changed, or the source \
             is not one of its inputs): {}",
            self.rewrite,
            self.missing.join("; ")
        )
    }
}

impl std::error::Error for ShaderPatternError {}

/// `src` for a shading pass, which records nothing: its `//!declare texture_demand` and
/// `//!declare texture_feedback` directives (the declarations of the demand buffer and the
/// feedback guard, [`crate::MaterialBindingConfig::lower_scene_texture_table`]) are dropped and its `//!use texture_demand` and
/// `//!use texture_feedback` lines become notes that record nothing and a guard
/// that accepts, so every read in it stays as it is. A shader with a storage
/// write has side effects, which switches off early depth rejection, so the
/// shading passes never record: the kind's feedback pass does
/// ([`TEXTURE_FEEDBACK_SNIPPET`], [`crate::feedback`]).
///
/// The source must be one the rewrite understands: the `//!use texture_demand`
/// line, with the buffer declared by its directive and not written by hand (and, with
/// a `//!use texture_feedback` line, the guard's declarations by its directive). A
/// source that is not panics, naming the text it did not find: use
/// [`try_without_texture_demand`] to handle that.
pub fn without_texture_demand(src: &str) -> String {
    try_without_texture_demand(src).unwrap_or_else(|error| panic!("{error}"))
}

/// [`without_texture_demand`], an error where the source is not one it understands.
pub fn try_without_texture_demand(src: &str) -> Result<String, ShaderPatternError> {
    const NONE: &str = "fn texture_demand_note(handle: u32, entry: SceneTextureEntry, uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) {}
fn texture_demand_note_level(handle: u32, entry: SceneTextureEntry, level: f32) {}
fn texture_demand_note_tiled_level(entry: SceneTextureEntry, uv: vec2<f32>, level: f32) {}
fn texture_demand_record_tile(word: u32) {}
var<private> texture_demand_live: bool = true;";
    const NO_GUARD: &str =
        "fn texture_feedback_visible(position: vec4<f32>) -> bool { return true; }
fn texture_feedback_texel(position: vec4<f32>) -> vec2<i32> { return vec2<i32>(position.xy); }
fn texture_feedback_begin(position: vec4<f32>) {}";
    // The directives a shading pass drops: the declarations of what only a recording
    // pass binds.
    const DECLARATIONS: [&str; 2] = ["//!declare texture_demand", "//!declare texture_feedback"];
    let kept: Vec<&str> = src
        .lines()
        .filter(|line| {
            !DECLARATIONS
                .iter()
                .any(|declaration| line.trim_start().starts_with(declaration))
        })
        .collect();
    let mut missing = Vec::new();
    // The note's functions are the marker's: without it the program's notes would
    // be the recording ones once its snippets resolve.
    if !src.contains(TEXTURE_DEMAND_SNIPPET.marker) {
        missing.push(format!("`{}`", TEXTURE_DEMAND_SNIPPET.marker));
    }
    // A declaration of a binding the pass drops that is still there (written by hand
    // instead of by its directive) would be bound by a layout that has no such entry. A program with a marker and no declaration (the
    // shadow depth program binds no demand buffer at all) is fine.
    let code: String = kept
        .iter()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join(
            "
",
        );
    for statement in code.split(';') {
        let declares = statement.contains("var<") || statement.contains("var ");
        let names_a_dropped_binding = statement
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| {
                matches!(
                    word,
                    "texture_demand" | "texture_feedback_depth" | "texture_feedback"
                )
            });
        if declares && names_a_dropped_binding {
            let summary: Vec<&str> = statement.split_whitespace().collect();
            missing.push(format!(
                "a declaration it does not know how to drop: `{}`",
                summary.join(" ")
            ));
        }
    }
    if !missing.is_empty() {
        return Err(ShaderPatternError {
            rewrite: "without_texture_demand",
            missing,
        });
    }
    Ok(kept
        .join("\n")
        .replace(TEXTURE_DEMAND_SNIPPET.marker, NONE)
        .replace(TEXTURE_FEEDBACK_SNIPPET.marker, NO_GUARD))
}

/// `src` with its `//!use texture_demand` and `//!use texture_feedback` lines
/// replaced by the snippets' text: a recording reader's program is self-contained
/// where the kind builds its module without the materials' snippet list (a
/// shading pass's counterpart is [`without_texture_demand`]).
pub fn inline_texture_demand(src: &str) -> String {
    src.replace(TEXTURE_DEMAND_SNIPPET.marker, TEXTURE_DEMAND_SNIPPET.source)
        .replace(
            TEXTURE_FEEDBACK_SNIPPET.marker,
            TEXTURE_FEEDBACK_SNIPPET.source,
        )
}

/// The texture demand note in WGSL (`//!use texture_demand`, with
/// `material_row`): what every reader of the texture table calls with the mip
/// it reads (`texture_demand_note`, `_note_level`). The reader declares the
/// table's `texture_demand` binding after its textures
/// ([`crate::MaterialBindingConfig::append_demand_layout_entry`]).
pub const TEXTURE_DEMAND_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use texture_demand", "../shaders/texture_demand.wgsl");

/// The guard of a texture feedback pass (`//!use texture_feedback`, with
/// `texture_demand`): `texture_feedback_visible(position)`, whether a fragment
/// of the low-resolution pass is the frame's visible surface, from the frame's
/// depth. The reader declares `texture_feedback_depth` and `texture_feedback`
/// after `texture_demand` ([`crate::MaterialBindingConfig::feedback_depth_binding`]).
pub const TEXTURE_FEEDBACK_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use texture_feedback",
    "../shaders/texture_feedback.wgsl"
);

/// Material evaluation in WGSL (`//!use material_surface`, with
/// `material_row`, `specular_aa` and the frame's `frame_surface`): the
/// texture metadata (`MaterialTextureSlot`/`MaterialTextureData`),
/// `MaterialInput` (the point a drawer hands a material); what it gets back
/// is the frame's `SurfaceData` (`helio_frame_api::gbuffer::SURFACE_SNIPPET`:
/// the surface a G-buffer texel and a ray's hit both hold);
/// `material_at` (a row, or the stand-in), `material_texture_data`,
/// `sample_texture` and `default_pbr_surface`. The reader declares the
/// table's bindings as `materials` and `material_textures`, and the texture
/// table by directive ([`crate::scene_table`]; see the file's header).
pub const MATERIAL_SURFACE_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use material_surface",
    "../shaders/material_surface.wgsl"
);

/// The gradients a material reads its textures with in a stage without
/// implicit derivatives (`//!use material_gradients`, with
/// `material_surface`): `material_duv_dx` / `_dy`, `material_dn_dx` / `_dy`
/// and `material_slot_gradient`. A compute program that evaluates materials
/// opts in, sets them for each point and is lowered with
/// [`explicit_gradients`].
pub const MATERIAL_GRADIENTS_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use material_gradients",
    "../shaders/material_gradients.wgsl"
);

/// Every material snippet, in the order they are prepended: what a
/// drawer's material program resolves (`RadiantTemplate::compose` adds
/// them itself). The frame's surface (`//!use frame_surface`) is the
/// struct a material returns; a program opts into it with the others.
pub const MATERIAL_SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    MATERIAL_ROW_SNIPPET,
    TEXTURE_DEMAND_SNIPPET,
    crate::scene_table::SCENE_TEXTURE_TABLE_SNIPPET,
    TEXTURE_FEEDBACK_SNIPPET,
    SPECULAR_AA_SNIPPET,
    MATERIAL_SURFACE_SNIPPET,
    MATERIAL_GRADIENTS_SNIPPET,
];

/// A composed material program (`RadiantTemplate::compose`, which has already
/// lowered the scene texture table for its device) lowered for a stage without
/// implicit derivatives: every texture read of the evaluator (`sample_texture`) at
/// the gradients the stage set (`//!use material_gradients`, through each slot's UV
/// transform), a material graph's own reads at `material_duv_dx` / `_dy`, specular
/// anti-aliasing's normal derivatives as `material_dn_dx` / `_dy`, and any other
/// derivative a graph takes (a screen-space DDX node) as zero: a compute stage has
/// no neighbouring invocations of the same surface. `bindless` is the program's
/// material binding ([`crate::MaterialBindingConfig::uses_binding_arrays`]).
///
/// The one lowering every compute evaluator of materials uses (virtual
/// geometry's visibility-buffer shade: a pixel's analytic derivatives; the
/// meshes' hit surfaces: a ray cone's footprint), so a material reads its
/// textures alike on the raster, in a visibility buffer and at a hit.
///
/// The lowering matches the text of the material snippets
/// ([`MATERIAL_SURFACE_SNIPPET`], [`SPECULAR_AA_SNIPPET`], the scene texture
/// table's own, [`crate::SCENE_TEXTURE_TABLE_SNIPPET`]): a source that holds a function
/// it lowers and not the text it expects of it panics, naming the text
/// ([`try_explicit_gradients`] returns the error). A rewrite that found nothing would
/// leave the note at a footprint of zero, which the demand ignores, and lose the demand
/// quietly.
pub fn explicit_gradients(src: &str, bindless: bool) -> String {
    try_explicit_gradients(src, bindless).unwrap_or_else(|error| panic!("{error}"))
}

/// [`explicit_gradients`], an error where the source holds a function it lowers
/// without the text it expects of it.
pub fn try_explicit_gradients(src: &str, bindless: bool) -> Result<String, ShaderPatternError> {
    let mut missing: Vec<String> = Vec::new();
    // `from` -> `to`, which must be found when `required`.
    fn rewrite(out: &mut String, from: &str, to: &str, required: bool, missing: &mut Vec<String>) {
        if out.contains(from) {
            *out = out.replace(from, to);
        } else if required {
            missing.push(format!("`{from}`"));
        }
    }
    let has_surface = src.contains("fn sample_texture(");
    let has_table = src.contains("fn scene_texture_sample(");
    let has_read = src.contains("fn scene_texture_slot_read(");
    let mut out = src.to_owned();
    // The evaluator reads each slot at the stage's footprint through the slot's UV
    // transform, and notes that footprint (the explicit read notes what it is given).
    rewrite(
        &mut out,
        "let texel = scene_texture_sample(slot.texture_index, uv);",
        "let texel = scene_texture_sample_grad(slot.texture_index, uv, material_slot_gradient(slot, material_duv_dx), material_slot_gradient(slot, material_duv_dy));",
        has_surface,
        &mut missing,
    );
    // Any other implicit read of the table (a material graph's, through `material_graph_sample`)
    // notes and reads at UV0's gradients: the table's implicit functions take their derivatives
    // first (`let dx = dpdx(uv);`: the note, the tiled read and the expanded read all use them),
    // before the generic derivative rewrites below, which would zero them.
    let takes_derivatives = has_table || has_read || src.contains("fn scene_texture_read(");
    rewrite(
        &mut out,
        "let dx = dpdx(uv) * scene_texture_footprint;",
        "let dx = material_duv_dx;",
        takes_derivatives,
        &mut missing,
    );
    rewrite(
        &mut out,
        "let dy = dpdy(uv) * scene_texture_footprint;",
        "let dy = material_duv_dy;",
        takes_derivatives,
        &mut missing,
    );
    // Specular anti-aliasing's normal derivatives.
    let has_specular = src.contains("let du = dpdx(");
    rewrite(
        &mut out,
        "dpdx(n)",
        "material_dn_dx",
        has_specular,
        &mut missing,
    );
    rewrite(
        &mut out,
        "dpdy(n)",
        "material_dn_dy",
        has_specular,
        &mut missing,
    );
    // UV0's own gradients: what a graph chains its UV transforms'
    // gradients from ([`uv_transform_gradients`]).
    rewrite(
        &mut out,
        "dpdx(input.tex_coords)",
        "material_duv_dx",
        false,
        &mut missing,
    );
    rewrite(
        &mut out,
        "dpdy(input.tex_coords)",
        "material_duv_dy",
        false,
        &mut missing,
    );
    // The expanded table's implicit read takes its derivatives before its switch
    // (`MaterialBindingConfig::lower_scene_texture_table`), the same text as above; a bindless one is
    // a `textureSample`, which the generic rewrite below makes a gradient read.
    let _ = bindless;
    if !missing.is_empty() {
        return Err(ShaderPatternError {
            rewrite: "explicit_gradients",
            missing,
        });
    }
    // What is left reads with implicit derivatives: a graph's own samples.
    out = rewrite_calls(&out, "textureSample(", |args| {
        (args.len() == 3).then(|| {
            format!(
                "textureSampleGrad({}, {}, {}, material_duv_dx, material_duv_dy)",
                args[0], args[1], args[2]
            )
        })
    });
    for derivative in [
        "dpdx(",
        "dpdy(",
        "fwidth(",
        "dpdxCoarse(",
        "dpdyCoarse(",
        "dpdxFine(",
        "dpdyFine(",
        "fwidthCoarse(",
        "fwidthFine(",
    ] {
        out = rewrite_calls(&out, derivative, |args| {
            (args.len() == 1).then(|| format!("(({0}) - ({0}))", args[0]))
        });
    }
    Ok(out)
}

/// `source` (a function body of `let` bindings, one per line, as a material
/// graph compiles to) with each texture read at a UV that a chain of
/// `material_uv_transform` bindings derives from `uv` read at that chain's
/// gradients: `uv`'s gradients `duv` (two expressions) through each
/// transform's linear part (`material_uv_transform_linear`; the offset drops
/// out). The transform is affine, so this is its exact chain rule: in a
/// fragment stage the same as the implicit derivatives, and in a stage
/// without them ([`explicit_gradients`], with `duv` UV0's
/// `dpdx(input.tex_coords)` / `dpdy`) a texture scaled 15 times still reads
/// the mip its footprint covers, rather than one 15 times too sharp.
///
/// A sample at any other UV expression is left as it is.
pub fn uv_transform_gradients(source: &str, uv: &str, duv: [&str; 2]) -> String {
    const TRANSFORM: &str = "material_uv_transform(";
    // Bindings of the UV itself (a `frag_uv` node).
    let mut aliases = std::collections::HashSet::from([uv.to_owned()]);
    // Bindings a transform chain derives from the UV -> their gradients.
    let mut transformed: std::collections::HashMap<String, [String; 2]> = Default::default();
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        out.push_str(line);
        out.push('\n');
        let trimmed = line.trim_start();
        let Some((name, expression)) = trimmed
            .strip_prefix("let ")
            .and_then(|rest| rest.split_once(" = "))
            .and_then(|(name, value)| Some((name.trim(), value.trim().strip_suffix(';')?)))
        else {
            continue;
        };
        if aliases.contains(strip_outer_parentheses(expression)) {
            aliases.insert(name.to_owned());
            continue;
        }
        let Some(args) = expression
            .starts_with(TRANSFORM)
            .then(|| call_arguments(expression, TRANSFORM.len() - 1))
            .flatten()
            .filter(|(end, _)| *end == expression.len())
            .map(|(_, args)| args)
        else {
            continue;
        };
        let [offset_scale, rotation, input] = split_wgsl_arguments(args)[..] else {
            continue;
        };
        let input = strip_outer_parentheses(input);
        let input_gradients = if aliases.contains(input) {
            duv.map(str::to_owned)
        } else if let Some(gradients) = transformed.get(input) {
            gradients.clone()
        } else {
            // A UV this chain cannot differentiate: left to the stage.
            continue;
        };
        let indent = &line[..line.len() - trimmed.len()];
        let names = ["dx", "dy"].map(|axis| format!("{name}_d{axis}"));
        for (gradient, d) in names.iter().zip(&input_gradients) {
            out.push_str(&format!(
                "{indent}let {gradient} = material_uv_transform_linear({offset_scale}, {rotation}, {d});\n"
            ));
        }
        transformed.insert(name.to_owned(), names);
    }
    if transformed.is_empty() {
        return source.to_owned();
    }
    rewrite_calls(&out, "textureSample(", |args| {
        let [texture, sampler, at] = args else {
            return None;
        };
        let at = strip_outer_parentheses(at);
        let [dx, dy] = transformed.get(at)?;
        Some(format!(
            "textureSampleGrad({texture}, {sampler}, {at}, {dx}, {dy})"
        ))
    })
}

/// `source` with every call `name(args)` (`name` ends in `(`, and is not
/// the tail of a longer identifier) replaced by what `rewrite` makes of its
/// arguments (kept as it is where `rewrite` returns `None`).
fn rewrite_calls(source: &str, name: &str, rewrite: impl Fn(&[&str]) -> Option<String>) -> String {
    let mut out = String::with_capacity(source.len());
    let mut cursor = 0;
    while let Some(offset) = source[cursor..].find(name) {
        let start = cursor + offset;
        let joined = source[..start]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let Some((end, args)) = (!joined)
            .then(|| call_arguments(source, start + name.len() - 1))
            .flatten()
        else {
            out.push_str(&source[cursor..start + name.len()]);
            cursor = start + name.len();
            continue;
        };
        let parts = split_wgsl_arguments(args);
        out.push_str(&source[cursor..start]);
        match rewrite(&parts) {
            Some(call) => out.push_str(&call),
            None => out.push_str(&source[start..end]),
        }
        cursor = end;
    }
    out.push_str(&source[cursor..]);
    out
}

/// The group and binding a reader's WGSL declares its `texture_demand` buffer at
/// (`@group(g) @binding(b) var<storage, read_write> texture_demand`), for the
/// test every drawer has that its declaration is where its layout puts the
/// buffer ([`crate::MaterialBindingConfig::demand_binding`]).
pub fn declared_demand_binding(wgsl: &str) -> Option<(u32, u32)> {
    let line = wgsl
        .lines()
        .find(|line| line.contains("var<storage, read_write> texture_demand:"))?;
    let number = |attribute: &str| -> Option<u32> {
        let open = line.find(attribute)? + attribute.len();
        line[open..][..line[open..].find(')')?].trim().parse().ok()
    };
    Some((number("@group(")?, number("@binding(")?))
}

/// A material graph's texture reads, routed through the materials' helpers
/// (`material_graph_sample`, `_level` and `_grad` in `material_surface.wgsl`):
/// each `textureSample*(scene_textures[i], scene_sampler, ..)` of the graph's
/// WGSL becomes `material_graph_sample*(i, ..)`, which notes the texture's
/// demand as `sample_texture` does and reads it all the same. The graph's
/// own format is untouched: this runs on the WGSL the compiler emits.
pub fn route_graph_texture_samples(source: &str) -> String {
    fn route(args: &[&str], helper: &str, arguments: usize) -> Option<String> {
        if args.len() != arguments {
            return None;
        }
        let texture = strip_outer_parentheses(args[0]);
        let index = texture.strip_prefix("scene_textures[")?.strip_suffix(']')?;
        let mut call = format!("{helper}({index}");
        for arg in &args[2..] {
            call.push_str(", ");
            call.push_str(arg);
        }
        call.push(')');
        Some(call)
    }
    let source = rewrite_calls(source, "textureSample(", |args| {
        route(args, "material_graph_sample", 3)
    });
    let source = rewrite_calls(&source, "textureSampleLevel(", |args| {
        route(args, "material_graph_sample_level", 4)
    });
    let source = rewrite_calls(&source, "textureSampleGrad(", |args| {
        route(args, "material_graph_sample_grad", 5)
    });
    // A parallax node's height maps (the first argument of `material_parallax_uv`, the
    // first two of `material_parallax_blend_uv`) are named by their table indices like a
    // sample's texture; the helpers read them through the table.
    fn route_height_maps(
        args: &[&str],
        name: &str,
        arguments: usize,
        maps: usize,
    ) -> Option<String> {
        if args.len() != arguments {
            return None;
        }
        let mut parts = Vec::with_capacity(arguments);
        for (position, arg) in args.iter().enumerate() {
            parts.push(if position < maps {
                let texture = strip_outer_parentheses(arg);
                texture
                    .strip_prefix("scene_textures[")?
                    .strip_suffix(']')?
                    .to_string()
            } else {
                (*arg).to_string()
            });
        }
        Some(format!("{name}{})", parts.join(", ")))
    }
    let source = rewrite_calls(&source, crate::parallax::CALL, |args| {
        route_height_maps(args, crate::parallax::CALL, 5, 1)
    });
    rewrite_calls(&source, crate::parallax::BLEND_CALL, |args| {
        route_height_maps(args, crate::parallax::BLEND_CALL, 7, 2)
    })
}

fn call_arguments(source: &str, open: usize) -> Option<(usize, &str)> {
    let bytes = source.as_bytes();
    let mut depth = 0usize;
    for (offset, byte) in bytes.iter().enumerate().skip(open) {
        match *byte {
            b'(' => depth += 1,
            b')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some((offset + 1, &source[open + 1..offset]));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_wgsl_arguments(args: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    for (index, byte) in args.bytes().enumerate() {
        match byte {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(args[start..index].trim());
                start = index + 1;
            }
            _ => {}
        }
    }
    parts.push(args[start..].trim());
    parts
}

fn strip_outer_parentheses(mut expression: &str) -> &str {
    expression = expression.trim();
    while expression.starts_with('(') && expression.ends_with(')') {
        let mut depth = 0usize;
        let closes_at_end = expression.bytes().enumerate().all(|(index, byte)| {
            match byte {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && index + 1 < expression.len() {
                        return false;
                    }
                }
                _ => {}
            }
            true
        });
        if !closes_at_end {
            break;
        }
        expression = expression[1..expression.len() - 1].trim();
    }
    expression
}

#[cfg(test)]
mod tests {
    use super::route_graph_texture_samples;
    use crate::{MaterialBindingConfig, MaterialBindingMode};

    fn expanded(max_textures: usize) -> MaterialBindingConfig {
        MaterialBindingConfig {
            mode: MaterialBindingMode::Expanded,
            max_textures,
        }
    }

    fn native(max_textures: usize) -> MaterialBindingConfig {
        MaterialBindingConfig {
            mode: MaterialBindingMode::BindingArray,
            max_textures,
        }
    }

    /// The materials' own snippets, as a composed program holds them.
    fn snippets() -> String {
        format!(
            "//!declare scene_texture_table(1, 2)\n{}\n{}\n{}\n",
            crate::TEXTURE_DEMAND_SNIPPET.source,
            crate::SCENE_TEXTURE_TABLE_SNIPPET.source,
            crate::MATERIAL_SURFACE_SNIPPET.source
        )
    }

    /// A graph's reads go through the table's one read API, in every form, and
    /// the expanded table reads them by a switch.
    #[test]
    fn graph_reads_are_routed_through_the_demand_helpers() {
        let source = r#"
fn graph(material: GpuMaterial, uv: vec2<f32>) -> vec4<f32> {
    let a = textureSample((scene_textures[material.tex_base_color]), scene_sampler, uv);
    let b = textureSampleLevel(scene_textures[material.tex_normal], scene_sampler, uv, 2.0);
    let c = textureSampleGrad(scene_textures[material.tex_roughness], scene_sampler, uv, vec2<f32>(1.0), vec2<f32>(1.0));
    let d = textureSample(other, scene_sampler, uv);
    return a + b + c + d;
}
"#;
        let routed = route_graph_texture_samples(source);
        assert!(
            routed.contains("material_graph_sample(material.tex_base_color, uv)"),
            "{routed}"
        );
        assert!(routed.contains("material_graph_sample_level(material.tex_normal, uv, 2.0)"));
        assert!(routed.contains(
            "material_graph_sample_grad(material.tex_roughness, uv, vec2<f32>(1.0), vec2<f32>(1.0))"
        ));
        // A read of something that is not the table is left alone.
        assert!(routed.contains("textureSample(other, scene_sampler, uv)"));
        assert!(!routed.contains("scene_textures[material."));

        // The helpers call the table's read API, whose own text is the only one that
        // names the table, and which the expanded table lowers: no table index is left.
        let fixed = expanded(2).lower_scene_texture_table(&format!("{routed}{}", snippets()));
        assert!(!fixed.contains("scene_textures["), "{fixed}");
        assert!(fixed.contains(
            "case 1u: { return textureSampleLevel(scene_texture_1, scene_sampler, uv, level); }"
        ));
        assert!(fixed.contains(
            "case 0u: { return textureSampleGrad(scene_texture_0, scene_sampler, uv, dx, dy); }"
        ));
    }

    /// A parallax node's height map is routed by its table index like a sample's.
    #[test]
    fn a_parallax_height_map_is_routed_by_its_index() {
        let source = "let p = material_parallax_uv((scene_textures[material_graph_texture(material_graph_list, 2u)]), (uv), (normal), (normalize(camera_pos - world_pos)), (0.02));";
        let routed = route_graph_texture_samples(source);
        assert_eq!(
            routed,
            "let p = material_parallax_uv(material_graph_texture(material_graph_list, 2u), (uv), (normal), (normalize(camera_pos - world_pos)), (0.02));"
        );
        let source = "let p = material_parallax_blend_uv((scene_textures[1u]), (scene_textures[3u]), (w), (uv), (normal), (v), (0.02));";
        assert_eq!(
            route_graph_texture_samples(source),
            "let p = material_parallax_blend_uv(1u, 3u, (w), (uv), (normal), (v), (0.02));"
        );
    }

    /// A compute stage's lowering: the evaluator reads at the stage's
    /// gradients through each slot's transform, a graph's own samples at
    /// the UV gradients, specular anti-aliasing's normal derivatives are the
    /// stage's, and any other derivative is zero; no implicit derivative is
    /// left, in either binding mode.
    #[test]
    fn explicit_gradients_leave_no_implicit_derivative() {
        use super::explicit_gradients;
        let source = format!(
            r#"{}
fn aa(n: vec3<f32>) -> f32 {{ return length(dpdx(n)) + length(dpdy(n)); }}
fn graph(material: GpuMaterial, uv: vec2<f32>) -> f32 {{
    let a = textureSample(other, scene_sampler, uv * 2.0);
    return a.x + fwidth(uv.x) + dpdxFine(uv.y) + material_graph_sample(material.tex_base_color, uv).x;
}}
"#,
            snippets()
        );
        for (binding, bindless) in [(native(4), true), (expanded(2), false)] {
            let lowered = explicit_gradients(&binding.lower_scene_texture_table(&source), bindless);
            assert!(lowered.contains("let texel = scene_texture_sample_grad(slot.texture_index, uv, material_slot_gradient(slot, material_duv_dx), material_slot_gradient(slot, material_duv_dy));"));
            assert!(lowered.contains("length(material_dn_dx) + length(material_dn_dy)"));
            assert!(lowered.contains("textureSampleGrad(other, scene_sampler, uv * 2.0, material_duv_dx, material_duv_dy)"));
            // The table's implicit functions take their derivatives first; the note and a tiled read use them.
            assert!(
                lowered.contains("let dx = material_duv_dx;")
                    && lowered.contains("texture_demand_note(handle, entry, uv, dx, dy);")
            );
            assert!(lowered.contains("((uv.x) - (uv.x))"));
            assert!(lowered.contains("((uv.y) - (uv.y))"));
            for implicit in ["textureSample(", "dpdx", "dpdy", "fwidth"] {
                assert!(
                    !lowered.contains(implicit),
                    "{implicit} left ({}):\n{lowered}",
                    bindless
                );
            }
        }
        let expanded = explicit_gradients(&expanded(2).lower_scene_texture_table(&source), false);
        assert!(expanded.contains("textureSampleGrad(scene_texture_1, scene_sampler, uv, dx, dy)"));
        assert!(expanded.contains("let dx = material_duv_dx;"));
    }

    /// The demand word's encoding is the shader's and the host's at once:
    /// the constants repeated in WGSL agree with the Rust ones.
    #[test]
    fn texture_demand_constants_agree_with_the_shader() {
        let wgsl = crate::TEXTURE_DEMAND_SNIPPET.source;
        assert!(
            wgsl.contains(&format!(
                "const TEXTURE_DEMAND_BIAS: i32 = {};",
                crate::TEXTURE_DEMAND_BIAS
            )),
            "TEXTURE_DEMAND_BIAS"
        );
        assert!(
            wgsl.contains(&format!(
                "const TEXTURE_DEMAND_UNSEEN: u32 = 0x{:X}u;",
                crate::TEXTURE_DEMAND_UNSEEN
            )),
            "TEXTURE_DEMAND_UNSEEN"
        );
        assert!(
            wgsl.contains(&format!(
                "const TEXTURE_DEMAND_VACANT_NAMED: u32 = 0x{:X}u;",
                crate::TEXTURE_DEMAND_VACANT_NAMED
            )),
            "TEXTURE_DEMAND_VACANT_NAMED"
        );
    }

    /// A stage without implicit derivatives notes the demand at the
    /// gradients it set (through the slot's transform), not at zero.
    #[test]
    fn explicit_gradients_note_demand_at_the_stage_gradients() {
        use super::explicit_gradients;
        let lowered = explicit_gradients(
            &format!(
                "{}\n{}",
                crate::SCENE_TEXTURE_TABLE_SNIPPET.source,
                crate::MATERIAL_SURFACE_SNIPPET.source
            ),
            true,
        );
        assert!(lowered.contains("let texel = scene_texture_sample_grad(slot.texture_index, uv, material_slot_gradient(slot, material_duv_dx), material_slot_gradient(slot, material_duv_dy));"));
        assert!(!lowered.contains("dpdx(uv)"));
    }

    /// A sample at a UV two texture transforms derive from the mesh UV reads
    /// at the chained gradients; a sample at the mesh UV, or at a UV the
    /// chain cannot differentiate, is left to the stage.
    #[test]
    fn transformed_samples_read_at_chained_gradients() {
        let source = "\
    let a = uv;
    let t = material_uv_transform(vec4<f32>((vec2<f32>(0.0, 0.0)), (vec2<f32>(2.0, 2.0))), vec4<f32>(sin((0.0)), cos((0.0)), 0.0, 0.0), (a));
    let s = material_uv_transform(vec4<f32>((vec2<f32>(0.5, 0.0)), (vec2<f32>(1.0, 1.0))), vec4<f32>(sin((0.3)), cos((0.3)), 0.0, 0.0), (t));
    let w = material_uv_transform(vec4<f32>((vec2<f32>(0.5, 0.0)), (vec2<f32>(1.0, 1.0))), vec4<f32>(sin((0.3)), cos((0.3)), 0.0, 0.0), (a * 2.0));
    let x = textureSample(scene_textures[material.tex_base_color], scene_sampler, (s));
    let y = textureSample(scene_textures[material.tex_normal], scene_sampler, (a));
    let z = textureSample(scene_textures[material.tex_roughness], scene_sampler, (w));
";
        let out = super::uv_transform_gradients(source, "uv", ["DX", "DY"]);
        assert!(out.contains("let t_ddx = material_uv_transform_linear(vec4<f32>((vec2<f32>(0.0, 0.0)), (vec2<f32>(2.0, 2.0))), vec4<f32>(sin((0.0)), cos((0.0)), 0.0, 0.0), DX);"), "{out}");
        assert!(out.contains("let s_ddy = material_uv_transform_linear(vec4<f32>((vec2<f32>(0.5, 0.0)), (vec2<f32>(1.0, 1.0))), vec4<f32>(sin((0.3)), cos((0.3)), 0.0, 0.0), t_ddy);"), "{out}");
        assert!(out.contains(
            "textureSampleGrad(scene_textures[material.tex_base_color], scene_sampler, s, s_ddx, s_ddy)"
        ), "{out}");
        assert!(
            out.contains("textureSample(scene_textures[material.tex_normal], scene_sampler, (a))"),
            "{out}"
        );
        assert!(!out.contains("w_ddx"), "{out}");
        assert!(
            out.contains(
                "textureSample(scene_textures[material.tex_roughness], scene_sampler, (w))"
            ),
            "{out}"
        );

        // Without a transform the source is untouched.
        let plain = "    let y = textureSample(t, s, (uv));\n";
        assert_eq!(
            super::uv_transform_gradients(plain, "uv", ["DX", "DY"]),
            plain
        );

        // `explicit_gradients` reads UV0's own gradients as the stage's.
        let lowered = super::explicit_gradients("let g = dpdx(input.tex_coords);", true);
        assert_eq!(lowered, "let g = material_duv_dx;");
    }
}

/// How strongly geometric specular anti-aliasing widens roughness
/// ([`SPECULAR_AA`]'s overrides): a renderer config's feature setting, which
/// a pass shading materials gives its pipelines ([`Self::constants`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecularAa {
    /// The share of a normal's turn across a pixel that widens roughness
    /// (0: no geometric anti-aliasing).
    pub variance: f32,
    /// The most it adds to the GGX alpha squared.
    pub clamp: f32,
}

impl Default for SpecularAa {
    fn default() -> Self {
        Self {
            variance: 0.15,
            clamp: 0.2,
        }
    }
}

impl SpecularAa {
    /// The overrides' values, for a fragment stage built from a program that
    /// includes [`SPECULAR_AA`].
    pub fn constants(&self) -> [(&'static str, f64); 2] {
        [
            ("SPECULAR_AA_VARIANCE", f64::from(self.variance)),
            ("SPECULAR_AA_CLAMP", f64::from(self.clamp)),
        ]
    }
}

#[cfg(test)]
mod loud_rewrites {
    use super::*;

    const DEMAND_DECL: &str = "//!declare texture_demand(1, 2)";
    const GUARD_DECL: &str = "//!declare texture_feedback(1, 2)";
    /// A declaration written by hand: what the directive replaced.
    const HAND_DECL: &str =
        "@group(1) @binding(4) var<storage, read_write> texture_demand: array<atomic<u32>>;";

    fn program(demand: bool, demand_decl: bool, guard: bool, guard_decls: bool) -> String {
        let mut lines = vec!["fn main() {}"];
        if demand {
            lines.push("//!use texture_demand");
        }
        if guard {
            lines.push("//!use texture_feedback");
        }
        if demand_decl {
            lines.push(DEMAND_DECL);
        }
        if guard_decls {
            lines.push(GUARD_DECL);
        }
        lines.join("\n")
    }

    #[test]
    fn a_program_the_rewrite_understands_loses_its_declarations_and_notes_nothing() {
        for (guard, decls) in [(false, false), (true, true)] {
            let out = without_texture_demand(&program(true, true, guard, decls));
            assert!(!out.contains("//!declare"), "{out}");
            assert!(out.contains("fn texture_demand_note(") && out.contains("{}"));
            assert_eq!(out.contains("fn texture_feedback_begin("), guard);
        }
    }

    #[test]
    fn a_program_whose_text_moved_is_an_error_not_a_program_that_records() {
        // A declaration written by hand instead of by its directive (the rewrite cannot
        // drop what it does not recognise: split over lines, or with other spacing), and
        // a program without the marker.
        let moved_demand = "//!use texture_demand
@group(1) @binding(4) var<storage, read_write>
    texture_demand: array<atomic<u32>>;";
        let moved_depth = "//!use texture_demand
//!use texture_feedback
@group(1) @binding(5) var texture_feedback_depth : texture_depth_2d;";
        for (source, what) in [
            (
                moved_demand.to_owned(),
                "a declaration split over two lines",
            ),
            (moved_depth.to_owned(), "a declaration with another spacing"),
            (
                format!("//!use texture_demand\n{HAND_DECL}"),
                "a hand-written declaration",
            ),
            (HAND_DECL.to_owned(), "a declaration and no marker"),
            (program(false, false, false, false), "nothing"),
        ] {
            let error = try_without_texture_demand(&source).expect_err(what);
            assert_eq!(error.rewrite, "without_texture_demand", "{what}");
            assert!(!error.missing.is_empty(), "{what}");
            assert!(
                error.to_string().contains("did not find"),
                "{what}: {error}"
            );
        }
        // A marker without a declaration is a program that binds no demand (the shadow
        // depth program): nothing to drop, and it is not an error.
        assert!(try_without_texture_demand(&program(true, false, false, false)).is_ok());
    }

    #[test]
    #[should_panic(expected = "without_texture_demand")]
    fn the_panicking_form_names_the_rewrite() {
        without_texture_demand("fn main() {}");
    }

    /// Every snippet the shipped programs are composed from lowers: the real
    /// text of the materials' own snippets is what the rewrites match.
    #[test]
    fn the_materials_own_snippets_lower_in_both_binding_modes() {
        let source = format!(
            "{}\n{}\n{}\n{}",
            TEXTURE_DEMAND_SNIPPET.source,
            crate::SCENE_TEXTURE_TABLE_SNIPPET.source,
            SPECULAR_AA_SNIPPET.source,
            MATERIAL_SURFACE_SNIPPET.source
        );
        let native = crate::MaterialBindingConfig {
            mode: crate::MaterialBindingMode::BindingArray,
            max_textures: 4,
        };
        let expanded = crate::MaterialBindingConfig {
            mode: crate::MaterialBindingMode::Expanded,
            max_textures: 4,
        };
        assert!(try_explicit_gradients(&native.lower_scene_texture_table(&source), true).is_ok());
        assert!(
            try_explicit_gradients(&expanded.lower_scene_texture_table(&source), false).is_ok()
        );
    }

    #[test]
    fn text_that_moved_out_of_a_lowered_function_is_an_error() {
        let source = format!(
            "{}\n{}",
            crate::SCENE_TEXTURE_TABLE_SNIPPET.source,
            MATERIAL_SURFACE_SNIPPET.source
        );
        let moved = source.replace(
            "let dx = dpdx(uv) * scene_texture_footprint;",
            "let dx = dpdx(uv * 1.0);",
        );
        let error =
            try_explicit_gradients(&moved, true).expect_err("a derivative that did not lower");
        assert!(
            error
                .missing
                .iter()
                .any(|text| text.contains("let dx = dpdx(uv)")),
            "{error}"
        );
        // A source with none of the functions is not an input the checks apply to.
        assert!(try_explicit_gradients("let g = dpdx(input.tex_coords);", true).is_ok());
        // The evaluator's read moved.
        let moved = source.replace(
            "let texel = scene_texture_sample(slot.texture_index, uv);",
            "let texel = scene_texture_sample(slot.texture_index, uv + vec2(0.0));",
        );
        assert!(try_explicit_gradients(&moved, true).is_err());
    }
}
