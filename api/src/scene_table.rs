//! The scene texture table in WGSL: the one read API every reader of the table
//! calls ([`SCENE_TEXTURE_TABLE_SNIPPET`], `scene_texture_table.wgsl`), and the
//! one generator that declares the table for a device and lowers it where the
//! device has no binding arrays ([`MaterialBindingConfig::lower_scene_texture_table`]).
//!
//! Before this, twelve shader files each wrote the read (`scene_textures[slot]`
//! under a sampler), each kind spelled the declarations by hand, and the
//! baseline-WebGPU lowering was three string patterns, one per spelling. Now a
//! kind writes `//!use scene_texture_table`, `//!use texture_demand` and a
//! directive per declaration, calls `scene_texture_sample*`, and nothing else
//! names the table: what a texture handle becomes is decided in this file's
//! snippet, so a change to it (the indirection of phase C of
//! `.agents/TEXTURE_STREAMING_NEXT_PLAN.md`: virtual ids, samplers per group,
//! normals from two channels, tiled pages) is one WGSL file and one generator.
//!
//! # Directives
//!
//! A reader declares the table's bindings with a comment line the generator
//! replaces, `first` being the table's first binding (its sampler):
//!
//! | directive | declares |
//! |---|---|
//! | `//!declare scene_texture_table(group, first)` | `scene_sampler`, `scene_textures` (a binding array, or one `scene_texture_<i>` per physical slot), `SCENE_TEXTURE_CAPACITY`, `scene_texture_entries` (at [`MaterialBindingConfig::entries_binding`]), `material_graph_textures` with `material_graph_texture` (at [`MaterialBindingConfig::graph_textures_binding`]) and SceneDB's handle and entry constants |
//! | `//!declare texture_demand(group, first)` | the demand buffer at [`MaterialBindingConfig::demand_binding`] |
//! | `//!declare texture_feedback(group, first)` | the feedback guard's parameters (`TextureFeedbackParams`) and depth at [`MaterialBindingConfig::feedback_params_binding`] and `feedback_depth_binding` |
//! | `//!declare texture_demand_at(group, binding)` | the demand buffer at a binding of the reader's own (a reader whose demand group is not the table's: the voxel terrain) |
//! | `//!declare texture_feedback_params(group, binding)` | `TextureFeedbackParams` alone, at a binding of the reader's own (a compute reader that follows the table's sweep and has no guard) |
//!
//! The two recording directives are what a shading pass drops
//! ([`crate::without_texture_demand`]).

use crate::material::{MaterialBindingConfig, MaterialBindingMode};
use crate::sampling::{AnisotropyMethod, SceneSampling};
use crate::shader::ShaderPatternError;

/// The table's one read API in WGSL (`//!use scene_texture_table`, with
/// `//!use texture_demand`): `scene_texture_sample`, `_sample_level`,
/// `_sample_grad` (read and note the mip read), `scene_texture_read*` (the same
/// reads noting nothing), `scene_texture_extent` and `scene_texture_valid`.
pub const SCENE_TEXTURE_TABLE_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use scene_texture_table",
    "../shaders/scene_texture_table.wgsl"
);

/// The tiled textures' read (`scene_texture_tiled.wgsl`): what the table's hooks become in a program
/// built with the tiled path ([`MaterialBindingConfig::try_lower_scene_texture_table_with`]).
const SCENE_TEXTURE_TILED: &str = include_str!("../shaders/scene_texture_tiled.wgsl");

/// The hooks the tiled path replaces in `scene_texture_table.wgsl`.
const TILED_HOOKS_BEGIN: &str = "// <scene_tiled_hooks>";
const TILED_HOOKS_END: &str = "// </scene_tiled_hooks>";

/// The block of `scene_texture_table.wgsl` anisotropic demand replaces.
const DEMAND_RHO_BEGIN: &str = "// <scene_demand_rho>";
const DEMAND_RHO_END: &str = "// </scene_demand_rho>";

/// `TextureFeedbackParams` in WGSL (the one copy; [`crate::feedback::TextureFeedbackParams`]
/// is its Rust side): emitted with every declaration of the parameters.
const TEXTURE_FEEDBACK_PARAMS: &str = include_str!("../shaders/texture_feedback_params.wgsl");

/// The prefix of a declaration directive.
pub(crate) const DECLARE: &str = "//!declare ";

/// The four statements of the snippet that name `scene_textures`, with what each
/// becomes where the table is one binding per texture: the only text the
/// lowering rewrites. `{case}` is the texture's own binding name.
const PRIMITIVES: [Primitive; 6] = [
    Primitive {
        function: "fn scene_texture_slot_extent(",
        statement: "return textureDimensions(scene_textures[slot]);",
        prelude: "",
        case: "return textureDimensions({texture});",
        fallback: "return vec2<u32>(0u);",
    },
    Primitive {
        function: "fn scene_texture_slot_read(",
        statement: "return textureSample(scene_textures[slot], scene_sampler, uv);",
        // No implicit derivative inside a switch: take them first.
        prelude: "let dx = dpdx(uv);\n    let dy = dpdy(uv);\n    ",
        case: "return textureSampleGrad({texture}, scene_sampler, uv, dx, dy);",
        fallback: "return vec4<f32>(1.0);",
    },
    Primitive {
        function: "fn scene_texture_slot_read_level(",
        statement: "return textureSampleLevel(scene_textures[slot], scene_sampler, uv, level);",
        prelude: "",
        case: "return textureSampleLevel({texture}, scene_sampler, uv, level);",
        fallback: "return vec4<f32>(1.0);",
    },
    Primitive {
        function: "fn scene_texture_slot_read_grad(",
        statement: "return textureSampleGrad(scene_textures[slot], scene_sampler, uv, dx, dy);",
        prelude: "",
        case: "return textureSampleGrad({texture}, scene_sampler, uv, dx, dy);",
        fallback: "return vec4<f32>(1.0);",
    },
    Primitive {
        function: "fn scene_texture_slot_load(",
        statement: "return textureLoad(scene_textures[slot], coord, 0);",
        prelude: "",
        case: "return textureLoad({texture}, coord, 0);",
        fallback: "return vec4<f32>(0.0);",
    },
    // The `classes` method's second sampler.
    Primitive {
        function: "fn scene_texture_slot_read_grad_alt(",
        statement: "return textureSampleGrad(scene_textures[slot], scene_sampler_alt, uv, dx, dy);",
        prelude: "",
        case: "return textureSampleGrad({texture}, scene_sampler_alt, uv, dx, dy);",
        fallback: "return vec4<f32>(1.0);",
    },
];

struct Primitive {
    function: &'static str,
    statement: &'static str,
    prelude: &'static str,
    case: &'static str,
    fallback: &'static str,
}

impl Primitive {
    /// The statement as a `switch` on the physical slot over `max_textures` bindings.
    fn lowered(&self, max_textures: usize) -> String {
        let mut switch = format!("{}switch slot {{\n", self.prelude);
        for index in 0..max_textures {
            let read = self
                .case
                .replace("{texture}", &format!("scene_texture_{index}"));
            switch.push_str(&format!("        case {index}u: {{ {read} }}\n"));
        }
        switch.push_str(&format!("        default: {{ {} }}\n    }}", self.fallback));
        switch
    }
}

/// The reads of the shared function under `sampling`: the anisotropy method's functions
/// appended, and the four calls that read the table by implicit derivatives or explicit
/// gradients going through them (a read by explicit level has no footprint and is left
/// alone). Nothing at all for `global`, and nothing where the source does not hold the
/// table's functions (the many programs that never name them).
fn sampled_reads(sampling: &SceneSampling, text: &mut String, missing: &mut Vec<String>) {
    let source = match sampling.method {
        AnisotropyMethod::Global => return,
        AnisotropyMethod::Gradient => {
            include_str!("../shaders/scene_texture_anisotropy_gradient.wgsl")
        }
        AnisotropyMethod::Classes => {
            include_str!("../shaders/scene_texture_anisotropy_classes.wgsl")
        }
    };
    if !text.contains("fn scene_texture_entry(") {
        return;
    }
    const CALLS: [(&str, &str); 1] = [(
        "scene_texture_slot_read_grad(entry.physical, uv, dx, dy)",
        "scene_texture_aniso_read_grad(entry, uv, dx, dy)",
    )];
    for (call, replacement) in CALLS {
        if text.contains(call) {
            *text = text.replace(call, replacement);
        } else {
            missing.push(format!(
                "`{call}` (a read of the table the {} method routes)",
                sampling.method.word()
            ));
        }
    }
    text.push_str(
        "
",
    );
    text.push_str(&sampling.constants());
    text.push_str(source);
}

/// `text` with the demand's footprint the anisotropic one, where `sampling` asks
/// for it. A text that has none of the table's functions is left alone, and off
/// (the default) the program is the one the table snippet holds.
fn demand_reads(sampling: &SceneSampling, text: &mut String, missing: &mut Vec<String>) {
    if !sampling.anisotropic_demand || !text.contains("fn scene_texture_entry(") {
        return;
    }
    let (Some(begin), Some(end)) = (text.find(DEMAND_RHO_BEGIN), text.find(DEMAND_RHO_END)) else {
        missing.push(format!(
            "`{DEMAND_RHO_BEGIN}` and `{DEMAND_RHO_END}` (the demand footprint in the table's snippet)"
        ));
        return;
    };
    text.replace_range(begin..end + DEMAND_RHO_END.len(), &sampling.demand_wgsl());
}

/// `text` with the table's tiled hooks replaced by the tiled path. A text that has none of the
/// table's functions is left alone.
fn tiled_reads(text: &mut String, missing: &mut Vec<String>) {
    if !text.contains("fn scene_texture_entry(") {
        return;
    }
    let (Some(begin), Some(end)) = (text.find(TILED_HOOKS_BEGIN), text.find(TILED_HOOKS_END))
    else {
        missing.push(format!("`{TILED_HOOKS_BEGIN}` and `{TILED_HOOKS_END}` (the tiled path's hooks in the table's snippet)"));
        return;
    };
    // The layout's numbers are SceneDB's, generated; the read is this crate's.
    let tiled = format!(
        "{}
{SCENE_TEXTURE_TILED}",
        pulsar_scenedb::gpu::tile_pool::wgsl_constants()
    );
    text.replace_range(begin..end + TILED_HOOKS_END.len(), &tiled);
}

impl MaterialBindingConfig {
    /// `src` with the table declared for this device and, where the device has no
    /// binding arrays, its reads lowered to one binding per texture and a `switch`
    /// on the handle: the one lowering of the scene texture table.
    ///
    /// 1. The `//!use scene_texture_table` marker, if present, becomes the snippet's
    ///    text (a reader's program is not resolved against the snippets yet where
    ///    the lowering has to see its reads).
    /// 2. Each `//!declare` directive (see the module) becomes its declarations:
    ///    in this device's mode, at the bindings [`Self::binding_count`],
    ///    [`Self::demand_binding`] and [`Self::feedback_depth_binding`] give, so a
    ///    layout and a declaration cannot disagree.
    /// 3. Where the table is expanded: the native-only `enable wgpu_binding_array;`
    ///    goes, and the snippet's four statements that name `scene_textures` become
    ///    switches.
    ///
    /// A source that holds a function it lowers without the text it expects of it,
    /// or reads the table by other text where it is expanded, panics, naming it
    /// ([`Self::try_lower_scene_texture_table`] returns the error): a lowering that
    /// quietly did nothing would leave a pipeline that does not compile on a
    /// baseline device, or one that reads nothing.
    pub fn lower_scene_texture_table(self, src: &str) -> String {
        self.try_lower_scene_texture_table(src)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Self::lower_scene_texture_table`] for an explicit sampling (a host or test that does
    /// not follow the project settings).
    pub fn lower_scene_texture_table_sampled(self, sampling: &SceneSampling, src: &str) -> String {
        self.try_lower_scene_texture_table_sampled(sampling, src)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Self::lower_scene_texture_table_sampled`] with the tiled path in (`tiled`) or out.
    pub fn lower_scene_texture_table_with(
        self,
        sampling: &SceneSampling,
        tiled: bool,
        src: &str,
    ) -> String {
        self.try_lower_scene_texture_table_with(sampling, tiled, src)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Self::lower_scene_texture_table`], an error where the source is not one
    /// it understands.
    pub fn try_lower_scene_texture_table(self, src: &str) -> Result<String, ShaderPatternError> {
        // Only a source that holds the table's read has a method to follow: the settings are
        // not read for the many programs that never name it.
        let sampling = if src.contains(SCENE_TEXTURE_TABLE_SNIPPET.marker)
            || src.contains("fn scene_texture_entry(")
        {
            SceneSampling::current()
        } else {
            SceneSampling::default()
        };
        let tiled = self.tiled_read_needed();
        self.try_lower_scene_texture_table_with(&sampling, tiled, src)
    }

    /// Whether a program of this device that reads the table needs the tiled path: where the table is
    /// one binding per texture (every texture that can be tiled is), or where the project holds a
    /// texture group tiled (`pulsar_settings::project::residency`). Read from the project settings:
    /// call it where a pipeline is built.
    pub fn tiled_read_needed(self) -> bool {
        pulsar_settings::project::residency::tiled_read_needed(
            self.uses_binding_arrays(),
            engine_state::settings::global_config(),
        )
    }

    /// [`Self::try_lower_scene_texture_table`] for an explicit sampling.
    pub fn try_lower_scene_texture_table_sampled(
        self,
        sampling: &SceneSampling,
        src: &str,
    ) -> Result<String, ShaderPatternError> {
        // An explicit sampling is a host or test that does not follow the project settings: the tiled
        // path is in only where the device forces it.
        self.try_lower_scene_texture_table_with(sampling, !self.uses_binding_arrays(), src)
    }

    /// [`Self::try_lower_scene_texture_table_sampled`] with the tiled path in (`tiled`) or out.
    pub fn try_lower_scene_texture_table_with(
        self,
        sampling: &SceneSampling,
        tiled: bool,
        src: &str,
    ) -> Result<String, ShaderPatternError> {
        let mut missing = Vec::new();
        let marker = SCENE_TEXTURE_TABLE_SNIPPET.marker;
        let expanded = self.mode == MaterialBindingMode::Expanded;
        let mut out = String::with_capacity(src.len() + 64 * self.max_textures);
        let text = src.replace(marker, SCENE_TEXTURE_TABLE_SNIPPET.source);
        let mut text = text;
        sampled_reads(sampling, &mut text, &mut missing);
        demand_reads(sampling, &mut text, &mut missing);
        if tiled {
            tiled_reads(&mut text, &mut missing);
        }
        for line in text.lines() {
            let trimmed = line.trim();
            if expanded && trimmed == "enable wgpu_binding_array;" {
                // wgpu-only extension; baseline WebGPU rejects the directive.
                continue;
            }
            if let Some(directive) = trimmed.strip_prefix(DECLARE) {
                match self.declaration(sampling, directive) {
                    Ok(declarations) => out.push_str(&declarations),
                    Err(error) => missing.push(error),
                }
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        if expanded {
            for primitive in &PRIMITIVES {
                if !out.contains(primitive.function) {
                    continue;
                }
                if out.contains(primitive.statement) {
                    out = out.replace(primitive.statement, &primitive.lowered(self.max_textures));
                } else {
                    missing.push(format!(
                        "`{}` (in `{}`)",
                        primitive.statement, primitive.function
                    ));
                }
            }
            for line in out.lines() {
                if line
                    .split("//")
                    .next()
                    .unwrap_or("")
                    .contains("scene_textures[")
                {
                    missing.push(format!(
                        "a read of the table by other text: `{}`",
                        line.trim()
                    ));
                }
            }
        }
        if missing.is_empty() {
            Ok(out)
        } else {
            Err(ShaderPatternError {
                rewrite: "lower_scene_texture_table",
                missing,
            })
        }
    }

    /// The WGSL a directive (`scene_texture_table(1, 2)`) declares.
    fn declaration(self, sampling: &SceneSampling, directive: &str) -> Result<String, String> {
        let demand = |group: u32, binding: u32| {
            format!(
                "@group({group}) @binding({binding}) var<storage, read_write> texture_demand: array<atomic<u32>>;\n"
            )
        };
        let params = |group: u32, binding: u32| {
            format!(
                "{TEXTURE_FEEDBACK_PARAMS}\n@group({group}) @binding({binding}) var<storage, read> texture_feedback: TextureFeedbackParams;\n"
            )
        };
        let bad = || format!("a directive it does not know: `{DECLARE}{directive}`");
        let (name, rest) = directive.split_once('(').ok_or_else(bad)?;
        let numbers: Vec<u32> = rest
            .trim()
            .strip_suffix(')')
            .ok_or_else(bad)?
            .split(',')
            .map(|number| number.trim().parse().map_err(|_| bad()))
            .collect::<Result<_, _>>()?;
        let [group, first] = numbers[..] else {
            return Err(bad());
        };
        let mut s = String::new();
        match name.trim() {
            "scene_texture_table" => {
                s.push_str(&format!(
                    "@group({group}) @binding({first}) var scene_sampler: sampler;\n"
                ));
                if sampling.extra_samplers() == 1 {
                    s.push_str(&format!(
                        "@group({group}) @binding({}) var scene_sampler_alt: sampler;\n",
                        first + 1
                    ));
                }
                let textures = self.textures_binding_sampled(sampling, first);
                match self.mode {
                    MaterialBindingMode::BindingArray => s.push_str(&format!(
                        "@group({group}) @binding({}) var scene_textures: binding_array<texture_2d<f32>, {}>;\n",
                        textures,
                        self.max_textures
                    )),
                    MaterialBindingMode::Expanded => {
                        for index in 0..self.max_textures as u32 {
                            s.push_str(&format!(
                                "@group({group}) @binding({}) var scene_texture_{index}: texture_2d<f32>;\n",
                                textures + index
                            ));
                        }
                    }
                }
                s.push_str(&format!(
                    "const SCENE_TEXTURE_CAPACITY: u32 = {}u;\n",
                    self.max_textures
                ));
                s.push_str(&format!(
                    "@group({group}) @binding({}) var<storage, read> scene_texture_entries: array<vec2<u32>>;\n",
                    self.entries_binding_sampled(sampling, first)
                ));
                // The graph materials' texture lists, and a graph's read of its own.
                s.push_str(&format!(
                    "@group({group}) @binding({}) var<storage, read> material_graph_textures: array<u32>;\nfn material_graph_texture(list: u32, ordinal: u32) -> u32 {{ return material_graph_textures[list + ordinal]; }}\n",
                    self.graph_textures_binding_sampled(sampling, first)
                ));
                // The handle and entry layout is SceneDB's: generated, never retyped.
                s.push_str(&pulsar_scenedb::gpu::texture_entry::wgsl_constants());
            }
            "texture_demand" => {
                s.push_str(&demand(group, first + self.binding_count_sampled(sampling)))
            }
            "texture_demand_at" => s.push_str(&demand(group, first)),
            "texture_feedback" => {
                s.push_str(&params(
                    group,
                    first + self.binding_count_sampled(sampling) + 2,
                ));
                s.push_str(&format!(
                    "@group({group}) @binding({}) var texture_feedback_depth: texture_depth_2d;\n",
                    first + self.binding_count_sampled(sampling) + 1,
                ));
            }
            "texture_feedback_params" => s.push_str(&params(group, first)),
            _ => return Err(bad()),
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const READER: &str = "enable wgpu_binding_array;\n//!use scene_texture_table\n//!use texture_demand\n\
        //!declare scene_texture_table(1, 2)\n//!declare texture_demand(1, 2)\n\
        fn read(handle: u32, uv: vec2<f32>) -> vec4<f32> { return scene_texture_sample_level(handle, uv, 0.0); }\n";

    fn config(mode: MaterialBindingMode, max_textures: usize) -> MaterialBindingConfig {
        MaterialBindingConfig { mode, max_textures }
    }

    /// The table is declared where the layout puts it, in both modes: the
    /// sampler, the textures, the entries, the graph materials' texture lists,
    /// and the demand buffer past them.
    #[test]
    fn declarations_are_where_the_layout_puts_them() {
        let array = config(MaterialBindingMode::BindingArray, 8).lower_scene_texture_table(READER);
        assert!(
            array.contains("@group(1) @binding(2) var scene_sampler: sampler;"),
            "{array}"
        );
        assert!(array.contains(
            "@group(1) @binding(3) var scene_textures: binding_array<texture_2d<f32>, 8>;"
        ));
        assert!(array.contains("const SCENE_TEXTURE_CAPACITY: u32 = 8u;"));
        assert!(array.contains(
            "@group(1) @binding(4) var<storage, read> scene_texture_entries: array<vec2<u32>>;"
        ));
        assert!(array.contains("const TEXTURE_HANDLE_ID_MASK: u32 = 16777215u;"));
        assert!(array.contains("@group(1) @binding(5) var<storage, read> material_graph_textures:"));
        assert!(array.contains("@group(1) @binding(6) var<storage, read_write> texture_demand:"));
        assert!(array.contains("enable wgpu_binding_array;"));
        assert_eq!(crate::declared_demand_binding(&array), Some((1, 6)));

        let expanded = config(MaterialBindingMode::Expanded, 3).lower_scene_texture_table(READER);
        assert!(
            expanded.contains("@group(1) @binding(2) var scene_sampler: sampler;"),
            "{expanded}"
        );
        assert!(expanded.contains("@group(1) @binding(3) var scene_texture_0: texture_2d<f32>;"));
        assert!(expanded.contains("@group(1) @binding(5) var scene_texture_2: texture_2d<f32>;"));
        // Sampler at 2, textures at 3 to 5, the entries at 6, the graph texture lists at 7:
        // the demand buffer at 8.
        assert!(
            expanded.contains("@group(1) @binding(6) var<storage, read> scene_texture_entries:")
        );
        assert!(
            expanded.contains("@group(1) @binding(7) var<storage, read> material_graph_textures:")
        );
        assert_eq!(crate::declared_demand_binding(&expanded), Some((1, 8)));
        assert_eq!(
            config(MaterialBindingMode::Expanded, 3).demand_binding(2),
            8
        );
        assert!(
            !expanded.contains("binding_array") && !expanded.contains("enable wgpu_binding_array")
        );
    }

    /// Where the table is expanded the snippet's four statements are switches
    /// over the bindings, and no read of the array is left.
    #[test]
    fn expanded_reads_are_switches_over_the_bindings() {
        let lowered = config(MaterialBindingMode::Expanded, 2).lower_scene_texture_table(READER);
        assert!(!lowered.contains("scene_textures["), "{lowered}");
        assert!(lowered.contains("case 1u: { return textureDimensions(scene_texture_1); }"));
        assert!(lowered.contains(
            "case 0u: { return textureSampleGrad(scene_texture_0, scene_sampler, uv, dx, dy); }"
        ));
        assert!(lowered.contains(
            "case 1u: { return textureSampleLevel(scene_texture_1, scene_sampler, uv, level); }"
        ));
        // The implicit read takes its derivatives before the switch.
        assert!(lowered.contains("let dx = dpdx(uv);"));
        assert!(lowered.contains("default: { return vec4<f32>(1.0); }"));
        // The native table keeps the snippet as it is.
        let native = config(MaterialBindingMode::BindingArray, 2).lower_scene_texture_table(READER);
        assert!(native.contains("textureSample(scene_textures[slot], scene_sampler, uv)"));
    }

    /// Both modes' composed text parses and validates, with a reader that
    /// records (the demand snippet, the table's own, the declarations).
    #[test]
    fn both_modes_validate() {
        let program = format!(
            "{}\n@compute @workgroup_size(1) fn main() {{\n    let a = scene_texture_sample_level(0u, vec2<f32>(0.5), 1.0) + scene_texture_sample_grad(1u, vec2<f32>(0.5), vec2<f32>(0.01), vec2<f32>(0.01)) + vec4<f32>(vec2<f32>(scene_texture_extent(1u)), 0.0, 0.0);\n    \
             if scene_texture_valid(2u) {{ _ = scene_texture_read_level(1u, vec2<f32>(0.5), 0.0); }}\n    _ = a;\n}}\n",
            READER.replace("//!use texture_demand", crate::TEXTURE_DEMAND_SNIPPET.source).replace(
                "fn read(handle: u32, uv: vec2<f32>) -> vec4<f32> { return scene_texture_sample_level(handle, uv, 0.0); }",
                ""
            )
        );
        for binding in [
            config(MaterialBindingMode::BindingArray, 4),
            config(MaterialBindingMode::Expanded, 4),
        ] {
            let source = binding.lower_scene_texture_table(&program);
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{:?}: {}", binding.mode, e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{:?}: {}", binding.mode, e.emit_to_string(&source)));
        }
    }

    /// The tiled path is in a program only where it is asked for: a default program has none of its
    /// text (the read is what it was before tiled textures), a program with it validates in both
    /// modes, and the device that cannot bind arrays always has it.
    #[test]
    fn the_tiled_path_is_compiled_in_only_where_it_is_needed() {
        let program = format!(
            "{}\n@fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{\n    return scene_texture_read(1u, uv) + scene_texture_read_grad(2u, uv, dpdx(uv), dpdy(uv)) + scene_texture_read_level(2u, uv, 1.0) + vec4<f32>(vec2<f32>(scene_texture_extent(3u)), 0.0, 0.0);\n}}\n",
            "enable wgpu_binding_array;\n//!use texture_demand\n//!use scene_texture_table\n//!declare scene_texture_table(0, 0)\n"
        );
        let program = crate::without_texture_demand(&program);
        let global = crate::sampling::SceneSampling::default();
        let validate = |source: &str, what: &str| {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(source)));
        };
        let array = config(MaterialBindingMode::BindingArray, 4);
        let without = array.lower_scene_texture_table_sampled(&global, &program);
        assert!(
            !without.contains("fn scene_tiled_word(") && !without.contains("SCENE_TILE_PAGE"),
            "a default program has no tiled code"
        );
        assert!(
            without.contains(
                "fn scene_tiled_is(entry: SceneTextureEntry) -> bool {\n    return false;"
            ),
            "its hooks say nothing is tiled"
        );
        validate(&without, "bindless, no tiled path");
        let with = array.lower_scene_texture_table_with(&global, true, &program);
        assert!(
            with.contains("fn scene_tiled_word(")
                && with.contains("return entry.mode == TEXTURE_MODE_TILED;")
        );
        assert!(
            !with.contains("// <scene_tiled_hooks>"),
            "the hooks are replaced, not kept beside"
        );
        validate(&with, "bindless, tiled path");
        let expanded = config(MaterialBindingMode::Expanded, 4);
        let forced = expanded.lower_scene_texture_table_sampled(&global, &program);
        assert!(
            forced.contains("fn scene_tiled_word("),
            "a device without binding arrays always has the path"
        );
        assert!(
            forced.contains("case 3u: { return textureLoad(scene_texture_3, coord, 0); }"),
            "the page table read is lowered to the bindings"
        );
        validate(&forced, "expanded");
        // A tiled entry read by a program without the path is white, never another texture's texels.
        assert!(
            without.contains("const SCENE_TILED_COMPILED: bool = false;")
                && with.contains("const SCENE_TILED_COMPILED: bool = true;")
        );
        // One hook block, once: a text that lost its markers is an error, not a program with no path.
        let broken = SCENE_TEXTURE_TABLE_SNIPPET
            .source
            .replace("// </scene_tiled_hooks>", "");
        assert!(array
            .try_lower_scene_texture_table_with(&global, true, &broken)
            .is_err());
    }

    /// Every method's composed text validates in both modes, through the implicit and the explicit
    /// gradient reads; `global` adds nothing; `classes` shifts the textures and the entries by one.
    #[test]
    fn every_anisotropy_method_validates_in_both_modes() {
        use crate::sampling::{AnisotropyMethod, SceneSampling};
        let program = format!(
            "{}
@fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{
    return scene_texture_read(1u, uv) + scene_texture_read_grad(2u, uv, dpdx(uv), dpdy(uv)) + scene_texture_read_level(2u, uv, 1.0);
}}
",
            "enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
"
        );
        let global = SceneSampling::default();
        let program = crate::without_texture_demand(&program);
        for binding in [
            config(MaterialBindingMode::BindingArray, 4),
            config(MaterialBindingMode::Expanded, 4),
        ] {
            let plain = binding.lower_scene_texture_table_sampled(&global, &program);
            assert!(
                !plain.contains("fn scene_texture_aniso") && !plain.contains("SCENE_ANISOTROPY"),
                "global adds nothing"
            );
            for method in AnisotropyMethod::ALL {
                let sampling = SceneSampling { method, ..global };
                let source = binding.lower_scene_texture_table_sampled(&sampling, &program);
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
                    panic!(
                        "{:?} {method:?}: {}",
                        binding.mode,
                        e.emit_to_string(&source)
                    )
                });
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| {
                    panic!(
                        "{:?} {method:?}: {}",
                        binding.mode,
                        e.emit_to_string(&source)
                    )
                });
                if method == AnisotropyMethod::Global {
                    assert_eq!(source, plain);
                } else {
                    assert!(
                        source.contains("scene_texture_aniso_read_grad(entry, uv, dx, dy)"),
                        "{method:?}"
                    );
                }
                if method == AnisotropyMethod::Classes {
                    assert!(source.contains("var scene_sampler_alt: sampler;"));
                    let entries = if binding.mode == MaterialBindingMode::Expanded {
                        6
                    } else {
                        3
                    };
                    assert!(
                        source.contains(&format!(
                            "@binding({entries}) var<storage, read> scene_texture_entries"
                        )),
                        "alt sampler at 1, textures at 2, entries last"
                    );
                }
            }
        }
    }

    /// The directives of a reader whose demand group is its own (the voxel terrain)
    /// declare at the binding they are given, and the parameters come with their struct.
    #[test]
    fn a_readers_own_group_is_declared_where_it_says() {
        let source =
            "//!declare texture_demand_at(3, 1)\n//!declare texture_feedback_params(3, 2)\n\
            //!declare texture_feedback(1, 0)\n";
        let lowered =
            config(MaterialBindingMode::BindingArray, 8).lower_scene_texture_table(source);
        assert!(
            lowered.contains("@group(3) @binding(1) var<storage, read_write> texture_demand:"),
            "{lowered}"
        );
        assert!(lowered.contains(
            "@group(3) @binding(2) var<storage, read> texture_feedback: TextureFeedbackParams;"
        ));
        assert!(lowered.contains("struct TextureFeedbackParams {"));
        // The table's bindings: sampler 0, textures 1, entries 2, graph texture lists 3,
        // demand 4, then the guard's depth 5 and params 6.
        assert!(lowered.contains(
            "@group(1) @binding(6) var<storage, read> texture_feedback: TextureFeedbackParams;"
        ));
        assert!(
            lowered.contains("@group(1) @binding(5) var texture_feedback_depth: texture_depth_2d;")
        );
        // A shading pass drops every one of them.
        let program = format!("//!use texture_demand\n{source}");
        let shading = crate::without_texture_demand(&program);
        assert!(!shading.contains("//!declare"), "{shading}");
    }

    /// A directive the generator does not know, and a snippet whose text moved,
    /// are errors, not a program that quietly misses a declaration.
    #[test]
    fn what_it_does_not_understand_is_an_error() {
        let error = config(MaterialBindingMode::BindingArray, 2)
            .try_lower_scene_texture_table("//!declare scene_samplers(1, 2)\n")
            .expect_err("an unknown directive");
        assert!(error.to_string().contains("scene_samplers"), "{error}");
        let error = config(MaterialBindingMode::BindingArray, 2)
            .try_lower_scene_texture_table("//!declare scene_texture_table(1)\n")
            .expect_err("a directive with no binding");
        assert_eq!(error.rewrite, "lower_scene_texture_table");

        let moved = SCENE_TEXTURE_TABLE_SNIPPET.source.replace(
            "return textureSampleLevel(scene_textures[slot], scene_sampler, uv, level);",
            "return textureSampleLevel(scene_textures[slot], scene_sampler, uv, level + 0.0);",
        );
        let error = config(MaterialBindingMode::Expanded, 2)
            .try_lower_scene_texture_table(&moved)
            .expect_err("a statement that moved");
        assert!(
            error
                .missing
                .iter()
                .any(|text| text.contains("scene_texture_slot_read_level")),
            "{error}"
        );
        let error = config(MaterialBindingMode::Expanded, 2)
            .try_lower_scene_texture_table(
                "fn f() { _ = textureSampleBias(scene_textures[0], s, uv, 1.0); }",
            )
            .expect_err("a read of the table by other text");
        assert!(error.to_string().contains("other text"), "{error}");
    }
}
