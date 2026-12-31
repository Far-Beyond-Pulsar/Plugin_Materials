use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::material::{
    MATERIAL_CLASS_ANISOTROPIC, MATERIAL_CLASS_CLEAR_COAT, MATERIAL_CLASS_FOLIAGE,
    MATERIAL_CLASS_SKIN, MATERIAL_CLASS_SUBSURFACE,
};

/// A material class's shading: its surface function (`radiant_eval_surface`) and the
/// helpers beside it, which a drawer composes into its own program
/// ([`Self::compose`]).
pub struct RadiantTemplate {
    pub name: Arc<str>,
    /// The surface function's WGSL, with `// RADIANT_OVERRIDE_SURFACE` /
    /// `// RADIANT_OVERRIDE_END` around what a material graph replaces.
    pub wgsl_source: Arc<str>,
}

impl Clone for RadiantTemplate {
    fn clone(&self) -> Self {
        Self {
            // Both fields are immutable for the lifetime of a template.  They
            // are already static (built-ins and registered strings), so a clone
            // can copy the references directly.  Allocating/leaking here used
            // to make every registry clone permanently grow the process heap.
            name: Arc::clone(&self.name),
            wgsl_source: Arc::clone(&self.wgsl_source),
        }
    }
}

impl RadiantTemplate {
    /// This template's surface in a drawer's `program`: the WGSL a drawer of
    /// any kind compiles to shade its surfaces with this material class.
    ///
    /// A template is only its surface function (`radiant_eval_surface`) and the
    /// helpers beside it, over [`crate::MATERIAL_SNIPPETS`]' declarations
    /// (`GpuMaterial`, `MaterialInput`, `SurfaceData`, `default_pbr_surface`).
    /// The program is the drawer's: its vertex layout, rows and bindings and
    /// the entry points that build a `MaterialInput` and write what the
    /// template returns. `snippets` are the program's other snippets (a
    /// kind's rows, the lights' functions). A non-empty `graph_wgsl` (a
    /// material graph, `/*RADIANT_GRAPH_DECLARATIONS*/` then
    /// `/*RADIANT_GRAPH_BODY*/`) replaces the template's override section.
    ///
    /// The scene texture table is declared for `binding`'s device and, where it
    /// has no binding arrays, lowered to one binding per texture
    /// ([`crate::MaterialBindingConfig::lower_scene_texture_table`]): what comes
    /// back is for that device.
    pub fn compose(
        &self,
        program: &str,
        graph_wgsl: &str,
        binding: crate::material::MaterialBindingConfig,
        snippets: &[helio_core::shader::ShaderSnippet],
    ) -> String {
        binding.lower_scene_texture_table(&self.compose_unlowered(program, graph_wgsl, snippets))
    }

    /// [`Self::compose`] before the scene texture table is declared for a device.
    fn compose_unlowered(
        &self,
        program: &str,
        graph_wgsl: &str,
        snippets: &[helio_core::shader::ShaderSnippet],
    ) -> String {
        let joined = format!("{program}\n{}\n", self.wgsl_source);
        let mut all = crate::MATERIAL_SNIPPETS.to_vec();
        all.extend_from_slice(snippets);
        #[cfg_attr(
            not(target_arch = "wasm32"),
            expect(unused_mut, reason = "only the browser build edits it")
        )]
        let mut src = helio_core::shader::resolve_with(&joined, &all).into_owned();

        // wgpu's Naga requires `enable wgpu_binding_array;` for binding_array
        // support.  Browser WebGPU (Chrome's Tint) does not recognise this
        // extension — it has binding_array support in core WGSL.  Strip it for
        // wasm builds, keep it for native wgpu.
        #[cfg(target_arch = "wasm32")]
        {
            src = src.replace("enable wgpu_binding_array;\n", "");
            src = src.replace("enable wgpu_binding_array;\r\n", "");
        }

        if graph_wgsl.is_empty() {
            // No graph: remove the override markers, leaving the default code
            src.replace("// RADIANT_OVERRIDE_SURFACE\n", "")
                .replace("// RADIANT_OVERRIDE_END\n", "")
        } else {
            // Graph materials carry module-scope declarations separately from
            // the surface assignments injected into radiant_eval_surface.
            // PSGC emits a complete fragment module; the runtime adapter turns
            // that into this small two-part representation.
            let (graph_declarations, graph_body) = graph_wgsl
                .split_once("\n/*RADIANT_GRAPH_BODY*/\n")
                .map(|(declarations, body)| {
                    (
                        declarations
                            .strip_prefix("/*RADIANT_GRAPH_DECLARATIONS*/\n")
                            .unwrap_or(declarations),
                        body,
                    )
                })
                .unwrap_or(("", graph_wgsl));
            // Graph `time` nodes read `radiant_graph_time()`. A template whose
            // `Globals` carries the shared clock (tagged `RADIANT_GLOBALS_TIME`)
            // reads it from there; any other template is frozen at 0, which is
            // always valid WGSL, rather than failing to compile.
            let time_fn = if src.contains("RADIANT_GLOBALS_TIME") {
                "fn radiant_graph_time() -> f32 { return globals.time; }\n"
            } else {
                "fn radiant_graph_time() -> f32 { return 0.0; }\n"
            };
            // A graph that reads a relief by parallax (`material_parallax_uv`) gets the
            // march, capped by the project's setting; no other program carries it.
            let parallax = if crate::parallax::called_by(graph_wgsl) {
                crate::Parallax::current().wgsl()
            } else {
                String::new()
            };
            // A graph that reads what is behind the surface (`material_depth_behind`)
            // gets it from a program with the scene's depth; in any other nothing is
            // behind. No other program carries it.
            let depth_behind = if crate::depth_behind::called_by(graph_wgsl) {
                crate::depth_behind::wgsl(src.contains(crate::depth_behind::SCENE_DEPTH_TAG))
            } else {
                String::new()
            };
            // A graph that gives the light through a leaf its own colour
            // (`material_light_through`) carries the function that notes it.
            let light_through = if crate::light_through::called_by(graph_wgsl) {
                crate::light_through::WGSL
            } else {
                ""
            };
            let graph_declarations =
                format!("{time_fn}{parallax}{depth_behind}{light_through}{graph_declarations}");
            let src = if let Some(at) = src.find("fn radiant_eval_surface") {
                format!("{}{}\n{}", &src[..at], graph_declarations, &src[at..])
            } else {
                src
            };
            // Graph present: replace everything from OVERRIDE_SURFACE to OVERRIDE_END
            // with the graph's override code
            let override_start = "// RADIANT_OVERRIDE_SURFACE";
            let override_end = "// RADIANT_OVERRIDE_END";
            if let Some(start) = src.find(override_start) {
                if let Some(end) = src.find(override_end) {
                    let before = &src[..start];
                    let after = &src[end + override_end.len()..];
                    format!("{}{}\n{}", before, graph_body, after)
                } else {
                    src
                }
            } else {
                src
            }
        }
    }
}

/// Built-in templates shipped with the engine.
pub struct RadiantTemplateRegistry {
    templates: HashMap<u32, RadiantTemplate>,
    next_id: u32,
    dynamic_ids: VecDeque<u32>,
}

const MAX_DYNAMIC_TEMPLATES: usize = 1024;

impl Clone for RadiantTemplateRegistry {
    fn clone(&self) -> Self {
        Self {
            templates: self.templates.clone(),
            next_id: self.next_id,
            dynamic_ids: self.dynamic_ids.clone(),
        }
    }
}

/// A cheaply-clonable, thread-safe handle to a registry that the renderer
/// and its passes share instead of each keeping their own copy.
///
/// A shared registry avoids copying the template map when it is handed to
/// multiple renderer passes. Template clones themselves only copy static
/// references and do not allocate.
pub type SharedTemplateRegistry = std::sync::Arc<std::sync::RwLock<RadiantTemplateRegistry>>;

impl Default for RadiantTemplateRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl RadiantTemplateRegistry {
    /// Create an empty registry (no built-in templates).
    pub fn new_empty() -> Self {
        Self {
            templates: HashMap::new(),
            next_id: crate::FIRST_CUSTOM_MATERIAL_CLASS,
            dynamic_ids: VecDeque::new(),
        }
    }

    pub fn new() -> Self {
        let mut reg = Self {
            templates: HashMap::new(),
            // Custom templates start past the built-ins:
            //   0 = default_pbr, 1 = clear_coat, 2 = subsurface,
            //   3 = anisotropic, 4 = skin, 5 = foliage
            next_id: crate::FIRST_CUSTOM_MATERIAL_CLASS,
            dynamic_ids: VecDeque::new(),
        };
        reg.templates.insert(
            0,
            RadiantTemplate {
                name: Arc::from("default_pbr"),
                wgsl_source: Arc::from(crate::templates::DEFAULT_SURFACE),
            },
        );
        reg.register_default_templates();
        reg
    }

    /// Register the built-in tier-2 surface templates shipped with the engine.
    /// Each template is registered with its predefined `MATERIAL_CLASS_*` ID
    /// so users can reference them by the constants from `helio_mats`.
    fn register_default_templates(&mut self) {
        for (class, name, source) in [
            (
                MATERIAL_CLASS_CLEAR_COAT,
                "clear_coat",
                crate::templates::CLEAR_COAT,
            ),
            (
                MATERIAL_CLASS_SUBSURFACE,
                "subsurface",
                crate::templates::SUBSURFACE,
            ),
            (
                MATERIAL_CLASS_ANISOTROPIC,
                "anisotropic",
                crate::templates::ANISOTROPIC,
            ),
            (MATERIAL_CLASS_SKIN, "skin", crate::templates::SKIN),
            (MATERIAL_CLASS_FOLIAGE, "foliage", crate::templates::FOLIAGE),
        ] {
            self.register_str_at(class, name, source.to_string());
        }
    }

    pub fn get(&self, class: u32) -> Option<&RadiantTemplate> {
        self.templates.get(&class)
    }

    pub fn keys(&self) -> Vec<u32> {
        self.templates.keys().copied().collect()
    }

    /// Iterate over all (class_id, template) pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&u32, &RadiantTemplate)> {
        self.templates.iter()
    }

    pub fn register(&mut self, class: u32, template: RadiantTemplate) {
        self.templates.insert(class, template);
    }

    /// Override an existing class with a new surface source.
    pub fn override_class(&mut self, class: u32, name: &str, wgsl_source: &str) {
        self.templates.insert(
            class,
            RadiantTemplate {
                name: Arc::from(name),
                wgsl_source: Arc::from(wgsl_source),
            },
        );
    }

    /// Register a template (a surface function and its helpers, see
    /// [`RadiantTemplate::compose`]) from a string.
    pub fn register_str(&mut self, name: &str, wgsl_source: String) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        log::info!("[Radiant] register_str '{}' → class {}", name, id);
        self.templates.insert(
            id,
            RadiantTemplate {
                name: Arc::from(format!("Radiant:{}", name)),
                wgsl_source: Arc::from(wgsl_source),
            },
        );
        self.dynamic_ids.push_back(id);
        while self.dynamic_ids.len() > MAX_DYNAMIC_TEMPLATES {
            if let Some(oldest) = self.dynamic_ids.pop_front() {
                self.templates.remove(&oldest);
            }
        }
        id
    }

    /// Register a template at a specific class ID (instead of auto-assigning).
    pub fn register_str_at(&mut self, class: u32, name: &str, wgsl_source: String) {
        self.templates.insert(
            class,
            RadiantTemplate {
                name: Arc::from(format!("Radiant:{}", name)),
                wgsl_source: Arc::from(wgsl_source),
            },
        );
    }

    pub fn len(&self) -> usize {
        self.templates.len()
    }
}

/// What a material graph that lets light through a thin surface (a leaf: its
/// `transmission` output property) appends to its override body, after the
/// surface fields it writes: the surface becomes the frame's two-sided one
/// (`SURFACE_FLAG_TWO_SIDED`, `subsurface_color` the share of its colour the
/// light behind it keeps), at the share the material's row holds for every
/// reader (`material_transmission`). The default template's locals
/// (`surface_flags`, `subsurface_color`, `albedo`) are the names it writes.
pub const GRAPH_TRANSMISSION_BODY: &str = "
let graph_transmission = material_transmission(material);
if graph_transmission > 0.0 {
    surface_flags = surface_flags | SURFACE_FLAG_TWO_SIDED;
    subsurface_color = surface_transmission_bound(albedo.rgb, material_transmitted(material, albedo.rgb));
}";

/// [`GRAPH_TRANSMISSION_BODY`] for a graph that gives the light through a
/// colour of its own ([`crate::light_through`]): that colour times the row's
/// share, in place of the base colour's.
pub const GRAPH_LIGHT_THROUGH_BODY: &str = "
let graph_transmission = material_transmission(material);
if graph_transmission > 0.0 {
    surface_flags = surface_flags | SURFACE_FLAG_TWO_SIDED;
    subsurface_color = surface_transmission_bound(albedo.rgb, material_graph_light_through * graph_transmission);
}";

/// What either is followed by where the graph sets a directional share
/// (`transmission_directional`): the row's (`material_transmission_directional`),
/// where the frame holds it for a thin surface.
pub const GRAPH_DIRECTIONAL_TRANSMISSION_BODY: &str = "
if graph_transmission > 0.0 {
    roughness_aniso_x = material_transmission_directional(material);
}";
