//! What is drawn behind a surface: the distance a material graph reads to fade
//! a blended card out where it meets the scene (the graph node `depth_behind`).
//!
//! The WGSL is appended to a program only where its material graph calls
//! [`CALL`] ([`crate::RadiantTemplate::compose`]), so no other material's
//! program changes. Only a drawer that has the opaque scene's depth can answer:
//! it says so with [`SCENE_DEPTH_TAG`]. In every other program (an opaque
//! surface, which the depth would only show itself, a shadow, a ray's hit, an
//! impostor's bake, the preview) nothing is behind the surface
//! ([`NOTHING_BEHIND`]), and a fade by the distance leaves it whole.

/// The call a material graph makes (the node's source): what the composition
/// looks for to append [`wgsl`].
pub const CALL: &str = "material_depth_behind(";

/// The comment a drawer's program carries on its `scene_depth` binding: the
/// opaque scene's depth (`texture_depth_2d`), at the resolution it draws at.
/// Such a program also declares `cameras`.
pub const SCENE_DEPTH_TAG: &str = "RADIANT_SCENE_DEPTH";

/// The distance (metres) where nothing is drawn behind the surface, the sky
/// included, or the drawer cannot tell: farther than any fade reaches.
pub const NOTHING_BEHIND: f32 = 1.0e6;

/// Whether a graph's WGSL reads what is behind the surface.
pub fn called_by(graph_wgsl: &str) -> bool {
    graph_wgsl.contains(CALL)
}

/// The function a graph calls, for a program that `reads_scene_depth` or not.
pub fn wgsl(reads_scene_depth: bool) -> String {
    let body = if reads_scene_depth {
        include_str!("../shaders/material_depth_behind.wgsl")
    } else {
        "fn material_depth_behind(frag_coord: vec4<f32>) -> f32 { return MATERIAL_NOTHING_BEHIND; }\n"
    };
    format!("const MATERIAL_NOTHING_BEHIND: f32 = {NOTHING_BEHIND:?};\n{body}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAPH: &str = "/*RADIANT_GRAPH_DECLARATIONS*/\nfn graph_fade(p: vec4<f32>) -> f32 { return material_depth_behind(p); }\n/*RADIANT_GRAPH_BODY*/\nalpha = graph_fade(input.clip_position);\n";
    const PLAIN: &str = "/*RADIANT_GRAPH_DECLARATIONS*/\n\n/*RADIANT_GRAPH_BODY*/\nalpha = 0.5;\n";

    fn composed(program: &str, graph: &str) -> String {
        let registry = crate::RadiantTemplateRegistry::new();
        let binding = crate::MaterialBindingConfig {
            mode: crate::MaterialBindingMode::BindingArray,
            max_textures: 4,
        };
        registry
            .get(crate::MATERIAL_CLASS_DEFAULT)
            .unwrap()
            .compose(program, graph, binding, &[])
    }

    /// Only a graph that asks gets the function, by the program's depth or as
    /// the constant, and no other program holds a trace of it.
    #[test]
    fn only_a_graph_that_reads_the_depth_behind_carries_it() {
        let tagged = format!("// {SCENE_DEPTH_TAG}\n");
        for program in ["", tagged.as_str()] {
            for graph in ["", PLAIN] {
                let source = composed(program, graph);
                assert!(!source.contains("material_depth_behind"));
                assert!(!source.contains("MATERIAL_NOTHING_BEHIND"));
            }
        }
        let define = format!("fn {CALL}");
        let without = composed("", GRAPH);
        assert_eq!(without.matches(&define).count(), 1);
        assert!(!without.contains("textureLoad(scene_depth"));
        let with = composed(&tagged, GRAPH);
        assert_eq!(with.matches(&define).count(), 1);
        assert!(with.contains("textureLoad(scene_depth"));
    }
}
