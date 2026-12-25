//! The colour of the light a thin surface (a leaf) lets through, where a
//! material graph gives it one: the graph node `light_through`, a base colour
//! with the colour beside it. Without the node the light takes the base colour.
//!
//! The node hands the base colour on and notes the other for the surface
//! ([`crate::radiant::GRAPH_LIGHT_THROUGH_BODY`]), so the colour can be a
//! texture, a constant or any maths of the graph, in every stage that
//! evaluates the material (raster, a ray's hit, an impostor's bake). The WGSL is
//! in a program only where its graph calls [`CALL`]
//! ([`crate::RadiantTemplate::compose`]): no other material's program changes.

/// The call a material graph makes (the node's source).
pub const CALL: &str = "material_light_through(";

/// The function a graph calls and what it notes, set before the graph runs.
pub const WGSL: &str = "\
var<private> material_graph_light_through: vec3<f32> = vec3<f32>(0.0);
fn material_light_through(base_color: vec4<f32>, light_through: vec4<f32>) -> vec4<f32> {
    material_graph_light_through = max(light_through.rgb, vec3<f32>(0.0));
    return base_color;
}
";

/// Whether a graph's WGSL gives the light through a colour of its own.
pub fn called_by(graph_wgsl: &str) -> bool {
    graph_wgsl.contains(CALL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MaterialBindingConfig, MaterialBindingMode};

    const LEAF: &str = "/*RADIANT_GRAPH_DECLARATIONS*/\nfn graph_leaf(c: vec4<f32>) -> vec4<f32> { return material_light_through(c, vec4<f32>(0.3, 0.5, 0.1, 1.0)); }\n/*RADIANT_GRAPH_BODY*/\nalbedo = graph_leaf(albedo);\n";

    fn compose(graph: &str) -> String {
        let registry = crate::RadiantTemplateRegistry::new();
        let template = registry
            .get(crate::material::MATERIAL_CLASS_DEFAULT)
            .unwrap();
        crate::compute::kernel_source(
            &crate::compute::MaterialKernel {
                label: "test",
                program: "",
                entry: "main",
                snippets: &[],
                points: "",
                point_snippets: &[],
                variants: &[],
            },
            template,
            graph,
            MaterialBindingConfig {
                mode: MaterialBindingMode::BindingArray,
                max_textures: 256,
            },
        )
    }

    #[test]
    fn only_a_graph_with_the_node_carries_it() {
        assert!(compose(LEAF).contains("fn material_light_through("));
        assert!(!compose("albedo = vec4<f32>(1.0);").contains("material_light_through"));
        assert!(!compose("").contains("material_graph_light_through"));
    }

    /// The colour noted is the one the surface's light through takes, and both
    /// bodies bound it by energy.
    #[test]
    fn the_surface_takes_the_colour_noted() {
        let own = crate::radiant::GRAPH_LIGHT_THROUGH_BODY;
        assert!(own.contains("surface_transmission_bound(albedo.rgb, material_graph_light_through"));
        assert!(!crate::radiant::GRAPH_TRANSMISSION_BODY.contains("material_graph_light_through"));
        assert!(WGSL.contains(CALL));
    }
}
