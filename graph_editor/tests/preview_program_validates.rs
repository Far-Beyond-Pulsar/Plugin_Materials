//! The graph editor's Compile button builds the graph's preview program and validates it with naga. These
//! graphs, shaped like ones people build (a texture sample, a noise node, both blended into base color),
//! must pass it: a failure here is the Compile button failing for the user.

use psgc::{
    get_shader_nodes, Connection, ConnectionType, DataType, GraphDescription, NodeInstance, Pin, PinInstance,
    PinType, Position, TypeInfo,
};
use std::path::Path;

fn node(id: &str, kind: &str) -> NodeInstance {
    let meta = get_shader_nodes()
        .into_iter()
        .find(|meta| meta.name == kind)
        .unwrap_or_else(|| panic!("no shader node named {kind}"));
    let mut node = NodeInstance::new(id, kind, Position { x: 0.0, y: 0.0 });
    for param in meta.params {
        node.inputs.push(PinInstance::new(
            &param.name,
            Pin::new(&param.name, &param.name, DataType::Data(TypeInfo::new(&param.param_type)), PinType::Input),
        ));
    }
    node
}

fn texture(id: &str, file: &str) -> NodeInstance {
    let mut node = node(id, "sample_texture");
    node.properties.insert("texture".into(), serde_json::json!(file));
    node
}

fn connect(graph: &mut GraphDescription, from: &str, to: &str, pin: &str) {
    graph.add_connection(Connection::new(from, "result", to, pin, ConnectionType::Data));
}

/// The program the Compile button validates, and naga's verdict on it.
fn validated(graph: &GraphDescription) -> Result<String, String> {
    let preview = materials_component::graph_preview::compile_graph(graph, Path::new("."))?;
    let source = materials_component::preview_program::program_source(&preview)?;
    let module = naga::front::wgsl::parse_str(&source)
        .map_err(|error| format!("parse: {}", error.emit_to_string(&source)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|error| format!("validate: {error:?}"))?;
    Ok(preview.snippet)
}

fn assert_validates(name: &str, graph: &GraphDescription) -> String {
    validated(graph).unwrap_or_else(|error| {
        let head: Vec<&str> = error.lines().take(12).collect();
        panic!("{name}: the preview program does not validate:\n{}", head.join("\n"))
    })
}

fn with_output() -> GraphDescription {
    let mut graph = GraphDescription::new("graph");
    graph.add_node(node("out", "fragment_output"));
    graph.add_node(node("uv", "frag_uv"));
    graph
}

#[test]
fn a_texture_sample_validates() {
    let mut graph = with_output();
    graph.add_node(texture("t", "test.png"));
    connect(&mut graph, "uv", "t", "uv");
    connect(&mut graph, "t", "out", "base_color");
    let snippet = assert_validates("texture -> base_color", &graph);
    // The texture is read at its ordinal in the viewer's own table, and the
    // unassigned fields read the white slot: each statement assigns a field.
    assert!(snippet.contains("material_graph_sample(0u,"), "{snippet}");
    assert!(
        snippet.contains("graph_material.tex_base_color = material_graph_texture_slot(0u);"),
        "{snippet}"
    );
    assert!(!snippet.contains("graph_0u"), "an assignment target was rewritten: {snippet}");
}

#[test]
fn a_graph_without_textures_validates() {
    let mut graph = with_output();
    graph.add_node(node("p", "perlin_texture_2d"));
    connect(&mut graph, "uv", "p", "uv");
    connect(&mut graph, "p", "out", "base_color");
    assert_validates("perlin texture -> base_color", &graph);
}

#[test]
fn a_perlin_noise_node_with_nothing_connected_validates() {
    let mut graph = with_output();
    graph.add_node(node("p", "perlin_texture_2d"));
    connect(&mut graph, "p", "out", "base_color");
    assert_validates("perlin texture (defaults) -> base_color", &graph);
}

#[test]
fn a_scalar_perlin_node_validates_on_a_scalar_pin() {
    let mut graph = with_output();
    graph.add_node(node("p", "perlin_2d"));
    connect(&mut graph, "uv", "p", "p");
    connect(&mut graph, "p", "out", "roughness");
    assert_validates("perlin_2d -> roughness", &graph);
}

#[test]
fn a_texture_blended_with_noise_validates() {
    let mut graph = with_output();
    graph.add_node(texture("t", "test.png"));
    graph.add_node(node("p", "perlin_texture_2d"));
    graph.add_node(node("mix", "color_lerp"));
    connect(&mut graph, "uv", "t", "uv");
    connect(&mut graph, "uv", "p", "uv");
    connect(&mut graph, "t", "mix", "a");
    connect(&mut graph, "p", "mix", "b");
    connect(&mut graph, "mix", "out", "base_color");
    assert_validates("lerp(texture, perlin) -> base_color", &graph);
}

#[test]
fn a_texture_and_noise_on_different_outputs_validate() {
    let mut graph = with_output();
    graph.add_node(texture("t", "test.png"));
    graph.add_node(node("p", "perlin_texture_2d"));
    connect(&mut graph, "uv", "t", "uv");
    connect(&mut graph, "uv", "p", "uv");
    connect(&mut graph, "t", "out", "base_color");
    connect(&mut graph, "p", "out", "emissive_color");
    assert_validates("texture -> base_color, perlin -> emissive", &graph);
}

#[test]
fn two_textures_use_their_own_ordinals() {
    let mut graph = with_output();
    graph.add_node(texture("a", "a.png"));
    graph.add_node(texture("b", "b.png"));
    graph.add_node(node("mix", "color_lerp"));
    connect(&mut graph, "uv", "a", "uv");
    connect(&mut graph, "uv", "b", "uv");
    connect(&mut graph, "a", "mix", "a");
    connect(&mut graph, "b", "mix", "b");
    connect(&mut graph, "mix", "out", "base_color");
    let snippet = assert_validates("lerp(texture, texture) -> base_color", &graph);
    assert!(snippet.contains("material_graph_sample(0u,") && snippet.contains("material_graph_sample(1u,"), "{snippet}");
}

/// Every node that yields a value, alone on the fragment output's first pin of its type (the editor connects
/// only equal types) with its inputs at their defaults: the preview program must validate for each.
#[test]
fn every_value_node_validates_alone_on_a_pin_of_its_type() {
    let output = get_shader_nodes().into_iter().find(|meta| meta.name == "fragment_output").unwrap();
    let mut failures = Vec::new();
    let mut tried = 0;
    for meta in get_shader_nodes() {
        let name = meta.name.to_string();
        if name.contains("output") || name == "frag_uv" || name.starts_with("sample_texture") {
            continue;
        }
        let Some(return_type) = meta.return_type.as_ref().map(|ty| ty.type_string.clone()) else {
            continue;
        };
        let Some(pin) = output.params.iter().find(|param| param.param_type == return_type).map(|p| p.name.clone())
        else {
            continue;
        };
        let mut graph = with_output();
        graph.add_node(node("n", &name));
        connect(&mut graph, "n", "out", &pin);
        tried += 1;
        if let Err(error) = validated(&graph) {
            failures.push(format!("{name}: {}", error.lines().next().unwrap_or("")));
        }
    }
    println!("nodes tried: {tried}, failed: {}", failures.len());
    for failure in &failures {
        println!("  FAIL {failure}");
    }
    assert!(tried > 20, "the node list was not found ({tried})");
    let failed: Vec<String> = failures.iter().map(|f| f.split(':').next().unwrap().to_string()).collect();
    let mut expected: Vec<String> = KNOWN_BROKEN.iter().map(|name| name.to_string()).collect();
    expected.sort();
    let mut failed_sorted = failed.clone();
    failed_sorted.sort();
    assert_eq!(
        failed_sorted, expected,
        "the nodes that fail changed. A node that now validates comes off KNOWN_BROKEN; one that newly fails is a regression:\n{}",
        failures.join("\n")
    );
}

/// Nodes that do not yet validate alone with their inputs at their defaults. This list only shrinks.
///
/// - `pow`, `divide`, `modulo`, `normalize`: naga evaluates the unconnected defaults (zeros) at compile
///   time ("Divide operation overflowed", "argument is out of valid range"), so a bare node is a
///   compile error until its inputs are set. Their defaults should be neutral (a divisor of 1, ...).
/// - `lerp`, `smoothstep`: a default argument does not convert to a concrete type ("failed to convert
///   expression to a concrete type").
/// - `camera_vector`, `object_position`: read `uniforms`, which a material graph's program does not have.
const KNOWN_BROKEN: [&str; 8] = [
    "pow",
    "divide",
    "modulo",
    "normalize",
    "lerp",
    "smoothstep",
    "camera_vector",
    "object_position",
];
