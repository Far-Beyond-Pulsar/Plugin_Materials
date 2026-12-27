//! The graph editor's Compile button builds the graph's preview program and validates it with naga. These
//! graphs, shaped like ones people build (a texture sample, a noise node, both blended into base color),
//! must pass it: a failure here is the Compile button failing for the user.

use psgc::{
    get_shader_nodes, Connection, ConnectionType, DataType, GraphDescription, NodeInstance, Pin,
    PinInstance, PinType, Position, TypeInfo,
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
            Pin::new(
                &param.name,
                &param.name,
                DataType::Data(TypeInfo::new(&param.param_type)),
                PinType::Input,
            ),
        ));
    }
    node
}

fn texture(id: &str, file: &str) -> NodeInstance {
    let mut node = node(id, "sample_texture");
    node.properties
        .insert("texture".into(), serde_json::json!(file));
    node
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

/// The program the Compile button validates, and naga's verdict on it.
fn validated(graph: &GraphDescription) -> Result<String, String> {
    let preview = materials_component::graph_preview::compile_graph(graph, Path::new("."))?;
    let source = materials_component::preview_program::program_source(&preview)?;
    let module = naga::front::wgsl::parse_str(&source)
        .map_err(|error| format!("parse: {}", error.emit_to_string(&source)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("validate: {error:?}"))?;
    Ok(preview.snippet)
}

fn assert_validates(name: &str, graph: &GraphDescription) -> String {
    validated(graph).unwrap_or_else(|error| {
        let head: Vec<&str> = error.lines().take(12).collect();
        panic!(
            "{name}: the preview program does not validate:\n{}",
            head.join("\n")
        )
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
    // The texture is read at its ordinal in the viewer's own table: the
    // preview keeps no texture list.
    assert!(snippet.contains("material_graph_sample(0u,"), "{snippet}");
    assert!(!snippet.contains("material_graph_texture("), "{snippet}");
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
    assert!(
        snippet.contains("material_graph_sample(0u,")
            && snippet.contains("material_graph_sample(1u,"),
        "{snippet}"
    );
}

/// Every node that yields a value, with its inputs at their defaults, reaches the fragment output and
/// the preview program must validate for each. A node whose type has an output pin sits alone on the
/// first pin of its type (the editor connects only equal types); any other goes through the first
/// node that takes its type and returns an output pin's type (a conversion, or a consumer such as
/// `vec2_to_vec4`); a node with textures takes one for each.
#[test]
fn every_value_node_validates_alone_on_a_pin_of_its_type() {
    let nodes = get_shader_nodes();
    let output = nodes
        .iter()
        .find(|meta| meta.name == "fragment_output")
        .unwrap();
    let pin_of = |ty: &str| {
        output
            .params
            .iter()
            .find(|param| param.param_type == ty)
            .map(|p| p.name.clone())
    };
    let mut failures = Vec::new();
    let mut uncovered = Vec::new();
    let mut tried = 0;
    for meta in &nodes {
        let name = meta.name.to_string();
        if name.contains("output") || name == "frag_uv" {
            continue;
        }
        let Some(return_type) = meta.return_type.as_ref().map(|ty| ty.type_string.clone()) else {
            uncovered.push(format!("{name} (no return type)"));
            continue;
        };
        let mut graph = with_output();
        let mut subject = node("n", &name);
        for param in meta
            .params
            .iter()
            .filter(|param| param.param_type == "TextureSrc")
        {
            subject
                .properties
                .insert(param.name.to_string(), serde_json::json!("test.png"));
        }
        graph.add_node(subject);
        if let Some(pin) = pin_of(&return_type) {
            connect(&mut graph, "n", "out", &pin);
        } else {
            // The first node that takes this type and returns what an output pin takes.
            let consumer = nodes.iter().find_map(|consumer| {
                let pin = pin_of(&consumer.return_type.as_ref()?.type_string)?;
                let param = consumer
                    .params
                    .iter()
                    .find(|param| param.param_type == return_type)?;
                (consumer.name != name && !consumer.name.contains("output"))
                    .then(|| (consumer.name.to_string(), param.name.clone(), pin))
            });
            let Some((consumer, param, pin)) = consumer else {
                uncovered.push(format!("{name} (returns {return_type}, nothing takes it)"));
                continue;
            };
            graph.add_node(node("c", &consumer));
            connect(&mut graph, "n", "c", &param);
            connect(&mut graph, "c", "out", &pin);
        }
        tried += 1;
        if let Err(error) = validated(&graph) {
            failures.push(format!("{name}: {}", error.lines().next().unwrap_or("")));
        }
    }
    println!("nodes tried: {tried}, failed: {}", failures.len());
    for failure in &failures {
        println!("  FAIL {failure}");
    }
    for node in &uncovered {
        println!("  NOT COVERED {node}");
    }
    assert!(tried > 20, "the node list was not found ({tried})");
    assert!(
        failures.is_empty(),
        "nodes whose preview program does not validate:\n{}",
        failures.join("\n")
    );
    let mut uncovered_names: Vec<&str> = uncovered
        .iter()
        .map(|n| n.split(' ').next().unwrap())
        .collect();
    uncovered_names.sort();
    assert_eq!(
        uncovered_names,
        UNCOVERED,
        "the nodes the sweep cannot reach changed:\n{}",
        uncovered.join("\n")
    );
}

/// Nodes the sweep cannot place on the output (no value, or no node takes their type). This list only shrinks.
const UNCOVERED: [&str; 0] = [];

/// A graph with `kind` alone on the first output pin of its type.
fn alone(kind: &str, pin: &str) -> GraphDescription {
    let mut graph = with_output();
    graph.add_node(node("n", kind));
    connect(&mut graph, "n", "out", pin);
    graph
}

/// The nodes whose zero defaults the compiler used to evaluate away, or whose default had no concrete
/// type, or that read what the program did not have, each validate with every input at its default.
#[test]
fn the_nodes_that_once_failed_alone_validate() {
    for (kind, pin) in [
        ("pow", "roughness"),
        ("divide", "roughness"),
        ("modulo", "roughness"),
        ("lerp", "roughness"),
        ("smoothstep", "roughness"),
        ("normalize", "normal"),
        ("camera_vector", "normal"),
        ("object_position", "normal"),
    ] {
        assert_validates(kind, &alone(kind, pin));
    }
}

#[test]
fn neutral_defaults_apply_only_to_unset_inputs() {
    // Unset: a divisor, a modulus and an exponent of 1, a normalize along +Z.
    assert!(assert_validates("divide", &alone("divide", "roughness")).contains("(f32(1"));
    assert!(assert_validates("modulo", &alone("modulo", "roughness")).contains("(f32(1"));
    assert!(assert_validates("pow", &alone("pow", "roughness")).contains("pow((f32(0.0)), (f32(1"));
    assert!(assert_validates("normalize", &alone("normalize", "normal"))
        .contains("vec3<f32>(0.0, 0.0, 1.0)"));

    // Set by the user, zero included: the value is the user's, never the neutral one.
    let mut graph = alone("divide", "roughness");
    graph
        .nodes
        .get_mut("n")
        .unwrap()
        .properties
        .insert("b".into(), serde_json::json!(0.0));
    let snippet = materials_component::graph_preview::compile_graph(&graph, Path::new("."))
        .unwrap()
        .snippet;
    assert!(
        snippet.contains("/ (f32(0"),
        "an explicit zero divisor was replaced: {snippet}"
    );
    // A text field's blank value is unset, not zero.
    graph
        .nodes
        .get_mut("n")
        .unwrap()
        .properties
        .insert("b".into(), serde_json::json!(""));
    let snippet = materials_component::graph_preview::compile_graph(&graph, Path::new("."))
        .unwrap()
        .snippet;
    assert!(snippet.contains("/ (f32(1"), "{snippet}");
}

/// A connected input is the connection, whatever its default: the divisor here is the multiply's result.
#[test]
fn a_connected_input_ignores_the_default() {
    let mut graph = alone("divide", "roughness");
    graph.add_node(node("m", "multiply"));
    connect(&mut graph, "m", "n", "b");
    let snippet = assert_validates("divide by a node", &graph);
    // The multiply's own unset factor is a 1.
    assert!(snippet.contains("/ (node_m_result)"), "{snippet}");
}

#[test]
fn the_camera_and_object_nodes_read_the_programs_own_inputs() {
    let snippet = assert_validates("camera_vector", &alone("camera_vector", "normal"));
    assert!(snippet.contains("camera_pos"), "{snippet}");
    assert!(!snippet.contains("uniforms"), "{snippet}");
}
