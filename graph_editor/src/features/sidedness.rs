//! A material's sidedness as a three-state choice: from the mesh (the graph
//! says nothing), on, off. It is the graph output's `double_sided` property,
//! shown in the Details panel and, for a selection of materials, as an asset
//! switch in the file manager. Writing it saves the graph, so the level shows
//! it at once; an editor showing the material takes the same choice on its
//! canvas, so its next save keeps it.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::{Path, PathBuf};

use materials_component::graph::{double_sided_set, DOUBLE_SIDED};
use plugin_editor_api::AssetSwitch;
use rust_i18n::t;
use serde_json::Value;

use crate::io::save_load::{decode, encode, GRAPH_SAVE_FILE_NAME};

/// The graph follows its source material (the mesh slot's surface).
pub(crate) const FROM_MESH: usize = 0;
pub(crate) const ON: usize = 1;
pub(crate) const OFF: usize = 2;

/// The names of the states, by index.
pub(crate) fn labels() -> Vec<String> {
    vec![
        t!("Sidedness.FromMesh").to_string(),
        t!("Sidedness.On").to_string(),
        t!("Sidedness.Off").to_string(),
    ]
}

/// The state of an output that says `set`.
pub(crate) fn state_of(set: Option<bool>) -> usize {
    match set {
        None => FROM_MESH,
        Some(true) => ON,
        Some(false) => OFF,
    }
}

/// The output property of `state`; `None` removes it.
pub(crate) fn property_of(state: usize) -> Option<Value> {
    match state {
        ON => Some(Value::Bool(true)),
        OFF => Some(Value::Bool(false)),
        _ => None,
    }
}

fn read_asset(graph_file: &Path) -> Result<crate::io::formats::ShaderAsset, String> {
    let text = engine_fs::virtual_fs::read_to_string(graph_file)
        .map_err(|error| format!("{}: {error:#}", graph_file.display()))?;
    decode(&text)
}

/// The state of the graph saved at `graph_file`.
pub(crate) fn read(graph_file: &Path) -> Result<usize, String> {
    read_asset(graph_file).map(|asset| state_of(double_sided_set(&asset.main_graph)))
}

/// Save `state` in the graph at `graph_file`, tell the editor showing it, and
/// drop the Problems entries it answers.
pub(crate) fn write(graph_file: &Path, state: usize) -> Result<(), String> {
    let mut asset = read_asset(graph_file)?;
    if state_of(double_sided_set(&asset.main_graph)) != state {
        let output = asset
            .main_graph
            .nodes
            .values_mut()
            .find(|node| node.node_type == "fragment_output")
            .ok_or_else(|| t!("Sidedness.NoOutput").to_string())?;
        match property_of(state) {
            Some(value) => output.properties.insert(DOUBLE_SIDED.into(), value),
            None => output.properties.remove(DOUBLE_SIDED),
        };
        let text = encode(&asset)?;
        engine_fs::virtual_fs::write_file_atomically(graph_file, text.as_bytes())
            .map_err(|error| format!("{}: {error:#}", graph_file.display()))?;
    }
    if let Some(folder) = graph_file.parent() {
        crate::ai_tools::set_live_sidedness(folder, state);
        if state != FROM_MESH {
            super::unstated_sidedness::resolve(folder);
        }
    }
    Ok(())
}

fn graph_file(asset: &Path) -> PathBuf {
    asset.join(GRAPH_SAVE_FILE_NAME)
}

/// The file manager's switch over `.material` assets.
pub struct DoubleSidedSwitch;

pub static DOUBLE_SIDED_SWITCH: DoubleSidedSwitch = DoubleSidedSwitch;

impl AssetSwitch for DoubleSidedSwitch {
    fn id(&self) -> &'static str {
        "pulsar.materials.double_sided"
    }

    fn title(&self) -> String {
        t!("Sidedness.Title").to_string()
    }

    fn choices(&self) -> Vec<String> {
        labels()
    }

    fn handles(&self, path: &Path) -> bool {
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("material"))
            && engine_fs::virtual_fs::exists(&graph_file(path)).unwrap_or(false)
    }

    fn get(&self, path: &Path) -> Result<usize, String> {
        read(&graph_file(path))
    }

    fn set(&self, path: &Path, state: usize) -> Result<(), String> {
        write(&graph_file(path), state)
    }
}

#[cfg(test)]
mod tests {
    use materials_component::graph::double_sided_set;

    use super::*;
    use crate::io::formats::ShaderAsset;

    fn material(dir: &Path) -> PathBuf {
        let definitions = crate::definitions::NodeDefinitions::load();
        let mut graph = graphy::GraphDescription::new("g");
        let definition = definitions
            .get_node_definition("fragment_output")
            .expect("output definition");
        graph.add_node(crate::profile::node_from_definition(
            definition,
            "output",
            graphy::Position::new(0.0, 0.0),
        ));
        let folder = dir.join("leaf.material");
        std::fs::create_dir_all(&folder).unwrap();
        let text = encode(&ShaderAsset::with_graph(graph)).unwrap();
        std::fs::write(folder.join(GRAPH_SAVE_FILE_NAME), text).unwrap();
        folder
    }

    /// The three states are three different graphs: "off" is written, "from
    /// the mesh" removes the property.
    #[test]
    fn each_state_is_saved_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let folder = material(dir.path());
        assert!(DOUBLE_SIDED_SWITCH.handles(&folder));
        assert_eq!(DOUBLE_SIDED_SWITCH.get(&folder), Ok(FROM_MESH));
        for (state, set) in [(ON, Some(true)), (OFF, Some(false)), (FROM_MESH, None)] {
            DOUBLE_SIDED_SWITCH.set(&folder, state).unwrap();
            assert_eq!(DOUBLE_SIDED_SWITCH.get(&folder), Ok(state));
            let asset = read_asset(&graph_file(&folder)).unwrap();
            assert_eq!(double_sided_set(&asset.main_graph), set);
        }
    }

    #[test]
    fn a_graph_without_an_output_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(GRAPH_SAVE_FILE_NAME);
        let graph = graphy::GraphDescription::new("g");
        let text = encode(&ShaderAsset::with_graph(graph)).unwrap();
        std::fs::write(&file, &text).unwrap();
        assert!(write(&file, ON).is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), text);
    }
}
