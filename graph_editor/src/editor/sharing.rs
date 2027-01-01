//! Live multi-user editing of the material: the graph and the shader metadata
//! replicate field by field. View state (pan, zoom, selection, preview mesh)
//! stays on this machine.

use std::path::PathBuf;

use gpui::*;
use graphy::GraphDescription;
use graphy_gpui::RemotePresence;
use serde_json::{json, Map, Value};
use ui::collab::{Peer, SharedModel};

use super::panel::ShaderEditorPanel;
use crate::io::formats::ShaderMetadata;
use crate::io::save_load::GRAPH_SAVE_FILE_NAME;

/// The fields that replicate.
pub(crate) const SHARED_FIELDS: &[&str] = &["main_graph/**", "shader_metadata/**"];

impl SharedModel for ShaderEditorPanel {
    fn shared_activity(
        &mut self,
        peers: Vec<(Peer, String)>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let peers = peers
            .into_iter()
            .filter_map(|(peer, what)| {
                Some(RemotePresence {
                    name: peer.name.to_string(),
                    color: peer.color,
                    state: serde_json::from_str(&what).ok()?,
                })
            })
            .collect();
        self.canvas
            .update(cx, |canvas, cx| canvas.set_peers(peers, cx));
    }

    fn shared_file(&self, _cx: &App) -> Option<PathBuf> {
        if self.file_loading || self.load_error.is_some() {
            return None;
        }
        self.current_material_path
            .as_ref()
            .map(|path| path.join(GRAPH_SAVE_FILE_NAME))
    }

    fn shared_snapshot(&self, cx: &App) -> Option<Value> {
        if self.file_loading || self.load_error.is_some() {
            return None;
        }
        let graph = graph_to_model(self.canvas.read(cx).graph())?;
        let mut metadata = self.meta.shader_metadata.clone();
        metadata.shader_model = self.shader_model.clone();
        Some(json!({
            "main_graph": graph,
            "shader_metadata": serde_json::to_value(metadata).ok()?,
        }))
    }

    fn shared_apply(&mut self, model: Value, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(metadata) = model
            .get("shader_metadata")
            .and_then(|m| serde_json::from_value::<ShaderMetadata>(m.clone()).ok())
        {
            self.shader_model = metadata.shader_model.clone();
            self.meta.shader_metadata = metadata;
        }
        if let Some(graph_model) = model.get("main_graph") {
            let old = self.canvas.read(cx).graph().clone();
            let new = graph_from_model(graph_model, &old);
            self.replace_graph_from_peer(&old, new, window, cx);
        }
        self.remote_dirty = true;
        self.peer_changes += 1;
        cx.notify();
    }
}

impl ShaderEditorPanel {
    /// Puts others' graph on the canvas, keeping the selection, the view and the
    /// undo history, and refreshes the inputs that show changed values.
    fn replace_graph_from_peer(
        &mut self,
        old: &GraphDescription,
        new: GraphDescription,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (nodes, comment_ids) = {
            let selection = &self.canvas.read(cx).controller().selection;
            let ids: Vec<String> = selection
                .comments
                .iter()
                .filter_map(|&i| old.comments.get(i).map(|c| c.id.clone()))
                .filter(|id| !id.is_empty())
                .collect();
            (selection.nodes.clone(), ids)
        };

        self.follow_graph_change(old, &new, window, cx);

        let comments: Vec<usize> = new
            .comments
            .iter()
            .enumerate()
            .filter(|(_, c)| comment_ids.contains(&c.id))
            .map(|(i, _)| i)
            .collect();
        self.canvas.update(cx, |canvas, cx| {
            canvas.merge_graph(new, cx);
            let nodes: Vec<String> = nodes
                .into_iter()
                .filter(|id| canvas.graph().nodes.contains_key(id))
                .collect();
            let selection = &mut canvas.controller_mut().selection;
            selection.nodes.extend(nodes);
            selection.comments.extend(comments);
        });
        if self
            .inline_pin
            .as_ref()
            .is_some_and(|(node, _)| !self.canvas.read(cx).graph().nodes.contains_key(node))
        {
            self.inline_pin = None;
        }
    }

    /// Brings what is typed into in step with a graph that changed under it,
    /// from `old` to `new`, so that leaving a field does not write its old text
    /// back: for others' edits, and for a step made by a tool.
    pub(super) fn follow_graph_change(
        &mut self,
        old: &GraphDescription,
        new: &GraphDescription,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Inputs showing a value that changed, a focused one too.
        for (key, input) in &self.detail_inputs {
            let (before, after) = (input_text(old, key), input_text(new, key));
            if let Some(after) = after.filter(|after| Some(after) != before.as_ref()) {
                input.update(cx, |input, cx| input.set_value_silent(after, window, cx));
            }
        }

        // The comment being renamed may have moved in the list, or be gone.
        if let Some(index) = self.editing_comment {
            let before = old.comments.get(index);
            let found = before.and_then(|before| {
                let at = if before.id.is_empty() {
                    (index < new.comments.len()).then_some(index)
                } else {
                    new.comments.iter().position(|c| c.id == before.id)
                };
                at.map(|i| (i, before.text != new.comments[i].text))
            });
            match found {
                Some((i, changed)) => {
                    self.editing_comment = Some(i);
                    if changed {
                        let text = new.comments[i].text.clone();
                        self.comment_input
                            .update(cx, |input, cx| input.set_value_silent(text, window, cx));
                    }
                }
                None => self.editing_comment = None,
            }
        }
    }
}

/// What the detail input `key` shows for `graph`.
fn input_text(graph: &GraphDescription, key: &str) -> Option<String> {
    if let Some(id) = key.strip_prefix("comment#") {
        return graph
            .comments
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.text.clone());
    }
    let (node, field) = key.split_once('#')?;
    let node = graph.nodes.get(node)?;
    let field = field.strip_prefix("prop:").unwrap_or(field);
    Some(match node.properties.get(field) {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    })
}

/// The graph with its connections keyed by the pin that takes only one, so that
/// two people wiring different pins both keep their wire, and of two wires into
/// one pin the newer wins.
fn graph_to_model(graph: &GraphDescription) -> Option<Value> {
    let mut model = serde_json::to_value(graph).ok()?;
    let mut connections = Map::new();
    for c in &graph.connections {
        // One string: a connection is never half one and half another.
        let text = serde_json::to_string(c).ok()?;
        connections.insert(c.slot_key(), Value::String(text));
    }
    model
        .as_object_mut()?
        .insert("connections".into(), Value::Object(connections));
    Some(model)
}

/// [`graph_to_model`] read back over `current`, whose connection order is kept.
fn graph_from_model(model: &Value, current: &GraphDescription) -> GraphDescription {
    let mut graph = current.clone();
    if let Some(metadata) = model
        .get("metadata")
        .and_then(|m| serde_json::from_value(m.clone()).ok())
    {
        graph.metadata = metadata;
    }

    graph.nodes.clear();
    for (id, node) in model
        .get("nodes")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
    {
        // A node without its id was removed while a field of it was written.
        if node.get("id").is_none() {
            continue;
        }
        if let Some(node) = serde_json::from_value(node.clone())
            .ok()
            .or_else(|| current.nodes.get(id).cloned())
        {
            graph.nodes.insert(id.clone(), node);
        }
    }

    let empty = Map::new();
    let mut wires: Map<String, Value> = model
        .get("connections")
        .and_then(Value::as_object)
        .unwrap_or(&empty)
        .clone();
    let mut texts: Vec<Value> = current
        .connections
        .iter()
        .filter_map(|c| wires.remove(&c.slot_key()))
        .collect();
    texts.extend(wires.into_iter().map(|(_, text)| text));
    graph.connections = texts
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|text| serde_json::from_str(text).ok())
        .collect();
    let nodes = &graph.nodes;
    graph
        .connections
        .retain(|c| nodes.contains_key(&c.source_node) && nodes.contains_key(&c.target_node));

    graph.comments = model
        .get("comments")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|c| serde_json::from_value(c.clone()).ok())
        .collect();
    graph.zip_ties = model
        .get("zip_ties")
        .and_then(|z| serde_json::from_value(z.clone()).ok())
        .unwrap_or_default();
    graph
}
