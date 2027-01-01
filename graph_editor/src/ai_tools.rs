use anyhow::{anyhow, Result};

use graphy::core::GraphComment;
use graphy::ConnectionType;
use graphy::{Connection, GraphDescription, NodeInstance, PinInstance, Position};
use plugin_editor_api::{AiToolDefinition, PluginError};
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tool_registry::{PluginToolRegistry, ToolContext, ToolRegistry};
use tool_registry_macros::tool;
use tracing::debug;
use ui_common::ui_call::Job;

use crate::definitions::NodeDefinitions;

#[derive(Clone)]
struct AiSession {
    file_key: PathBuf,
    graph: GraphDescription,
    dirty: bool,
}

#[derive(Default)]
struct RuntimeState {
    active_file: Option<PathBuf>,
    sessions: HashMap<PathBuf, AiSession>,
}

static STATE: OnceLock<Mutex<RuntimeState>> = OnceLock::new();
thread_local! {
    static REQUESTED_FILE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// The file the call running on this thread names.
struct RequestedFileScope(Option<PathBuf>);

impl RequestedFileScope {
    fn enter(file_path: &Path) -> Self {
        let requested = session_key(file_path);
        Self(REQUESTED_FILE.with(|slot| slot.replace(Some(requested))))
    }
}

impl Drop for RequestedFileScope {
    fn drop(&mut self) {
        REQUESTED_FILE.with(|slot| slot.replace(self.0.take()));
    }
}

/// What a finished save left: the file holds the material, and
/// `unsaved_changes` says whether the editor holds changes that it does not.
#[derive(Clone, Debug)]
pub(crate) struct Saved {
    pub unsaved_changes: bool,
}

/// How a save ended, or why it did not save.
pub(crate) type SaveOutcome = Result<Saved, String>;

/// Where the outcome of a save that has begun arrives.
pub(crate) type SaveWait = mpsc::Receiver<SaveOutcome>;

/// What is asked of the editor showing a material. Called on the UI thread.
pub(crate) trait LiveCanvas {
    /// The graph the canvas shows.
    fn read(&mut self) -> Result<GraphDescription, String>;
    /// Make the canvas's graph `after`, as one undo step, if the canvas still
    /// shows `before`, the graph the edit was made on.
    fn apply(
        &mut self,
        before: &GraphDescription,
        after: GraphDescription,
    ) -> Result<GraphDescription, String>;
    /// Take a sidedness saved outside the editor (`features::sidedness`).
    fn set_sidedness(&mut self, state: usize);
    /// Start the editor's own Save.
    fn save(&mut self) -> Result<SaveWait, String>;
}

/// A request in the editor's queue. A call that gives up takes it back, so
/// that it does nothing later ([`ui_common::ui_call::request`]).
pub(crate) type LiveJob = Job<Box<dyn LiveCanvas>>;

/// How long a tool waits: for the editor to take and answer a request (or for
/// the edit before it), and for a save to end.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub editor: Duration,
    pub save: Duration,
}

thread_local! {
    static LIMITS: Cell<Limits> = const {
        Cell::new(Limits {
            editor: Duration::from_secs(10),
            save: Duration::from_secs(60),
        })
    };
}

fn limits() -> Limits {
    LIMITS.with(Cell::get)
}

/// Shorter limits for the calls made on this thread.
#[cfg(test)]
pub(crate) fn set_limits(limits: Limits) {
    LIMITS.with(|slot| slot.set(limits));
}

/// Have the editor behind `route` do `work`, within the editor limit.
fn ask<R: Send + 'static>(
    route: &smol::channel::Sender<LiveJob>,
    work: impl FnOnce(&mut dyn LiveCanvas) -> Result<R, String> + Send + 'static,
) -> Result<R> {
    let (job, request) =
        ui_common::ui_call::request(move |canvas: &mut Box<dyn LiveCanvas>| work(canvas.as_mut()));
    // Unbounded, so this never waits.
    route
        .send_blocking(job)
        .map_err(|_| anyhow!("The material editor is no longer available"))?;
    request
        .wait(limits().editor)
        .map_err(|error| anyhow!("The material editor did not answer: {error}"))?
        .map_err(|error| anyhow!("{error}"))
}

/// The editors showing each material, by registration; the last one answers.
type LiveEditors = HashMap<PathBuf, Vec<(u64, smol::channel::Sender<LiveJob>)>>;

fn live_editors() -> std::sync::MutexGuard<'static, LiveEditors> {
    static LIVE: OnceLock<Mutex<LiveEditors>> = OnceLock::new();
    LIVE.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The editor that answers for the material `key`, if it is still there.
fn editor_of(key: &Path) -> Option<smol::channel::Sender<LiveJob>> {
    let editors = live_editors();
    let (_, route) = editors.get(key)?.last()?;
    (!route.is_closed()).then(|| route.clone())
}

/// Held by the editor the tools reach a material through. Dropped with it: the
/// material's session goes too, so a closed tab is not edited and then lost.
pub(crate) struct LiveEditor {
    key: PathBuf,
    id: u64,
}

impl Drop for LiveEditor {
    fn drop(&mut self) {
        {
            let mut editors = live_editors();
            let Some(routes) = editors.get_mut(&self.key) else {
                return;
            };
            routes.retain(|(id, _)| *id != self.id);
            if !routes.is_empty() {
                return;
            }
            editors.remove(&self.key);
        }
        if let Ok(mut guard) = state().lock() {
            guard.sessions.remove(&self.key);
            if guard.active_file.as_ref() == Some(&self.key) {
                guard.active_file = None;
            }
        }
    }
}

/// Route the tools' reads and edits of the material `key` ([`session_key`]) to
/// the editor showing it. Never touches the disk, so the UI thread may call it.
pub(crate) fn register_live_editor(key: PathBuf) -> (LiveEditor, smol::channel::Receiver<LiveJob>) {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (sender, receiver) = smol::channel::unbounded();
    live_editors()
        .entry(key.clone())
        .or_default()
        .push((id, sender));
    (LiveEditor { key, id }, receiver)
}

/// Tell the editor showing the material in `folder`, if one is, that its
/// saved sidedness is now `state`.
pub(crate) fn set_live_sidedness(folder: &Path, state: usize) {
    if let Some(editor) = editor_of(&session_key(folder)) {
        // Nobody waits for this one, so it is never taken back.
        let (job, _) = ui_common::ui_call::request(move |canvas: &mut Box<dyn LiveCanvas>| {
            canvas.set_sidedness(state)
        });
        // Unbounded, so this never waits for the UI thread; a closed editor
        // is not an error.
        let _ = editor.try_send(job);
    }
}

/// A material an editor is still reading, or could not read.
struct PendingRead {
    id: u64,
    /// As the editor was given it: listing it must not ask the disk.
    folder: PathBuf,
    failed: Option<String>,
}

fn pending_reads() -> std::sync::MutexGuard<'static, Vec<PendingRead>> {
    static PENDING: Mutex<Vec<PendingRead>> = Mutex::new(Vec::new());
    PENDING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Held by an editor from the moment it starts reading its material until the
/// tools can reach its canvas. Tool calls made meanwhile are refused: they
/// would see an empty graph, and the read would replace what they changed.
/// Dropped with the editor, so a closed one refuses nothing.
pub(crate) struct PendingLoad(u64);

impl PendingLoad {
    pub(crate) fn begin(folder: PathBuf) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        pending_reads().push(PendingRead {
            id,
            folder,
            failed: None,
        });
        Self(id)
    }

    /// The read ended without a material: calls stay refused, saying why.
    pub(crate) fn failed(&self, error: &str) {
        if let Some(read) = pending_reads().iter_mut().find(|read| read.id == self.0) {
            read.failed = Some(error.to_owned());
        }
    }
}

impl Drop for PendingLoad {
    fn drop(&mut self) {
        pending_reads().retain(|read| read.id != self.0);
    }
}

/// Refuse a call for a material that is not on a canvas yet. A call that
/// names no material would go to whichever one is open, which need not be the
/// one being opened, so any load in progress refuses it.
fn refuse_while_loading(requested: &Path) -> Result<()> {
    // Copied out: the UI thread takes this lock, and the keys ask the disk.
    let pending: Vec<(PathBuf, Option<String>)> = pending_reads()
        .iter()
        .map(|read| (read.folder.clone(), read.failed.clone()))
        .collect();
    let named = names_a_material(requested);
    for (folder, failed) in pending {
        if named && comparable(&session_key(&folder)) != comparable(requested) {
            continue;
        }
        match failed {
            None => {
                return Err(anyhow!(
                    "The material {} is still loading. Nothing was read or changed; retry the call in a moment.",
                    folder.display()
                ))
            }
            // Another editor of the same material may have read it.
            Some(error) if named => {
                let key = state()
                    .lock()
                    .map_err(|_| anyhow!("AI session state lock poisoned"))
                    .map(|guard| resolve_session_key(&guard, requested))?;
                if key.and_then(|key| editor_of(&key)).is_none() {
                    return Err(anyhow!(
                        "The material {} could not be loaded: {error}. Nothing was read or changed; fix the file, then close and reopen its editor.",
                        folder.display()
                    ));
                }
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// The material the call is for and the editor showing it.
fn open_editor() -> Result<(PathBuf, smol::channel::Sender<LiveJob>)> {
    let requested = {
        let guard = state()
            .lock()
            .map_err(|_| anyhow!("AI session state lock poisoned"))?;
        requested_file(&guard)?
    };
    refuse_while_loading(&requested)?;
    // Without an editor there is nothing to read, and an edit would be lost.
    let guard = state()
        .lock()
        .map_err(|_| anyhow!("AI session state lock poisoned"))?;
    let key =
        resolve_session_key(&guard, &requested).ok_or_else(|| not_open(&guard, &requested))?;
    let route = editor_of(&key).ok_or_else(|| {
        anyhow!(
            "No material editor is showing {}. Open it with editor_open_file first.",
            key.display()
        )
    })?;
    Ok((key, route))
}

/// Copy the canvas into the session, so a call sees what the editor shows.
/// Neither lock is held while the UI thread answers. Returns the material the
/// call is for, so it stays that one for the rest of the call.
fn refresh_session() -> Result<PathBuf> {
    let (key, route) = open_editor()?;
    let graph = ask(&route, |canvas| canvas.read())?;
    if let Some(session) = state()
        .lock()
        .map_err(|_| anyhow!("AI session state lock poisoned"))?
        .sessions
        .get_mut(&key)
    {
        session.graph = graph;
    }
    Ok(key)
}

/// Put `after`, the session's graph as a tool just edited it from `before`, on
/// the canvas. `Ok` means the editor applied it.
fn publish_session(key: &Path, before: GraphDescription, after: GraphDescription) -> Result<()> {
    let route = editor_of(key).ok_or_else(|| {
        anyhow!(
            "The editor of {} closed: the edit was not applied.",
            key.display()
        )
    })?;
    ask(&route, move |canvas| {
        canvas
            .apply(&before, after)
            .map_err(|error| format!("Could not apply the edit: {error}"))
    })?;
    Ok(())
}

fn state() -> &'static Mutex<RuntimeState> {
    STATE.get_or_init(|| Mutex::new(RuntimeState::default()))
}

/// The key a material's session and editor are known by: its folder, as the
/// file system spells it. Asks the disk, so never on the UI thread.
pub(crate) fn session_key(file_path: &Path) -> PathBuf {
    let candidate = if file_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "shader_graph_save.json")
    {
        file_path.parent().unwrap_or(file_path).to_path_buf()
    } else {
        file_path.to_path_buf()
    };

    engine_fs::virtual_fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.to_path_buf())
}

/// Make `graph` the session of the material `key` ([`session_key`]) and the
/// active one. Never touches the disk.
pub(crate) fn upsert_session(key: PathBuf, graph: GraphDescription) {
    if let Ok(mut guard) = state().lock() {
        guard.active_file = Some(key.clone());
        guard.sessions.insert(
            key.clone(),
            AiSession {
                file_key: key,
                graph,
                dirty: false,
            },
        );
    }
}

fn set_active_file(file_path: &Path) {
    if let Ok(mut guard) = state().lock() {
        // A call that names no open material (the MCP server's placeholder
        // path) must not replace the editor the user last worked in.
        if let Some(key) = resolve_session_key(&guard, file_path) {
            guard.active_file = Some(key);
        }
    }
}

fn resolve_session_key(guard: &RuntimeState, requested: &Path) -> Option<PathBuf> {
    let requested = session_key(requested);
    if guard.sessions.contains_key(&requested) {
        return Some(requested);
    }
    // The same folder spelled differently (verbatim prefix, separators, case).
    let wanted = comparable(&requested);
    if let Some(key) = guard.sessions.keys().find(|key| comparable(key) == wanted) {
        return Some(key.clone());
    }
    // Another material must not stand in for the one the call names.
    if names_a_material(&requested) {
        return None;
    }

    // No material named: the last one opened or used, or the only one.
    if let Some(active) = guard.active_file.as_ref() {
        if guard.sessions.contains_key(active) {
            return Some(active.clone());
        }
    }

    if guard.sessions.len() == 1 {
        return guard.sessions.keys().next().cloned();
    }

    None
}

fn comparable(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    let text = text.strip_prefix("//?/").unwrap_or(&text);
    let text = text.trim_end_matches('/');
    if cfg!(windows) {
        text.to_lowercase()
    } else {
        text.to_string()
    }
}

/// Whether `path` (a [`session_key`]) is a material, not a placeholder.
fn names_a_material(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("material"))
}

fn not_open(guard: &RuntimeState, requested: &Path) -> anyhow::Error {
    let open = guard
        .sessions
        .keys()
        .map(|key| key.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    anyhow!(
        "Material graph is not open in editor: {}. Open materials: [{}]. Open it with editor_open_file first.",
        requested.display(),
        open
    )
}

fn requested_file(guard: &RuntimeState) -> Result<PathBuf> {
    REQUESTED_FILE
        .with(|slot| slot.borrow().clone())
        .or_else(|| guard.active_file.clone())
        .ok_or_else(|| anyhow!("No material is open. Open one with editor_open_file first."))
}

fn with_session<R>(f: impl FnOnce(&AiSession) -> Result<R>) -> Result<R> {
    let key = refresh_session()?;
    let guard = state()
        .lock()
        .map_err(|_| anyhow!("AI session state lock poisoned"))?;
    let session = guard
        .sessions
        .get(&key)
        .ok_or_else(|| anyhow!("Material graph is not open in editor: {}", key.display()))?;
    f(session)
}

/// One editing call at a time, from its read of the canvas to the editor's
/// answer: two at once would start from the same graph. The UI thread never
/// takes this, so waiting for it under this lock cannot stop both.
static EDITS: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

fn with_session_mut<R>(f: impl FnOnce(&mut AiSession) -> Result<R>) -> Result<R> {
    let _edit = EDITS.try_lock_for(limits().editor).ok_or_else(|| {
        anyhow!("Another edit of a material is still running. Nothing was changed; retry the call.")
    })?;
    let key = refresh_session()?;
    let mut guard = state()
        .lock()
        .map_err(|_| anyhow!("AI session state lock poisoned"))?;
    let session = guard
        .sessions
        .get_mut(&key)
        .ok_or_else(|| anyhow!("Material graph is not open in editor: {}", key.display()))?;
    let before = session.graph.clone();
    let result = f(session)?;
    // Taken here: a reading call may replace the session's graph at any time.
    let after = session.graph.clone();
    drop(guard);
    publish_session(&key, before, after)?;
    Ok(result)
}

fn is_blueprint_file(file_path: &Path) -> bool {
    if engine_fs::virtual_fs::is_dir(file_path) {
        return true;
    }

    file_path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext == "class")
        || file_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "shader_graph_save.json")
}

fn pin_to_json(pin: &PinInstance) -> Value {
    json!({
        "id": pin.id,
        "name": pin.pin.name,
        "pin_type": format!("{:?}", pin.pin_type()),
        "data_type": crate::types::type_name(pin.data_type()),
    })
}

fn sorted_nodes(graph: &GraphDescription) -> Vec<&NodeInstance> {
    let mut nodes: Vec<&NodeInstance> = graph.nodes.values().collect();
    nodes.sort_by(|a, b| a.id.cmp(&b.id));
    nodes
}

fn node_to_json(node: &NodeInstance) -> Value {
    let definitions = NodeDefinitions::load();
    let description = definitions
        .get_node_definition(&node.node_type)
        .map(|d| d.description.clone())
        .unwrap_or_default();
    json!({
        "id": node.id,
        "definition_id": node.node_type,
        "title": crate::features::compilation::lowering::node_title(node),
        "position": { "x": node.position.x, "y": node.position.y },
        "inputs": node.inputs.iter().map(pin_to_json).collect::<Vec<_>>(),
        "outputs": node.outputs.iter().map(pin_to_json).collect::<Vec<_>>(),
        "properties": node.properties,
        "description": description,
    })
}

fn comment_to_json(comment: &GraphComment) -> Value {
    json!({
        "id": comment.id,
        "text": comment.text,
        "position": { "x": comment.position.x, "y": comment.position.y },
        "size": { "width": comment.size.0, "height": comment.size.1 },
        "contained_node_ids": comment.contained_node_ids,
    })
}

fn connection_to_json(connection: &Connection) -> Value {
    json!({
        "id": connection.id,
        "source_node": connection.source_node,
        "source_pin": connection.source_pin,
        "target_node": connection.target_node,
        "target_pin": connection.target_pin,
        "connection_type": format!("{:?}", connection.connection_type),
    })
}

/// Whether a node sits inside a comment box (by its position; the session has no
/// layout to measure nodes with).
fn comment_holds(comment: &GraphComment, node: &NodeInstance) -> bool {
    node.position.x >= comment.position.x
        && node.position.y >= comment.position.y
        && node.position.x <= comment.position.x + comment.size.0
        && node.position.y <= comment.position.y + comment.size.1
}

fn update_comment_containment(graph: &mut GraphDescription) {
    let positions: Vec<(String, Position)> = sorted_nodes(graph)
        .into_iter()
        .map(|n| (n.id.clone(), n.position))
        .collect();
    for comment in &mut graph.comments {
        comment.contained_node_ids = positions
            .iter()
            .filter(|(_, p)| {
                p.x >= comment.position.x
                    && p.y >= comment.position.y
                    && p.x <= comment.position.x + comment.size.0
                    && p.y <= comment.position.y + comment.size.1
            })
            .map(|(id, _)| id.clone())
            .collect();
    }
}

fn parse_properties(value: Option<Value>) -> Result<serde_json::Map<String, Value>> {
    let Some(value) = value else {
        return Ok(serde_json::Map::new());
    };

    match value {
        Value::Object(map) => Ok(map),
        _ => Err(anyhow!("properties must be a JSON object")),
    }
}

fn parse_connection_type(kind: Option<String>) -> ConnectionType {
    match kind
        .unwrap_or_else(|| "data".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "execution" | "exec" => ConnectionType::Execution,
        _ => ConnectionType::Data,
    }
}

fn tool_registry() -> &'static ToolRegistry {
    static REGISTRY: OnceLock<ToolRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = ToolRegistry::new();
        registry.merge_plugin(&PluginToolRegistry::from_namespace(module_path!()));
        registry
    })
}

fn counts(graph: &GraphDescription) -> Value {
    json!({
        "nodes": graph.nodes.len(),
        "connections": graph.connections.len(),
        "comments": graph.comments.len(),
    })
}

/// Save the open material to its folder, like the editor's Save button, and
/// wait for the result. `saved` is true only if the file holds what the editor
/// holds; otherwise `message` says why, or the call fails with the reason.
#[tool(category = "material_graph", effect = "destructive")]
pub fn material_graph_save() -> Result<Value> {
    let (key, route) = open_editor()?;
    let saving = ask(&route, |canvas| canvas.save())?;
    let file = key.display().to_string();
    match saving.recv_timeout(limits().save) {
        Ok(Ok(Saved {
            unsaved_changes: false,
        })) => Ok(json!({ "ok": true, "saved": true, "file": file })),
        Ok(Ok(Saved {
            unsaved_changes: true,
        })) => Ok(json!({
            "ok": false,
            "saved": false,
            "unsaved_changes": true,
            "file": file,
            "message": "The file was written with what the material held when the save began. \
                        Changes made since are not in it: call material_graph_save again.",
        })),
        Ok(Err(error)) => Err(anyhow!("Save failed: {error}")),
        Err(mpsc::RecvTimeoutError::Timeout) => Ok(json!({
            "ok": false,
            "saved": false,
            "still_saving": true,
            "file": file,
            "message": format!(
                "The save had not ended after {:?}. It may still finish: follow it with \
                 tasks_list and logs_query, then call material_graph_save again to confirm.",
                limits().save
            ),
        })),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(anyhow!(
            "The material editor closed before the save reported its result. It may still \
             finish: check the file."
        )),
    }
}

/// Summarize graph-wide structure and counts.
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_query_graph() -> Result<Value> {
    with_session(|session| {
        Ok(json!({
            "ok": true,
            "apply_mode": "editor_state",
            "open_file": session.file_key.display().to_string(),
            "dirty": session.dirty,
            "counts": counts(&session.graph),
        }))
    })
}

/// List nodes with optional filtering and pagination.
///
/// # Arguments
/// * `query` - Text to look for in a node's id, title, definition id or properties. Omit for all.
/// * `definition_id` - Only nodes with this definition id.
/// * `offset` - Matches to skip, for paging (default 0).
/// * `limit` - Most nodes to return (default 200, at most 1000).
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_list_nodes(
    query: Option<String>,
    definition_id: Option<String>,
    offset: Option<i64>,
    limit: Option<i64>,
) -> Result<Value> {
    with_session(|session| {
        let offset = offset.unwrap_or(0).max(0) as usize;
        let limit = limit.unwrap_or(200).clamp(1, 1000) as usize;
        let query_norm = query.as_ref().map(|q| q.to_ascii_lowercase());

        let matched = sorted_nodes(&session.graph)
            .into_iter()
            .filter(|node| {
                if let Some(def) = definition_id.as_ref() {
                    if &node.node_type != def {
                        return false;
                    }
                }

                if let Some(q) = query_norm.as_ref() {
                    let haystack = format!(
                        "{} {} {} {}",
                        node.id,
                        crate::features::compilation::lowering::node_title(node),
                        node.node_type,
                        node.properties
                            .iter()
                            .map(|(k, v)| format!("{}:{}", k, v))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                    .to_ascii_lowercase();
                    haystack.contains(q)
                } else {
                    true
                }
            })
            .collect::<Vec<_>>();

        let items = matched
            .iter()
            .skip(offset)
            .take(limit)
            .map(|node| node_to_json(node))
            .collect::<Vec<_>>();

        Ok(json!({
            "ok": true,
            "total_matches": matched.len(),
            "offset": offset,
            "limit": limit,
            "items": items,
        }))
    })
}

/// Get one node by id.
///
/// # Arguments
/// * `id` - Id of the node.
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_get_node(id: String) -> Result<Value> {
    with_session(|session| {
        let node = session.graph.nodes.get(&id);
        Ok(json!({
            "ok": true,
            "found": node.is_some(),
            "node": node.map(node_to_json),
        }))
    })
}

/// Add a node from node definitions to the current graph.
///
/// # Arguments
/// * `definition_id` - Definition id of the node to add.
/// * `x` - Horizontal position on the graph.
/// * `y` - Vertical position on the graph.
/// * `properties` - JSON object of property names and values to set on the new node.
#[tool(category = "material_graph", effect = "writes")]
pub fn material_graph_add_node(
    definition_id: String,
    x: f64,
    y: f64,
    properties: Option<Value>,
) -> Result<Value> {
    with_session_mut(|session| {
        let definitions = NodeDefinitions::load();
        let definition = definitions
            .get_node_definition(&definition_id)
            .ok_or_else(|| anyhow!("Unknown node definition_id: {}", definition_id))?;

        let id = uuid::Uuid::new_v4().to_string();
        let mut node = crate::profile::node_from_definition(definition, &id, Position::new(x, y));
        for (key, value) in parse_properties(properties)? {
            node.properties.insert(key, value);
        }

        session.graph.add_node(node.clone());
        update_comment_containment(&mut session.graph);
        session.dirty = true;

        Ok(json!({
            "ok": true,
            "node_id": id,
            "node": node_to_json(&node),
            "counts": counts(&session.graph),
        }))
    })
}

/// Update node position/properties.
///
/// # Arguments
/// * `id` - Id of the node.
/// * `x` - New horizontal position. Omit to keep it.
/// * `y` - New vertical position. Omit to keep it.
/// * `properties_merge` - JSON object of property names and values to set on the node.
/// * `replace_properties` - True to drop the node's other properties when `properties_merge` is given (default false).
#[tool(category = "material_graph", effect = "writes")]
pub fn material_graph_update_node(
    id: String,
    x: Option<f64>,
    y: Option<f64>,
    properties_merge: Option<Value>,
    replace_properties: Option<bool>,
) -> Result<Value> {
    with_session_mut(|session| {
        let node_json = {
            let node = session
                .graph
                .nodes
                .get_mut(&id)
                .ok_or_else(|| anyhow!("Node not found: {}", id))?;

            if let Some(x) = x {
                node.position.x = x;
            }
            if let Some(y) = y {
                node.position.y = y;
            }

            if let Some(props) = properties_merge {
                let parsed = parse_properties(Some(props))?;
                if replace_properties.unwrap_or(false) {
                    node.properties = parsed.into_iter().collect();
                } else {
                    for (k, v) in parsed {
                        node.properties.insert(k, v);
                    }
                }
            }

            node_to_json(node)
        };

        update_comment_containment(&mut session.graph);
        session.dirty = true;

        Ok(json!({
            "ok": true,
            "node": node_json,
        }))
    })
}

/// Remove a node and all attached connections.
///
/// # Arguments
/// * `id` - Id of the node.
#[tool(category = "material_graph", effect = "destructive")]
pub fn material_graph_remove_node(id: String) -> Result<Value> {
    with_session_mut(|session| {
        let before_connections = session.graph.connections.len();
        let removed = session.graph.remove_node(&id);
        session
            .graph
            .connections
            .retain(|c| c.source_node != id && c.target_node != id);
        update_comment_containment(&mut session.graph);

        if removed {
            session.dirty = true;
        }

        Ok(json!({
            "ok": true,
            "removed": removed,
            "removed_connections": before_connections.saturating_sub(session.graph.connections.len()),
            "counts": counts(&session.graph),
        }))
    })
}

/// List comments and their contained node counts.
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_list_comments() -> Result<Value> {
    with_session(|session| {
        let items = session
            .graph
            .comments
            .iter()
            .map(|comment| {
                let mut value = comment_to_json(comment);
                if let Some(obj) = value.as_object_mut() {
                    obj.insert(
                        "contained_node_count".to_string(),
                        json!(comment.contained_node_ids.len()),
                    );
                }
                value
            })
            .collect::<Vec<_>>();

        Ok(json!({ "ok": true, "items": items, "total": items.len() }))
    })
}

/// List node details contained by a comment box.
///
/// # Arguments
/// * `comment_id` - Id of the comment box.
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_nodes_in_comment(comment_id: String) -> Result<Value> {
    with_session(|session| {
        let comment = session
            .graph
            .comments
            .iter()
            .find(|c| c.id == comment_id)
            .ok_or_else(|| anyhow!("Comment not found: {}", comment_id))?;

        let items = sorted_nodes(&session.graph)
            .into_iter()
            .filter(|node| comment_holds(comment, node))
            .map(node_to_json)
            .collect::<Vec<_>>();

        Ok(json!({
            "ok": true,
            "comment": comment_to_json(comment),
            "nodes": items,
            "count": items.len(),
        }))
    })
}

/// Add a new comment box.
///
/// # Arguments
/// * `text` - Text of the comment.
/// * `x` - Horizontal position on the graph.
/// * `y` - Vertical position on the graph.
/// * `width` - Width of the box (default 300).
/// * `height` - Height of the box (default 200).
#[tool(category = "material_graph", effect = "writes")]
pub fn material_graph_add_comment(
    text: String,
    x: f64,
    y: f64,
    width: Option<f64>,
    height: Option<f64>,
) -> Result<Value> {
    with_session_mut(|session| {
        let mut comment = GraphComment::new(
            text,
            Position::new(x, y),
            (width.unwrap_or(300.0), height.unwrap_or(200.0)),
        );
        comment.id = uuid::Uuid::new_v4().to_string();
        comment.color = [0.2, 0.4, 0.8, 0.35];

        let id = comment.id.clone();
        session.graph.comments.push(comment);
        update_comment_containment(&mut session.graph);
        session.dirty = true;
        let comment = session.graph.comments.last().expect("just pushed");

        Ok(json!({ "ok": true, "comment_id": id, "comment": comment_to_json(comment) }))
    })
}

/// Remove a comment box.
///
/// # Arguments
/// * `comment_id` - Id of the comment box.
#[tool(category = "material_graph", effect = "destructive")]
pub fn material_graph_remove_comment(comment_id: String) -> Result<Value> {
    with_session_mut(|session| {
        let before = session.graph.comments.len();
        session.graph.comments.retain(|c| c.id != comment_id);
        let removed = before != session.graph.comments.len();
        if removed {
            session.dirty = true;
        }

        Ok(json!({
            "ok": true,
            "removed": removed,
            "comments": session.graph.comments.len(),
        }))
    })
}

/// List connections with optional node filter.
///
/// # Arguments
/// * `node_id` - Only the connections of this node. Omit for all.
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_list_connections(node_id: Option<String>) -> Result<Value> {
    with_session(|session| {
        let items = session
            .graph
            .connections
            .iter()
            .filter(|conn| {
                if let Some(id) = node_id.as_ref() {
                    &conn.source_node == id || &conn.target_node == id
                } else {
                    true
                }
            })
            .map(connection_to_json)
            .collect::<Vec<_>>();

        Ok(json!({ "ok": true, "total": items.len(), "items": items }))
    })
}

/// Add a connection between two node pins.
///
/// # Arguments
/// * `source_node` - Id of the node the connection starts at.
/// * `source_pin` - Id of the output pin on the source node.
/// * `target_node` - Id of the node the connection ends at.
/// * `target_pin` - Id of the input pin on the target node.
/// * `connection_type` - `data` (the default) or `execution`.
#[tool(category = "material_graph", effect = "writes")]
pub fn material_graph_add_connection(
    source_node: String,
    source_pin: String,
    target_node: String,
    target_pin: String,
    connection_type: Option<String>,
) -> Result<Value> {
    with_session_mut(|session| {
        let source = session
            .graph
            .nodes
            .get(&source_node)
            .ok_or_else(|| anyhow!("Source node not found: {}", source_node))?;
        let target = session
            .graph
            .nodes
            .get(&target_node)
            .ok_or_else(|| anyhow!("Target node not found: {}", target_node))?;

        if !source.outputs.iter().any(|pin| pin.id == source_pin) {
            return Err(anyhow!(
                "Source pin '{}' not found on node '{}'",
                source_pin,
                source_node
            ));
        }
        if !target.inputs.iter().any(|pin| pin.id == target_pin) {
            return Err(anyhow!(
                "Target pin '{}' not found on node '{}'",
                target_pin,
                target_node
            ));
        }

        let conn = Connection::new(
            &source_node,
            &source_pin,
            &target_node,
            &target_pin,
            parse_connection_type(connection_type),
        );

        let conn_json = connection_to_json(&conn);
        let conn_id = conn.id.clone();
        session.graph.add_connection(conn);
        session.dirty = true;

        Ok(json!({ "ok": true, "connection_id": conn_id, "connection": conn_json }))
    })
}

/// Remove a connection by id.
///
/// # Arguments
/// * `connection_id` - Id of the connection.
#[tool(category = "material_graph", effect = "destructive")]
pub fn material_graph_remove_connection(connection_id: String) -> Result<Value> {
    with_session_mut(|session| {
        let before = session.graph.connections.len();
        session
            .graph
            .connections
            .retain(|c| c.id.as_deref() != Some(connection_id.as_str()));
        let removed = before != session.graph.connections.len();
        if removed {
            session.dirty = true;
        }

        Ok(json!({
            "ok": true,
            "removed": removed,
            "connections": session.graph.connections.len(),
        }))
    })
}

/// Extract a partial subgraph view by node ids.
///
/// # Arguments
/// * `node_ids` - Ids of the nodes to include.
/// * `include_comments` - Whether to include comment boxes that hold any of the nodes (default true).
#[tool(category = "material_graph", effect = "read_only")]
pub fn material_graph_get_subgraph(
    node_ids: Vec<String>,
    include_comments: Option<bool>,
) -> Result<Value> {
    with_session(|session| {
        let node_set = node_ids
            .into_iter()
            .collect::<std::collections::HashSet<_>>();

        let nodes = sorted_nodes(&session.graph)
            .into_iter()
            .filter(|n| node_set.contains(&n.id))
            .map(node_to_json)
            .collect::<Vec<_>>();

        let connections = session
            .graph
            .connections
            .iter()
            .filter(|c| node_set.contains(&c.source_node) && node_set.contains(&c.target_node))
            .map(connection_to_json)
            .collect::<Vec<_>>();

        let comments = if include_comments.unwrap_or(true) {
            session
                .graph
                .comments
                .iter()
                .filter(|comment| {
                    session
                        .graph
                        .nodes
                        .values()
                        .any(|node| node_set.contains(&node.id) && comment_holds(comment, node))
                })
                .map(comment_to_json)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        Ok(json!({
            "ok": true,
            "nodes": nodes,
            "connections": connections,
            "comments": comments,
        }))
    })
}

pub fn ai_tools() -> Vec<AiToolDefinition> {
    tool_registry()
        .definitions()
        .into_iter()
        .map(|definition| {
            let mut out = AiToolDefinition::new(
                definition.name,
                definition.description,
                definition.parameters_schema,
            );
            if let Some(category) = definition.category {
                out = out.with_category(category);
            }
            if let Some(effect) = definition.effect {
                out = out.with_effect(effect);
            }
            out
        })
        .collect()
}

pub fn capabilities_for_file(file_path: &Path) -> Vec<String> {
    if !is_blueprint_file(file_path) {
        return Vec::new();
    }

    tool_registry()
        .names()
        .into_iter()
        .map(|name| name.to_string())
        .collect()
}

pub fn execute_compiled_tool(
    file_path: &Path,
    tool_name: &str,
    tool_args: Value,
) -> Result<Value, PluginError> {
    let started_at = Instant::now();
    debug!(tool = tool_name, file = %file_path.display(), "blueprint execute_compiled_tool start");
    let _requested = RequestedFileScope::enter(file_path);
    set_active_file(file_path);
    let ctx = ToolContext::new()
        .with_current_file(file_path)
        .with_workspace(file_path.parent().unwrap_or(file_path).to_path_buf());

    tool_registry()
        .execute(tool_name, tool_args, &ctx)
        .map_err(|error| PluginError::Other {
            message: format!("{}", error),
        })
        .inspect(|_value| {
            debug!(tool = tool_name, file = %file_path.display(), elapsed_ms = started_at.elapsed().as_millis() as u64, "blueprint execute_compiled_tool end");
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use editor_task_queue::threads::{register_current_thread, ThreadRole, ThreadSpec};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn opening_an_editor_asks_nothing_of_the_disk_on_the_ui_thread() {
        let _ui = register_current_thread(ThreadSpec::new("test-ui", ThreadRole::Main));
        let key = PathBuf::from("materials/test.material");

        let _loading = PendingLoad::begin(key.clone());
        upsert_session(key.clone(), GraphDescription::new("ShaderGraph"));
        let _editor = register_live_editor(key);

        let blocked = editor_task_queue::blocking_snapshots()
            .into_iter()
            .filter(|site| site.location.file().ends_with("ai_tools.rs"))
            .map(|site| site.what)
            .collect::<Vec<_>>();
        assert!(blocked.is_empty(), "{blocked:?}");
    }

    /// Call a tool from a worker thread, as the chat does, while the test
    /// thread answers for the editor.
    fn call(
        cx: &mut gpui::TestAppContext,
        file: &Path,
        tool: &'static str,
        args: Value,
    ) -> Result<Value, String> {
        let file = file.to_path_buf();
        let worker = std::thread::spawn(move || {
            execute_compiled_tool(&file, tool, args).map_err(|error| error.to_string())
        });
        while !worker.is_finished() {
            cx.run_until_parked();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        worker.join().expect("the tool call panicked")
    }

    #[gpui::test]
    fn a_call_made_while_the_material_loads_is_refused_and_loses_nothing(
        cx: &mut gpui::TestAppContext,
    ) {
        use gpui::AppContext as _;

        cx.executor().allow_parking();
        cx.update(ui::init);
        let root = std::env::temp_dir().join(format!("material_loading_{}", std::process::id()));
        let material = root.join("Loading.material");
        std::fs::create_dir_all(&material).unwrap();
        std::fs::write(
            material.join("shader_graph_save.json"),
            crate::file_types()[0].default_content.to_string(),
        )
        .unwrap();
        let add = || json!({ "definition_id": "time", "x": 0.0, "y": 0.0 });

        let window = cx.add_window(|_, _| gpui::Empty);
        let panel = window
            .update(cx, |_, window, cx| {
                cx.new(|cx| {
                    crate::ShaderEditorPanel::new_with_path(material.clone(), window, cx).unwrap()
                })
            })
            .unwrap();

        // Nothing has run the read yet.
        assert!(panel.read_with(cx, |panel, _| panel.file_loading));
        for tool in ["material_graph_add_node", "material_graph_query_graph"] {
            let args = if tool == "material_graph_add_node" {
                add()
            } else {
                json!({})
            };
            let error = execute_compiled_tool(&material, tool, args)
                .expect_err("answered before the material was read")
                .to_string();
            assert!(error.contains("still loading"), "{error}");
        }

        for _ in 0..1000 {
            cx.run_until_parked();
            if !panel.read_with(cx, |panel, _| panel.file_loading) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        call(cx, &material, "material_graph_add_node", add()).unwrap();
        let nodes = panel.read_with(cx, |panel, cx| panel.graph_snapshot(cx).nodes.len());
        assert_eq!(nodes, 1);

        // A material that is not open is not answered by the one that is.
        let other = root.join("Other.material");
        for tool in ["material_graph_add_node", "material_graph_query_graph"] {
            let args = if tool == "material_graph_add_node" {
                add()
            } else {
                json!({})
            };
            let error = call(cx, &other, tool, args).expect_err("another material answered");
            assert!(error.contains("not open"), "{error}");
        }
        let nodes = panel.read_with(cx, |panel, cx| panel.graph_snapshot(cx).nodes.len());
        assert_eq!(nodes, 1);

        // Its tab closed: nothing is left to edit, so every call says so.
        drop(panel);
        cx.update(|_| {});
        cx.run_until_parked();
        for _ in 0..2 {
            let error = call(cx, &material, "material_graph_add_node", add())
                .expect_err("edited a material whose editor closed");
            assert!(error.contains("not open"), "{error}");
        }

        let broken = root.join("Broken.material");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(broken.join("shader_graph_save.json"), "not a graph").unwrap();
        let _broken_panel = window
            .update(cx, |_, window, cx| {
                cx.new(|cx| {
                    crate::ShaderEditorPanel::new_with_path(broken.clone(), window, cx).unwrap()
                })
            })
            .unwrap();
        cx.run_until_parked();
        let error = call(cx, &broken, "material_graph_add_node", add())
            .expect_err("edited a material that was never read");
        assert!(error.contains("could not be loaded"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[gpui::test]
    fn an_edit_made_on_the_canvas_during_a_call_is_not_reverted(cx: &mut gpui::TestAppContext) {
        use gpui::AppContext as _;

        cx.executor().allow_parking();
        cx.update(ui::init);
        let root = std::env::temp_dir().join(format!("material_canvas_{}", std::process::id()));
        let material = root.join("Edited.material");
        std::fs::create_dir_all(&material).unwrap();
        std::fs::write(
            material.join("shader_graph_save.json"),
            crate::file_types()[0].default_content.to_string(),
        )
        .unwrap();

        let window = cx.add_window(|_, _| gpui::Empty);
        let panel = window
            .update(cx, |_, window, cx| {
                cx.new(|cx| {
                    crate::ShaderEditorPanel::new_with_path(material.clone(), window, cx).unwrap()
                })
            })
            .unwrap();
        for _ in 0..1000 {
            cx.run_until_parked();
            if !panel.read_with(cx, |panel, _| panel.file_loading) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let add = json!({ "definition_id": "time", "x": 0.0, "y": 0.0 });
        call(cx, &material, "material_graph_add_node", add).unwrap();
        let id = panel.read_with(cx, |panel, cx| {
            panel.graph_snapshot(cx).nodes.into_keys().next().unwrap()
        });

        // An editing call held between its read of the canvas and its apply.
        let (editing, has_read) = std::sync::mpsc::channel();
        let (resume, resumed) = std::sync::mpsc::channel::<()>();
        let (file, node) = (material.clone(), id.clone());
        let worker = std::thread::spawn(move || {
            let _requested = RequestedFileScope::enter(&file);
            with_session_mut(|session| {
                let node = session.graph.nodes.get_mut(&node).unwrap();
                node.properties.insert("edited".into(), json!(true));
                editing.send(()).unwrap();
                resumed.recv().unwrap();
                Ok(())
            })
            .map_err(|error| error.to_string())
        });
        while has_read.try_recv().is_err() {
            assert!(!worker.is_finished(), "the call ended before its edit");
            cx.run_until_parked();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let moved = graphy::GraphCommand::MoveNode {
            id: id.clone(),
            x: 320.0,
            y: 160.0,
        };
        panel.update(cx, |panel, cx| {
            panel
                .canvas
                .update(cx, |canvas, cx| canvas.apply("Move", &[moved], cx))
                .unwrap();
        });
        resume.send(()).unwrap();
        while !worker.is_finished() {
            cx.run_until_parked();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let error = worker
            .join()
            .expect("the tool call panicked")
            .expect_err("applied over an edit it had not seen");
        assert!(error.contains("retry"), "{error}");
        let node = panel.read_with(cx, |panel, cx| panel.graph_snapshot(cx).nodes[&id].clone());
        assert_eq!((node.position.x, node.position.y), (320.0, 160.0));
        assert!(!node.properties.contains_key("edited"));

        // The retry reads the canvas again, so both edits stay.
        let add = json!({ "definition_id": "time", "x": 0.0, "y": 0.0 });
        call(cx, &material, "material_graph_add_node", add).unwrap();
        let graph = panel.read_with(cx, |panel, cx| panel.graph_snapshot(cx));
        assert_eq!(graph.nodes.len(), 2);
        assert_eq!(graph.nodes[&id].position.x, 320.0);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A canvas that only counts what is asked of it. Its save answers with
    /// what `saving` receives.
    #[derive(Default)]
    struct FakeCanvas {
        asked: Arc<AtomicUsize>,
        saving: Option<SaveWait>,
    }

    impl LiveCanvas for FakeCanvas {
        fn read(&mut self) -> Result<GraphDescription, String> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            Ok(GraphDescription::new("ShaderGraph"))
        }

        fn apply(
            &mut self,
            _before: &GraphDescription,
            after: GraphDescription,
        ) -> Result<GraphDescription, String> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            Ok(after)
        }

        fn set_sidedness(&mut self, _state: usize) {
            self.asked.fetch_add(1, Ordering::SeqCst);
        }

        fn save(&mut self) -> Result<SaveWait, String> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            self.saving
                .take()
                .ok_or_else(|| "nothing to save".to_string())
        }
    }

    const SHORT: Limits = Limits {
        editor: Duration::from_millis(100),
        save: Duration::from_millis(100),
    };

    #[test]
    fn a_busy_editor_ends_the_call_and_nothing_happens_later() {
        set_limits(SHORT);
        let key = PathBuf::from("materials/busy.material");
        upsert_session(key.clone(), GraphDescription::new("ShaderGraph"));
        // Registered, and nobody serves its queue.
        let (_editor, requests) = register_live_editor(key.clone());

        for tool in ["material_graph_query_graph", "material_graph_save"] {
            let error = execute_compiled_tool(&key, tool, json!({}))
                .expect_err("answered by an editor that took nothing")
                .to_string();
            assert!(error.contains("did not begin"), "{error}");
            assert!(error.contains("will not run"), "{error}");
        }

        let asked = Arc::new(AtomicUsize::new(0));
        let mut canvas: Box<dyn LiveCanvas> = Box::new(FakeCanvas {
            asked: asked.clone(),
            saving: None,
        });
        let mut late = 0;
        while let Ok(job) = requests.try_recv() {
            job(&mut canvas);
            late += 1;
        }
        assert_eq!(late, 2);
        assert_eq!(
            asked.load(Ordering::SeqCst),
            0,
            "a call that gave up still ran"
        );
    }

    #[test]
    fn a_save_that_has_not_ended_is_reported_as_still_saving() {
        set_limits(SHORT);
        let key = PathBuf::from("materials/slow.material");
        upsert_session(key.clone(), GraphDescription::new("ShaderGraph"));
        let (_editor, requests) = register_live_editor(key.clone());
        let (report, saving) = mpsc::channel();
        std::thread::spawn(move || {
            let mut canvas: Box<dyn LiveCanvas> = Box::new(FakeCanvas {
                asked: Arc::default(),
                saving: Some(saving),
            });
            while let Ok(job) = requests.recv_blocking() {
                job(&mut canvas);
            }
        });

        let answer = execute_compiled_tool(&key, "material_graph_save", json!({})).unwrap();
        assert_eq!(answer["ok"], false, "{answer}");
        assert_eq!(answer["still_saving"], true, "{answer}");
        drop(report);
    }

    #[gpui::test]
    fn a_save_says_whether_it_saved(cx: &mut gpui::TestAppContext) {
        use gpui::AppContext as _;

        cx.executor().allow_parking();
        cx.update(ui::init);
        let root = tempfile::tempdir().unwrap();
        let material = root.path().join("Saved.material");
        let graph_file = material.join("shader_graph_save.json");
        std::fs::create_dir_all(&material).unwrap();
        std::fs::write(
            &graph_file,
            crate::file_types()[0].default_content.to_string(),
        )
        .unwrap();

        let window = cx.add_window(|_, _| gpui::Empty);
        let panel = window
            .update(cx, |_, window, cx| {
                cx.new(|cx| {
                    crate::ShaderEditorPanel::new_with_path(material.clone(), window, cx).unwrap()
                })
            })
            .unwrap();
        for _ in 0..1000 {
            cx.run_until_parked();
            if !panel.read_with(cx, |panel, _| panel.file_loading) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let add = json!({ "definition_id": "time", "x": 0.0, "y": 0.0 });
        call(cx, &material, "material_graph_add_node", add).unwrap();

        let answer = call(cx, &material, "material_graph_save", json!({})).unwrap();
        assert_eq!(answer["saved"], true, "{answer}");
        assert!(!panel.read_with(cx, |panel, _| panel.is_dirty()));
        assert!(std::fs::read_to_string(&graph_file)
            .unwrap()
            .contains("time"));

        // An edit made while the file is being written is not in it.
        let saving = window
            .update(cx, |_, window, cx| {
                panel.update(cx, |panel, cx| {
                    let saving = panel.save_and_report(window, cx);
                    panel.canvas.update(cx, |canvas, cx| {
                        let mut after = canvas.graph().clone();
                        for node in after.nodes.values_mut() {
                            node.position.x += 40.0;
                        }
                        let commands = graphy::diff_commands(canvas.graph(), &after);
                        canvas.apply("Move", &commands, cx).unwrap();
                    });
                    saving
                })
            })
            .unwrap();
        let outcome = loop {
            cx.run_until_parked();
            match saving.try_recv() {
                Err(mpsc::TryRecvError::Empty) => std::thread::sleep(Duration::from_millis(5)),
                outcome => break outcome,
            }
        };
        let saved = outcome
            .expect("the save never reported")
            .expect("the save failed");
        assert!(saved.unsaved_changes);

        // A directory where the graph file goes cannot be written over.
        std::fs::remove_file(&graph_file).unwrap();
        std::fs::create_dir(&graph_file).unwrap();
        let error = call(cx, &material, "material_graph_save", json!({}))
            .expect_err("saved over a directory");
        assert!(error.contains("Save failed"), "{error}");
        assert!(panel.read_with(cx, |panel, _| panel.is_dirty()));
    }
}
