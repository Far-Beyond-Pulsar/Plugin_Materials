//! The shader editor: one document on the shared Graphy canvas.
//!
//! The document is a Graphy `GraphDescription` owned by the canvas entity; there is
//! no other editable copy. Edits are `GraphCommand` batches the canvas applies and
//! reports as `CanvasEvent::Edited`, which is where undo and dirty state hook in.
//! `.material` text is read once at load ([`crate::io::save_load`]) and written from
//! the canvas's graph at save; compiling and the previews read the same graph.

use rust_i18n::t;
use std::path::PathBuf;
use std::sync::Arc;

use gpui::*;
use graphy::{GraphCommand, GraphDescription, NodeInstance, Position};
use graphy_gpui::canvas::{system_fonts, CanvasEvent, GraphCanvas};
use graphy_gpui::{Action, GraphProfile as _};
use graphy_render::Vec2;
use materials_component::graph::DOUBLE_SIDED;
use plugin_editor_api::{DocumentId, EditorUndo, History, SharedHistory, UndoEntry, UndoService};
use serde_json::Value;
use ui::confirm::ConfirmHost;
use ui::input::{InputEvent, InputState};
use ui::scroll::ScrollbarState;
use ui::workspace::Workspace;

use crate::editor::workspace_panels::FindPanel;
use ui::VirtualListScrollHandle;
use ui_common::reflected_properties_panel::PropertyStateManager;
use uuid::Uuid;

use crate::actions::{CompileShader, FindInGraph};
use crate::features::compilation::compiler::CompileWait;
use crate::features::compilation::{CompilationState, CompilationStatus};
use crate::io::formats::{ShaderEditorState, ShaderMetadata};
use crate::previews::PinPreviews;
use crate::profile::ShaderProfile;

/// Grid the canvas snaps nodes and comments to.
pub const GRID: f64 = 10.0;

pub(crate) fn snap(v: f64) -> f64 {
    (v / GRID).round() * GRID
}

/// Mesh types available for the 3D material preview
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshType {
    Sphere,
    Quad,
    Cube,
    Cinderblock,
}

impl MeshType {
    pub fn variants() -> &'static [MeshType] {
        &[
            MeshType::Sphere,
            MeshType::Quad,
            MeshType::Cube,
            MeshType::Cinderblock,
        ]
    }

    pub fn name(&self) -> &'static str {
        match self {
            MeshType::Sphere => "Sphere",
            MeshType::Quad => "Quad",
            MeshType::Cube => "Cube",
            MeshType::Cinderblock => "Cinderblock",
        }
    }
}

/// One undoable edit of the graph: the change set to revert and the commands to
/// replay.
#[derive(Debug, Clone)]
pub struct Command {
    pub label: String,
    pub commands: Vec<GraphCommand>,
    pub changes: graphy::ChangeSet,
}

impl UndoEntry for Command {
    /// `label` is the canvas's fixed English name of the edit; it is
    /// translated when shown.
    fn label(&self) -> String {
        ui_common::canvas_edits::canvas_edit_label(&self.label)
    }
}

/// Compilation history entry
#[derive(Clone, Debug)]
pub struct CompilationHistoryEntry {
    pub timestamp: String,
    pub state: CompilationState,
    pub stage: String,
    pub message: String,
    pub detail: Option<String>,
}

/// What the file holds besides the graph, kept as loaded so a round trip loses
/// nothing.
#[derive(Clone, Debug)]
pub(crate) struct DocMeta {
    pub format_version: u32,
    pub editor_state: Option<ShaderEditorState>,
    pub shader_metadata: ShaderMetadata,
    pub extra: serde_json::Map<String, Value>,
}

impl Default for DocMeta {
    fn default() -> Self {
        Self {
            format_version: crate::io::formats::FORMAT_VERSION,
            editor_state: None,
            shader_metadata: ShaderMetadata::default(),
            extra: serde_json::Map::new(),
        }
    }
}

/// Main shader editor struct
pub struct ShaderEditorPanel {
    pub(crate) focus_handle: FocusHandle,
    pub(crate) confirm: ConfirmHost,
    pub(crate) canvas: Entity<GraphCanvas>,
    pub(crate) profile: Arc<ShaderProfile>,
    pub(crate) previews: Arc<PinPreviews>,
    pub(crate) history: SharedHistory<Command>,
    pub(crate) meta: DocMeta,

    // Workspace with full docking support
    pub(super) workspace: Option<Entity<Workspace>>,
    pub(super) find_panel: Option<Entity<FindPanel>>,

    // File I/O
    pub current_material_path: Option<PathBuf>,
    pub tab_title: Option<String>,
    /// Initial graph data is being read on the background executor.
    pub file_loading: bool,
    /// The file being read again, on request. Separate from the first load:
    /// the material stays in its shared session.
    pub(crate) reloading: Option<Task<()>>,
    /// Error from opening the requested material, if loading failed.
    pub load_error: Option<String>,

    // Canvas overlays
    pub(crate) editing_comment: Option<usize>,
    pub(crate) comment_input: Entity<InputState>,

    // Compilation
    /// A compile is running ([`Self::start_compilation`]).
    pub(crate) compiling: bool,
    /// Who waits to hear how the running compile ends.
    pub(crate) compile_waiters:
        Vec<std::sync::mpsc::Sender<crate::features::compilation::compiler::Compiled>>,
    pub compilation_status: CompilationStatus,
    pub compilation_history: Vec<CompilationHistoryEntry>,
    /// Why the material preview's last shader build failed, if it did.
    /// Shown in the Compiler Output panel until a build succeeds.
    pub material_preview_error: Option<String>,
    pub compiler_output_scroll_handle: VirtualListScrollHandle,
    pub compiler_output_scrollbar_state: ScrollbarState,
    pub find_output_scroll_handle: VirtualListScrollHandle,
    pub find_output_scrollbar_state: ScrollbarState,

    /// The host's undo histories (Pulsar-Native#931), once given them.
    pub undo_service: Option<UndoService>,
    /// This editor's Undo and Redo as the host holds them.
    undo_hand_over: Option<Arc<dyn EditorUndo>>,
    /// How many times others in a session changed the material.
    pub(super) peer_changes: u64,

    // Details panel state
    pub(crate) pin_property_state: PropertyStateManager,
    pub(crate) inline_pin: Option<(String, String)>,
    pub(crate) inline_pin_state: ui_common::PropertyStateManager,
    pub(crate) node_inspector: Option<ui_common::inspector::Inspector<Self>>,
    pub(crate) inspected_node: Option<std::sync::Arc<graphy::NodeInstance>>,
    pub(crate) detail_inputs: std::collections::HashMap<String, Entity<InputState>>,

    // Shader model
    pub shader_model: String,

    // Compiled WGSL output
    /// The last material compile (the materials' compiler's output).
    pub last_compiled: Option<materials_component::graph_preview::GraphPreview>,

    // Preview settings
    pub preview_mesh: MeshType,
    pub preview_auto_rotate: bool,
    pub preview_rotation: (f32, f32),

    pub subscriptions: Vec<Subscription>,

    /// Others' changes not yet saved here (they are not undo steps).
    pub(crate) remote_dirty: bool,
    /// Live sharing of the graph with others in the session.
    pub(crate) share: ui::collab::ModelShare,

    /// Refuses the AI tools until the material is on the canvas.
    ai_loading: Option<crate::ai_tools::PendingLoad>,
    /// The AI tools reach this material while the editor lives.
    _ai_editor: Option<crate::ai_tools::LiveEditor>,
    /// What the graph file held when it was last read or written here.
    pub(crate) seen: ui_common::document_io::Seen,
    pub(crate) me: WeakEntity<Self>,
}

/// The editor as the AI tools' requests reach it.
struct EditorCanvas {
    editor: WeakEntity<ShaderEditorPanel>,
    cx: AsyncWindowContext,
}

impl EditorCanvas {
    /// Reaches the panel without a window, so a panel whose window has closed
    /// and that no other has drawn yet still answers.
    fn with_editor<R>(
        &mut self,
        work: impl FnOnce(&mut ShaderEditorPanel, &mut Context<ShaderEditorPanel>) -> Result<R, String>,
    ) -> Result<R, String> {
        self.editor
            .update(&mut self.cx, work)
            .map_err(|error| error.to_string())
            .and_then(|result| result)
    }
}

impl crate::ai_tools::LiveCanvas for EditorCanvas {
    fn read(&mut self) -> Result<(GraphDescription, bool, u64), String> {
        self.with_editor(|panel, cx| {
            Ok((panel.graph_snapshot(cx), panel.is_dirty(), panel.revision()))
        })
    }

    fn apply(
        &mut self,
        before: &GraphDescription,
        after: GraphDescription,
    ) -> Result<Option<u64>, String> {
        self.with_editor(|panel, cx| {
            if panel.is_reading() {
                return Err("the material is being reloaded".to_string());
            }
            panel.canvas.update(cx, |canvas, cx| {
                // `after` is the whole graph: over a canvas edited since it was
                // read, it would undo that edit.
                if !graphy::diff_commands(canvas.graph(), before).is_empty() {
                    return Err("the graph changed on the canvas while the tool was \
                                editing it. Nothing was changed; retry the call."
                        .to_string());
                }
                let commands = graphy::diff_commands(canvas.graph(), &after);
                if !commands.is_empty() {
                    canvas
                        .apply("AI edit", &commands, cx)
                        .map_err(|error| error.to_string())?;
                }
                Ok(())
            })
        })?;
        // The canvas tells the history of the edit when the update above ends,
        // so the number is read after it. The edit is made either way.
        Ok(self.with_editor(|panel, _| Ok(panel.revision())).ok())
    }

    fn set_sidedness(&mut self, state: usize) {
        // A closed editor has nothing to take.
        let _ = self.with_editor(|panel, cx| {
            panel.set_sidedness(state, cx);
            Ok(())
        });
    }

    fn save(&mut self) -> Result<crate::ai_tools::SaveWait, String> {
        self.with_editor(|panel, cx| Ok(panel.save_and_report(cx)))
    }

    fn compile(&mut self) -> Result<CompileWait, String> {
        self.with_editor(|panel, cx| panel.compile_and_report(cx))
    }
}

impl ShaderEditorPanel {
    /// Create a new shader editor panel with the sample graph
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut panel = Self::new_internal(Self::create_sample_graph(), window, cx);
        panel.meta.editor_state = None;
        panel
    }

    /// Create a shader editor panel that loads the material at `file_path`
    /// in the background.
    pub fn new_with_path(
        file_path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut panel = Self::new_internal(GraphDescription::new("ShaderGraph"), window, cx);
        panel.file_loading = true;
        panel.set_path(file_path.clone());
        panel.ai_loading = Some(crate::ai_tools::PendingLoad::begin(file_path.clone()));
        let graph_file = file_path.join(crate::io::save_load::GRAPH_SAVE_FILE_NAME);
        let folder = file_path;
        let seen = panel.seen.clone();
        ui_common::document_io::read_in(
            window,
            cx,
            &graph_file,
            move |graph_file: &std::path::Path| {
                // The AI tools' key asks the disk, so it is found here.
                let key = crate::ai_tools::session_key(&folder);
                seen.note_file(graph_file);
                (key, Self::parse_asset_from_path(graph_file))
            },
            move |panel, (key, parsed), window, cx| {
                let result = parsed
                    .and_then(|(path, asset)| panel.apply_loaded_asset(path, asset, window, cx));
                panel.file_loading = false;
                match result {
                    Ok(()) => {
                        panel.load_error = None;
                        crate::ai_tools::upsert_session(key.clone(), panel.graph_snapshot(cx));
                        panel.serve_tool_edits(key, window, cx);
                        // Only now can a call reach the canvas.
                        panel.ai_loading = None;
                    }
                    Err(error) => {
                        tracing::error!("Failed to load shader: {error}");
                        if let Some(loading) = &panel.ai_loading {
                            loading.failed(&error);
                        }
                        panel.load_error = Some(error);
                    }
                }
                cx.notify();
            },
        )
        .detach();

        Ok(panel)
    }

    /// Answer the AI tools' reads, edits and saves of this material.
    fn serve_tool_edits(&mut self, key: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let (editor, requests) = crate::ai_tools::register_live_editor(key);
        self._ai_editor = Some(editor);
        cx.spawn_in(window, async move |this, cx| {
            let mut canvas: Box<dyn crate::ai_tools::LiveCanvas> = Box::new(EditorCanvas {
                editor: this.clone(),
                cx: cx.clone(),
            });
            // A job whose caller gave up does nothing.
            while let Ok(job) = requests.recv().await {
                job(&mut canvas);
                if this.upgrade().is_none() {
                    break;
                }
            }
        })
        .detach();
    }

    /// Create a new shader editor for an engine library (virtual shader)
    pub fn new_for_library(
        library_id: String,
        library_name: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let _ = library_id;
        let mut panel = Self::new_internal(GraphDescription::new("ShaderGraph"), window, cx);
        panel.tab_title =
            Some(rust_i18n::t!("ShaderEditor.LibraryTab", name = library_name).to_string());
        panel
    }

    /// A graph with a few demo nodes: a shifting rainbow gradient.
    ///
    /// ```text
    ///   frag_uv ──┐
    ///             ├─▶ rainbow ──▶ fragment_output
    ///   time ─────┘
    /// ```
    ///
    /// Every shader graph is a pure dataflow ending in a single output node
    /// (fragment_output/vertex_output): PSGC compiles from that node's inputs, so
    /// every new graph ends with one.
    fn create_sample_graph() -> GraphDescription {
        let definitions = crate::definitions::NodeDefinitions::load();
        let mut graph = GraphDescription::new("ShaderGraph");
        let mut add = |kind: &str, x: f64, y: f64| -> Option<String> {
            let definition = definitions.get_node_definition(kind)?;
            let id = Uuid::new_v4().to_string();
            graph.add_node(crate::profile::node_from_definition(
                definition,
                &id,
                Position::new(x, y),
            ));
            Some(id)
        };
        let frag_uv = add("frag_uv", -400.0, -80.0);
        let time = add("time", -400.0, 80.0);
        let rainbow = add("rainbow", -100.0, 0.0);
        let output = add("fragment_output", 200.0, 0.0);
        let mut connect =
            |from: &Option<String>, from_pin: &str, to: &Option<String>, to_pin: &str| {
                if let (Some(from), Some(to)) = (from, to) {
                    graph.add_connection(graphy::Connection::new(
                        from,
                        from_pin,
                        to,
                        to_pin,
                        graphy::ConnectionType::Data,
                    ));
                }
            };
        connect(&frag_uv, "result", &rainbow, "uv");
        connect(&time, "result", &rainbow, "shift");
        connect(&rainbow, "result", &output, "color");
        graph
    }

    fn new_internal(graph: GraphDescription, window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.bind_keys([
            KeyBinding::new("f7", CompileShader, Some("ShaderEditor")),
            KeyBinding::new("secondary-f", FindInGraph, Some("ShaderEditor")),
        ]);

        let previews = Arc::new(PinPreviews::new());
        let profile = Arc::new(ShaderProfile::new(previews.clone()));
        let canvas = cx.new(|cx| {
            GraphCanvas::new(
                graph,
                profile.clone(),
                system_fonts(),
                crate::theme::graph_theme(cx),
                cx,
            )
            .expect("the bundled canvas font parses")
        });
        previews.attach(canvas.downgrade(), cx.weak_entity());

        let comment_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(t!("ShaderEditor.CommentPlaceholder").to_string())
        });
        let mut subscriptions = Vec::new();
        subscriptions.push(cx.subscribe_in(
            &comment_input,
            window,
            |this, _input, event: &InputEvent, _window, cx| {
                if matches!(event, InputEvent::Blur | InputEvent::PressEnter { .. }) {
                    this.finish_comment_editing(cx);
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &canvas,
            window,
            |this, _canvas, event: &CanvasEvent, window, cx| {
                this.on_canvas_event(event, window, cx)
            },
        ));

        let history: SharedHistory<Command> =
            Arc::new(std::sync::Mutex::new(History::with_capacity(100)));
        let meta = DocMeta::default();
        let share = ui::collab::share_model(super::sharing::SHARED_FIELDS, window, cx);
        // What we select and drag is shown to the others in a session.
        subscriptions.push(cx.subscribe(
            &canvas,
            |this, _, presence: &graphy_gpui::CanvasPresence, cx| {
                if let Ok(what) = serde_json::to_string(presence) {
                    this.share.set_activity(what, cx);
                }
            },
        ));
        Self {
            focus_handle: cx.focus_handle(),
            confirm: ConfirmHost::new(cx),
            canvas,
            profile,
            previews,
            history,
            shader_model: meta.shader_metadata.shader_model.clone(),
            meta,
            workspace: None,
            find_panel: None,
            current_material_path: None,
            tab_title: None,
            file_loading: false,
            reloading: None,
            load_error: None,
            ai_loading: None,
            _ai_editor: None,
            editing_comment: None,
            comment_input,
            compiling: false,
            compile_waiters: Vec::new(),
            compilation_status: CompilationStatus::default(),
            compilation_history: Vec::new(),
            material_preview_error: None,
            compiler_output_scroll_handle: VirtualListScrollHandle::new(),
            compiler_output_scrollbar_state: ScrollbarState::default(),
            find_output_scroll_handle: VirtualListScrollHandle::new(),
            find_output_scrollbar_state: ScrollbarState::default(),
            undo_service: None,
            undo_hand_over: None,
            peer_changes: 0,
            pin_property_state: PropertyStateManager::new(),
            inline_pin: None,
            inline_pin_state: ui_common::PropertyStateManager::new(),
            node_inspector: None,
            inspected_node: None,
            detail_inputs: std::collections::HashMap::new(),
            last_compiled: None,
            preview_mesh: MeshType::Sphere,
            preview_auto_rotate: true,
            preview_rotation: (0.0, 0.3),
            subscriptions,
            remote_dirty: false,
            share,
            seen: Default::default(),
            me: cx.weak_entity(),
        }
    }

    /// Get focus handle
    pub fn focus_handle(&self) -> &FocusHandle {
        &self.focus_handle
    }

    // ── The document ───────────────────────────────────────────────────────

    /// A copy of the document, for compiling, saving and the AI session.
    pub fn graph_snapshot(&self, cx: &App) -> GraphDescription {
        self.canvas.read(cx).graph().clone()
    }

    /// The document for a worker: the same copy, as a `Result` for call sites that
    /// have nothing else to say when it is missing.
    pub(crate) fn document_snapshot(&self, cx: &App) -> Result<GraphDescription, String> {
        Ok(self.graph_snapshot(cx))
    }

    /// Replaces the document (load, reload). Undo history is dropped with it.
    pub(crate) fn install_graph(&mut self, graph: GraphDescription, cx: &mut Context<Self>) {
        self.canvas
            .update(cx, |canvas, cx| canvas.set_graph(graph, cx));
        {
            let mut history = plugin_editor_api::undo::lock(&self.history);
            history.clear();
            history.mark_saved();
        }
        self.remote_dirty = false;
        self.editing_comment = None;
        self.inline_pin = None;
        self.inline_pin_state.clear();
        self.pin_property_state.clear();
        self.detail_inputs.clear();
        cx.notify();
    }

    pub fn is_dirty(&self) -> bool {
        self.remote_dirty || plugin_editor_api::undo::lock(&self.history).is_dirty()
    }

    // ── Undo ───────────────────────────────────────────────────────────────

    /// The number that `editor_undo` and `editor_redo` are given to show that
    /// their caller saw this state. It moves with every edit made here, with
    /// a save, and with others' changes, which reach no history.
    pub(crate) fn revision(&self) -> u64 {
        plugin_editor_api::undo::lock(&self.history).revision() + self.peer_changes
    }

    /// Use the host's undo history (Pulsar-Native#931), registered under this
    /// material.
    /// The editor's own Undo and Redo go there too, for the `editor_undo` and
    /// `editor_redo` tools.
    pub fn set_undo_service(&mut self, service: UndoService, cx: &mut Context<Self>) {
        self.adopt_history(&service);
        self.undo_hand_over = Some(super::undo_ops::hand_over(&service, cx));
        self.undo_service = Some(service);
    }

    pub(crate) fn adopt_history(&self, service: &UndoService) {
        if let Some(path) = &self.current_material_path {
            let material = DocumentId::for_path(path);
            service.adopt(&DocumentId::new(format!("{material}#main")), &self.history);
        }
    }

    /// Take the last edit back. `Err` says that the step, or a part of it,
    /// changed nothing, for a caller that cannot see the graph.
    pub fn undo(&mut self, cx: &mut Context<Self>) -> Result<(), String> {
        let (history, canvas) = (self.history.clone(), self.canvas.clone());
        let mut taken_back = None;
        let undone = plugin_editor_api::undo::lock(&history).undo(|command| {
            canvas.update(cx, |canvas, cx| {
                // In a session others edit this graph: take back only what is
                // still as this edit left it.
                if ui::collab::Shared::get(cx).is_some() {
                    let own = command.changes.still_mine(canvas.graph());
                    taken_back = Some((own.changes.len(), command.changes.changes.len()));
                    canvas.undo_changes(&own, cx);
                    // Redo makes again only what was taken back.
                    command.commands = own.commands();
                    command.changes = own;
                } else {
                    canvas.undo_changes(&command.changes, cx)
                }
            });
            true
        });
        let Some(label) = undone else {
            return Err("there is nothing to undo; nothing was changed".to_owned());
        };
        // A step of which nothing was taken back has nothing to make again.
        if matches!(taken_back, Some((0, _))) {
            plugin_editor_api::undo::lock(&history).retain_mut(|entry| !entry.commands.is_empty());
        }
        self.after_edit(cx);
        match taken_back {
            Some((0, _)) => Err(format!(
                "\"{label}\" changed nothing: what it changed was changed by others since. The \
                 material is as it was, and that step is gone from the history."
            )),
            Some((own, all)) if own < all => Err(format!(
                "\"{label}\" was taken back only in part: the rest was changed by others since, \
                 and stays. Redo makes again only what was taken back. Read the material again \
                 before the next step."
            )),
            _ => Ok(()),
        }
    }

    /// Make the last edit taken back again. `Err` says why it could not be.
    pub fn redo(&mut self, cx: &mut Context<Self>) -> Result<(), String> {
        let (history, canvas) = (self.history.clone(), self.canvas.clone());
        let mut refused = None;
        let mut label = None;
        let redone = plugin_editor_api::undo::lock(&history).redo(|command| {
            label = Some(UndoEntry::label(command));
            canvas.update(cx, |canvas, cx| {
                canvas
                    .redo_commands(&command.commands, cx)
                    .map_err(|error| refused = Some(error.to_string()))
                    .is_ok()
            })
        });
        // A refused step changes the history too.
        self.after_edit(cx);
        if redone.is_some() {
            return Ok(());
        }
        Err(match (label, refused) {
            (Some(label), Some(why)) => format!(
                "\"{label}\" could not be made again ({why}). Nothing was changed; that step and \
                 whatever else could be redone are gone from the history."
            ),
            _ => "there is nothing to redo; nothing was changed".to_owned(),
        })
    }

    fn after_edit(&mut self, cx: &mut Context<Self>) {
        cx.notify();
    }

    // ── Canvas events ──────────────────────────────────────────────────────

    fn on_canvas_event(
        &mut self,
        event: &CanvasEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            CanvasEvent::Edited {
                label,
                commands,
                changes,
            } => {
                let mut history = plugin_editor_api::undo::lock(&self.history);
                history.push(Command {
                    label: (*label).to_string(),
                    commands: commands.clone(),
                    changes: changes.clone(),
                });
                history.seal();
                drop(history);
                self.after_edit(cx);
            }
            CanvasEvent::Rejected(why) => tracing::warn!("graph edit rejected: {why}"),
            CanvasEvent::SelectionChanged => {
                self.inline_pin = None;
                self.inline_pin_state.clear();
                cx.notify();
            }
            CanvasEvent::ViewChanged => {
                if self.inline_pin.is_some() {
                    cx.notify();
                }
            }
            CanvasEvent::Request(action) => self.on_canvas_request(action.clone(), window, cx),
            CanvasEvent::NodePicked {
                definition,
                graph_pos,
                source,
            } => self.place_picked(definition, *graph_pos, source.clone(), cx),
        }
    }

    fn on_canvas_request(&mut self, action: Action, window: &mut Window, cx: &mut Context<Self>) {
        match action {
            Action::EditPinWidget { node, pin } => {
                self.inline_pin_state.clear();
                self.inline_pin = Some((node, pin));
                cx.notify();
            }
            Action::CommentActivated(index) => self.start_comment_editing(index, window, cx),
            Action::ConnectionRefused(why) => tracing::debug!("connection refused: {why}"),
            _ => {}
        }
    }

    /// Adds the node picked in the canvas's picker where it was opened, wired to
    /// the dragged wire's source if there was one.
    fn place_picked(
        &mut self,
        definition: &str,
        graph_pos: Vec2,
        source: Option<graphy::PinRef>,
        cx: &mut Context<Self>,
    ) {
        let at = Position::new(snap(f64::from(graph_pos.x)), snap(f64::from(graph_pos.y)));
        self.add_node(definition, at, source, cx);
        cx.notify();
    }

    /// Adds a node of the catalogue to the graph, wired from `source` when given.
    /// One edit.
    pub(crate) fn add_node(
        &mut self,
        definition: &str,
        at: Position,
        source: Option<graphy::PinRef>,
        cx: &mut Context<Self>,
    ) -> Option<String> {
        let id = Uuid::new_v4().to_string();
        let node = self.profile.create_node(definition, &id, at)?;
        let mut commands = vec![GraphCommand::AddNode(node.clone())];
        if let Some(source) = source {
            let graph = self.canvas.read(cx).graph();
            commands.extend(graphy_gpui::connect_new_node_commands(
                &*self.profile,
                graph,
                &source,
                &node,
            ));
        }
        self.canvas
            .update(cx, |canvas, cx| canvas.apply("Add node", &commands, cx))
            .ok()?;
        Some(id)
    }

    // ── Node properties ────────────────────────────────────────────────────

    /// Sets (or with `None` removes) one property of a node as one edit. No-op when
    /// the value is unchanged.
    pub fn set_node_property(
        &mut self,
        node_id: &str,
        key: &str,
        value: Option<Value>,
        cx: &mut Context<Self>,
    ) {
        let unchanged = self
            .canvas
            .read(cx)
            .graph()
            .nodes
            .get(node_id)
            .is_some_and(|n| n.properties.get(key) == value.as_ref());
        if unchanged {
            return;
        }
        let command = GraphCommand::SetProperty {
            node: node_id.to_string(),
            key: key.to_string(),
            value,
        };
        let _ = self.canvas.update(cx, |canvas, cx| {
            canvas.apply("Edit property", &[command], cx)
        });
    }

    /// Sets the material's sidedness (`features::sidedness`) on its output
    /// node, as one edit.
    pub(crate) fn set_sidedness(&mut self, state: usize, cx: &mut Context<Self>) {
        let output = self
            .canvas
            .read(cx)
            .graph()
            .nodes
            .values()
            .find(|node| node.node_type == "fragment_output")
            .map(|node| node.id.clone());
        if let Some(output) = output {
            self.set_node_property(
                &output,
                DOUBLE_SIDED,
                crate::features::sidedness::property_of(state),
                cx,
            );
        }
    }

    // ── Comments ───────────────────────────────────────────────────────────

    /// Adds a comment at the centre of the view, around the selected nodes if any.
    pub fn add_comment(&mut self, cx: &mut Context<Self>) {
        if self.is_reading() {
            return;
        }
        let canvas = self.canvas.clone();
        let canvas_ref = canvas.read(cx);
        let (pan, zoom) = canvas_ref.view();
        let vp = canvas_ref.viewport();
        let at = Vec2::new(vp.x * 0.5 / zoom - pan.x, vp.y * 0.5 / zoom - pan.y);
        let mut comment = graphy::core::GraphComment::new(
            "Comment",
            Position::new(snap(f64::from(at.x)), snap(f64::from(at.y))),
            (300.0, 200.0),
        );
        comment.id = Uuid::new_v4().to_string();
        comment.color = [0.2, 0.4, 0.8, 0.35];
        let selected: Vec<String> = canvas_ref
            .controller()
            .selection
            .nodes
            .iter()
            .cloned()
            .collect();
        let rects: Vec<_> = selected
            .iter()
            .filter_map(|id| canvas_ref.scene().node(id))
            .map(|n| n.rect())
            .collect();
        if !rects.is_empty() {
            const PADDING: f32 = 30.0;
            let left = rects.iter().map(|r| r.min.x).fold(f32::INFINITY, f32::min) - PADDING;
            let top = rects.iter().map(|r| r.min.y).fold(f32::INFINITY, f32::min) - PADDING;
            let right = rects
                .iter()
                .map(|r| r.max.x)
                .fold(f32::NEG_INFINITY, f32::max)
                + PADDING;
            let bottom = rects
                .iter()
                .map(|r| r.max.y)
                .fold(f32::NEG_INFINITY, f32::max)
                + PADDING;
            comment.position = Position::new(snap(f64::from(left)), snap(f64::from(top)));
            comment.size = (
                snap(f64::from(right - left)).max(100.0),
                snap(f64::from(bottom - top)).max(50.0),
            );
            comment.contained_node_ids = selected;
        }
        let index = canvas_ref.graph().comments.len();
        let _ = canvas.update(cx, |canvas, cx| {
            canvas.apply(
                "Add comment",
                &[GraphCommand::AddComment { index, comment }],
                cx,
            )
        });
    }

    fn start_comment_editing(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(text) = self
            .canvas
            .read(cx)
            .graph()
            .comments
            .get(index)
            .map(|c| c.text.clone())
        else {
            return;
        };
        self.editing_comment = Some(index);
        self.comment_input
            .update(cx, |input, cx| input.set_value(text, window, cx));
        let handle = self.comment_input.read(cx).focus_handle(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    /// Renames a comment as one edit.
    pub(crate) fn set_comment_text(&mut self, index: usize, text: String, cx: &mut Context<Self>) {
        let changed = self
            .canvas
            .read(cx)
            .graph()
            .comments
            .get(index)
            .is_some_and(|c| c.text != text);
        if changed {
            let _ = self.canvas.update(cx, |canvas, cx| {
                canvas.apply(
                    "Edit comment",
                    &[GraphCommand::EditComment {
                        index,
                        text: Some(text),
                        color: None,
                        contained_node_ids: None,
                    }],
                    cx,
                )
            });
        }
    }

    fn finish_comment_editing(&mut self, cx: &mut Context<Self>) {
        let Some(index) = self.editing_comment.take() else {
            return;
        };
        let text = self.comment_input.read(cx).text().to_string();
        self.set_comment_text(index, text, cx);
        cx.notify();
    }

    /// Closes the value editor on a pin, which would hold the value it opened
    /// with.
    pub(super) fn close_inline_pin(&mut self, cx: &mut Context<Self>) {
        if self.inline_pin.take().is_some() {
            self.inline_pin_state.clear();
            cx.notify();
        }
    }

    // ── Selection helpers ──────────────────────────────────────────────────

    /// Selects `id` in the graph and brings it into view.
    pub(crate) fn focus_node(&mut self, id: &str, cx: &mut Context<Self>) {
        let id = id.to_string();
        self.canvas.update(cx, |canvas, cx| {
            canvas.select_nodes([id.clone()], cx);
            canvas.center_on(&id, cx);
        });
    }

    /// Cycles through the catalogue of node ids for tools that need one at a time.
    pub fn node(&self, id: &str, cx: &App) -> Option<NodeInstance> {
        self.canvas.read(cx).graph().nodes.get(id).cloned()
    }
}
