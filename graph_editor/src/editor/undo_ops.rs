//! The editor's own Undo and Redo as the host holds them, for the
//! `editor_undo` and `editor_redo` tools.

use std::sync::Arc;

use gpui::*;
use plugin_editor_api::{EditorUndo, EditorUndoState, UndoService, UndoStep};

use super::panel::ShaderEditorPanel;

/// Give the host this editor's Undo and Redo. The editor keeps what is
/// returned; the host's hold ends with it.
pub(super) fn hand_over(
    service: &UndoService,
    cx: &mut Context<ShaderEditorPanel>,
) -> Arc<dyn EditorUndo> {
    let undo: Arc<dyn EditorUndo> = Arc::new(HandOver(cx.weak_entity()));
    service.register_editor(cx.entity_id(), &undo);
    undo
}

struct HandOver(WeakEntity<ShaderEditorPanel>);

impl HandOver {
    /// The editor, once it holds its material.
    fn editor(&self, cx: &App) -> Result<Entity<ShaderEditorPanel>, String> {
        let editor = self
            .0
            .upgrade()
            .ok_or_else(|| "the editor was closed; nothing was changed".to_owned())?;
        let panel = editor.read(cx);
        if panel.is_reading() {
            return Err(
                "the material is still loading from disk; nothing was changed, retry in a moment"
                    .to_owned(),
            );
        }
        if let Some(error) = &panel.load_error {
            return Err(format!(
                "the material could not be loaded, so nothing was changed: {error}"
            ));
        }
        Ok(editor)
    }
}

impl EditorUndo for HandOver {
    fn state(&self, cx: &mut App) -> Result<EditorUndoState, String> {
        let editor = self.editor(cx)?;
        let panel = editor.read(cx);
        let revision = panel.revision();
        let history = plugin_editor_api::undo::lock(&panel.history);
        Ok(EditorUndoState {
            revision,
            undo: history.undo_label(),
            redo: history.redo_label(),
        })
    }

    fn step(&self, step: UndoStep, window: &mut Window, cx: &mut App) -> Result<(), String> {
        self.editor(cx)?.update(cx, |panel, cx| {
            let old = panel.graph_snapshot(cx);
            let done = match step {
                UndoStep::Undo => panel.undo(cx),
                UndoStep::Redo => panel.redo(cx),
            };
            let new = panel.graph_snapshot(cx);
            // A tool's step can come while a field here has the focus, which
            // the keys of Undo never do.
            panel.follow_graph_change(&old, &new, window, cx);
            panel.close_inline_pin(cx);
            done
        })
    }
}

#[cfg(test)]
mod tests {
    // Named one by one: a glob would bring in gpui's own `test` attribute.
    use super::ShaderEditorPanel;
    use gpui::{AppContext as _, Entity, TestAppContext, WindowHandle};
    use plugin_editor_api::{EditorUndo, EditorUndoState, UndoService, UndoStep};
    use std::sync::Arc;
    use ui::collab::SharedModel as _;

    struct Editor {
        window: WindowHandle<gpui::Empty>,
        panel: Entity<ShaderEditorPanel>,
        handed: Arc<dyn EditorUndo>,
    }

    /// An editor of no file, and what it hands to the host.
    fn open(cx: &mut TestAppContext) -> Editor {
        cx.executor().allow_parking();
        cx.update(ui::init);
        let service = UndoService::new();
        let window = cx.add_window(|_, _| gpui::Empty);
        let panel = window
            .update(cx, |_, window, cx| {
                cx.new(|cx| ShaderEditorPanel::new(window, cx))
            })
            .unwrap();
        panel.update(cx, |panel, cx| panel.set_undo_service(service.clone(), cx));
        cx.run_until_parked();
        let handed = service.editor(panel.entity_id()).expect("handed over");
        Editor {
            window,
            panel,
            handed,
        }
    }

    impl Editor {
        fn state(&self, cx: &mut TestAppContext) -> Result<EditorUndoState, String> {
            cx.update(|cx| self.handed.state(cx))
        }

        fn step(&self, cx: &mut TestAppContext, step: UndoStep) -> Result<(), String> {
            let done = self
                .window
                .update(cx, |_, window, cx| self.handed.step(step, window, cx))
                .unwrap();
            cx.run_until_parked();
            done
        }

        fn add_comment(&self, cx: &mut TestAppContext) {
            self.panel.update(cx, |panel, cx| panel.add_comment(cx));
            cx.run_until_parked();
        }

        fn comments(&self, cx: &mut TestAppContext) -> usize {
            self.panel
                .read_with(cx, |panel, cx| panel.graph_snapshot(cx).comments.len())
        }
    }

    #[gpui::test]
    fn a_tool_takes_an_edit_back_and_makes_it_again(cx: &mut TestAppContext) {
        let editor = open(cx);
        let before = editor.state(cx).unwrap();
        assert_eq!((before.undo.as_ref(), before.redo.as_ref()), (None, None));
        assert_eq!(editor.state(cx).unwrap(), before, "reading changes nothing");

        editor.add_comment(cx);
        let edited = editor.state(cx).unwrap();
        assert!(edited.revision > before.revision && edited.undo.is_some());

        editor.step(cx, UndoStep::Undo).unwrap();
        assert_eq!(editor.comments(cx), 0);
        let undone = editor.state(cx).unwrap();
        assert!(undone.revision > edited.revision);
        assert_eq!(undone.redo, edited.undo);

        editor.step(cx, UndoStep::Redo).unwrap();
        assert_eq!(editor.comments(cx), 1);
        let redone = editor.state(cx).unwrap();
        assert!(redone.revision > undone.revision && redone.redo.is_none());

        let nothing = editor.step(cx, UndoStep::Redo).unwrap_err();
        assert!(nothing.contains("nothing was changed"), "{nothing}");
    }

    #[gpui::test]
    fn others_changes_move_the_revision(cx: &mut TestAppContext) {
        let editor = open(cx);
        let before = editor.state(cx).unwrap();
        editor
            .window
            .update(cx, |_, window, cx| {
                editor.panel.update(cx, |panel, cx| {
                    let model = panel.shared_snapshot(cx).expect("a model");
                    panel.shared_apply(model, window, cx);
                })
            })
            .unwrap();
        assert!(editor.state(cx).unwrap().revision > before.revision);
    }

    #[gpui::test]
    fn a_material_being_read_is_not_stepped(cx: &mut TestAppContext) {
        let editor = open(cx);
        editor.add_comment(cx);
        editor
            .panel
            .update(cx, |panel, _| panel.file_loading = true);

        let read = editor.state(cx).expect_err("still loading");
        assert!(read.contains("loading"), "{read}");
        let stepped = editor.step(cx, UndoStep::Undo).expect_err("still loading");
        assert!(stepped.contains("loading"), "{stepped}");
        assert_eq!(editor.comments(cx), 1);
    }
}
