//! Workspace initialization and layout
//!
//! Handles setting up the docking workspace: the canvas in the centre, the
//! preview and graph tools on the left, and a full-height details inspector
//! on the right.

use gpui::*;
use std::sync::Arc;
use ui::dock::{DockItem, DockPlacement, PanelView};
use ui::workspace::Workspace;

use crate::editor::panel::ShaderEditorPanel;
use crate::editor::workspace_panels::{
    CanvasPanel, CompilerPanel, FindPanel, PreviewPanel, PropertiesPanel,
};

impl ShaderEditorPanel {
    /// Initialize the docking workspace with panels
    pub fn initialize_workspace(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.workspace.is_some() {
            return;
        }

        let editor = cx.entity().downgrade();
        let workspace = cx.new(|cx| {
            Workspace::new_with_channel(
                "shader-editor-workspace",
                ui::dock::DockChannel(1),
                window,
                cx,
            )
        });

        workspace.update(cx, |workspace, cx| {
            let dock = workspace.dock_area().downgrade();

            let canvas = cx.new(|cx| CanvasPanel::new(editor.clone(), cx));
            let compiler = cx.new(|cx| CompilerPanel::new(editor.clone(), cx));
            let find = cx.new(|cx| FindPanel::new(editor.clone(), window, cx));
            self.find_panel = Some(find.clone());
            let properties = cx.new(|cx| PropertiesPanel::new(editor.clone(), cx));
            let preview = cx.new(|cx| PreviewPanel::new(editor.clone(), cx));

            let center = DockItem::tabs(
                vec![Arc::new(canvas) as Arc<dyn PanelView>],
                Some(0),
                &dock,
                window,
                cx,
            );
            let left = DockItem::split_with_sizes(
                Axis::Vertical,
                vec![
                    DockItem::tabs(vec![Arc::new(preview)], None, &dock, window, cx),
                    DockItem::tabs(
                        vec![Arc::new(find), Arc::new(compiler)],
                        None,
                        &dock,
                        window,
                        cx,
                    ),
                ],
                vec![Some(px(260.)), None],
                &dock,
                window,
                cx,
            );
            let right = DockItem::tabs(vec![Arc::new(properties)], None, &dock, window, cx);
            workspace.initialize(center, Some(left), Some(right), None, window, cx);
        });

        self.workspace = Some(workspace);
    }

    /// Bring the Find panel to the front, wherever it was moved to, and put
    /// the cursor in its search field. A closed one comes back on the left.
    pub fn show_find(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(workspace), Some(find)) = (&self.workspace, &self.find_panel) else {
            return;
        };
        let dock = workspace.read(cx).dock_area().clone();
        let place = dock
            .read(cx)
            .tab_panels(cx)
            .into_iter()
            .find_map(|(placement, tabs)| {
                let index = tabs
                    .read(cx)
                    .index_of_panel_by_entity_id(find.entity_id())?;
                Some((placement, tabs, index))
            });
        let placement = match place {
            Some((placement, tabs, index)) => {
                tabs.update(cx, |tabs, cx| tabs.set_active_tab(index, window, cx));
                placement
            }
            None => {
                let find = Arc::new(find.clone());
                dock.update(cx, |dock, cx| {
                    dock.add_panel(find, DockPlacement::Left, None, window, cx)
                });
                DockPlacement::Left
            }
        };
        dock.update(cx, |dock, cx| {
            if placement != DockPlacement::Center && !dock.is_dock_open(placement, cx) {
                dock.toggle_dock(placement, window, cx);
            }
        });
        find.update(cx, |find, cx| find.focus_search(window, cx));
    }
}

#[cfg(test)]
mod tests {
    use gpui::{AppContext as _, Entity, Focusable as _, TestAppContext, VisualTestContext};
    use ui::dock::DockPlacement;

    use crate::ShaderEditorPanel;

    /// The place of the Find panel, and whether its tab is the shown one.
    fn find_tab(
        panel: &Entity<ShaderEditorPanel>,
        cx: &mut VisualTestContext,
    ) -> Option<(DockPlacement, bool)> {
        panel.read_with(cx, |panel, cx| {
            let find = panel.find_panel.as_ref().unwrap().entity_id();
            let dock = panel.workspace.as_ref().unwrap().read(cx).dock_area();
            let groups = dock.read(cx).tab_panels(cx);
            groups.into_iter().find_map(|(placement, tabs)| {
                let tabs = tabs.read(cx);
                let index = tabs.index_of_panel_by_entity_id(find)?;
                Some((placement, tabs.active_tab_index() == Some(index)))
            })
        })
    }

    #[gpui::test]
    fn find_shows_its_panel_with_the_cursor_in_the_search_field(cx: &mut TestAppContext) {
        cx.executor().allow_parking();
        cx.update(ui::init);
        let folder = tempfile::tempdir().unwrap();
        let mut built = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let panel = cx.new(|cx| {
                ShaderEditorPanel::new_with_path(folder.path().join("A.material"), window, cx)
                    .unwrap()
            });
            panel.update(cx, |panel, cx| {
                panel.load_error = None;
                panel.initialize_workspace(window, cx);
            });
            built = Some(panel);
            gpui::Empty
        });
        let panel = built.unwrap();
        let dock = panel.read_with(cx, |panel, cx| {
            let workspace = panel.workspace.as_ref().unwrap();
            workspace.read(cx).dock_area().clone()
        });
        let show = |cx: &mut VisualTestContext| {
            panel.update_in(cx, |panel, window, cx| panel.show_find(window, cx));
            let focused = panel.update_in(cx, |panel, window, cx| {
                let search = panel.find_panel.as_ref().unwrap().read(cx).search();
                search.focus_handle(cx).is_focused(window)
            });
            assert!(focused, "the cursor is in the search field");
        };

        // Behind another tab, in a dock that is folded away.
        dock.update_in(cx, |dock, window, cx| {
            let (_, tabs) = dock
                .tab_panels(cx)
                .into_iter()
                .find(|(_, tabs)| tabs.read(cx).all_panels().len() == 2)
                .expect("Find shares its place with the compiler's messages");
            tabs.update(cx, |tabs, cx| tabs.set_active_tab(1, window, cx));
            dock.toggle_dock(DockPlacement::Left, window, cx);
        });
        assert_eq!(find_tab(&panel, cx), Some((DockPlacement::Left, false)));
        show(cx);
        assert_eq!(find_tab(&panel, cx), Some((DockPlacement::Left, true)));
        assert!(dock.read_with(cx, |dock, cx| dock.is_dock_open(DockPlacement::Left, cx)));

        // Closed.
        dock.update_in(cx, |dock, window, cx| {
            let find = panel.read(cx).find_panel.clone().unwrap();
            dock.remove_panel(std::sync::Arc::new(find), DockPlacement::Left, window, cx);
        });
        cx.run_until_parked();
        assert_eq!(find_tab(&panel, cx), None);
        show(cx);
        assert_eq!(find_tab(&panel, cx), Some((DockPlacement::Left, true)));
    }
}
