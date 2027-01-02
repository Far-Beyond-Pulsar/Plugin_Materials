//! The canvas area: the canvas and the comment title editor over it. The canvas draws
//! and handles input, and owns the context menu and node picker; the title editor is
//! editor chrome Graphy leaves to the host.

use super::panel::ShaderEditorPanel;
use gpui::*;
use ui::input::TextInput;

impl ShaderEditorPanel {
    /// The canvas of the document and the overlays over it.
    pub(crate) fn render_center(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = crate::theme::graph_theme(cx);
        if self.canvas.read(cx).theme() != &theme {
            self.canvas
                .update(cx, |canvas, cx| canvas.set_theme(theme, cx));
        }
        let canvas = self.canvas.clone();
        if let Some(comment) = self
            .editing_comment
            .and_then(|i| canvas.read(cx).graph().comments.get(i))
        {
            let name = format!("comment#{}", comment.id);
            self.share.caret(&self.comment_input, &name, window, cx);
        }
        div()
            .relative()
            .size_full()
            .on_action(cx.listener(|editor, _: &plugin_editor_api::Undo, _, cx| {
                // What it could not do shows on the canvas.
                let _ = editor.undo(cx);
            }))
            .on_action(cx.listener(|editor, _: &plugin_editor_api::Redo, _, cx| {
                // What it could not do shows on the canvas.
                let _ = editor.redo(cx);
            }))
            .child(div().size_full().child(canvas))
            .child(self.render_comment_editor(cx))
            .children(self.render_inline_pin_editor(window, cx))
            .into_any_element()
    }

    fn render_inline_pin_editor(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let (node_id, pin_id) = self.inline_pin.clone()?;
        let canvas = self.canvas.read(cx);
        if canvas.read_only() {
            return None;
        }
        let scene = canvas.scene();
        let node_index = scene.node_index(&node_id)?;
        let pin_index = scene
            .node(&node_id)?
            .inputs
            .iter()
            .position(|pin| pin.id == pin_id && !pin.connected && !pin.hidden)?;
        let rect = scene.widget_rect(node_index, pin_index)?;
        let (_, zoom) = canvas.view();
        if !graphy_render::LodTier::for_zoom(zoom).shows_pin_labels() {
            return None;
        }
        let origin = canvas.graph_to_window(rect.min);
        let viewport = canvas.viewport();
        let canvas_bounds = Bounds {
            origin: canvas.local_to_window(graphy_render::Vec2::new(0., 0.)),
            size: size(px(viewport.x), px(viewport.y)),
        };
        if !canvas_bounds.contains(&canvas.graph_to_window(rect.center())) {
            return None;
        }
        let chip = Bounds {
            origin,
            size: size(px(rect.width() * zoom), px(rect.height() * zoom)),
        };
        let node = self.canvas.read(cx).graph().nodes.get(&node_id)?.clone();
        let pin = node.inputs.get(pin_index)?;
        let editor = crate::ui_components::properties::PropertiesRenderer::render_input_pin_row(
            self, &node, pin, false, true, window, cx,
        );
        let panel = cx.weak_entity();
        let close = move |_: &mut Window, cx: &mut App| {
            let _ = panel.update(cx, |this, cx| {
                this.inline_pin = None;
                this.inline_pin_state.clear();
                cx.notify();
            });
        };
        Some(ui_common::inspector::pin_editor_overlay(
            chip,
            canvas_bounds,
            editor,
            close,
            window,
            cx,
        ))
    }

    /// Title editor over the comment being renamed.
    fn render_comment_editor(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(index) = self.editing_comment else {
            return div().into_any_element();
        };
        let canvas = self.canvas.read(cx);
        let Some(comment) = canvas.graph().comments.get(index) else {
            return div().into_any_element();
        };
        let (_, zoom) = canvas.view();
        let title_h = (30.0 * zoom).clamp(18.0, 44.0);
        let title_w = (comment.size.0 as f32 * zoom - 24.0 * zoom).max(80.0);
        let origin = canvas.graph_to_window(graphy_render::Vec2::new(
            comment.position.x as f32,
            comment.position.y as f32,
        ));
        let position = Point::new(origin.x + px(12.0 * zoom), origin.y + px(6.0 * zoom));
        deferred(
            anchored()
                .position(position)
                .snap_to_window_with_margin(px(4.0))
                .anchor(Corner::TopLeft)
                .child(
                    div().occlude().w(px(title_w)).h(px(title_h * 0.68)).child(
                        TextInput::new(&self.comment_input)
                            .appearance(false)
                            .bordered(false)
                            .focus_bordered(false),
                    ),
                ),
        )
        .with_priority(2)
        .into_any_element()
    }
}
