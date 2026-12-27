//! Details panel: the properties of the selected node or comment.
//!
//! Reads the selection and the document from the canvas and writes edits back
//! through the editor as graph commands, so every change is one undo step. The
//! shader-specific controls live here: reflected property widgets for pin default
//! values (colours, textures, vectors), plain text for the basic WGSL types, and
//! text fields for a node's other properties.

use gpui::*;
use graphy::{DataType, NodeInstance, PinInstance};
use materials_component::graph::{
    double_sided_value, DOUBLE_SIDED, EMISSIVE_LIGHTS_SCENE, TRANSMISSION, TRANSMISSION_DIRECTIONAL,
};
use pulsar_reflection::RUNTIME_TYPE_REGISTRY;
use rust_i18n::t;
use serde_json::Value;
use std::any::Any;
use std::sync::Arc;
use ui::button::{Button, ButtonVariants as _};
use ui::checkbox::Checkbox;
use ui::input::{InputEvent, InputState, TextInput};
use ui::{
    h_flex, v_flex, ActiveTheme as _, Disableable as _, IconName, Selectable as _, Sizable as _,
    StyledExt,
};
use ui_common::inspector::{Inspector, InspectorRow};
use ui_common::inspector_model::{CardDesc, PropDesc};
use ui_common::reflected_properties_panel::rgba_to_hsla;

use crate::definitions::NodeDefinitions;
use crate::editor::panel::ShaderEditorPanel;
use crate::features::sidedness;
use crate::profile::text_to_value;
use crate::types::type_name;

/// Renderer for the details panel
pub struct PropertiesRenderer;

impl PropertiesRenderer {
    pub fn render(
        panel: &mut ShaderEditorPanel,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> impl IntoElement {
        let (nodes, comments) = {
            let selection = &panel.canvas.read(cx).controller().selection;
            (
                selection.nodes.iter().cloned().collect::<Vec<_>>(),
                selection.comments.iter().copied().collect::<Vec<_>>(),
            )
        };
        if let ([id], []) = (nodes.as_slice(), comments.as_slice()) {
            let node = panel.canvas.read(cx).graph().nodes.get(id).cloned();
            if let Some(node) = node {
                return Self::render_node(panel, node, window, cx);
            }
        }
        let count = nodes.len() + comments.len();
        let content = Self::render_properties_content(panel, &nodes, &comments, window, cx);
        v_flex()
            .size_full()
            .bg(cx.theme().sidebar)
            .child(
                h_flex()
                    .w_full()
                    .px_2()
                    .py_1p5()
                    .bg(cx.theme().secondary)
                    .border_b_1()
                    .border_color(cx.theme().border)
                    .items_center()
                    .gap_2()
                    .child(
                        ui::Icon::new(IconName::Settings)
                            .size(px(16.0))
                            .text_color(cx.theme().info),
                    )
                    .child(
                        div()
                            .text_sm()
                            .font_semibold()
                            .text_color(cx.theme().foreground)
                            .child(t!("ShaderEditor.Details.Title").to_string()),
                    )
                    .child(
                        div().flex_1().text_right().child(
                            div()
                                .text_xs()
                                .text_color(cx.theme().muted_foreground)
                                .child(match count {
                                    0 => t!("ShaderEditor.Details.None").to_string(),
                                    1 => t!("ShaderEditor.Details.OneItem").to_string(),
                                    n => t!("ShaderEditor.Details.Items", count = n).to_string(),
                                }),
                        ),
                    ),
            )
            .child(
                v_flex()
                    .flex_1()
                    .overflow_hidden()
                    .p_3()
                    .scrollable(Axis::Vertical)
                    .child(content),
            )
            .into_any_element()
    }

    fn render_properties_content(
        panel: &mut ShaderEditorPanel,
        nodes: &[String],
        comments: &[usize],
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        match (nodes, comments) {
            ([_], []) => Self::render_empty_state(cx),
            ([], [index]) => Self::render_comment(panel, *index, window, cx),
            ([], []) => Self::render_empty_state(cx),
            (nodes, comments) => {
                Self::render_multi_selection_state(nodes.len(), comments.len(), cx)
            }
        }
    }

    /// A text input kept in step with `current` while it is not being typed in,
    /// which sends edits to `apply`.
    fn text_input(
        panel: &mut ShaderEditorPanel,
        key: String,
        current: &str,
        placeholder: String,
        apply: impl Fn(&mut ShaderEditorPanel, String, &mut Context<ShaderEditorPanel>) + 'static,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> Entity<InputState> {
        if let Some(existing) = panel.detail_inputs.get(&key) {
            panel.share.caret(existing, &key, window, cx);
            let existing = existing.clone();
            let focused = existing.read(cx).focus_handle(cx).is_focused(window);
            if !focused && existing.read(cx).text().to_string() != current {
                existing.update(cx, |input, cx| {
                    input.set_value(current.to_string(), window, cx)
                });
            }
            return existing;
        }
        let input = cx.new(|cx| {
            let mut input = InputState::new(window, cx).placeholder(placeholder);
            input.set_value(current.to_string(), window, cx);
            input
        });
        cx.subscribe_in(
            &input,
            window,
            move |this, state: &Entity<InputState>, event: &InputEvent, _window, cx| {
                if matches!(
                    event,
                    InputEvent::Change | InputEvent::Blur | InputEvent::PressEnter { .. }
                ) {
                    let text = state.read(cx).text().to_string();
                    apply(this, text, cx);
                }
            },
        )
        .detach();
        panel.share.caret(&input, &key, window, cx);
        panel.detail_inputs.insert(key, input.clone());
        input
    }

    fn render_node(
        panel: &mut ShaderEditorPanel,
        node: NodeInstance,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let definitions = NodeDefinitions::load();
        let title = definitions
            .get_node_definition(&node.node_type)
            .map_or_else(|| format_property_name(&node.node_type), |d| d.name.clone());
        let mut fields = Vec::new();
        fields.extend(node.inputs.iter().map(|pin| {
            PropDesc::graph_field(
                &pin.id,
                format_property_name(&pin.pin.name),
                &t!("ShaderEditor.Properties.Inputs"),
                0,
                false,
            )
        }));
        fields.extend(node.outputs.iter().map(|pin| {
            PropDesc::graph_field(
                &pin.id,
                format_property_name(&pin.pin.name),
                &t!("ShaderEditor.Properties.Outputs"),
                1,
                true,
            )
        }));
        let inputs: std::collections::HashSet<_> = node.inputs.iter().map(|pin| &pin.id).collect();
        let mut keys: Vec<_> = node
            .properties
            .keys()
            .filter(|key| {
                !inputs.contains(key)
                    && ![
                        EMISSIVE_LIGHTS_SCENE,
                        DOUBLE_SIDED,
                        TRANSMISSION,
                        TRANSMISSION_DIRECTIONAL,
                    ]
                    .contains(&key.as_str())
            })
            .collect();
        keys.sort_unstable();
        fields.extend(keys.into_iter().map(|key| {
            PropDesc::graph_field(
                key,
                format_property_name(key),
                &t!("ShaderEditor.Properties.Group"),
                2,
                false,
            )
        }));
        // A switch of the material, listed whether or not the graph sets it.
        if node.node_type == "fragment_output" {
            fields.push(PropDesc::graph_field(
                DOUBLE_SIDED,
                sidedness_title(),
                &t!("ShaderEditor.Properties.Surface"),
                2,
                false,
            ));
            for key in [TRANSMISSION, TRANSMISSION_DIRECTIONAL] {
                fields.push(PropDesc::graph_field(
                    key,
                    light_through_label(key),
                    &t!("ShaderEditor.Properties.LightThrough"),
                    2,
                    false,
                ));
            }
            fields.push(PropDesc::graph_field(
                EMISSIVE_LIGHTS_SCENE,
                format_property_name(EMISSIVE_LIGHTS_SCENE),
                &t!("ShaderEditor.Properties.Emission"),
                2,
                false,
            ));
        }
        // The names are what `render_inspector_row` matches; labels are drawn.
        let info = t!("ShaderEditor.Properties.NodeInfo").to_string();
        fields.extend(
            [
                ("Node ID", t!("ShaderEditor.Properties.NodeId")),
                ("Type", t!("ShaderEditor.Properties.Type")),
                ("Position", t!("ShaderEditor.Properties.Position")),
            ]
            .map(|(name, label)| PropDesc::graph_field(name, label.to_string(), &info, 3, true)),
        );
        let card = CardDesc {
            key: node.node_type.clone(),
            title,
            props: fields,
            custom: false,
            note: None,
        };
        panel.inspected_node = Some(Arc::new(node));
        let inspector = panel.node_inspector.get_or_insert_with(|| {
            Inspector::new(
                "shader-node-details",
                ui_common::inspector::SearchPlaceholder::Translated(|| {
                    rust_i18n::t!("ShaderEditor.Properties.SearchNodeProperties").into_owned()
                }),
                0,
                |this: &mut ShaderEditorPanel| {
                    this.node_inspector
                        .as_mut()
                        .expect("node inspector initialized")
                },
                window,
                cx,
            )
        });
        inspector.set_cards(vec![card]);
        inspector.render(Self::render_inspector_row, cx)
    }

    fn render_inspector_row(
        panel: &mut ShaderEditorPanel,
        row: InspectorRow,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let InspectorRow::Property { card, prop } = row else {
            return div().into_any_element();
        };
        let Some(node) = panel.inspected_node.clone() else {
            return div().into_any_element();
        };
        let Some(field) = panel
            .node_inspector
            .as_ref()
            .and_then(|i| i.card(card))
            .and_then(|c| c.props.get(prop))
            .cloned()
        else {
            return div().into_any_element();
        };
        // The section a row is in is its order and name, not its translated title.
        let element =
            match (field.category_order, field.name.as_str()) {
                (Some(0), _) => node
                    .inputs
                    .iter()
                    .find(|pin| pin.id == field.name)
                    .map(|pin| {
                        let connected = panel
                            .canvas
                            .read(cx)
                            .graph()
                            .connections
                            .iter()
                            .any(|c| c.target_node == node.id && c.target_pin == pin.id);
                        Self::render_input_pin_row(panel, &node, pin, connected, false, window, cx)
                    }),
                (Some(1), _) => node
                    .outputs
                    .iter()
                    .find(|pin| pin.id == field.name)
                    .map(|pin| Self::render_pin_row(pin, cx).into_any_element()),
                (Some(2), DOUBLE_SIDED) => Some(Self::render_sidedness(panel, &node, cx)),
                (Some(2), TRANSMISSION | TRANSMISSION_DIRECTIONAL) => Some(
                    Self::render_light_through(panel, &node, &field.name, window, cx),
                ),
                (Some(2), EMISSIVE_LIGHTS_SCENE) => {
                    Some(Self::render_lights_scene(panel, &node, cx))
                }
                (Some(2), _) => node.properties.get(&field.name).map(|value| {
                    Self::render_property_field(panel, &node, &field.name, value, window, cx)
                }),
                (Some(3), _) => {
                    let value = match field.name.as_str() {
                        "Node ID" => node.id.clone(),
                        "Type" => node.node_type.clone(),
                        _ => format!("({:.0}, {:.0})", node.position.x, node.position.y),
                    };
                    Some(Self::render_info_row(&field.display_name, &value, cx).into_any_element())
                }
                _ => None,
            };
        let element = element.unwrap_or_else(|| div().into_any_element());
        panel
            .node_inspector
            .as_ref()
            .expect("node inspector initialized")
            .wrap_row(card, prop, element, cx)
    }

    fn render_comment(
        panel: &mut ShaderEditorPanel,
        index: usize,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let Some(comment) = panel.canvas.read(cx).graph().comments.get(index).cloned() else {
            return Self::render_empty_state(cx);
        };
        let [r, g, b, a] = comment.color;
        let swatch = gpui::Rgba {
            r,
            g,
            b,
            a: a.max(0.35),
        };
        let key = format!("comment#{}", comment.id);
        let id = comment.id.clone();
        let input = Self::text_input(
            panel,
            key,
            &comment.text,
            t!("ShaderEditor.CommentPlaceholder").to_string(),
            move |this, text, cx| {
                // By id: others may add or remove comments before this one.
                let found = this
                    .canvas
                    .read(cx)
                    .graph()
                    .comments
                    .iter()
                    .position(|c| c.id == id);
                let index = if id.is_empty() { Some(index) } else { found };
                if let Some(index) = index {
                    this.set_comment_text(index, text, cx);
                }
            },
            window,
            cx,
        );
        v_flex()
            .gap_4()
            .child(
                h_flex()
                    .items_center()
                    .gap_3()
                    .child(
                        ui::Icon::new(IconName::Info)
                            .size(px(18.0))
                            .text_color(cx.theme().info),
                    )
                    .child(
                        div()
                            .text_lg()
                            .font_bold()
                            .text_color(cx.theme().foreground)
                            .child(comment.text.clone()),
                    ),
            )
            .child(Self::render_separator(cx))
            .child(
                v_flex()
                    .gap_3()
                    .child(Self::render_section_header(
                        &t!("ShaderEditor.Details.CommentProperties").to_string(),
                        cx,
                    ))
                    .child(
                        v_flex()
                            .gap_2()
                            .child(
                                div()
                                    .text_xs()
                                    .font_semibold()
                                    .text_color(cx.theme().muted_foreground)
                                    .child(t!("ShaderEditor.Details.Name").to_string()),
                            )
                            .child(div().w_full().child(TextInput::new(&input))),
                    )
                    .child(
                        h_flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_xs()
                                    .font_semibold()
                                    .text_color(cx.theme().muted_foreground)
                                    .child(t!("ShaderEditor.Details.Color").to_string()),
                            )
                            .child(
                                div()
                                    .w(px(24.0))
                                    .h(px(24.0))
                                    .rounded(px(4.0))
                                    .border_1()
                                    .border_color(cx.theme().border)
                                    .bg(gpui::Hsla::from(swatch)),
                            ),
                    ),
            )
            .child(Self::render_separator(cx))
            .child(
                v_flex()
                    .gap_3()
                    .child(Self::render_section_header(
                        &t!("ShaderEditor.Details.CommentInfo").to_string(),
                        cx,
                    ))
                    .child(Self::render_info_row(
                        &t!("ShaderEditor.Details.CommentId").to_string(),
                        &comment.id,
                        cx,
                    ))
                    .child(Self::render_info_row(
                        &t!("ShaderEditor.Details.Position").to_string(),
                        &format!("({:.0}, {:.0})", comment.position.x, comment.position.y),
                        cx,
                    ))
                    .child(Self::render_info_row(
                        &t!("ShaderEditor.Details.Size").to_string(),
                        &format!("{:.0} × {:.0} px", comment.size.0, comment.size.1),
                        cx,
                    ))
                    .child(Self::render_info_row(
                        &t!("ShaderEditor.Details.ContainedNodes").to_string(),
                        &comment.contained_node_ids.len().to_string(),
                        cx,
                    )),
            )
            .into_any_element()
    }

    fn render_multi_selection_state(
        node_count: usize,
        comment_count: usize,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let summary = match (node_count, comment_count) {
            (n, 0) => t!("ShaderEditor.Details.NodesSelected", count = n).to_string(),
            (0, c) => t!("ShaderEditor.Details.CommentsSelected", count = c).to_string(),
            (n, c) => t!("ShaderEditor.Details.BothSelected", nodes = n, comments = c).to_string(),
        };
        v_flex()
            .size_full()
            .items_center()
            .justify_center()
            .gap_2()
            .child(
                ui::Icon::new(IconName::Copy)
                    .size(px(20.0))
                    .text_color(cx.theme().muted_foreground.opacity(0.5)),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(summary),
            )
            .into_any_element()
    }

    fn render_section_header(title: &str, cx: &mut Context<ShaderEditorPanel>) -> impl IntoElement {
        h_flex().items_center().gap_2().child(
            div()
                .text_xs()
                .font_bold()
                .text_color(cx.theme().foreground)
                .child(title.to_uppercase()),
        )
    }

    fn render_separator(cx: &mut Context<ShaderEditorPanel>) -> impl IntoElement {
        div().w_full().h_px().bg(cx.theme().border.opacity(0.3))
    }

    /// Compact, centered placeholder shown when there's nothing to inspect.
    fn render_empty_state(cx: &mut Context<ShaderEditorPanel>) -> AnyElement {
        v_flex()
            .size_full()
            .items_center()
            .justify_center()
            .gap_2()
            .child(
                ui::Icon::new(IconName::Component)
                    .size(px(20.0))
                    .text_color(cx.theme().muted_foreground.opacity(0.5)),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(t!("ShaderEditor.Details.SelectNode").to_string()),
            )
            .into_any_element()
    }

    /// An input pin with the control that edits its default value, unless a wire
    /// feeds it. Reflected types get their registered widget (colour picker,
    /// texture slot, vector fields); the basic WGSL types get a text field.
    pub(crate) fn render_input_pin_row(
        panel: &mut ShaderEditorPanel,
        node: &NodeInstance,
        pin: &PinInstance,
        connected: bool,
        inline: bool,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let label = if inline {
            String::new()
        } else {
            format_property_name(&pin.pin.name)
        };
        let row = Self::render_pin_row(pin, cx);
        if connected || panel.canvas.read(cx).read_only() {
            return row.into_any_element();
        }
        let ty = pin.data_type();
        let name = type_name(ty);

        let Some(type_info) = shader_pin_editor_type(ty) else {
            if !matches!(
                name,
                "f32"
                    | "vec2<f32>"
                    | "vec3<f32>"
                    | "vec4<f32>"
                    | "int"
                    | "uint"
                    | "bool"
                    | "mat4x4<f32>"
            ) {
                return row.into_any_element();
            }
            let stored = node
                .properties
                .get(&pin.id)
                .map(property_text)
                .unwrap_or_default();
            let (node_id, pin_id) = (node.id.clone(), pin.id.clone());
            let input = Self::text_input(
                panel,
                format!("{}#{}", node.id, pin.id),
                &stored,
                "value".to_string(),
                move |this, text, cx| {
                    this.set_node_property(&node_id, &pin_id, text_to_value(&text), cx)
                },
                window,
                cx,
            );
            return pulsar_reflection::prims::style::property_row(
                &label,
                TextInput::new(&input).w_full(),
                cx,
            );
        };

        let state_key = format!("{}#{}", node.id, pin.id);
        let current_json = node
            .properties
            .get(&pin.id)
            .map(|value| ui_common::inspector::normalize_pin_value(value, type_info).into_owned())
            .unwrap_or(Value::Null);
        let current_any: Box<dyn Any> = if current_json.is_null() {
            Box::new(())
        } else {
            RUNTIME_TYPE_REGISTRY
                .deserialize_json_for_type(type_info, current_json)
                .unwrap_or_else(|_| Box::new(()))
        };

        // Weak: the panel's own row state keeps this, and must not keep the
        // panel alive after its tab closes.
        let editor = cx.entity().downgrade();
        let (node_id, pin_id) = (node.id.clone(), pin.id.clone());
        let write_back = Arc::new(
            move |new_val: Box<dyn Any + Send>, _window: &mut Window, cx: &mut App| {
                if let Ok(json) = RUNTIME_TYPE_REGISTRY.serialize_json_for_any(new_val.as_ref()) {
                    let value = if json.is_null() { None } else { Some(json) };
                    let _ = editor.update(cx, |editor, cx| {
                        editor.set_node_property(&node_id, &pin_id, value, cx)
                    });
                }
            },
        );

        let widget = ui_common::render_property_row_runtime(
            if inline {
                &mut panel.inline_pin_state
            } else {
                &mut panel.pin_property_state
            },
            "node-input",
            &state_key,
            &node.node_type,
            &label,
            &pin.id,
            type_info,
            current_any.as_ref(),
            write_back,
            window,
            cx,
        );

        widget
    }

    fn render_pin_row(pin: &PinInstance, cx: &mut Context<ShaderEditorPanel>) -> impl IntoElement {
        let ty = pin.data_type();
        let badge_color: gpui::Hsla = {
            let [r, g, b, a] = crate::types::pin_color(ty);
            rgba_to_hsla([r, g, b, a]).into()
        };
        let type_label = if ty.is_execution() {
            t!("ShaderEditor.Details.Execution").to_string()
        } else if matches!(type_name(ty), "?" | "_") {
            t!("ShaderEditor.Details.Wildcard").to_string()
        } else {
            type_name(ty).to_string()
        };
        let name = if pin.pin.name.is_empty() {
            t!("ShaderEditor.Details.Unnamed").to_string()
        } else {
            pin.pin.name.clone()
        };

        use pulsar_reflection::prims::style;
        let name = name;
        style::property_row(
            &name,
            h_flex()
                .flex_1()
                .min_w_0()
                .gap_1()
                .items_center()
                .child(
                    div()
                        .size(px(6.))
                        .rounded_full()
                        .bg(badge_color)
                        .flex_none(),
                )
                .child(
                    style::mono()
                        .text_color(cx.theme().muted_foreground)
                        .min_w_0()
                        .truncate()
                        .child(type_label),
                ),
            cx,
        )
    }

    /// Whether the material's glow lights the scene. Unticked writes `false` on
    /// the output node; ticked removes it, so the source material's value stands.
    fn render_lights_scene(
        panel: &mut ShaderEditorPanel,
        node: &NodeInstance,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let lights = node
            .properties
            .get(EMISSIVE_LIGHTS_SCENE)
            .is_none_or(|value| value != &Value::Bool(false) && value.as_str() != Some("false"));
        let read_only = panel.canvas.read(cx).read_only();
        let node_id = node.id.clone();
        let editor = cx.entity();
        pulsar_reflection::prims::style::property_row(
            &format_property_name(EMISSIVE_LIGHTS_SCENE),
            Checkbox::new("emissive-lights-scene")
                .checked(lights)
                .disabled(read_only)
                .on_click(move |checked: &bool, _window, cx| {
                    let value = (!*checked).then_some(Value::Bool(false));
                    editor.update(cx, |editor, cx| {
                        editor.set_node_property(&node_id, EMISSIVE_LIGHTS_SCENE, value, cx)
                    });
                }),
            cx,
        )
        .into_any_element()
    }

    /// Whether the material is double-sided: from the mesh, on or off.
    fn render_sidedness(
        panel: &mut ShaderEditorPanel,
        node: &NodeInstance,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let read_only = panel.canvas.read(cx).read_only();
        let current =
            sidedness::state_of(node.properties.get(DOUBLE_SIDED).map(double_sided_value));
        let buttons = sidedness::labels()
            .into_iter()
            .enumerate()
            .map(|(state, label)| {
                let editor = cx.entity();
                Button::new(("double-sided", state))
                    .label(label)
                    .xsmall()
                    .ghost()
                    .selected(state == current)
                    .disabled(read_only)
                    .on_click(move |_, _window, cx| {
                        editor.update(cx, |editor, cx| editor.set_sidedness(state, cx));
                    })
            })
            .collect::<Vec<_>>();
        pulsar_reflection::prims::style::property_row(
            &sidedness_title(),
            h_flex().flex_1().min_w_0().gap_1().children(buttons),
            cx,
        )
        .into_any_element()
    }

    /// The light a thin surface lets through: its amount, or its directional
    /// share. Blank removes it.
    fn render_light_through(
        panel: &mut ShaderEditorPanel,
        node: &NodeInstance,
        key: &str,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let (node_id, prop) = (node.id.clone(), key.to_string());
        let value = node.properties.get(key).cloned().unwrap_or(Value::Null);
        let input = Self::text_input(
            panel,
            format!("{}#prop:{}", node.id, key),
            &property_text(&value),
            "0".to_string(),
            move |this, text, cx| this.set_node_property(&node_id, &prop, text_to_value(&text), cx),
            window,
            cx,
        );
        let hint = if key == TRANSMISSION {
            rust_i18n::t!("LightThrough.Amount.Hint")
        } else {
            rust_i18n::t!("LightThrough.Directional.Hint")
        };
        pulsar_reflection::prims::style::property_row(
            &light_through_label(key),
            v_flex()
                .flex_1()
                .min_w_0()
                .gap_1()
                .child(TextInput::new(&input).w_full())
                .child(
                    div()
                        .text_xs()
                        .text_color(cx.theme().muted_foreground)
                        .child(hint.to_string()),
                ),
            cx,
        )
        .into_any_element()
    }

    /// A property of the node that is not a pin default (a constant's value).
    fn render_property_field(
        panel: &mut ShaderEditorPanel,
        node: &NodeInstance,
        key: &str,
        value: &Value,
        window: &mut Window,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> AnyElement {
        let (node_id, prop) = (node.id.clone(), key.to_string());
        let input = Self::text_input(
            panel,
            format!("{}#prop:{}", node.id, key),
            &property_text(value),
            "value".to_string(),
            move |this, text, cx| {
                // A blank property is kept blank rather than removed: it is part of the node.
                let value = text_to_value(&text).unwrap_or(Value::String(String::new()));
                this.set_node_property(&node_id, &prop, Some(value), cx)
            },
            window,
            cx,
        );
        pulsar_reflection::prims::style::property_row(
            &format_property_name(key),
            TextInput::new(&input).w_full(),
            cx,
        )
    }

    fn render_info_row(
        label: &str,
        value: &str,
        cx: &mut Context<ShaderEditorPanel>,
    ) -> impl IntoElement {
        use pulsar_reflection::prims::style;
        style::property_row(
            label,
            style::mono()
                .flex_1()
                .min_w_0()
                .truncate()
                .child(value.to_owned()),
            cx,
        )
    }
}

/// The registered reflection info for a pin's type, for pins whose value is
/// edited with a reflected widget. `None` for execution, wildcard and the basic
/// WGSL types the registry does not know.
pub(crate) fn shader_pin_editor_type(
    ty: &DataType,
) -> Option<&'static pulsar_reflection::RuntimeTypeInfo> {
    let name = type_name(ty);
    if ty.is_execution() || matches!(name, "?" | "_") || name.len() == 1 {
        return None;
    }
    let name = match name {
        "int" => "i32",
        "uint" => "u32",
        other => other,
    };
    RUNTIME_TYPE_REGISTRY
        .get_by_name(name)
        .filter(|ty| ui_common::property_editor_registry::PROPERTY_EDITOR_REGISTRY.has(ty.type_id))
}

/// A property value as the text field shows it.
fn property_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// `snake_case` to `Title Case`.
fn format_property_name(key: &str) -> String {
    key.split('_')
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
            }
        })
        .collect::<Vec<String>>()
        .join(" ")
}

fn light_through_label(key: &str) -> String {
    if key == TRANSMISSION {
        rust_i18n::t!("LightThrough.Amount").to_string()
    } else {
        rust_i18n::t!("LightThrough.Directional").to_string()
    }
}

fn sidedness_title() -> String {
    rust_i18n::t!("Sidedness.Title").to_string()
}
