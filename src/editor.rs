//! What the materials plugin registers for the editor (the `editor`
//! feature): the material graph editor and the double-sided switch.

use materials_editor::MaterialGraphEditorProvider;

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Asset editors ───────────────────────────────────────────────────────

    // `.material` assets open in the material graph editor, which also offers the
    // graph's AI tools and the import companion.
    p.add(plugin_manager::PluginEditorProvider {
        origin: p.origin(),
        id: MaterialGraphEditorProvider::ID,
        create: MaterialGraphEditorProvider::create,
    });

    // Double-sided, over a selection of materials in the file manager.
    p.add(plugin_editor_api::AssetSwitchRegistration {
        origin: p.origin(),
        switch: &materials_editor::DOUBLE_SIDED_SWITCH,
    });
}
