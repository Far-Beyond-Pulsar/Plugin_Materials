//! What the materials plugin registers for the editor (the `editor`
//! feature): the material graph editor, the import companion and the
//! double-sided switch.

use materials_editor::MaterialGraphEditorProvider;

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Asset editors ───────────────────────────────────────────────────────

    // `.material` assets open in the material graph editor, which also offers the
    // graph's AI tools.
    p.add(plugin_manager::PluginEditorProvider {
        origin: p.origin(),
        id: MaterialGraphEditorProvider::ID,
        create: MaterialGraphEditorProvider::create,
    });

    // Materials for the surfaces of an imported model.
    p.add(asset_import::ImportCompanionRegistration {
        origin: p.origin(),
        companion: &materials_editor::MATERIAL_IMPORT_COMPANION,
    });

    // Packaging makes each texture ready for the use its materials make of it.
    p.add(helio_component::shipped_textures::TextureUseReader {
        origin: p.origin(),
        id: "materials.graphs",
        uses: materials_component::assets::texture_uses_of_file,
    });

    // Double-sided, over a selection of materials in the file manager.
    p.add(plugin_editor_api::AssetSwitchRegistration {
        origin: p.origin(),
        switch: &materials_editor::DOUBLE_SIDED_SWITCH,
    });
}
