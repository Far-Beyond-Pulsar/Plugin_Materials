//! Textures as PNG, and a mesh with a graph material as glTF binary: the
//! graph's constants and textures travel, and the engine's importer reads
//! them back.

// The plugins as a game links them: their roots, with every registration.

#![expect(clippy::disallowed_methods)]

use materials_plugin as _;
use meshes_plugin as _;

use std::path::Path;

use asset_export::{Overwrite, export_to, exporter_by_id, exporters_for};
use asset_import::{OptionValues, Previous, importer_for};
use helio_mats::asset::SHADER_GRAPH_FILE;
use meshes_component::mesh_cache::{
    MeshAssetSettings, MeshAssetUpload, MeshLocalBounds, MeshMaterialSlot, MeshSection,
    content_id_for_bytes, encode_asset,
};
use meshes_plugin::helio_mesh_api::{MeshUpload, PackedVertex};
use plugin_editor_api::SourceImageRole;
use psgc::{Connection, ConnectionType, GraphDescription, NodeInstance, Position};

fn image(path: &Path, pixel: [u8; 4]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::save_buffer(path, &pixel, 1, 1, image::ExtendedColorType::Rgba8).unwrap();
}

/// base colour = albedo tinted, normal = a green-down map, roughness and
/// metalness = two channels of one image.
fn write_material(root: &Path) {
    let mut graph = GraphDescription::new("wood");
    let mut add = |id: &str, kind: &str, property: Option<(&str, serde_json::Value)>| {
        let mut node = NodeInstance::new(id, kind, Position { x: 0.0, y: 0.0 });
        if let Some((name, value)) = property {
            node.properties.insert(name.into(), value);
        }
        graph.add_node(node);
    };
    add("out", "fragment_output", None);
    add(
        "albedo",
        "sample_texture",
        Some(("texture", "t/albedo.png".into())),
    );
    add(
        "tint",
        "color_tint",
        Some(("tint", serde_json::json!([0.5, 1.0, 0.25, 1.0]))),
    );
    add(
        "bump",
        "sample_texture",
        Some(("texture", "t/normal.png".into())),
    );
    add("flip", "flip_green", None);
    add("normal", "normal_map", None);
    add(
        "orm",
        "sample_texture",
        Some(("texture", "t/orm.png".into())),
    );
    add("rough", "component_g", None);
    add("metal", "component_b", None);
    for (from, to, pin) in [
        ("albedo", "tint", "color"),
        ("tint", "out", "base_color"),
        ("bump", "flip", "texel"),
        ("flip", "normal", "texel"),
        ("normal", "out", "normal"),
        ("orm", "rough", "vec"),
        ("rough", "out", "roughness"),
        ("orm", "metal", "vec"),
        ("metal", "out", "metallic"),
    ] {
        graph.add_connection(Connection::new(
            from,
            "result",
            to,
            pin,
            ConnectionType::Data,
        ));
    }
    let folder = root.join("wood.material");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(
        folder.join(SHADER_GRAPH_FILE),
        serde_json::json!({ "main_graph": graph }).to_string(),
    )
    .unwrap();
}

fn write_mesh(root: &Path) -> std::path::PathBuf {
    let corner = |position, uv| {
        PackedVertex::from_components(position, [0.0, 0.0, 1.0], uv, [1.0, 0.0, 0.0], 1.0)
    };
    let geometry = MeshUpload {
        vertices: vec![
            corner([0.0, 0.0, 0.0], [0.0, 1.0]),
            corner([1.0, 0.0, 0.0], [1.0, 1.0]),
            corner([0.0, 1.0, 0.0], [0.0, 0.0]),
        ],
        indices: vec![0, 1, 2],
    };
    let bounds = MeshLocalBounds::from_geometry(&geometry).unwrap();
    let asset = MeshAssetUpload {
        geometry,
        sections: vec![MeshSection {
            first_index: 0,
            index_count: 3,
            material_slot: 0,
        }],
        material_slots: vec![MeshMaterialSlot {
            name: "wood".to_string(),
            material_asset: "wood.material".to_string(),
            ..Default::default()
        }],
        bounds,
        settings: MeshAssetSettings::default(),
    };
    let path = root.join("plank.mesh");
    let id = content_id_for_bytes(&asset.geometry);
    std::fs::write(&path, encode_asset(&asset, id)).unwrap();
    path
}

#[test]
fn a_graph_material_travels_as_its_constants_and_textures() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(&root.join("t/albedo.png"), [200, 120, 40, 255]);
    image(&root.join("t/normal.png"), [128, 64, 255, 255]);
    image(&root.join("t/orm.png"), [255, 100, 30, 255]);
    write_material(root);
    let mesh = write_mesh(root);
    let glb = root.join("plank.glb");
    let lost = export_to(
        exporter_by_id("mesh.glb").unwrap(),
        root,
        &mesh,
        &glb,
        Overwrite::Refuse,
        &mut |_, _| {},
    )
    .unwrap();
    assert!(
        lost.iter()
            .any(|line| line.contains("constants and textures only")),
        "{lost:?}"
    );

    let imported = importer_for("glb")
        .unwrap()
        .import(
            &glb,
            &root.join("back.mesh"),
            &OptionValues::new(),
            &Previous {
                project_root: root,
                outputs: &[],
            },
        )
        .unwrap();
    let surface = &imported.surfaces[0];
    let factors = surface.factors.unwrap();
    assert_eq!(factors.base_color, [0.5, 1.0, 0.25, 1.0]);
    assert_eq!((factors.metallic, factors.roughness), (1.0, 1.0));
    let pixel = |role: SourceImageRole| {
        let found = surface.images.iter().find(|i| i.role == role);
        let path = &found.unwrap_or_else(|| panic!("no {role:?} image")).path;
        image::open(path).unwrap().to_rgba8().get_pixel(0, 0).0
    };
    assert_eq!(pixel(SourceImageRole::BaseColor), [200, 120, 40, 255]);
    // Green turned to point up, as glTF reads it.
    assert_eq!(pixel(SourceImageRole::Normal), [128, 191, 255, 255]);
    assert_eq!(pixel(SourceImageRole::MetallicRoughness)[1..3], [100, 30]);
}

#[test]
fn textures_export_as_png() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let source = root.join("a.tga");
    image(&source, [10, 20, 30, 40]);
    let found = exporters_for(&source);
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].id(), found[0].extension()), ("image.png", "png"));
    let out = root.join("a.png");
    export_to(
        found[0],
        root,
        &source,
        &out,
        Overwrite::Refuse,
        &mut |_, _| {},
    )
    .unwrap();
    assert_eq!(
        image::open(&out).unwrap().to_rgba8().get_pixel(0, 0).0,
        [10, 20, 30, 40]
    );
}
