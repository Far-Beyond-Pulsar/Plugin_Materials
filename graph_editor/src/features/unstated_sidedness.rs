//! Materials whose name says two-sided although no sidedness was read from their
//! source.
//!
//! FBX and OBJ materials carry no sidedness, and a USD mesh that authors no
//! `doubleSided` is one-sided, so such a material is imported one-sided. Some
//! libraries put it in the material's name instead (`Leaves.DoubleSided`). A
//! name is not the source's data, so nothing is set from it: the import lists
//! each such material in the Problems panel, with a one-click fix.
//! A re-import keeps the graph, and so that choice.
//!
//! Materials imported before that listing existed (or before mesh slots kept
//! sidedness) are migrated by [`list_older_materials`]: once a session, the
//! project's two-sided-named materials that state nothing are listed with the
//! same fix. Re-importing a glTF also restores its mesh's sidedness.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::io::save_load::GRAPH_SAVE_FILE_NAME;
use editor_task_queue::{TaskDescription, TaskDuration};
use materials_component::graph::double_sided_set;
use pulsar_findings::{Action, Callback, Category, Finding, Location, Severity};
use rust_i18n::t;

/// The source formats whose import may not know a material's sidedness: FBX and
/// OBJ cannot state it, and a USD need not. A USD mesh that does state it gives
/// its material graph the setting, so it is not listed. glTF states it
/// (`doubleSided`), and the import takes it from there.
const SILENT_FORMATS: [&str; 6] = ["fbx", "obj", "usd", "usda", "usdc", "usdz"];

/// How the name of each import's findings starts.
const SOURCE_PREFIX: &str = "Material sidedness#";

/// What the findings about older materials are published under.
const OLDER_SOURCE: &str = "Material sidedness#older materials";

/// The graph file of each material an import wrote or kept, with the name its
/// surface has in the source.
pub(super) struct ImportedMaterial {
    pub(super) surface: String,
    pub(super) graph_file: PathBuf,
}

/// Publish the findings for one import of `source`: the complete set, so a
/// material fixed since the last import drops off the list. A source whose
/// format states sidedness publishes nothing.
pub(super) fn report(project_root: &Path, source: &Path, materials: &[ImportedMaterial]) {
    let silent = source
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| SILENT_FORMATS.iter().any(|f| ext.eq_ignore_ascii_case(f)));
    if !silent {
        return;
    }
    let findings = materials
        .iter()
        .filter(|material| name_says_two_sided(&material.surface))
        .filter(|material| !states_sidedness(&material.graph_file))
        .map(|material| finding(project_root, source, material))
        .collect();
    pulsar_findings::publish(&findings_source(project_root, source), findings);
}

/// List, off the UI thread and once a session for each project, the materials
/// an earlier import left one-sided although their name says two-sided.
pub(crate) fn list_older_materials() {
    static LISTED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
    let Some(root) = engine_state::get_project_path().map(PathBuf::from) else {
        return;
    };
    let Ok(mut listed) = LISTED.lock() else {
        return;
    };
    if listed.contains(&root) {
        return;
    }
    listed.push(root.clone());
    let description = TaskDescription::new(
        t!("Sidedness.Title").to_string(),
        "Materials",
        TaskDuration::Short,
    );
    editor_task_queue::global().submit(description, move |_| {
        publish_older(&root);
        Ok(())
    });
}

/// Publish the complete set of older materials of the project at `root`. One
/// that an import already listed is left to that listing.
fn publish_older(root: &Path) {
    let already: Vec<PathBuf> = pulsar_findings::snapshot()
        .iter()
        .filter(|(name, _)| name.starts_with(SOURCE_PREFIX) && name.as_str() != OLDER_SOURCE)
        .flat_map(|(_, findings)| findings.iter())
        .filter_map(|finding| match &finding.location {
            Location::Asset(path) => Some(path.clone()),
            _ => None,
        })
        .collect();
    let mut folders = Vec::new();
    material_folders(root, &mut folders);
    let findings = folders
        .into_iter()
        .filter(|folder| !already.contains(folder))
        .filter(|folder| {
            folder
                .file_stem()
                .is_some_and(|name| name_says_two_sided(&name.to_string_lossy()))
        })
        .filter(|folder| !states_sidedness(&folder.join(GRAPH_SAVE_FILE_NAME)))
        .map(|folder| older_finding(root, &folder))
        .collect();
    pulsar_findings::publish(OLDER_SOURCE, findings);
}

/// Every `.material` folder under `folder` that holds a graph. Hidden folders
/// and build output are not looked into.
fn material_folders(folder: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = engine_fs::virtual_fs::list_dir(folder) else {
        return;
    };
    for entry in entries {
        if !entry.is_dir || entry.name.starts_with('.') || entry.name == "target" {
            continue;
        }
        let path = folder.join(&entry.name);
        if path.extension().is_some_and(|ext| ext == "material") {
            if engine_fs::virtual_fs::is_file(&path.join(GRAPH_SAVE_FILE_NAME)) {
                out.push(path);
            }
        } else {
            material_folders(&path, out);
        }
    }
}

fn older_finding(project_root: &Path, folder: &Path) -> Finding {
    let key = relative(project_root, folder);
    let graph_file = folder.join(GRAPH_SAVE_FILE_NAME);
    Finding::new(
        key.clone(),
        Category::Project,
        Severity::Warning,
        t!("Sidedness.Finding.Title", asset = &key).to_string(),
    )
    .location(Location::Asset(folder.to_path_buf()))
    .action(
        t!("Sidedness.Finding.Fix").to_string(),
        fix(graph_file.clone()),
    )
    .action(
        t!("Sidedness.Finding.OpenGraph").to_string(),
        Action::OpenFile {
            path: graph_file,
            line: 0,
            column: 0,
        },
    )
}

/// The name the findings of an import of `source` are published under.
fn findings_source(project_root: &Path, source: &Path) -> String {
    format!("{SOURCE_PREFIX}{}", relative(project_root, source))
}

/// `path` as the Problems panel names it: relative to the project, with `/`.
pub(crate) fn relative(project_root: &Path, path: &Path) -> String {
    path.strip_prefix(project_root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Whether `name` has `DoubleSided` or `TwoSided` in it, however it is spelled
/// (`.DoubleSided`, `double_sided`, `Two Sided`).
fn name_says_two_sided(name: &str) -> bool {
    let squashed: String = name
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    squashed.contains("doublesided") || squashed.contains("twosided")
}

/// Whether the graph saved at `file` says its sidedness, either way. A file
/// that cannot be read says nothing.
fn states_sidedness(file: &Path) -> bool {
    engine_fs::virtual_fs::read_to_string(file)
        .ok()
        .and_then(|text| crate::io::save_load::decode(&text).ok())
        .is_some_and(|asset| double_sided_set(&asset.main_graph).is_some())
}

/// Drop the entries about the material in `folder`: its graph now states its
/// sidedness.
pub(super) fn resolve(folder: &Path) {
    let canonical = |path: &Path| {
        engine_fs::virtual_fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    };
    let folder = canonical(folder);
    for (name, findings) in pulsar_findings::snapshot().iter() {
        if !name.starts_with(SOURCE_PREFIX) {
            continue;
        }
        let left: Vec<Finding> = findings
            .iter()
            .filter(|finding| {
                !matches!(&finding.location, Location::Asset(path) if canonical(path) == folder)
            })
            .cloned()
            .collect();
        if left.len() != findings.len() {
            pulsar_findings::publish(name, left);
        }
    }
}

/// The one-click fix: save `double_sided` on in the graph, as an editor task.
fn fix(graph_file: PathBuf) -> Action {
    let id = format!("materials.double_sided|{}", graph_file.display());
    Action::Run(Callback::new(id, move || {
        let graph_file = graph_file.clone();
        let description = TaskDescription::new(
            t!("Sidedness.Finding.Fix").to_string(),
            "Materials",
            TaskDuration::Short,
        );
        editor_task_queue::global().submit(description, move |_| {
            super::sidedness::write(&graph_file, super::sidedness::ON)
        });
    }))
}

fn finding(project_root: &Path, source: &Path, material: &ImportedMaterial) -> Finding {
    let folder = material.graph_file.parent().unwrap_or(&material.graph_file);
    let key = relative(project_root, folder);
    Finding::new(
        key.clone(),
        Category::Project,
        Severity::Warning,
        t!("Sidedness.Finding.Title", asset = &key).to_string(),
    )
    .detail(
        t!(
            "Sidedness.Finding.Detail",
            surface = &material.surface,
            source = relative(project_root, source)
        )
        .to_string(),
    )
    .subject(relative(project_root, source))
    .location(Location::Asset(folder.to_path_buf()))
    .action(
        t!("Sidedness.Finding.Fix").to_string(),
        fix(material.graph_file.clone()),
    )
    .action(
        t!("Sidedness.Finding.OpenGraph").to_string(),
        Action::OpenFile {
            path: material.graph_file.clone(),
            line: 0,
            column: 0,
        },
    )
}

#[cfg(test)]
mod tests {
    use materials_component::graph::DOUBLE_SIDED;
    use plugin_editor_api::{ImportCompanion, ImportCompanionContext, SourceSurface};

    use super::*;
    use crate::features::import_companion::MaterialFromImages;

    fn surface(slot: u32, name: &str, image: &Path) -> SourceSurface {
        SourceSurface {
            slot,
            name: name.into(),
            // Any image makes the companion write a material; one inside the
            // project is named, not copied, and a missing file has no cut-out.
            images: vec![plugin_editor_api::SourceImage::new(
                plugin_editor_api::SourceImageRole::BaseColor,
                image.into(),
            )],
            factors: None,
            double_sided: false,
            vertex_colors: false,
        }
    }

    fn published(project_root: &Path, source: &Path) -> Vec<String> {
        let name = findings_source(project_root, source);
        pulsar_findings::snapshot()
            .get(&name)
            .map(|findings| findings.iter().map(|finding| finding.key.clone()).collect())
            .unwrap_or_default()
    }

    /// The migration lists older two-sided-named materials that state nothing,
    /// and only those.
    #[test]
    fn older_two_sided_named_materials_are_listed() {
        let project = tempfile::tempdir().unwrap();
        let graph = |name: &str| {
            let folder = project.path().join("content").join(name);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join(GRAPH_SAVE_FILE_NAME), "{}").unwrap();
        };
        graph("leaf.DoubleSided.material");
        graph("trunk.material");
        publish_older(project.path());
        let listed: Vec<String> = pulsar_findings::snapshot()
            .get(OLDER_SOURCE)
            .map(|findings| findings.iter().map(|finding| finding.key.clone()).collect())
            .unwrap_or_default();
        assert_eq!(listed, ["content/leaf.DoubleSided.material"]);
    }

    #[test]
    fn a_name_is_two_sided_however_it_is_spelled() {
        for name in [
            "Leaves.DoubleSided",
            "leaves_double_sided",
            "Flag Two-Sided",
        ] {
            assert!(name_says_two_sided(name), "{name}");
        }
        for name in ["Trunk", "Double_Door", "Glass_Sided"] {
            assert!(!name_says_two_sided(name), "{name}");
        }
    }

    /// An FBX states no sidedness: nothing is set from the name, the material
    /// is listed, and what the person then sets outlives a re-import.
    #[test]
    fn a_name_only_material_is_listed_and_a_reimport_keeps_the_fix() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let source = root.join("tree.fbx");
        let native = root.join("tree.mesh");
        let image = root.join("leaf.png");
        let surfaces = [
            surface(0, "Leaves.DoubleSided", &image),
            surface(1, "Trunk", &image),
        ];
        let context = ImportCompanionContext {
            project_root: root,
            source: &source,
            native_asset: &native,
            surfaces: &surfaces,
        };

        let outputs = MaterialFromImages.run(&context).expect("materials");
        let leaves = outputs[0].path.join("shader_graph_save.json");
        let mut asset =
            crate::io::save_load::decode(&std::fs::read_to_string(&leaves).unwrap()).unwrap();
        assert_eq!(double_sided_set(&asset.main_graph), None, "not guessed");
        assert_eq!(published(root, &source), [relative(root, &outputs[0].path)]);

        asset
            .main_graph
            .nodes
            .get_mut("output")
            .expect("output node")
            .properties
            .insert(DOUBLE_SIDED.into(), true.into());
        let edited = crate::io::save_load::encode(&asset).unwrap();
        std::fs::write(&leaves, &edited).unwrap();

        MaterialFromImages.run(&context).expect("re-import");
        assert_eq!(std::fs::read_to_string(&leaves).unwrap(), edited);
        assert!(published(root, &source).is_empty());
    }

    /// What a USD mesh states is set on the graph and nothing is listed.
    #[test]
    fn a_usd_surface_stated_double_sided_is_set_and_not_listed() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let source = root.join("tree.usda");
        let native = root.join("tree.mesh");
        let mut leaves = surface(0, "Leaves.DoubleSided", &root.join("leaf.png"));
        leaves.double_sided = true;
        let surfaces = [leaves];
        let context = ImportCompanionContext {
            project_root: root,
            source: &source,
            native_asset: &native,
            surfaces: &surfaces,
        };

        let outputs = MaterialFromImages.run(&context).expect("materials");
        let graph = outputs[0].path.join("shader_graph_save.json");
        assert_eq!(
            crate::features::sidedness::read(&graph),
            Ok(crate::features::sidedness::ON)
        );
        assert!(published(root, &source).is_empty());
    }

    /// A USD that states no sidedness has a two-sided name listed.
    #[test]
    fn a_usd_import_lists_a_two_sided_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let image = root.join("leaf.png");
        let surfaces = [surface(0, "Leaves.DoubleSided", &image)];
        for extension in ["usd", "usda", "usdc", "USDZ"] {
            let source = root.join(format!("{extension}_tree.{extension}"));
            let native = root.join(format!("{extension}_tree.mesh"));
            let context = ImportCompanionContext {
                project_root: root,
                source: &source,
                native_asset: &native,
                surfaces: &surfaces,
            };
            MaterialFromImages.run(&context).expect("materials");
            assert_eq!(published(root, &source).len(), 1, "{extension}");
        }
    }

    /// The entry's fix saves "on" and takes the entry off the list.
    #[test]
    fn choosing_a_side_clears_the_entry() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let source = root.join("flag.obj");
        let native = root.join("flag.mesh");
        let image = root.join("cloth.png");
        let surfaces = [surface(0, "Cloth.TwoSided", &image)];
        let context = ImportCompanionContext {
            project_root: root,
            source: &source,
            native_asset: &native,
            surfaces: &surfaces,
        };

        let outputs = MaterialFromImages.run(&context).expect("materials");
        let graph = outputs[0].path.join("shader_graph_save.json");
        assert_eq!(published(root, &source).len(), 1);
        crate::features::sidedness::write(&graph, crate::features::sidedness::ON).expect("fix");
        assert!(published(root, &source).is_empty());
        assert_eq!(
            crate::features::sidedness::read(&graph),
            Ok(crate::features::sidedness::ON)
        );
    }
}
