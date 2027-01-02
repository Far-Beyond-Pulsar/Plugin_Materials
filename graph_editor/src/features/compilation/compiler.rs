//! Compiler - Compile shader graphs to WGSL code via PSGC

use super::{CompilationState, CompilationStatus};
use crate::editor::panel::{CompilationHistoryEntry, ShaderEditorPanel};
use crate::features::unstated_sidedness::relative;
use editor_task_queue::{TaskDescription, TaskDuration};
use gpui::*;
use pulsar_findings::{Category, Finding, Location, Severity};
use rust_i18n::t;
use std::path::Path;
use ui_common::in_task::InTask as _;

// ── ShaderEditorPanel helpers ──────────────────────────────────────────────

impl ShaderEditorPanel {
    pub(crate) fn push_compilation_history(
        &mut self,
        state: CompilationState,
        stage: impl Into<String>,
        message: impl Into<String>,
        detail: Option<String>,
    ) {
        const MAX_HISTORY_ENTRIES: usize = 2000;

        let now = chrono::Local::now();
        self.compilation_history.push(CompilationHistoryEntry {
            timestamp: now.format("%H:%M:%S").to_string(),
            state,
            stage: stage.into(),
            message: message.into(),
            detail,
        });

        if self.compilation_history.len() > MAX_HISTORY_ENTRIES {
            let overflow = self.compilation_history.len() - MAX_HISTORY_ENTRIES;
            self.compilation_history.drain(0..overflow);
        }
    }

    /// Record the material preview's latest shader build for the Compiler
    /// Output panel: an error is listed (and added to the history once per
    /// distinct message) until a build succeeds and clears it.
    pub(crate) fn set_material_preview_error(
        &mut self,
        error: Option<String>,
        cx: &mut Context<Self>,
    ) {
        if self.material_preview_error == error {
            return;
        }
        if let Some(message) = &error {
            self.push_compilation_history(
                CompilationState::Error,
                "preview",
                t!("ShaderEditor.Compile.PreviewFailed").to_string(),
                Some(message.clone()),
            );
        }
        self.material_preview_error = error;
        cx.notify();
    }

    /// Compile the document as the engine draws it: the WGSL of the
    /// material's preview program (the graph composed into its template).
    pub fn compile_to_wgsl(&self, cx: &App) -> Result<String, String> {
        let preview = Self::compile_document(self.document_snapshot(cx)?)?;
        materials_component::preview_program::program_source(&preview)
    }

    /// The materials' one compiler (`materials_component::graph`) over the
    /// document, validated as the program it draws with. Pure CPU work on
    /// owned data: run it on a worker, never inside a UI update.
    fn compile_document(
        graph: graphy::GraphDescription,
    ) -> Result<materials_component::graph_preview::GraphPreview, String> {
        let root = engine_state::get_project_path()
            .map(std::path::PathBuf::from)
            .unwrap_or_default();
        let preview = materials_component::graph_preview::compile_graph(&graph, &root)?;
        validate_wgsl(&materials_component::preview_program::program_source(
            &preview,
        )?)?;
        Ok(preview)
    }

    /// Compile the graph on the canvas, as the Compile button and F7 do: the
    /// compiler runs in an editor task, and its result fills Compiler Output,
    /// updates the preview and the material's finding. While a compile runs,
    /// this starts no other.
    pub fn start_compilation(&mut self, cx: &mut Context<Self>) {
        // A canvas that is still being read is not the material yet.
        if self.compiling || self.is_reading() {
            return;
        }
        self.compiling = true;
        self.compilation_status = CompilationStatus {
            state: CompilationState::Compiling,
            message: t!("ShaderEditor.Compile.Running").to_string(),
            progress: 0.0,
            is_compiling: true,
        };
        self.push_compilation_history(
            CompilationState::Compiling,
            "prepare",
            t!("ShaderEditor.Compile.Started").to_string(),
            Some(t!("ShaderEditor.Compile.StartedDetail").to_string()),
        );
        cx.notify();

        let started_at = std::time::Instant::now();
        let graph = self.graph_snapshot(cx);
        let name = self
            .current_material_path
            .as_deref()
            .and_then(std::path::Path::file_name)
            .map_or_else(
                || t!("ShaderEditor.Untitled").to_string(),
                |name| name.to_string_lossy().into_owned(),
            );
        let description = TaskDescription::new(
            t!("ShaderEditor.Compile.Task", name = name).to_string(),
            "Materials",
            TaskDuration::Short,
        );
        cx.try_in_task(
            description,
            move |_| Self::compile_document(graph),
            move |panel, result, cx| {
                let result = result
                    .map_err(|error| error.to_string())
                    .and_then(|result| result);
                panel.finish_compilation(result, started_at, cx);
            },
        )
        .detach();
    }

    /// [`Self::start_compilation`] for a caller outside the UI thread that
    /// wants to know how it ends. While a compile runs, it hears of that one.
    pub(crate) fn compile_and_report(
        &mut self,
        cx: &mut Context<Self>,
    ) -> Result<CompileWait, String> {
        if self.is_reading() {
            return Err("the material is still being read".to_owned());
        }
        let (report, wait) = std::sync::mpsc::channel();
        self.compile_waiters.push(report);
        self.start_compilation(cx);
        Ok(wait)
    }

    fn finish_compilation(
        &mut self,
        result: Result<materials_component::graph_preview::GraphPreview, String>,
        started_at: std::time::Instant,
        cx: &mut Context<Self>,
    ) {
        self.compiling = false;
        let elapsed_ms = started_at.elapsed().as_millis();
        let error = match result {
            Ok(preview) => {
                let bytes = preview.snippet.len();
                self.last_compiled = Some(preview);
                self.compilation_status = CompilationStatus {
                    state: CompilationState::Success,
                    message: t!("ShaderEditor.Compile.SuccessStatus").to_string(),
                    progress: 1.0,
                    is_compiling: false,
                };
                self.push_compilation_history(
                    CompilationState::Success,
                    "complete",
                    t!("ShaderEditor.Compile.Success").to_string(),
                    Some(
                        t!(
                            "ShaderEditor.Compile.SuccessDetail",
                            ms = elapsed_ms,
                            bytes = bytes
                        )
                        .to_string(),
                    ),
                );
                None
            }
            Err(error) => {
                // The status badge is one line: the headline only. The whole
                // text (naga quotes the shader around its error) is in the
                // history entry, which the Compiler Output panel clips and
                // copies in full.
                self.compilation_status = CompilationStatus {
                    state: CompilationState::Error,
                    message: t!(
                        "ShaderEditor.Compile.FailedStatus",
                        error = error_headline(&error)
                    )
                    .to_string(),
                    progress: 0.0,
                    is_compiling: false,
                };
                self.push_compilation_history(
                    CompilationState::Error,
                    "error",
                    t!("ShaderEditor.Compile.Failed").to_string(),
                    Some(format!("Duration: {elapsed_ms} ms | Reason: {error}")),
                );
                Some(error)
            }
        };
        if let Some(material) = &self.current_material_path {
            publish_compile_finding(material, error.as_deref());
        }
        let outcome = Compiled {
            error,
            preview_error: self.material_preview_error.clone(),
        };
        for waiter in self.compile_waiters.drain(..) {
            // One who stopped waiting is not an error.
            let _ = waiter.send(outcome.clone());
        }
        cx.notify();

        cx.spawn(async move |panel, cx| {
            smol::Timer::after(std::time::Duration::from_secs(3)).await;
            let _ = panel.update(cx, |panel, cx| {
                if !panel.compiling {
                    panel.compilation_status = CompilationStatus::default();
                    cx.notify();
                }
            });
        })
        .detach();
    }
}

/// How a compile ended.
#[derive(Clone, Debug)]
pub(crate) struct Compiled {
    /// The compiler's whole error text; `None` when it compiled.
    pub error: Option<String>,
    /// Why the material preview's last shader build failed, as it stood when
    /// the compile ended: the preview is built after that.
    pub preview_error: Option<String>,
}

/// Where the outcome of a compile arrives.
pub(crate) type CompileWait = std::sync::mpsc::Receiver<Compiled>;

/// List in the Problems panel why the material in `folder` does not compile,
/// or, with no `error`, take the entry off.
fn publish_compile_finding(folder: &Path, error: Option<&str>) {
    let root = engine_state::get_project_path()
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    let material = relative(&root, folder);
    let findings = error
        .map(|error| {
            Finding::new(
                material.clone(),
                Category::Project,
                Severity::Error,
                t!(
                    "ShaderEditor.Compile.Finding.Title",
                    asset = &material,
                    error = error_headline(error)
                )
                .to_string(),
            )
            .detail(format!(
                "{error}\n\n{}",
                t!("ShaderEditor.Compile.Finding.Detail")
            ))
            .location(Location::Asset(folder.to_path_buf()))
        })
        .into_iter()
        .collect();
    pulsar_findings::publish(&format!("Material compile#{material}"), findings);
}

/// Longest a one-line summary of an error runs, in characters.
const HEADLINE_CHARS: usize = 160;

/// The line of `error` that says what went wrong: the first line that is not
/// blank, and not just a `WGSL validation failed:` lead-in (naga's report
/// follows it on the next lines with the shader quoted around the fault),
/// cut to [`HEADLINE_CHARS`]. A whole report in a status badge is unreadable.
pub(crate) fn error_headline(error: &str) -> String {
    let line = error
        .lines()
        .map(str::trim)
        .map(|line| line.trim_start_matches("WGSL validation failed:").trim())
        .find(|line| !line.is_empty())
        .unwrap_or("");
    clip_chars(line, HEADLINE_CHARS)
}

/// What a history row shows of an entry's detail: the report itself, without
/// the `Duration: N ms | Reason:` lead-in and naga's `WGSL validation failed:`
/// label, so the row's one line says what failed (the full text is what a
/// click copies).
pub(crate) fn row_summary(detail: &str) -> String {
    let body = detail
        .split_once("Reason: ")
        .map_or(detail, |(_, rest)| rest);
    body.trim_start()
        .trim_start_matches("WGSL validation failed:")
        .trim_start()
        .to_string()
}

/// The first `max_lines` lines of `text`, each cut to `max_chars`, with `…`
/// where anything was left out: what a fixed-height row can show of a
/// multi-line report.
pub(crate) fn clip_lines(text: &str, max_lines: usize, max_chars: usize) -> String {
    let mut shown: Vec<String> = text
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .take(max_lines)
        .map(|line| clip_chars(line, max_chars))
        .collect();
    let total = text.lines().filter(|line| !line.trim().is_empty()).count();
    if total > max_lines {
        if let Some(last) = shown.last_mut() {
            last.push_str(" …");
        }
    }
    shown.join("\n")
}

fn clip_chars(line: &str, max_chars: usize) -> String {
    if line.chars().count() <= max_chars {
        return line.to_string();
    }
    let mut clipped: String = line.chars().take(max_chars.saturating_sub(1)).collect();
    clipped.push('…');
    clipped
}

pub(crate) fn validate_wgsl(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|error| format!("WGSL validation failed: {}", error.emit_to_string(source)))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("WGSL validation failed: {error}"))?;
    Ok(())
}

#[cfg(test)]
mod error_text_tests {
    use super::{clip_lines, error_headline, row_summary};

    const NAGA: &str = "WGSL validation failed: error: no definition in scope for identifier: `graph_0u`\n   ┌─ wgsl:855:1\n   │\n855 │ graph_0u = material_graph_texture_slot(0u);\n   │ ^^^^^^^^ unknown identifier\n";

    #[test]
    fn the_headline_is_the_line_that_says_what_failed() {
        assert_eq!(
            error_headline(NAGA),
            "error: no definition in scope for identifier: `graph_0u`"
        );
        assert_eq!(
            error_headline("WGSL validation failed:\nerror: bad\nmore"),
            "error: bad"
        );
        assert_eq!(error_headline(""), "");
    }

    #[test]
    fn a_row_leads_with_the_error_not_its_labels() {
        assert_eq!(
            row_summary("Duration: 77 ms | Reason: WGSL validation failed: error: Divide operation overflowed\n   ┌─ wgsl:784:27"),
            "error: Divide operation overflowed\n   ┌─ wgsl:784:27"
        );
        // An entry that is not a failure is shown as it is.
        assert_eq!(
            row_summary("Duration: 77 ms | WGSL output: 3957 bytes"),
            "Duration: 77 ms | WGSL output: 3957 bytes"
        );
    }

    #[test]
    fn a_long_line_is_cut_with_an_ellipsis() {
        let headline = error_headline(&"x".repeat(500));
        assert_eq!(headline.chars().count(), 160);
        assert!(headline.ends_with('…'));
    }

    #[test]
    fn a_report_is_clipped_to_the_lines_a_row_can_show() {
        let shown = clip_lines(NAGA, 2, 200);
        assert_eq!(shown.lines().count(), 2, "{shown}");
        assert!(shown.ends_with(" …"), "{shown}");
        // Nothing is left out of a short one.
        assert_eq!(clip_lines("one\ntwo", 2, 200), "one\ntwo");
    }
}

#[cfg(test)]
mod wgsl_validation_tests {
    use super::validate_wgsl;

    #[test]
    fn rejects_string_literals_before_wgpu_pipeline_creation() {
        let invalid = r#"
struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

@fragment
fn fragment_main() -> FragmentOutput {
    return FragmentOutput("");
}
"#;

        let error = validate_wgsl(invalid).expect_err("WGSL string literal must be rejected");
        assert!(error.contains("WGSL validation failed"));
    }

    #[test]
    fn accepts_valid_fragment_output() {
        let valid = r#"
struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

@fragment
fn fragment_main() -> FragmentOutput {
    return FragmentOutput(vec4<f32>(0.0, 0.0, 0.0, 1.0));
}
"#;

        validate_wgsl(valid).expect("valid WGSL");
    }
}
