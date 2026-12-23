//! Materials evaluated at points in compute: the one way anything outside
//! the raster drawers evaluates a material class or graph. A user supplies
//! its points (a ray's hit, a sample of a bake) and what to do with each
//! surface; the programs, their compiles, the sort by program and the
//! material bindings are here.
//!
//! **A user** writes a kernel ([`MaterialKernel::program`], WGSL): it takes
//! its point from `material_dispatch_point` (`//!use material_dispatch`),
//! builds a `MaterialInput` and the gradients (`//!use material_gradients`),
//! calls `radiant_eval_surface` and stores what it wants. Its own bindings
//! are group 0; group 1 is the material table and group 2 the dispatch. It
//! also says how a point names its program ([`MaterialKernel::points`],
//! group 0 of the binning).
//!
//! **Programs.** A point names the program its material is evaluated by
//! ([`MaterialProgram`]): a material class's template, and for a material
//! graph the graph, keyed as the drawers key their pipelines
//! ([`crate::RadiantShaderKey`] without raster flags). Each program is the
//! user's kernel with the template and graph composed in
//! (`RadiantTemplate::compose`, the drawers' composition), lowered to
//! explicit gradients ([`crate::shader::explicit_gradients`]). Program 0, the
//! table-driven evaluation (the default class, no graph: the row's factors
//! and textures), is built with the [`MaterialKernels`]; every other program
//! compiles off the frame (`helio_core::compile::Compiling`) the first time
//! it is asked for.
//!
//! **Binning.** Where every point's program is the table-driven one (no other
//! program given, or none ready yet), one dispatch over the points evaluates
//! them all. Otherwise the points are binned by program (`material_bins.wgsl`:
//! a count with workgroup-local histograms, a prefix over the bins, a scatter
//! into each bin's list) and each bin's program runs over its own list by an
//! indirect dispatch. At most [`MAX_MATERIAL_BINS`] bins, bin 0 the
//! table-driven one: a program not compiled yet, one that failed, and one
//! without a bin are evaluated by the table-driven program (their row's
//! factors and textures), never left without a surface. The count marks each
//! program it met without a bin, so a program that comes into view takes one
//! once the mark is read back, frames later; with fewer programs than bins
//! [`MaterialDispatch::bin_every_program`] avoids even that.
//!
//! The bins' dispatches overlap (`ComputeCmds::begin_overlap`: no barrier
//! between them, their arguments validated together): a bin with few points
//! takes about one kernel's latency, and bins in a row with barriers
//! between them cost that latency each, whatever their points (r2 measured
//! 0.03-0.06 ms a program with ray hits); overlapped, they share it.
//!
//! Cost: the table-driven dispatch alone is one pass over the points; with
//! programs, three binning passes plus one dispatch a bin (empty bins
//! dispatch no workgroups), each kernel over its own points only, the bins
//! running concurrently.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use helio_core::compile::Variants;
use helio_core::shader::ShaderSnippet;

use crate::{
    MaterialBindingConfig, MaterialStandIn, MaterialTextureBindings, RadiantTemplate,
    SharedTemplateRegistry,
};

/// The most bins an evaluation takes in a frame (bin 0 the table-driven
/// evaluation): what a point's rank word has bits for. It bounds the programs
/// with points in one frame, not the programs a scene has: with more ready
/// than bins, those the points named last take them. `MATERIAL_BINS` in the
/// shaders.
pub const MAX_MATERIAL_BINS: usize = 256;
/// `u32` words of a bin (`material_bin_layout.wgsl`).
const BIN_WORDS: u64 = 8;
/// The bin-table entry of a dispatch over every point.
const UNBINNED: u32 = u32::MAX;
/// The bin table's stride (the dynamic uniform offset alignment).
const BIN_STRIDE: u64 = 256;

/// The bins' layout, for the kernels and the binning.
pub const MATERIAL_BIN_LAYOUT_SNIPPET: ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use material_bin_layout",
    "../shaders/material_bin_layout.wgsl"
);
/// Which point an invocation of a kernel evaluates
/// (`//!use material_dispatch`).
pub const MATERIAL_DISPATCH_SNIPPET: ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use material_dispatch",
    "../shaders/material_dispatch.wgsl"
);
const BINS_SHADER: &str = include_str!("../shaders/material_bins.wgsl");

/// The program a material is evaluated by (the drawers' material key,
/// [`crate::RadiantShaderKey`] without its raster flags): its material
/// class's template and, for a material graph, the graph's hash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialProgram {
    pub template: u32,
    pub graph_hash: u64,
}

impl MaterialProgram {
    /// The default material class with no graph: the table-driven
    /// evaluation every row's material falls back to (its row's factors and
    /// textures), always program 0.
    pub const TABLE: Self = Self {
        template: 0,
        graph_hash: 0,
    };
}

/// The programs a set of points may need, by the index a point names one
/// with: entry 0 is always [`MaterialProgram::TABLE`]. Whoever lays the
/// points' materials out lists them, so they compile before they are needed
/// and no row is read back to find them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialPrograms {
    programs: Vec<MaterialProgram>,
}

impl Default for MaterialPrograms {
    fn default() -> Self {
        Self {
            programs: vec![MaterialProgram::TABLE],
        }
    }
}

impl MaterialPrograms {
    /// `program`'s index, added if new.
    pub fn index(&mut self, program: MaterialProgram) -> u32 {
        match self.programs.iter().position(|p| *p == program) {
            Some(index) => index as u32,
            None => {
                self.programs.push(program);
                (self.programs.len() - 1) as u32
            }
        }
    }

    /// The programs, by index.
    pub fn programs(&self) -> &[MaterialProgram] {
        &self.programs
    }
}

/// A user's kernel (see the module doc).
#[derive(Clone, Copy)]
pub struct MaterialKernel {
    /// Names pipelines and passes.
    pub label: &'static str,
    /// The kernel: a template's surface function and a graph are composed
    /// after it.
    pub program: &'static str,
    pub entry: &'static str,
    /// The snippets `program` takes besides the materials' and the
    /// dispatch's.
    pub snippets: &'static [ShaderSnippet],
    /// The points as the binning reads them: group 0 bindings,
    /// `material_point_count` and `material_point_program`.
    pub points: &'static str,
    /// The snippets `points` takes.
    pub point_snippets: &'static [ShaderSnippet],
    /// The pipelines each program is built as, by their override constants.
    pub variants: &'static [&'static [(&'static str, f64)]],
}

/// The source of `kernel` composed from `template` and `graph` (empty:
/// none), lowered for `binding` and to explicit gradients: what a program
/// compiles.
pub fn kernel_source(
    kernel: &MaterialKernel,
    template: &RadiantTemplate,
    graph: &str,
    binding: MaterialBindingConfig,
) -> String {
    let mut snippets = vec![MATERIAL_BIN_LAYOUT_SNIPPET, MATERIAL_DISPATCH_SNIPPET];
    snippets.extend_from_slice(kernel.snippets);
    let composed = template.compose(kernel.program, graph, binding, &snippets);
    crate::shader::explicit_gradients(&composed, binding.uses_binding_arrays())
}

/// The source of `kernel`'s binning.
pub fn binning_source(kernel: &MaterialKernel) -> String {
    let joined = format!(
        "//!use material_bin_layout\n{}\n{BINS_SHADER}",
        kernel.points
    );
    let mut snippets = vec![MATERIAL_BIN_LAYOUT_SNIPPET];
    snippets.extend_from_slice(kernel.point_snippets);
    helio_core::shader::resolve_with(&joined, &snippets).into_owned()
}

/// A program's pipelines, one a variant.
type Pipelines = Arc<[wgpu::ComputePipeline]>;

fn build_program(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    kernel: &MaterialKernel,
    source: String,
    label: &str,
) -> Pipelines {
    // Runtime-composed WGSL (template, graph, lowering): no source file to
    // watch, as the drawers' programs (`crate::radiant::compose_program`).
    #[allow(clippy::disallowed_methods)]
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    kernel
        .variants
        .iter()
        .map(|constants| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &module,
                    entry_point: Some(kernel.entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        })
        .collect()
}

/// What a program compiles from, or why it has nothing to compile yet.
enum Source {
    Ready(RadiantTemplate, String),
    /// A graph whose source is not registered yet: asked again next frame.
    Waiting,
    /// The table-driven program (a template the registry lacks).
    Table,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Every program of a kernel (one set, shared by whoever evaluates with it):
/// the layouts, the binning pipelines, the table-driven program and the
/// programs compiling or compiled.
pub struct MaterialKernels {
    kernel: MaterialKernel,
    binding: MaterialBindingConfig,
    templates: Option<SharedTemplateRegistry>,
    materials_layout: wgpu::BindGroupLayout,
    dispatch_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    bins_layout: wgpu::BindGroupLayout,
    count: wgpu::ComputePipeline,
    offsets: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    table: Pipelines,
    compiling: Mutex<Variants<MaterialProgram, Pipelines>>,
    /// The bin each dynamic offset names: entry `k` (at `k * BIN_STRIDE`)
    /// holds `k`, the last [`UNBINNED`].
    bin_table: wgpu::Buffer,
    stand_in: MaterialStandIn,
}

impl MaterialKernels {
    /// The layouts, the binning and the table-driven program (built now).
    /// `points` is the layout of the kernel's group 0, `binning_points` of
    /// the binning's; `templates`, the materials' opaque registry (the
    /// built-ins without).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        templates: Option<SharedTemplateRegistry>,
        kernel: MaterialKernel,
        points: &wgpu::BindGroupLayout,
        binning_points: &wgpu::BindGroupLayout,
    ) -> Self {
        let binding = MaterialBindingConfig::for_device(device);
        let mut material_entries = vec![storage(0, true), storage(1, true)];
        binding.append_layout_entries(&mut material_entries, 2, wgpu::ShaderStages::COMPUTE);
        binding.append_demand_layout_entry(&mut material_entries, 2, wgpu::ShaderStages::COMPUTE);
        let materials_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{} materials", kernel.label)),
            entries: &material_entries,
        });
        let dispatch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{} dispatch", kernel.label)),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                storage(1, true),
                storage(2, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(kernel.label),
            bind_group_layouts: &[
                Some(points),
                Some(&materials_layout),
                Some(&dispatch_layout),
            ],
            immediate_size: 0,
        });
        let bins_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{} bins", kernel.label)),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                storage(3, false),
                storage(4, false),
            ],
        });
        let bins_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{} bins", kernel.label)),
            bind_group_layouts: &[Some(binning_points), Some(&bins_layout)],
            immediate_size: 0,
        });
        // The user's points composed with the binning: no single source file.
        #[allow(clippy::disallowed_methods)]
        let bins_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{} bins", kernel.label)),
            source: wgpu::ShaderSource::Wgsl(binning_source(&kernel).into()),
        });
        let bins_pipeline = |entry: &str| {
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&bins_pipeline_layout),
                    module: &bins_module,
                    entry_point: Some(entry),
                    // Every workgroup variable is written before it is
                    // read (each lane clears its own counter; a base is
                    // read only for a bin that counted): no zeroing pass.
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let table_template = template_of(templates.as_ref(), 0).unwrap_or_else(default_template);
        let table = build_program(
            device,
            &pipeline_layout,
            &kernel,
            kernel_source(&kernel, &table_template, "", binding),
            &format!("{} (table)", kernel.label),
        );
        let bin_table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Material bin table"),
            size: (MAX_MATERIAL_BINS as u64 + 1) * BIN_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut table_words =
            vec![0u32; ((MAX_MATERIAL_BINS as u64 + 1) * BIN_STRIDE / 4) as usize];
        for k in 0..=MAX_MATERIAL_BINS {
            table_words[k * (BIN_STRIDE / 4) as usize] = if k == MAX_MATERIAL_BINS {
                UNBINNED
            } else {
                k as u32
            };
        }
        helio_core::upload::write_buffer(queue, &bin_table, 0, bytemuck::cast_slice(&table_words));
        Self {
            binding,
            templates,
            materials_layout,
            dispatch_layout,
            pipeline_layout,
            bins_layout,
            count: bins_pipeline("material_bin_count"),
            offsets: bins_pipeline("material_bin_offsets"),
            scatter: bins_pipeline("material_bin_scatter"),
            table,
            compiling: Mutex::new(Variants::new()),
            bin_table,
            stand_in: MaterialStandIn::new(device, queue),
            kernel,
        }
    }

    /// What `program` compiles from.
    fn source(&self, program: MaterialProgram) -> Source {
        let Some(template) = template_of(self.templates.as_ref(), program.template)
            .or_else(|| {
                // The built-in classes without a registry; a custom class
                // without its registry is the table's.
                (program.template < crate::FIRST_CUSTOM_MATERIAL_CLASS)
                    .then(|| {
                        crate::RadiantTemplateRegistry::new()
                            .get(program.template)
                            .cloned()
                    })
                    .flatten()
            })
            // A class no registry holds with a graph (a material graph's own
            // class, `MATERIAL_CLASS_CUSTOM`): the graph over the default
            // class's template, as the drawers compose it.
            .or_else(|| {
                (program.graph_hash != 0).then(|| {
                    template_of(self.templates.as_ref(), 0).unwrap_or_else(default_template)
                })
            })
        else {
            return Source::Table;
        };
        if program.graph_hash == 0 {
            return Source::Ready(template, String::new());
        }
        match crate::graph_source(program.graph_hash) {
            Some(graph) => Source::Ready(template, graph),
            None => Source::Waiting,
        }
    }

    fn compiling(&self) -> std::sync::MutexGuard<'_, Variants<MaterialProgram, Pipelines>> {
        self.compiling
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `program`'s pipelines once compiled (its compile started the first
    /// time it is asked for); `None` while it compiles, waits for its graph,
    /// failed, or is the table-driven program.
    fn ready(&self, device: &wgpu::Device, program: MaterialProgram) -> Option<Pipelines> {
        if program == MaterialProgram::TABLE {
            return None;
        }
        let mut compiling = self.compiling();
        if compiling.contains(&program) {
            return compiling.ready(&program).cloned();
        }
        let Source::Ready(template, graph) = self.source(program) else {
            return None;
        };
        let (layout, binding, kernel) = (self.pipeline_layout.clone(), self.binding, self.kernel);
        let label = format!(
            "{} (template {}, graph {:016x})",
            kernel.label, program.template, program.graph_hash
        );
        let named = label.clone();
        compiling
            .get(
                device,
                &program,
                || named,
                move |device| {
                    let source = kernel_source(&kernel, &template, &graph, binding);
                    build_program(device, &layout, &kernel, source, &label)
                },
            )
            .cloned()
    }

    /// Whether `program` waits for its graph's source (not registered yet).
    fn waits_for_graph(&self, program: MaterialProgram) -> bool {
        program.graph_hash != 0
            && !self.compiling().contains(&program)
            && matches!(self.source(program), Source::Waiting)
    }

    /// How many of `programs` have yet to compile (starting what is not asked
    /// for yet), for a user that must not take the table-driven program in a
    /// program's place: a bake, whose result is kept. `Err` where one of them
    /// will never be ready, or there are more than the bins hold. A class no
    /// registry holds is the table-driven program for every drawer, and counts
    /// as ready.
    pub fn outstanding(
        &self,
        device: &wgpu::Device,
        programs: &MaterialPrograms,
    ) -> Result<usize, String> {
        if programs.programs().len() > MAX_MATERIAL_BINS {
            return Err(format!(
                "{} material programs, past the {MAX_MATERIAL_BINS} one evaluation takes",
                programs.programs().len()
            ));
        }
        let mut outstanding = 0;
        for &program in programs.programs() {
            if program == MaterialProgram::TABLE || self.ready(device, program).is_some() {
                continue;
            }
            if self.compiling().failed(&program).is_some() {
                return Err(format!(
                    "the material program (class {}, graph {:016x}) did not compile",
                    program.template, program.graph_hash
                ));
            }
            if !matches!(self.source(program), Source::Table) {
                outstanding += 1;
            }
        }
        Ok(outstanding)
    }

    /// Programs compiling and programs whose compile failed.
    pub fn compile_states(&self) -> (usize, usize) {
        let compiling = self.compiling();
        let pending = compiling.compiles().filter(|job| job.is_pending()).count();
        let failed = compiling
            .compiles()
            .filter(|job| job.failed().is_some())
            .count();
        (pending, failed)
    }

    /// Blocks until every program asked for so far has compiled: for tests
    /// and offline tools, never a frame.
    pub fn wait(&self) {
        for job in self.compiling().compiles() {
            let _ = job.wait();
        }
    }
}

fn template_of(templates: Option<&SharedTemplateRegistry>, class: u32) -> Option<RadiantTemplate> {
    templates?.read().ok()?.get(class).cloned()
}

fn default_template() -> RadiantTemplate {
    crate::RadiantTemplateRegistry::new()
        .get(0)
        .cloned()
        .expect("the default material class's template")
}

/// The points one evaluation runs over.
#[derive(Clone, Copy)]
pub struct MaterialPoints<'a> {
    /// The most points there can be.
    pub capacity: u64,
    /// The kernel's group 0.
    pub kernel: &'a wgpu::BindGroup,
    /// The binning's group 0.
    pub binning: &'a wgpu::BindGroup,
    /// Dispatch arguments at offset 0 for 64 points a workgroup, wrapping
    /// at `MATERIAL_ROW_GROUPS` along x.
    pub dispatch: &'a wgpu::Buffer,
}

/// [`MaterialDispatch::set_stage_timestamps`]' stages.
pub const STAGE_COUNT: u32 = 0;
pub const STAGE_OFFSETS: u32 = 1;
pub const STAGE_SCATTER: u32 = 2;
pub const STAGE_SHADE: u32 = 3;

/// One set of points evaluated frame after frame: this frame's bins (bin
/// `k`'s program), the program-to-bin table and the binning buffers.
pub struct MaterialDispatch {
    kernels: Arc<MaterialKernels>,
    variant: usize,
    /// Program index to bin, as last uploaded.
    remap: wgpu::Buffer,
    remap_rows: Vec<u32>,
    /// The programs of the remap's rows.
    listed: Vec<MaterialProgram>,
    /// This frame's bins: bin 0 the table-driven program, bin `k` the
    /// program of its entry.
    bins: Vec<Pipelines>,
    /// Bin `k`'s program (bin 0 the table's).
    bin_programs: Vec<MaterialProgram>,
    /// The programs known to have had no point in the last frame read back
    /// ([`Self::set_programs`]): they take no bin (no dispatch), or only one
    /// that is left over, and their points, if they get some, are evaluated
    /// by the table for the frame or two before their mark comes back.
    without_points: HashSet<MaterialProgram>,
    /// Ready programs without a bin this frame.
    unbinned: usize,
    /// The bins' counts and the programs' marks, copied each binned frame and
    /// read back without waiting: three slots in flight.
    readback: [Readback; 3],
    readback_next: usize,
    /// Measurement only: each bin in a pass of its own, its end stamped.
    bin_timestamps: Option<(wgpu::QuerySet, u32)>,
    /// [`Self::bin_every_program`].
    every: bool,
    /// This frame's programs handed over, and those waiting for their
    /// graph's source (frame statistics).
    seen: usize,
    waiting: usize,
    /// The ranks and the list, for the capacity they were made for.
    binning: Option<(u64, wgpu::Buffer, wgpu::Buffer)>,
    /// Each bin's indirect arguments, list offset and count.
    bin_args: wgpu::Buffer,
    /// The count pass's counter a bin, then the programs' marks.
    counters: wgpu::Buffer,
    /// A profile's stage timestamps ([`Self::set_stage_timestamps`]).
    timestamps: Option<(wgpu::QuerySet, u32)>,
    /// The binning's and the dispatch's groups, for the buffers they name.
    groups: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup, wgpu::BindGroup)>,
    materials: Option<((wgpu::Buffer, wgpu::Buffer, u64), wgpu::BindGroup)>,
}

impl MaterialDispatch {
    /// An evaluation with pipeline `variant` of `kernels`' kernel.
    pub fn new(device: &wgpu::Device, kernels: Arc<MaterialKernels>, variant: usize) -> Self {
        let table = kernels.table.clone();
        Self {
            kernels,
            variant,
            remap: remap_buffer(device, 1),
            remap_rows: vec![0],
            listed: vec![MaterialProgram::TABLE],
            bins: vec![table],
            bin_programs: vec![MaterialProgram::TABLE],
            without_points: HashSet::new(),
            unbinned: 0,
            readback: std::array::from_fn(|_| Readback::new(device, 1)),
            readback_next: 0,
            bin_timestamps: None,
            every: false,
            seen: 0,
            waiting: 0,
            binning: None,
            bin_args: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Material bins"),
                size: MAX_MATERIAL_BINS as u64 * BIN_WORDS * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            counters: counter_buffer(device, 1),
            timestamps: None,
            groups: None,
            materials: None,
        }
    }

    pub fn kernels(&self) -> &Arc<MaterialKernels> {
        &self.kernels
    }

    /// Takes this frame's programs (`None`: the table-driven one alone):
    /// starts the compiles of those not asked for yet, gives each compiled
    /// one a bin while there are bins (those with points first), and writes the program-to-bin table
    /// through `write` (buffer, offset, bytes) when it changed.
    pub fn set_programs(
        &mut self,
        device: &wgpu::Device,
        programs: Option<&MaterialPrograms>,
        write: impl FnOnce(&wgpu::Buffer, u64, &[u8]),
    ) {
        self.collect_counts();
        let list = programs.map_or(&[MaterialProgram::TABLE][..], MaterialPrograms::programs);
        let mut rows = vec![0u32; list.len().max(1)];
        self.bins.truncate(1);
        self.bin_programs.truncate(1);
        self.seen = programs.map_or(0, |p| p.programs().len());
        self.waiting = 0;
        let mut ready = Vec::new();
        for (index, program) in list.iter().enumerate().skip(1) {
            match self.kernels.ready(device, *program) {
                Some(pipelines) => ready.push((index, *program, pipelines)),
                None => self.waiting += usize::from(self.kernels.waits_for_graph(*program)),
            }
        }
        let programs: Vec<MaterialProgram> = ready.iter().map(|(_, program, _)| *program).collect();
        let binned = programs_to_bin(&programs, &self.without_points, self.every);
        self.unbinned = ready.len() - binned.iter().filter(|binned| **binned).count();
        for ((index, program, pipelines), _) in
            ready.into_iter().zip(binned).filter(|(_, binned)| *binned)
        {
            rows[index] = self.bins.len() as u32;
            self.bins.push(pipelines);
            self.bin_programs.push(program);
        }
        self.listed.clear();
        self.listed.extend_from_slice(list);
        if rows != self.remap_rows {
            if self.remap.size() < (rows.len() * 4) as u64 {
                self.remap = remap_buffer(device, rows.len());
                // Sized for the table's capacity, not the count of now: the table
                // grows in doubling steps and the marks must hold until it does.
                self.counters = counter_buffer(device, self.remap.size() as usize / 4);
                self.groups = None;
            }
            write(&self.remap, 0, bytemuck::cast_slice(&rows));
            self.remap_rows = rows;
        }
    }

    /// Reads the counts of the slots whose copies came back, and starts
    /// mapping the slots copied last frame (submitted by now): never waits.
    fn collect_counts(&mut self) {
        for slot in &mut self.readback {
            match slot.state.load(Ordering::Acquire) {
                READBACK_MAPPED => {
                    {
                        let view = slot.buffer.slice(..).get_mapped_range();
                        if let Ok(view) = view {
                            let words: &[u32] = bytemuck::cast_slice(&view);
                            for (k, program) in slot.programs.iter().enumerate().skip(1) {
                                if words[k * BIN_WORDS as usize + 4] == 0 {
                                    self.without_points.insert(*program);
                                } else {
                                    self.without_points.remove(program);
                                }
                            }
                            let marks = &words[MAX_MATERIAL_BINS * BIN_WORDS as usize..];
                            for (index, program) in slot.listed.iter().enumerate() {
                                if marks[index / 32] & (1 << (index % 32)) != 0 {
                                    self.without_points.remove(program);
                                }
                            }
                        }
                    }
                    slot.buffer.unmap();
                    slot.state.store(READBACK_IDLE, Ordering::Release);
                }
                READBACK_COPIED => {
                    slot.state.store(READBACK_MAPPING, Ordering::Release);
                    let state = slot.state.clone();
                    slot.buffer
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |result| {
                            state.store(
                                if result.is_ok() {
                                    READBACK_MAPPED
                                } else {
                                    READBACK_IDLE
                                },
                                Ordering::Release,
                            );
                        });
                }
                _ => {}
            }
        }
    }

    /// Every ready program takes a bin, whatever points it had last time,
    /// while there are bins for all: for points that differ from one record to
    /// the next, where last time's counts say little.
    pub fn bin_every_program(&mut self) {
        self.every = true;
    }

    /// Measurement only: each bin evaluated in a pass of its own whose end
    /// is stamped at `base + k` (a bench's per-bin times).
    #[doc(hidden)]
    pub fn set_bin_timestamps(&mut self, stamps: Option<(wgpu::QuerySet, u32)>) {
        self.bin_timestamps = stamps;
    }

    /// Times each stage of the next records into `query_set` from index
    /// `base` (8 timestamps: the count, the prefix, the scatter and the
    /// shading kernels, a beginning and an end each; only the shading's on a
    /// frame without binning): a profile's seam, `None` to stop.
    pub fn set_stage_timestamps(&mut self, timestamps: Option<(wgpu::QuerySet, u32)>) {
        self.timestamps = timestamps;
    }

    /// The bins this frame (1: every point takes the table-driven program,
    /// in one dispatch with no binning).
    pub fn bin_count(&self) -> usize {
        self.bins.len()
    }

    /// This frame's programs handed over.
    pub fn programs_seen(&self) -> usize {
        self.seen
    }

    /// Those of them waiting for their graph's source.
    pub fn programs_waiting(&self) -> usize {
        self.waiting
    }

    /// Records the evaluation of `points`. `materials`: the scene's material
    /// rows and texture table, if published (the stand-in's otherwise).
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        points: MaterialPoints<'_>,
        materials: Option<(&wgpu::Buffer, MaterialTextureBindings<'_>)>,
    ) {
        let capacity = points.capacity.max(1);
        if self.binning.as_ref().is_none_or(|(c, _, _)| *c != capacity) {
            let buffer = |label| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: capacity * 4,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            self.binning = Some((
                capacity,
                buffer("Material point ranks"),
                buffer("Material point list"),
            ));
            self.groups = None;
        }
        let (_, ranks, list) = self.binning.as_ref().expect("made above");
        let kernels = &self.kernels;
        if !self
            .groups
            .as_ref()
            .is_some_and(|(r, l, _, _)| r == ranks && l == list)
        {
            fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }
            let binning = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Material bins"),
                layout: &kernels.bins_layout,
                entries: &[
                    entry(0, &self.remap),
                    entry(1, &self.bin_args),
                    entry(2, ranks),
                    entry(3, &self.counters),
                    entry(4, list),
                ],
            });
            let dispatch = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Material dispatch"),
                layout: &kernels.dispatch_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &kernels.bin_table,
                            offset: 0,
                            size: wgpu::BufferSize::new(16),
                        }),
                    },
                    entry(1, &self.bin_args),
                    entry(2, list),
                ],
            });
            self.groups = Some((ranks.clone(), list.clone(), binning, dispatch));
        }
        let (rows, textures) =
            materials.unwrap_or((kernels.stand_in.rows(), kernels.stand_in.textures()));
        let key = (
            rows.clone(),
            textures.material_textures.clone(),
            textures.version,
        );
        if self.materials.as_ref().is_none_or(|(k, _)| *k != key) {
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rows.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: textures.material_textures.as_entire_binding(),
                },
            ];
            kernels.binding.append_bind_group_entries(
                &mut entries,
                2,
                textures.texture_views,
                textures.sampler,
                textures.entries,
                textures.graph_textures,
            );
            kernels
                .binding
                .append_demand_bind_group_entry(&mut entries, 2, textures.demand);
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Material kernel materials"),
                layout: &kernels.materials_layout,
                entries: &entries,
            });
            self.materials = Some((key, group));
        }
        let (Some((_, _, binning, dispatch)), Some((_, materials))) =
            (&self.groups, &self.materials)
        else {
            return;
        };
        let label = kernels.kernel.label;
        // Each stage a compute pass of its own, so a profile can time it
        // ([`Self::set_stage_timestamps`]).
        let timestamps = self.timestamps.as_ref();
        let writes = |stage: u32| {
            timestamps.map(|(query_set, base)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(base + 2 * stage),
                end_of_pass_write_index: Some(base + 2 * stage + 1),
            })
        };
        if self.bins.len() == 1 && self.unbinned == 0 {
            // Every point's program is the table-driven one: no binning.
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: writes(STAGE_SHADE),
            });
            pass.set_bind_group(1, Some(materials), &[]);
            pass.set_pipeline(&self.bins[0][self.variant]);
            pass.set_bind_group(0, Some(points.kernel), &[]);
            pass.set_bind_group(
                2,
                Some(dispatch),
                &[(MAX_MATERIAL_BINS as u64 * BIN_STRIDE) as u32],
            );
            pass.dispatch_workgroups_indirect(points.dispatch, 0);
            return;
        }
        for (stage, pipeline) in [
            (STAGE_COUNT, &kernels.count),
            (STAGE_OFFSETS, &kernels.offsets),
            (STAGE_SCATTER, &kernels.scatter),
        ] {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Material bins"),
                timestamp_writes: writes(stage),
            });
            pass.set_bind_group(0, Some(points.binning), &[]);
            pass.set_bind_group(1, Some(binning), &[]);
            pass.set_pipeline(pipeline);
            if stage == STAGE_OFFSETS {
                pass.dispatch_workgroups(1, 1, 1);
            } else {
                pass.dispatch_workgroups_indirect(points.dispatch, 0);
            }
        }
        let bins = &self.bin_args;
        if let Some((set, base)) = &self.bin_timestamps {
            for (k, program) in self.bins.iter().enumerate() {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: set,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(base + k as u32),
                    }),
                });
                pass.set_bind_group(0, Some(points.kernel), &[]);
                pass.set_bind_group(1, Some(materials), &[]);
                pass.set_pipeline(&program[self.variant]);
                pass.set_bind_group(2, Some(dispatch), &[(k as u64 * BIN_STRIDE) as u32]);
                pass.dispatch_workgroups_indirect(bins, k as u64 * BIN_WORDS * 4);
            }
        } else {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: writes(STAGE_SHADE),
            });
            pass.set_bind_group(0, Some(points.kernel), &[]);
            pass.set_bind_group(1, Some(materials), &[]);
            // The bins hold disjoint points (a point is in one bin): they
            // run concurrently, with no barrier between them and their
            // arguments validated together.
            pass.begin_overlap();
            for (k, program) in self.bins.iter().enumerate() {
                pass.set_pipeline(&program[self.variant]);
                pass.set_bind_group(2, Some(dispatch), &[(k as u64 * BIN_STRIDE) as u32]);
                pass.dispatch_workgroups_indirect(bins, k as u64 * BIN_WORDS * 4);
            }
            pass.end_overlap();
        }
        // The bins' counts and the programs' marks, read back frames later, so
        // programs with no points take no bin and those that got some do.
        let slot = &mut self.readback[self.readback_next];
        if slot.state.load(Ordering::Acquire) == READBACK_IDLE {
            let marks_at = MAX_MATERIAL_BINS as u64 * 4;
            let marks = self.counters.size() - marks_at;
            if slot.buffer.size() != bins.size() + marks {
                *slot = Readback::new(device, marks / 4);
            }
            cmds.copy_buffer_to_buffer(bins, 0, &slot.buffer, 0, bins.size());
            cmds.copy_buffer_to_buffer(&self.counters, marks_at, &slot.buffer, bins.size(), marks);
            cmds.clear_buffer(&self.counters, marks_at, Some(marks));
            slot.programs.clone_from(&self.bin_programs);
            slot.listed.clone_from(&self.listed);
            slot.state.store(READBACK_COPIED, Ordering::Release);
            self.readback_next = (self.readback_next + 1) % self.readback.len();
        }
    }
}

const READBACK_IDLE: u8 = 0;
const READBACK_COPIED: u8 = 1;
const READBACK_MAPPING: u8 = 2;
const READBACK_MAPPED: u8 = 3;

/// A slot of the bins' counts on their way back to the CPU.
struct Readback {
    buffer: wgpu::Buffer,
    /// Bin `k`'s program when the counts were copied.
    programs: Vec<MaterialProgram>,
    /// The programs of the marks.
    listed: Vec<MaterialProgram>,
    state: Arc<AtomicU8>,
}

impl Readback {
    fn new(device: &wgpu::Device, mark_words: u64) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Material bin counts"),
                size: (MAX_MATERIAL_BINS as u64 * BIN_WORDS + mark_words) * 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            programs: Vec::new(),
            listed: Vec::new(),
            state: Arc::new(AtomicU8::new(READBACK_IDLE)),
        }
    }
}

/// Which of the ready `programs` take a bin (bin 0 is the table's): those not
/// known to be without points, then, for `every`, the others while bins are
/// left.
fn programs_to_bin(
    programs: &[MaterialProgram],
    without_points: &HashSet<MaterialProgram>,
    every: bool,
) -> Vec<bool> {
    let mut left = MAX_MATERIAL_BINS - 1;
    let mut take = |wanted: bool| {
        let taken = wanted && left > 0;
        left -= usize::from(taken);
        taken
    };
    let mut binned: Vec<bool> = programs
        .iter()
        .map(|program| take(!without_points.contains(program)))
        .collect();
    if every {
        for (binned, program) in binned.iter_mut().zip(programs) {
            *binned |= take(without_points.contains(program));
        }
    }
    binned
}

/// The count pass's counters, then a mark bit for each of `programs`.
fn counter_buffer(device: &wgpu::Device, programs: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Material bin counters"),
        size: (MAX_MATERIAL_BINS as u64 + programs.div_ceil(32) as u64) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn remap_buffer(device: &wgpu::Device, rows: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Material program bins"),
        size: (rows.max(1).next_power_of_two() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shaders_share_this_file_s_bin_layout() {
        let layout = include_str!("../shaders/material_bin_layout.wgsl");
        for line in [
            format!("const MATERIAL_BINS: u32 = {MAX_MATERIAL_BINS}u;"),
            format!("const MATERIAL_BIN_WORDS: u32 = {BIN_WORDS}u;"),
            format!("const MATERIAL_UNBINNED: u32 = {UNBINNED:#x}u;"),
        ] {
            assert!(layout.contains(&line), "{line}");
        }
    }

    /// With more programs than bins, those with points take them; with fewer,
    /// a user that asks for every program gets every one.
    #[test]
    fn the_programs_with_points_take_the_bins() {
        let program = |graph_hash| MaterialProgram {
            template: 0,
            graph_hash,
        };
        let programs: Vec<_> = (1..=300).map(program).collect();
        // Only the last 40 of 300 have points.
        let without: HashSet<_> = programs[..260].iter().copied().collect();
        let binned = programs_to_bin(&programs, &without, false);
        assert!(binned[..260].iter().all(|b| !b) && binned[260..].iter().all(|b| *b));
        let binned = programs_to_bin(&programs, &without, true);
        assert!(binned[260..].iter().all(|b| *b));
        assert_eq!(binned.iter().filter(|b| **b).count(), MAX_MATERIAL_BINS - 1);
        assert!(programs_to_bin(&programs[..200], &without, true)
            .iter()
            .all(|b| *b));
        // Nothing known yet: as many as there are bins.
        let binned = programs_to_bin(&programs, &HashSet::new(), false);
        assert_eq!(binned.iter().filter(|b| **b).count(), MAX_MATERIAL_BINS - 1);
    }

    #[test]
    fn programs_are_indexed_after_the_table_one() {
        let mut programs = MaterialPrograms::default();
        assert_eq!(programs.index(MaterialProgram::TABLE), 0);
        let graph = MaterialProgram {
            template: 0,
            graph_hash: 7,
        };
        assert_eq!(programs.index(graph), 1);
        assert_eq!(programs.index(graph), 1);
        assert_eq!(programs.programs(), [MaterialProgram::TABLE, graph]);
    }
}
