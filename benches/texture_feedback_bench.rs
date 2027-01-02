//! What each way of recording texture demand costs, on this machine's GPU.
//!
//! A dense-overdraw scene (layers of full-screen quads at distinct depths, a
//! full-resolution depth prepass, then a shading pass with an EQUAL depth test
//! reading four material textures a pixel) timed with GPU timestamps. Every
//! candidate is the GPU time from the start of the shading pass to the end of
//! its last feedback pass (the prepass is the same for all and not counted).
//! Candidates run interleaved, round after round, and each is the mean of the
//! rounds' medians.
//!
//! A measurement, not a gate: `cargo bench -p materials_plugin --bench
//! texture_feedback_bench`.
//!
//! The candidates (the shader text is local to this file, so the numbers do
//! not move with the snippet):
//! - `baseline`: no demand at all.
//! - `in-shader note`: the shading shader notes with storage atomics (what the
//!   engine did before this work): the shader has side effects, so no early depth.
//! - `in-shader 1/16`: the same note for one pixel in sixteen, picked by a hash
//!   of the pixel position (the shader still contains the atomics).
//! - `forced early depth`: the in-shader note with `@early_depth_test(force)`
//!   (Vulkan and GL only; a reference, not a design).
//! - `records in G-buffer`: the shading pass writes each read's demand word to
//!   an extra colour target (no storage in the shader), and a compute pass
//!   reduces one pixel in sixteen of them into the per-slot buffer.
//! - `low-res pass, atomics`: a second pass re-draws the geometry at a quarter
//!   of the resolution with a shader that only notes, guarded by a read of the
//!   frame's depth so only visible fragments record.
//! - `low-res pass, records`: a second pass at a quarter of the resolution
//!   whose shader writes the demand words to colour targets, depth-tested
//!   (LEQUAL) against a decimated copy of the frame's depth (hardware early
//!   depth: a hidden fragment runs no shader), then a compute pass reduces the
//!   targets into the per-slot buffer.

use std::sync::Mutex;

use materials_plugin as _;

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The feedback resolution is `1 / DECIMATE` of the frame's on each axis.
const DECIMATE: u32 = 4;
const SLOTS: usize = 6;
const TEXTURE: u32 = 2048;
const LEVELS: u32 = 12;
const ROUNDS: usize = 8;
const FRAMES: usize = 12;

const COMMON: &str = r#"
enable wgpu_binding_array;

@group(1) @binding(0) var<storage, read> rows: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> rows2: array<vec4<f32>>;
@group(1) @binding(2) var scene_sampler: sampler;
@group(1) @binding(3) var scene_textures: binding_array<texture_2d<f32>, 6>;
@group(1) @binding(4) var<storage, read_write> texture_demand: array<atomic<u32>>;
@group(2) @binding(0) var frame_depth: texture_depth_2d;

struct Quad {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// A grid of `GRID x GRID` cells, two triangles each, covering the screen at one
// depth: the geometry of a scene whose triangles are a few pixels across.
override GRID: u32 = 1u;
@vertex fn grid_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Quad {
    let corner = vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u));
    let cell = vec2<f32>(f32(instance % GRID), f32(instance / GRID));
    let size = 2.0 / f32(GRID);
    let at = cell * size - 1.0 + corner * size;
    var out: Quad;
    out.position = vec4<f32>(at, 0.5, 1.0);
    out.uv = (at * 0.5 + 0.5) * 3.0;
    return out;
}

@vertex fn quad_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Quad {
    let corner = vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u));
    var out: Quad;
    out.position = vec4<f32>(corner * 2.0 - 1.0, 0.9 - f32(instance) * 0.05, 1.0);
    out.uv = vec2<f32>(corner.x, 1.0 - corner.y) * 3.0 + vec2<f32>(f32(instance) * 0.01);
    return out;
}

fn shade(uv: vec2<f32>) -> vec4<f32> {
    let a = textureSample(scene_textures[1], scene_sampler, uv);
    let b = textureSample(scene_textures[2], scene_sampler, uv);
    let c = textureSample(scene_textures[3], scene_sampler, uv);
    let d = textureSample(scene_textures[4], scene_sampler, uv);
    return a * 0.4 + b * 0.3 + c * 0.2 + d * 0.1;
}

const UNSEEN: u32 = 0xFFFFFFFFu;

// The word a read of `index` at footprint `dx`, `dy` says: its level plus 16,
// or UNSEEN when the footprint says nothing.
fn demand_word(index: u32, dx: vec2<f32>, dy: vec2<f32>) -> u32 {
    return demand_word_scaled(index, dx, dy, 1.0);
}

fn demand_word_scaled(index: u32, dx: vec2<f32>, dy: vec2<f32>, scale: f32) -> u32 {
    let size = vec2<f32>(textureDimensions(scene_textures[index])) * scale;
    let rho = max(length(dx * size), length(dy * size));
    if !(rho > 0.0) || rho > 1.0e30 {
        return UNSEEN;
    }
    return u32(i32(clamp(floor(log2(rho)), -16.0, 30.0)) + 16);
}

fn note_word(index: u32, word: u32) {
    if word < atomicLoad(&texture_demand[index]) {
        atomicMin(&texture_demand[index], word);
    }
}

fn note(index: u32, uv: vec2<f32>) {
    note_word(index, demand_word(index, dpdx(uv), dpdy(uv)));
}

fn note_all(uv: vec2<f32>) {
    note(1u, uv);
    note(2u, uv);
    note(3u, uv);
    note(4u, uv);
}

// One pixel in sixteen, by a hash of its position.
fn picked(position: vec4<f32>) -> bool {
    let p = vec2<u32>(position.xy);
    let h = (p.x * 73856093u) ^ (p.y * 19349663u);
    return ((h * 2654435761u) >> 28u) == 0u;
}

@fragment fn frag_base(input: Quad) -> @location(0) vec4<f32> {
    return shade(input.uv);
}

@fragment fn frag_note(input: Quad) -> @location(0) vec4<f32> {
    note_all(input.uv);
    return shade(input.uv);
}

@fragment fn frag_note_sixteenth(input: Quad) -> @location(0) vec4<f32> {
    // Derivatives are taken by every lane (uniform control flow), the atomics
    // by the picked ones only.
    let uv = input.uv;
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    if picked(input.position) {
        note_word(1u, demand_word(1u, dx, dy));
        note_word(2u, demand_word(2u, dx, dy));
        note_word(3u, demand_word(3u, dx, dy));
        note_word(4u, demand_word(4u, dx, dy));
    }
    return shade(uv);
}

struct Records {
    @location(0) a: u32,
    @location(1) b: u32,
    @location(2) c: u32,
    @location(3) d: u32,
}

fn records(uv: vec2<f32>, scale: f32) -> Records {
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    return Records(demand_word_scaled(1u, dx, dy, scale), demand_word_scaled(2u, dx, dy, scale), demand_word_scaled(3u, dx, dy, scale), demand_word_scaled(4u, dx, dy, scale));
}

struct ShadeAndRecords {
    @location(0) color: vec4<f32>,
    @location(1) a: u32,
    @location(2) b: u32,
    @location(3) c: u32,
    @location(4) d: u32,
}

@fragment fn frag_shade_records(input: Quad) -> ShadeAndRecords {
    let r = records(input.uv, 1.0);
    return ShadeAndRecords(shade(input.uv), r.a, r.b, r.c, r.d);
}

// The low-resolution pass, atomics: only a fragment that is the frame's
// visible surface notes (the reference depth is the full-resolution frame
// depth at the texel the low-resolution sample lines up with).
@fragment fn frag_low_atomics(input: Quad) {
    let uv = input.uv;
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let texel = vec2<i32>(input.position.xy) * 4 + vec2<i32>(1, 1);
    let reference = textureLoad(frame_depth, texel, 0);
    if input.position.z > reference + 1.0e-6 {
        return;
    }
    note_word(1u, demand_word_scaled(1u, dx, dy, 0.25));
    note_word(2u, demand_word_scaled(2u, dx, dy, 0.25));
    note_word(3u, demand_word_scaled(3u, dx, dy, 0.25));
    note_word(4u, demand_word_scaled(4u, dx, dy, 0.25));
}

// The same with `discard` for the hidden fragments, and the derivatives taken after
// it (what a material program does: its samples follow the guard).
@fragment fn frag_low_atomics_discard(input: Quad) {
    let texel = vec2<i32>(input.position.xy) * 4 + vec2<i32>(1, 1);
    let reference = textureLoad(frame_depth, texel, 0);
    if input.position.z > reference + 1.0e-6 {
        discard;
    }
    let uv = input.uv;
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    note_word(1u, demand_word_scaled(1u, dx, dy, 0.25));
    note_word(2u, demand_word_scaled(2u, dx, dy, 0.25));
    note_word(3u, demand_word_scaled(3u, dx, dy, 0.25));
    note_word(4u, demand_word_scaled(4u, dx, dy, 0.25));
}

// The low-resolution pass, records: no storage, no sampling. A footprint at a
// quarter of the resolution is four times the frame's: two levels coarser.
@fragment fn frag_low_records(input: Quad) -> Records {
    return records(input.uv, 0.25);
}

struct Full {
    @builtin(position) position: vec4<f32>,
}

@vertex fn full_vertex(@builtin(vertex_index) index: u32) -> Full {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return Full(vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0));
}

// The frame's depth, decimated: the texel each low-resolution pixel lines up
// with (see `LOW_VIEWPORT`).
@fragment fn frag_decimate(input: Full) -> @builtin(frag_depth) f32 {
    let texel = vec2<i32>(input.position.xy) * 4 + vec2<i32>(1, 1);
    return textureLoad(frame_depth, texel, 0);
}
"#;

const REDUCE: &str = r#"
@group(0) @binding(0) var r0: texture_2d<u32>;
@group(0) @binding(1) var r1: texture_2d<u32>;
@group(0) @binding(2) var r2: texture_2d<u32>;
@group(0) @binding(3) var r3: texture_2d<u32>;
@group(0) @binding(4) var<storage, read_write> texture_demand: array<atomic<u32>>;

override STRIDE: u32 = 1u;

fn note_word(index: u32, word: u32) {
    if word != 0xFFFFFFFFu && word < atomicLoad(&texture_demand[index]) {
        atomicMin(&texture_demand[index], word);
    }
}

@compute @workgroup_size(8, 8) fn reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(r0);
    let p = id.xy * STRIDE;
    if p.x >= size.x || p.y >= size.y {
        return;
    }
    let q = vec2<i32>(p);
    note_word(1u, textureLoad(r0, q, 0).x);
    note_word(2u, textureLoad(r1, q, 0).x);
    note_word(3u, textureLoad(r2, q, 0).x);
    note_word(4u, textureLoad(r3, q, 0).x);
}
"#;

/// What the scene is: layers of full-screen quads (overdraw), or a grid of small
/// triangles (geometry).
#[derive(Clone, Copy)]
enum SceneKind {
    Layers(u32),
    Grid(u32),
}

impl SceneKind {
    fn name(self) -> String {
        match self {
            Self::Layers(layers) => format!("{layers} layers"),
            Self::Grid(grid) => format!("a {grid} x {grid} grid ({} triangles)", 2 * grid * grid),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Candidate {
    Baseline,
    InShaderNote,
    InShaderSixteenth,
    ForcedEarly,
    RecordsInGBuffer,
    LowResAtomics,
    LowResAtomicsDiscard,
    LowResRecords,
}

impl Candidate {
    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline (no demand)",
            Self::InShaderNote => "in-shader note (before)",
            Self::InShaderSixteenth => "in-shader note, 1/16 pixels",
            Self::ForcedEarly => "in-shader, forced early depth",
            Self::RecordsInGBuffer => "records in G-buffer + reduce 1/16",
            Self::LowResAtomics => "low-res pass, atomics, depth guard",
            Self::LowResAtomicsDiscard => "low-res pass, atomics, discard guard",
            Self::LowResRecords => "low-res pass, records + reduce",
        }
    }
}

fn layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn main_run(scene: SceneKind) -> Vec<(Candidate, f64, f64)> {
    let (vertex_entry, instances) = match scene {
        SceneKind::Layers(layers) => ("quad_vertex", layers),
        SceneKind::Grid(grid) => ("grid_vertex", grid * grid),
    };
    // The grid scene's vertex entry reads the grid size; the others read nothing.
    let grid_constants: Vec<(&str, f64)> = match scene {
        SceneKind::Grid(grid) => vec![("GRID", f64::from(grid))],
        SceneKind::Layers(_) => Vec::new(),
    };
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).expect("a GPU");
    let early = adapter
        .features()
        .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST);
    let needed = helio_mats::BINDLESS_MATERIAL_FEATURES
        | wgpu::Features::TIMESTAMP_QUERY
        | if early {
            wgpu::Features::SHADER_EARLY_DEPTH_TEST
        } else {
            wgpu::Features::empty()
        };
    assert!(
        adapter.features().contains(needed),
        "bindless and timestamps required"
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: needed,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    eprintln!("adapter: {:?}", adapter.get_info().name);

    let binding = helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::BindingArray,
        max_textures: SLOTS,
    };
    let frag = wgpu::ShaderStages::FRAGMENT;
    let storage = |binding| {
        layout_entry(
            binding,
            frag,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        )
    };
    let mut layout_entries = vec![storage(0), storage(1)];
    binding.append_layout_entries(&mut layout_entries, 2, frag);
    binding.append_demand_layout_entry(&mut layout_entries, 2, frag);
    let textures_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &layout_entries,
    });
    let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[layout_entry(
            0,
            frag,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        )],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[
            Some(&empty_layout),
            Some(&textures_layout),
            Some(&depth_layout),
        ],
        immediate_size: 0,
    });

    let primitive = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleStrip,
        ..Default::default()
    };
    let depth_state = |write: bool, compare| {
        Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        })
    };
    let module = |source: String| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    };
    let common = module(COMMON.to_string());
    let forced = module(
        COMMON
            .replace(
                "@fragment fn frag_note(",
                "@early_depth_test(force) @fragment fn frag_note(",
            )
            .to_string(),
    );
    let rgba = wgpu::TextureFormat::Rgba8Unorm;
    let uint = wgpu::TextureFormat::R32Uint;
    let color_target = |format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    let pipeline = |label: &str,
                    module: &wgpu::ShaderModule,
                    entry: &str,
                    targets: &[Option<wgpu::ColorTargetState>],
                    depth: Option<wgpu::DepthStencilState>,
                    full_screen: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &common,
                entry_point: Some(if full_screen {
                    "full_vertex"
                } else {
                    vertex_entry
                }),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: if full_screen { &[] } else { &grid_constants },
                    ..Default::default()
                },
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets,
            }),
            primitive: if full_screen {
                wgpu::PrimitiveState::default()
            } else {
                primitive
            },
            depth_stencil: depth,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    // The shading pipelines use the prepass's own vertex module, so every
    // pipeline computes the depth bit for bit alike (EQUAL needs it).
    let prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("prepass"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &common,
            entry_point: Some(vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &grid_constants,
                ..Default::default()
            },
            buffers: &[],
        },
        fragment: None,
        primitive,
        depth_stencil: depth_state(true, wgpu::CompareFunction::Less),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let equal = depth_state(false, wgpu::CompareFunction::Equal);
    let base_pipe = pipeline(
        "base",
        &common,
        "frag_base",
        &[color_target(rgba)],
        equal.clone(),
        false,
    );
    let note_pipe = pipeline(
        "note",
        &common,
        "frag_note",
        &[color_target(rgba)],
        equal.clone(),
        false,
    );
    let forced_pipe = early.then(|| {
        pipeline(
            "forced",
            &forced,
            "frag_note",
            &[color_target(rgba)],
            equal.clone(),
            false,
        )
    });
    let sixteenth_pipe = pipeline(
        "sixteenth",
        &common,
        "frag_note_sixteenth",
        &[color_target(rgba)],
        equal.clone(),
        false,
    );
    let shade_records_pipe = pipeline(
        "shade+records",
        &common,
        "frag_shade_records",
        &[
            color_target(rgba),
            color_target(uint),
            color_target(uint),
            color_target(uint),
            color_target(uint),
        ],
        equal.clone(),
        false,
    );
    let low_atomics_pipe = pipeline(
        "low atomics",
        &common,
        "frag_low_atomics",
        &[],
        depth_state(false, wgpu::CompareFunction::Always),
        false,
    );
    let low_atomics_discard_pipe = pipeline(
        "low atomics discard",
        &common,
        "frag_low_atomics_discard",
        &[],
        depth_state(false, wgpu::CompareFunction::Always),
        false,
    );
    let low_records_pipe = pipeline(
        "low records",
        &common,
        "frag_low_records",
        &[
            color_target(uint),
            color_target(uint),
            color_target(uint),
            color_target(uint),
        ],
        depth_state(false, wgpu::CompareFunction::LessEqual),
        false,
    );
    let decimate_pipe = pipeline(
        "decimate",
        &common,
        "frag_decimate",
        &[],
        depth_state(true, wgpu::CompareFunction::Always),
        true,
    );

    let reduce_module = module(REDUCE.to_string());
    let reduce_layout_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..4)
        .map(|binding| {
            layout_entry(
                binding,
                wgpu::ShaderStages::COMPUTE,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        })
        .chain([layout_entry(
            4,
            wgpu::ShaderStages::COMPUTE,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        )])
        .collect();
    let reduce_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &reduce_layout_entries,
    });
    let reduce_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&reduce_bgl)],
        immediate_size: 0,
    });
    let reduce = |stride: f64| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&reduce_pl),
            module: &reduce_module,
            entry_point: Some("reduce"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("STRIDE", stride)],
                ..Default::default()
            },
            cache: None,
        })
    };
    let reduce_full = reduce(f64::from(DECIMATE));
    let reduce_low = reduce(1.0);

    let make_texture = |width, height, format, usage, label| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let render_sampled =
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let low_width = WIDTH / DECIMATE + 1;
    let low_height = HEIGHT / DECIMATE + 1;
    let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
    let color = view(&make_texture(
        WIDTH,
        HEIGHT,
        rgba,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
        "color",
    ));
    let depth_texture = make_texture(
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Depth32Float,
        render_sampled,
        "depth",
    );
    let depth_view = view(&depth_texture);
    let depth_low = view(&make_texture(
        low_width,
        low_height,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
        "depth low",
    ));
    let full_records: Vec<wgpu::TextureView> = (0..4)
        .map(|_| {
            view(&make_texture(
                WIDTH,
                HEIGHT,
                uint,
                render_sampled,
                "records full",
            ))
        })
        .collect();
    let low_records: Vec<wgpu::TextureView> = (0..4)
        .map(|_| {
            view(&make_texture(
                low_width,
                low_height,
                uint,
                render_sampled,
                "records low",
            ))
        })
        .collect();

    let texture = |size: u32, levels: u32| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("table texture"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: rgba,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let mut textures = vec![texture(1, 1)];
    textures.extend((1..SLOTS).map(|_| texture(TEXTURE, LEVELS)));
    let views: Vec<wgpu::TextureView> = textures.iter().map(view).collect();
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let rows = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rows"),
        size: 256,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let demand = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("demand"),
        size: (SLOTS * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let unseen = vec![0xFFu8; SLOTS * 4];
    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: rows.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: rows.as_entire_binding(),
        },
    ];
    let identity_entries = helio_mats::create_identity_entries(&device, view_refs.len().max(1));
    let graph_textures = helio_mats::create_empty_graph_textures(&device);
    binding.append_bind_group_entries(
        &mut entries,
        2,
        &view_refs,
        &sampler,
        &identity_entries,
        &graph_textures,
    );
    binding.append_demand_bind_group_entry(&mut entries, 2, &demand);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &textures_layout,
        entries: &entries,
    });
    let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &empty_layout,
        entries: &[],
    });
    let depth_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &depth_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&depth_view),
        }],
    });
    // Passes whose depth attachment is the frame's depth bind this instead (a
    // texture cannot be sampled and written in one pass).
    let dummy_depth = view(&make_texture(
        1,
        1,
        wgpu::TextureFormat::Depth32Float,
        render_sampled,
        "dummy depth",
    ));
    let dummy_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &depth_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&dummy_depth),
        }],
    });
    let reduce_group = |records: &[wgpu::TextureView]| {
        let mut entries: Vec<wgpu::BindGroupEntry> = records
            .iter()
            .enumerate()
            .map(|(binding, view)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: demand.as_entire_binding(),
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &reduce_bgl,
            entries: &entries,
        })
    };
    let reduce_full_group = reduce_group(&full_records);
    let reduce_low_group = reduce_group(&low_records);

    let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let period = f64::from(queue.get_timestamp_period());

    let start = |index: Option<u32>, end: Option<u32>| {
        (index.is_some() || end.is_some()).then(|| wgpu::RenderPassTimestampWrites {
            query_set: &queries,
            beginning_of_pass_write_index: index,
            end_of_pass_write_index: end,
        })
    };
    let color_attachment = |view| {
        Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                // An unsigned target clears to UNSEEN: a pixel no fragment wrote
                // says nothing (the colour target ignores the value).
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: f64::from(u32::MAX),
                    g: f64::from(u32::MAX),
                    b: f64::from(u32::MAX),
                    a: f64::from(u32::MAX),
                }),
                store: wgpu::StoreOp::Store,
            },
        })
    };
    let depth_load = |view| {
        Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        })
    };

    // One frame of one candidate: the GPU milliseconds from its first pass to
    // its last feedback pass.
    let frame = |candidate: Candidate| -> f64 {
        queue.write_buffer(&demand, 0, &unseen);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&prepass);
            pass.set_bind_group(0, &empty, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.set_bind_group(2, &dummy_group, &[]);
            pass.draw(0..4, 0..instances);
        }
        // The shading pass of the candidate.
        let last_in_shading = matches!(
            candidate,
            Candidate::Baseline
                | Candidate::InShaderNote
                | Candidate::InShaderSixteenth
                | Candidate::ForcedEarly
        );
        {
            let shading = match candidate {
                Candidate::Baseline
                | Candidate::LowResAtomics
                | Candidate::LowResAtomicsDiscard
                | Candidate::LowResRecords => &base_pipe,
                Candidate::InShaderNote => &note_pipe,
                Candidate::InShaderSixteenth => &sixteenth_pipe,
                Candidate::ForcedEarly => forced_pipe.as_ref().unwrap_or(&note_pipe),
                Candidate::RecordsInGBuffer => &shade_records_pipe,
            };
            let mut attachments = vec![color_attachment(&color)];
            if candidate == Candidate::RecordsInGBuffer {
                attachments.extend(full_records.iter().map(|view| color_attachment(view)));
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shading"),
                color_attachments: &attachments,
                depth_stencil_attachment: depth_load(&depth_view),
                timestamp_writes: start(Some(0), last_in_shading.then_some(1)),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(shading);
            pass.set_bind_group(0, &empty, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.set_bind_group(2, &dummy_group, &[]);
            pass.draw(0..4, 0..instances);
        }
        let low_viewport = |pass: &mut wgpu::RenderPass<'_>| {
            // The sample of low-resolution pixel `i` is the frame's pixel
            // centre `4 i + 1.5`: shift the viewport by an eighth of a pixel.
            pass.set_viewport(
                0.125,
                0.125,
                (WIDTH / DECIMATE) as f32,
                (HEIGHT / DECIMATE) as f32,
                0.0,
                1.0,
            );
        };
        match candidate {
            Candidate::LowResAtomics | Candidate::LowResAtomicsDiscard => {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("low atomics"),
                    color_attachments: &[],
                    depth_stencil_attachment: depth_load(&depth_low),
                    timestamp_writes: start(None, Some(1)),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                low_viewport(&mut pass);
                pass.set_pipeline(if candidate == Candidate::LowResAtomics {
                    &low_atomics_pipe
                } else {
                    &low_atomics_discard_pipe
                });
                pass.set_bind_group(0, &empty, &[]);
                pass.set_bind_group(1, &group, &[]);
                pass.set_bind_group(2, &depth_group, &[]);
                pass.draw(0..4, 0..instances);
            }
            Candidate::LowResRecords => {
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("decimate depth"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth_low,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&decimate_pipe);
                    pass.set_bind_group(0, &empty, &[]);
                    pass.set_bind_group(1, &group, &[]);
                    pass.set_bind_group(2, &depth_group, &[]);
                    pass.draw(0..3, 0..1);
                }
                {
                    let attachments: Vec<_> = low_records
                        .iter()
                        .map(|view| color_attachment(view))
                        .collect();
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("low records"),
                        color_attachments: &attachments,
                        depth_stencil_attachment: depth_load(&depth_low),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    low_viewport(&mut pass);
                    pass.set_pipeline(&low_records_pipe);
                    pass.set_bind_group(0, &empty, &[]);
                    pass.set_bind_group(1, &group, &[]);
                    pass.set_bind_group(2, &depth_group, &[]);
                    pass.draw(0..4, 0..instances);
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("reduce low"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&reduce_low);
                pass.set_bind_group(0, &reduce_low_group, &[]);
                pass.dispatch_workgroups((low_width).div_ceil(8), (low_height).div_ceil(8), 1);
            }
            Candidate::RecordsInGBuffer => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("reduce full"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &queries,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(1),
                    }),
                });
                pass.set_pipeline(&reduce_full);
                pass.set_bind_group(0, &reduce_full_group, &[]);
                pass.dispatch_workgroups(
                    (WIDTH / DECIMATE).div_ceil(8),
                    (HEIGHT / DECIMATE).div_ceil(8),
                    1,
                );
            }
            _ => {}
        }
        encoder.resolve_query_set(&queries, 0..2, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let ticks: Vec<u64> = {
            let data = readback.slice(..).get_mapped_range().unwrap();
            data.chunks_exact(8)
                .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
                .collect()
        };
        readback.unmap();
        (ticks[1] - ticks[0]) as f64 * period / 1.0e6
    };

    let mut candidates = vec![
        Candidate::Baseline,
        Candidate::InShaderNote,
        Candidate::InShaderSixteenth,
    ];
    if early {
        candidates.push(Candidate::ForcedEarly);
    }
    candidates.extend([
        Candidate::RecordsInGBuffer,
        Candidate::LowResAtomics,
        Candidate::LowResAtomicsDiscard,
        Candidate::LowResRecords,
    ]);
    for candidate in &candidates {
        for _ in 0..4 {
            frame(*candidate);
        }
    }
    // What each recorded: the words of slots 1 to 4 after one frame (17 is level 1,
    // the level the footprint of 3.2 texels a pixel names).
    for candidate in &candidates {
        frame(*candidate);
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (SLOTS * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&demand, 0, &copy, 0, (SLOTS * 4) as u64);
        queue.submit([encoder.finish()]);
        copy.slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let words: Vec<u32> = copy
            .slice(..)
            .get_mapped_range()
            .unwrap()
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        eprintln!(
            "  words after one frame, {}: {:?}",
            candidate.name(),
            &words[1..5]
        );
    }
    // Cadence: the low-resolution pass every frame against every second frame,
    // alternated (so thermal and clock drift hit both alike), as per-frame GPU
    // times. Every second frame costs the pass twice, on the frames it runs in: a
    // spike of the pass's whole cost; every frame costs it the same each frame.
    {
        let mut runs: [Vec<f64>; 2] = Default::default();
        for _ in 0..ROUNDS {
            for (index, period) in [1usize, 2].into_iter().enumerate() {
                for i in 0..2 * FRAMES {
                    let candidate = if i % period == 0 {
                        Candidate::LowResAtomics
                    } else {
                        Candidate::Baseline
                    };
                    runs[index].push(frame(candidate));
                }
            }
        }
        for (period, times) in [1, 2].into_iter().zip(&runs) {
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            let deviation =
                (times.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / times.len() as f64).sqrt();
            let max = times.iter().cloned().fold(f64::MIN, f64::max);
            let mut sorted = times.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p99 = sorted[(sorted.len() * 99 / 100).min(sorted.len() - 1)];
            eprintln!(
                "  cadence every {period} frame(s): mean {mean:.3} ms, std dev {deviation:.3}, p99 {p99:.3}, max {max:.3}"
            );
        }
    }
    let mut totals = vec![Vec::<f64>::new(); candidates.len()];
    for _ in 0..ROUNDS {
        for (index, candidate) in candidates.iter().enumerate() {
            let mut times: Vec<f64> = (0..FRAMES).map(|_| frame(*candidate)).collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            totals[index].push(times[times.len() / 2]);
        }
    }
    candidates
        .iter()
        .zip(&totals)
        .map(|(candidate, times)| {
            let mean = times.iter().sum::<f64>() / ROUNDS as f64;
            let spread = times.iter().cloned().fold(f64::MIN, f64::max)
                - times.iter().cloned().fold(f64::MAX, f64::min);
            (*candidate, mean, spread)
        })
        .collect()
}

fn demand_feedback_candidates() {
    for scene in [
        SceneKind::Layers(12),
        SceneKind::Layers(2),
        SceneKind::Layers(1),
        SceneKind::Grid(256),
        SceneKind::Grid(1024),
    ] {
        let results = main_run(scene);
        let layers = scene.name();
        let base = results[0].1;
        eprintln!(
            "{layers} of {WIDTH}x{HEIGHT}, 4 textures a pixel (GPU ms, mean of {ROUNDS} round medians)"
        );
        for (candidate, mean, spread) in results {
            eprintln!(
                "  {:<40} {:>8.3} ms  (+{:>7.3} over baseline, round spread {:.3})",
                candidate.name(),
                mean,
                mean - base,
                spread
            );
        }
    }
}

fn main() {
    // `cargo bench` passes `--bench`; `cargo test --all-targets` runs this too, without it.
    if !std::env::args().any(|arg| arg == "--bench") {
        return;
    }
    demand_feedback_candidates();
}
