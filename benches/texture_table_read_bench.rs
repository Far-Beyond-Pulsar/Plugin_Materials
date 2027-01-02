//! What one read of the scene texture table costs per sample, and what the
//! indirection of `.agents/TEXTURE_STREAMING_NEXT_PLAN.md` adds to it: the go/no-go
//! number of phase A, which phase C waits on.
//!
//! A dense-overdraw scene (layers of full-screen quads at distinct depths, a
//! full-resolution depth prepass, then a shading pass with an EQUAL depth test
//! reading four table textures a pixel, 1080p) timed with GPU timestamps: the GPU
//! time of the shading pass. Candidates run interleaved, round after round; each is
//! the median of `FRAMES` frames, and the result is the mean of the rounds' medians.
//! The prepass is the same for all and not counted.
//!
//! The candidates (the read's text is local to this file for the ones that model
//! phase C; 2 is the engine's snippet itself, declared and lowered as every drawer's):
//! 1. `today`: `textureSample(scene_textures[slot], scene_sampler, uv)`, the read
//!    open-coded in twelve shaders before phase A.
//! 2. `shared read`: `scene_texture_sample` of the scene texture table snippet,
//!    identity handle, noting nothing (a shading pass lowers the note away).
//! 3. `entry fetch`: what phase C does: one word of a storage buffer by the handle's
//!    id (word 0 of the entry of `scene_texture_entry`'s layout: physical slot,
//!    generation, sampler class, mode), the generation compared with the handle's,
//!    then the table read at the physical slot.
//! 4. `entry fetch + sampler switch` (phase D2): the entry's sampler class chooses one
//!    of six samplers, every read at explicit gradients.
//! 5. `entry fetch + mode branch` (phase D1): a normal read from two channels
//!    reconstructs the third when the entry says so (never, here: the branch itself
//!    is the cost).
//!
//! 6. `shared read without mode` (phase D1b's baseline): the entry fetch and the table read of
//!    the shared read as it was before the mode, written out here from `scene_texture_entry`
//!    and `scene_texture_slot_read`.
//! 7. `shared read, entries say normal-from-RG` (phase D1b): candidate 2 over entries whose
//!    mode is 1, the branch taken on every read (an upper bound: a pixel reads one normal map).
//!    2 over 6 is the cost of the mode branch itself.
//!
//! The entry buffer holds a million ids (8 MB) and the four handles name ids spread
//! over it, so the fetch is from four distinct cache lines of a large buffer (as a
//! scene whose materials name few textures a draw reads them), not from an
//! otherwise empty one.
//!
//! A measurement, not a gate: `cargo bench -p materials_plugin --bench
//! texture_table_read_bench`. The design's gate: candidate 3
//! over candidate 1 is at most 5 percent of the shading pass on the 12 layer scene.
//!
//! `default_path` runs only what a project's own read costs, after the tiled
//! path was added: candidate 1, candidate 6, candidate 2 (the engine's lowering
//! with every group whole, checked to hold no tiled code) and candidate 14, the
//! same whole textures read by a program with the tiled path compiled in (what a
//! project pays on its other textures once it holds one group tiled):
//! `cargo bench -p materials_plugin --bench texture_table_read_bench --
//! default_path`.

use std::sync::Mutex;

use helio_mats::sampling::{AnisotropyMethod, SceneSampling};
use materials_plugin as _;

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const SLOTS: usize = 6;
const TEXTURE: u32 = 2048;
const LEVELS: u32 = 12;
/// Rounds, each the median of `FRAMES` frames of every candidate in turn.
const ROUNDS: usize = 8;
const FRAMES: usize = 12;
/// Ids the entry buffer holds (two words each).
const IDS: u32 = 1 << 20;
/// The ids of the four textures (physical slots 1 to 4) and their generation.
const VIDS: [u32; 4] = [0x12345, 0x54321, 0x9ABCD, 0xFEDCB];
const GENERATION: u32 = 3;

/// The binding of the extra samplers (the sampler switch), after the table's two
/// bindings and the entry buffer.
const FIRST_EXTRA_SAMPLER: u32 = 3;
const EXTRA_SAMPLERS: u32 = 5;

/// The hand-written samplers of candidate 4, which the `classes` module leaves out.
const SAMPLER_DECLARATIONS: &str = "@group(0) @binding(3) var sampler_1: sampler;
@group(0) @binding(4) var sampler_2: sampler;
@group(0) @binding(5) var sampler_3: sampler;
@group(0) @binding(6) var sampler_4: sampler;
@group(0) @binding(7) var sampler_5: sampler;
";

const COMMON: &str = r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
@group(0) @binding(3) var sampler_1: sampler;
@group(0) @binding(4) var sampler_2: sampler;
@group(0) @binding(5) var sampler_3: sampler;
@group(0) @binding(6) var sampler_4: sampler;
@group(0) @binding(7) var sampler_5: sampler;

struct Quad {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex fn quad_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Quad {
    let corner = vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u));
    var out: Quad;
    out.position = vec4<f32>(corner * 2.0 - 1.0, 0.9 - f32(instance) * 0.05, 1.0);
    out.uv = vec2<f32>(corner.x, 1.0 - corner.y) * 3.0 + vec2<f32>(f32(instance) * 0.01);
    return out;
}

// The entries of `scene_texture_entry`'s layout, word 0: physical slot | generation << 16
// | sampler class << 24 | mode << 27.
fn handle_of(vid: u32) -> u32 {
    return vid | (GENERATION_BITS << 24u);
}

// Word 0 of the entry the handle names; the fallback (physical 0) where its
// generation differs from the handle's.
fn entry_of(handle: u32) -> u32 {
    let word = scene_texture_entries[handle & 0xFFFFFFu].x;
    if ((word >> 16u) & 0xFFu) != (handle >> 24u) {
        return 0u;
    }
    return word;
}

fn combine(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> vec4<f32> {
    return a * 0.4 + b * 0.3 + c * 0.2 + d * 0.1;
}

// 1. The read as it was written in every drawer.
@fragment fn frag_today(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(
        textureSample(scene_textures[1], scene_sampler, uv),
        textureSample(scene_textures[2], scene_sampler, uv),
        textureSample(scene_textures[3], scene_sampler, uv),
        textureSample(scene_textures[4], scene_sampler, uv));
}

// 2. The scene texture table's one read: the entry fetch of phase C is part of it.
@fragment fn frag_shared(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(
        scene_texture_sample(handle_of(VID_0), uv),
        scene_texture_sample(handle_of(VID_1), uv),
        scene_texture_sample(handle_of(VID_2), uv),
        scene_texture_sample(handle_of(VID_3), uv));
}

// 3. The entry fetch, then the table read at the physical slot.
fn entry_read(vid: u32, uv: vec2<f32>) -> vec4<f32> {
    let word = entry_of(handle_of(vid));
    return textureSample(scene_textures[word & 0xFFFFu], scene_sampler, uv);
}

@fragment fn frag_entry(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(entry_read(VID_0, uv), entry_read(VID_1, uv), entry_read(VID_2, uv), entry_read(VID_3, uv));
}

// 4. The entry's sampler class chooses the sampler; explicit gradients (a switch has
// no uniform control flow for implicit ones).
fn class_read(vid: u32, uv: vec2<f32>) -> vec4<f32> {
    let word = entry_of(handle_of(vid));
    let table = scene_textures[word & 0xFFFFu];
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    switch (word >> 24u) & 7u {
        case 1u: { return textureSampleGrad(table, sampler_1, uv, dx, dy); }
        case 2u: { return textureSampleGrad(table, sampler_2, uv, dx, dy); }
        case 3u: { return textureSampleGrad(table, sampler_3, uv, dx, dy); }
        case 4u: { return textureSampleGrad(table, sampler_4, uv, dx, dy); }
        case 5u: { return textureSampleGrad(table, sampler_5, uv, dx, dy); }
        default: { return textureSampleGrad(table, scene_sampler, uv, dx, dy); }
    }
}

@fragment fn frag_entry_sampler(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(class_read(VID_0, uv), class_read(VID_1, uv), class_read(VID_2, uv), class_read(VID_3, uv));
}

// 6. The shared read as it was before phase D1b: the entry fetch of `scene_texture_entry` and the
// table read, no mode (the baseline the mode branch is measured against).
fn plain_shared(vid: u32, uv: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle_of(vid));
    return scene_texture_slot_read(entry.physical, uv);
}

@fragment fn frag_shared_plain(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(plain_shared(VID_0, uv), plain_shared(VID_1, uv), plain_shared(VID_2, uv), plain_shared(VID_3, uv));
}

// 5. The entry's mode: a normal in two channels rebuilds the third.
fn mode_read(vid: u32, uv: vec2<f32>) -> vec4<f32> {
    let word = entry_of(handle_of(vid));
    var t = textureSample(scene_textures[word & 0xFFFFu], scene_sampler, uv);
    if ((word >> 27u) & 7u) == 1u {
        let xy = t.rg * 2.0 - 1.0;
        t = vec4<f32>(t.rg, sqrt(max(0.0, 1.0 - dot(xy, xy))) * 0.5 + 0.5, 1.0);
    }
    return t;
}

@fragment fn frag_entry_mode(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(mode_read(VID_0, uv), mode_read(VID_1, uv), mode_read(VID_2, uv), mode_read(VID_3, uv));
}

// 12. Explicit gradients and nothing else: the cost of `textureSampleGrad` against `textureSample`.
fn grad_read(vid: u32, uv: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle_of(vid));
    return scene_texture_slot_read_grad(entry.physical, uv, dpdx(uv), dpdy(uv));
}

@fragment fn frag_grad_only(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(grad_read(VID_0, uv), grad_read(VID_1, uv), grad_read(VID_2, uv), grad_read(VID_3, uv));
}

// 13. The `gradient` method's arithmetic with no texture query: the footprint taken as if the
// texture were square (what the method would cost if the entry carried the texture's aspect).
fn square_read(vid: u32, uv: vec2<f32>) -> vec4<f32> {
    let entry = scene_texture_entry(handle_of(vid));
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let lx = dot(dx, dx);
    let ly = dot(dy, dy);
    let x_is_minor = lx < ly;
    let ratio = sqrt(max(lx, ly) / max(min(lx, ly), 1.0e-30));
    let limit = select(8.0, exp2(f32(entry.sampler) - 1.0), entry.sampler != 0u);
    let stretch = min(max(1.0, ratio / limit), 65536.0);
    return scene_texture_slot_read_grad(entry.physical, uv, dx * select(1.0, stretch, x_is_minor), dy * select(stretch, 1.0, x_is_minor));
}

@fragment fn frag_square(input: Quad) -> @location(0) vec4<f32> {
    let uv = input.uv;
    return combine(square_read(VID_0, uv), square_read(VID_1, uv), square_read(VID_2, uv), square_read(VID_3, uv));
}
"#;

#[derive(Clone, Copy, PartialEq)]
enum Candidate {
    Today,
    Shared,
    Entry,
    EntrySampler,
    EntryMode,
    SharedPlain,
    SharedNormal,
    /// 8: the `gradient` method of `helio_mats::sampling`, entries of class 3 (a 4x group).
    Gradient,
    /// 9: the same, entries of class 0 (the project's own value: the limit is a constant).
    GradientInherit,
    /// 10: the `classes` method, entries of class 0 (the project's sampler).
    ClassesProject,
    /// 11: the `classes` method, entries of class 2 (the alternative sampler).
    ClassesAlternative,
    /// 12: explicit gradients only.
    GradOnly,
    /// 13: the gradient method's arithmetic with a square texture assumed (no texture query).
    GradientSquare,
    /// 14: the shared read with the tiled path compiled in, entries whole (`default_path` only).
    SharedTiled,
}

impl Candidate {
    const ALL: [Candidate; 13] = [
        Self::Today,
        Self::Shared,
        Self::Entry,
        Self::EntrySampler,
        Self::EntryMode,
        Self::SharedPlain,
        Self::SharedNormal,
        Self::Gradient,
        Self::GradientInherit,
        Self::ClassesProject,
        Self::ClassesAlternative,
        Self::GradOnly,
        Self::GradientSquare,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Today => "1. today: textureSample(scene_textures[slot])",
            Self::Shared => "2. shared read (entry fetch included)",
            Self::Entry => "3. entry fetch + table read",
            Self::EntrySampler => "4. entry fetch + sampler switch (D2)",
            Self::EntryMode => "5. entry fetch + mode branch (D1)",
            Self::SharedPlain => "6. shared read without mode (before D1b)",
            Self::SharedNormal => "7. shared read, entries say normal-from-RG",
            Self::Gradient => "8. gradient method, class 3 (D2)",
            Self::GradientInherit => "9. gradient method, class 0 (D2)",
            Self::ClassesProject => "10. classes method, project sampler (D2)",
            Self::ClassesAlternative => "11. classes method, alternative sampler (D2)",
            Self::GradOnly => "12. explicit gradients only (no conditioning)",
            Self::GradientSquare => "13. gradient arithmetic, no texture query",
            Self::SharedTiled => "14. shared read, tiled path compiled in",
        }
    }

    fn entry_point(self) -> &'static str {
        match self {
            Self::Today => "frag_today",
            Self::Shared | Self::SharedTiled => "frag_shared",
            Self::Entry => "frag_entry",
            Self::EntrySampler => "frag_entry_sampler",
            Self::EntryMode => "frag_entry_mode",
            Self::SharedPlain => "frag_shared_plain",
            Self::GradOnly => "frag_grad_only",
            Self::GradientSquare => "frag_square",
            Self::SharedNormal
            | Self::Gradient
            | Self::GradientInherit
            | Self::ClassesProject
            | Self::ClassesAlternative => "frag_shared",
        }
    }
}

/// The GPU milliseconds of the shading pass of each candidate: (mean of the rounds'
/// medians, spread of the rounds' medians).
fn measure(candidates: &[Candidate], layers: u32, shade_all: bool) -> Vec<(Candidate, f64, f64)> {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).expect("a GPU");
    let needed = helio_mats::BINDLESS_MATERIAL_FEATURES | wgpu::Features::TIMESTAMP_QUERY;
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
    let global = SceneSampling {
        method: AnisotropyMethod::Global,
        project: 8,
        alternative: 2,
        anisotropic_demand: false,
    };
    let gradient = SceneSampling {
        method: AnisotropyMethod::Gradient,
        ..global
    };
    let classes = SceneSampling {
        method: AnisotropyMethod::Classes,
        ..global
    };
    let frag = wgpu::ShaderStages::FRAGMENT;
    let mut layout_entries = Vec::new();
    binding.append_layout_entries(&mut layout_entries, 0, frag);
    for extra in 0..EXTRA_SAMPLERS {
        layout_entries.push(wgpu::BindGroupLayoutEntry {
            binding: FIRST_EXTRA_SAMPLER + extra,
            visibility: frag,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
    }
    let table_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &layout_entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&table_layout)],
        immediate_size: 0,
    });
    // The `classes` method's layout: a second sampler after the first, the textures behind it.
    let mut classes_entries = Vec::new();
    binding.append_layout_entries_sampled(&classes, &mut classes_entries, 0, frag);
    let table_layout_classes = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &classes_entries,
    });
    let layout_classes = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&table_layout_classes)],
        immediate_size: 0,
    });

    // The program as a shading pass builds it: the demand note lowered to nothing,
    // the table declared and lowered for the device.
    let mut program = COMMON.to_string();
    for (index, vid) in VIDS.iter().enumerate() {
        program = program.replace(&format!("VID_{index}"), &format!("{vid}u"));
    }
    let program = program.replace("GENERATION_BITS", &format!("{GENERATION}u"));
    let stripped = helio_mats::without_texture_demand(&program);
    let program = binding.lower_scene_texture_table(&stripped);
    // What candidate 2 measures is the default project's read: no tiled code in it.
    assert!(
        !program.contains("fn scene_tiled_footprint"),
        "the default program holds the tiled path"
    );
    let program_tiled = binding.lower_scene_texture_table_with(&global, true, &stripped);
    assert!(
        program_tiled.contains("fn scene_tiled_footprint"),
        "the tiled path is not compiled in"
    );
    let program_of = |sampling: &SceneSampling, text: &str| {
        let text = text.to_string();
        let mut text = text;
        for (index, vid) in VIDS.iter().enumerate() {
            text = text.replace(&format!("VID_{index}"), &format!("{vid}u"));
        }
        let text = text.replace("GENERATION_BITS", &format!("{GENERATION}u"));
        binding
            .lower_scene_texture_table_sampled(sampling, &helio_mats::without_texture_demand(&text))
    };
    let make_module = |source: String| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texture table read bench"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    };
    let module = make_module(program);
    let module_tiled = make_module(program_tiled);
    // The methods' modules: the same text lowered under the method (the classes one without
    // the hand-written samplers, whose bindings its second sampler takes).
    let module_gradient = make_module(program_of(&gradient, COMMON));
    let shared_only = COMMON.replace(SAMPLER_DECLARATIONS, "");
    let shared_only = shared_only
        .split("// 3. The entry fetch, then the table read")
        .next()
        .unwrap();
    let module_classes = make_module(program_of(&classes, shared_only));
    let rgba = wgpu::TextureFormat::Rgba8Unorm;
    let depth_state = |write: bool, compare| {
        Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        })
    };
    let primitive = wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleStrip,
        ..Default::default()
    };
    let vertex = || wgpu::VertexState {
        module: &module,
        entry_point: Some("quad_vertex"),
        compilation_options: Default::default(),
        buffers: &[],
    };
    let prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("prepass"),
        layout: Some(&layout),
        vertex: vertex(),
        fragment: None,
        primitive,
        depth_stencil: depth_state(true, wgpu::CompareFunction::Less),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let shading: Vec<wgpu::RenderPipeline> = candidates
        .iter()
        .map(|candidate| {
            let (module, layout) = match candidate {
                Candidate::SharedTiled => (&module_tiled, &layout),
                Candidate::Gradient | Candidate::GradientInherit => (&module_gradient, &layout),
                Candidate::ClassesProject | Candidate::ClassesAlternative => {
                    (&module_classes, &layout_classes)
                }
                _ => (&module, &layout),
            };
            let vertex = || wgpu::VertexState {
                module,
                entry_point: Some("quad_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(candidate.entry_point()),
                layout: Some(layout),
                vertex: vertex(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(candidate.entry_point()),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: rgba,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive,
                // The prepass's depth shades only the visible layer (EQUAL); `shade_all`
                // shades every layer (the overdraw of a scene with no prepass to reuse).
                depth_stencil: depth_state(
                    false,
                    if shade_all {
                        wgpu::CompareFunction::Always
                    } else {
                        wgpu::CompareFunction::Equal
                    },
                ),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        })
        .collect();

    let make_texture = |width, height, format, usage| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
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
            .create_view(&Default::default())
    };
    let color = make_texture(WIDTH, HEIGHT, rgba, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let depth = make_texture(
        WIDTH,
        HEIGHT,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );

    let table_texture = |size: u32, levels: u32| {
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
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let mut textures = vec![table_texture(1, 1)];
    textures.extend((1..SLOTS).map(|_| table_texture(TEXTURE, LEVELS)));
    // Real texels (noise, so reads miss the caches as a scene's textures do), every level.
    let mut seed = 0x9E3779B9u32;
    let noise: Vec<u8> = (0..TEXTURE * TEXTURE * 4)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    for texture in &textures[1..] {
        for level in 0..LEVELS {
            let side = (TEXTURE >> level).max(1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &noise[..(side * side * 4) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * 4),
                    rows_per_image: Some(side),
                },
                wgpu::Extent3d {
                    width: side,
                    height: side,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    let views: Vec<wgpu::TextureView> = textures
        .iter()
        .map(|t| t.create_view(&Default::default()))
        .collect();
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    let sampler_of = |anisotropy: u16| {
        device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: anisotropy,
            ..Default::default()
        })
    };
    let sampler = sampler_of(8);
    let extra: Vec<wgpu::Sampler> = [1u16, 2, 4, 8, 16].map(sampler_of).into();

    // The entries: physical slot k for the k-th id, generation `GENERATION`, class 3
    // (a switch case the shader takes), mode 0.
    let mut words = vec![0u32; (IDS * 2) as usize];
    for (index, vid) in VIDS.iter().enumerate() {
        words[(*vid * 2) as usize] = (index as u32 + 1) | (GENERATION << 16) | (3 << 24);
    }
    let entries = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("texture entries"),
        size: u64::from(IDS) * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&entries, 0, bytemuck::cast_slice(&words));

    // The same entries with mode 1 (a normal from two channels) in every one: what the
    // shared read costs when the branch is taken.
    let normal_entries = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("texture entries, normal from two channels"),
        size: u64::from(IDS) * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    for vid in VIDS {
        words[(vid * 2) as usize] |= 1 << 27;
    }
    queue.write_buffer(&normal_entries, 0, bytemuck::cast_slice(&words));

    // The table's own entry binding (2) holds the bench's entries: the shared read and
    // the hand-written candidates fetch from the same buffer.
    let graph_textures = helio_mats::create_empty_graph_textures(&device);
    let make_group = |entries: &wgpu::Buffer| {
        let mut bind_entries = Vec::new();
        binding.append_bind_group_entries(
            &mut bind_entries,
            0,
            &view_refs,
            &sampler,
            entries,
            &graph_textures,
        );
        for (index, extra) in extra.iter().enumerate() {
            bind_entries.push(wgpu::BindGroupEntry {
                binding: FIRST_EXTRA_SAMPLER + index as u32,
                resource: wgpu::BindingResource::Sampler(extra),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &table_layout,
            entries: &bind_entries,
        })
    };
    let group = make_group(&entries);
    let group_normal = make_group(&normal_entries);

    // The methods' groups: the gradient method's one sampler is the highest the hardware has;
    // the classes method binds the project's and the alternative.
    let entries_of_class = |class: u32| {
        let mut words = vec![0u32; (IDS * 2) as usize];
        for (index, vid) in VIDS.iter().enumerate() {
            words[(*vid * 2) as usize] = (index as u32 + 1) | (GENERATION << 16) | (class << 24);
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("texture entries, one class"),
            size: u64::from(IDS) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
        buffer
    };
    let (entries_class0, entries_class2) = (entries_of_class(0), entries_of_class(2));
    let sixteen = sampler_of(16);
    let alternative = sampler_of(2);
    let gradient_group = |entries: &wgpu::Buffer| {
        let mut bind_entries = Vec::new();
        binding.append_bind_group_entries(
            &mut bind_entries,
            0,
            &view_refs,
            &sixteen,
            entries,
            &graph_textures,
        );
        for (index, extra) in extra.iter().enumerate() {
            bind_entries.push(wgpu::BindGroupEntry {
                binding: FIRST_EXTRA_SAMPLER + index as u32,
                resource: wgpu::BindingResource::Sampler(extra),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &table_layout,
            entries: &bind_entries,
        })
    };
    let classes_group = |entries: &wgpu::Buffer| {
        let mut bind_entries = Vec::new();
        binding.append_bind_group_entries_sampled(
            &classes,
            &mut bind_entries,
            0,
            &view_refs,
            [&sampler, &alternative],
            entries,
            &graph_textures,
        );
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &table_layout_classes,
            entries: &bind_entries,
        })
    };
    let group_gradient = gradient_group(&entries);
    let group_gradient_inherit = gradient_group(&entries_class0);
    let group_classes_project = classes_group(&entries_class0);
    let group_classes_alternative = classes_group(&entries_class2);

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

    // One frame of one candidate: the GPU milliseconds of its shading pass.
    let frame = |index: usize| -> f64 {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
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
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..4, 0..layers);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shading"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                    query_set: &queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&shading[index]);
            let bound = match candidates[index] {
                Candidate::SharedNormal => &group_normal,
                Candidate::Gradient => &group_gradient,
                Candidate::GradientInherit => &group_gradient_inherit,
                Candidate::ClassesProject => &group_classes_project,
                Candidate::ClassesAlternative => &group_classes_alternative,
                _ => &group,
            };
            pass.set_bind_group(0, bound, &[]);
            pass.draw(0..4, 0..layers);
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

    for index in 0..candidates.len() {
        for _ in 0..4 {
            frame(index);
        }
    }
    let mut totals = vec![Vec::<f64>::new(); candidates.len()];
    for _ in 0..ROUNDS {
        for index in 0..candidates.len() {
            let mut times: Vec<f64> = (0..FRAMES).map(|_| frame(index)).collect();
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

fn table_read_candidates() {
    for (layers, shade_all) in [(12, false), (12, true), (1, false)] {
        let results = measure(&Candidate::ALL, layers, shade_all);
        let today = results[0].1;
        let shared = results[1].1;
        eprintln!(
            "{layers} layer(s){} of {WIDTH}x{HEIGHT}, 4 table textures a pixel (GPU ms of the shading pass, mean of {ROUNDS} round medians of {FRAMES} frames)",
            if shade_all {
                ", every layer shaded"
            } else {
                ", the visible one shaded (prepass, EQUAL)"
            }
        );
        for (candidate, mean, spread) in &results {
            eprintln!(
                "  {:<46} {:>8.4} ms  ({:>+7.4} ms, {:>+6.2} % over today, round spread {:.4})",
                candidate.name(),
                mean,
                mean - today,
                (mean - today) / today * 100.0,
                spread
            );
        }
        let (shared_plain, shared_normal) = (results[5].1, results[6].1);
        for (index, label) in [
            (7, "gradient, class 3"),
            (8, "gradient, class 0"),
            (9, "classes, project sampler"),
            (10, "classes, alternative sampler"),
            (11, "explicit gradients only"),
            (12, "gradient arithmetic without the texture query"),
        ] {
            eprintln!(
                "  D2 {label}: over the shared read (the default, `global`): {:+.4} ms = {:+.2} % (GATE 5 %{})",
                results[index].1 - shared,
                (results[index].1 - shared) / shared * 100.0,
                if (results[index].1 - shared) / shared * 100.0 > 5.0 {
                    "; OVER THE GATE"
                } else {
                    ""
                }
            );
        }
        eprintln!(
            "  D1b mode branch: shared read with the branch (mode 0) over without it: {:+.4} ms = {:+.2} % of the shading pass; with the branch taken (mode 1, every read): {:+.4} ms = {:+.2} %",
            shared - shared_plain,
            (shared - shared_plain) / shared_plain * 100.0,
            shared_normal - shared_plain,
            (shared_normal - shared_plain) / shared_plain * 100.0
        );
        let entry = results[2].1;
        eprintln!(
            "  GATE entry fetch over today: {:+.4} ms = {:+.2} % of the shading pass (limit 5 %); over the shared read: {:+.2} %",
            entry - today,
            (entry - today) / today * 100.0,
            (entry - shared) / shared * 100.0
        );
    }
}

fn default_path() {
    const CANDIDATES: [Candidate; 4] = [
        Candidate::Today,
        Candidate::SharedPlain,
        Candidate::Shared,
        Candidate::SharedTiled,
    ];
    for (layers, shade_all) in [(12, false), (12, true), (1, false)] {
        let results = measure(&CANDIDATES, layers, shade_all);
        let (today, shared) = (results[0].1, results[2].1);
        eprintln!(
            "{layers} layer(s){} of {WIDTH}x{HEIGHT}, 4 whole table textures a pixel (GPU ms of the shading pass, mean of {ROUNDS} round medians of {FRAMES} frames)",
            if shade_all {
                ", every layer shaded"
            } else {
                ", the visible one shaded (prepass, EQUAL)"
            }
        );
        for (candidate, mean, spread) in &results {
            eprintln!(
                "  {:<46} {:>8.4} ms  ({:>+6.2} % over today, {:>+6.2} % over the default read, round spread {:.4})",
                candidate.name(),
                mean,
                (mean - today) / today * 100.0,
                (mean - shared) / shared * 100.0,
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
    // `-- default_path` runs that one alone.
    if !std::env::args().any(|arg| arg == "default_path") {
        table_read_candidates();
    }
    default_path();
}
