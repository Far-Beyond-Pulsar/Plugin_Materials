//! The texture feedback pass (`helio_mats::feedback`) on a real device: a depth
//! prepass stands for the frame's shading passes, then a pass at a quarter of
//! the frame's resolution, attaching that depth read-only, draws the same
//! quads with a fragment that notes the textures it reads behind the guard of
//! `texture_feedback.wgsl`. What it must hold:
//!
//! - what is visible notes the texture it reads, at the exact level the frame's
//!   own footprint names (the same levels `texture_demand.rs` asserts for a
//!   shader that notes where it shades), whatever the pass's coarser pixels;
//! - what is hidden behind nearer geometry notes nothing, with the nearer
//!   surface sloped or flat;
//! - every pixel of the frame is sampled within a cycle of frames, so a surface
//!   one pixel wide is not missed for good.
//!
//! Run: cargo test --release -p materials_plugin --test texture_feedback -- --nocapture
//! The tests hold the device-creation lock and print how many GPU runs they
//! made. With no adapter they skip, unless `PULSAR_REQUIRE_GPU=1`.

use std::sync::Mutex;

use helio_mats::feedback::{self, TextureFeedbackParams};
use materials_plugin as _;

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const FRAME: u32 = 64;
const TEXTURE: u32 = 256;
const LEVELS: u32 = 9;
/// Slot 0 is the white fallback; 1.. hold the textures below.
const SLOTS: usize = 8;
const UNSEEN: u32 = helio_mats::TEXTURE_DEMAND_UNSEEN;
const BIAS: u32 = helio_mats::TEXTURE_DEMAND_BIAS as u32;

fn require_gpu() -> bool {
    std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1")
}

/// One quad of the scene: its rectangle in frame pixels, its depth at the
/// rectangle's left and right edges (a slope when they differ), the table slot
/// it reads and how many times its UV covers the texture across its width.
#[derive(Clone, Copy)]
struct Quad {
    rect: [f32; 4],
    depth: [f32; 2],
    slot: u32,
    uv_scale: f32,
}

fn quad(rect: [u32; 4], depth: f32, slot: u32) -> Quad {
    Quad {
        rect: rect.map(|v| v as f32),
        depth: [depth; 2],
        slot,
        uv_scale: 1.0,
    }
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu(bindless: bool) -> Option<Gpu> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok();
    let usable = adapter.as_ref().filter(|adapter| {
        !bindless
            || adapter
                .features()
                .contains(helio_mats::BINDLESS_MATERIAL_FEATURES)
    });
    let Some(adapter) = usable else {
        assert!(
            !require_gpu(),
            "PULSAR_REQUIRE_GPU=1 and no adapter for bindless={bindless}"
        );
        eprintln!("texture feedback: no adapter for bindless={bindless}; skipped");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: if bindless {
            helio_mats::BINDLESS_MATERIAL_FEATURES
        } else {
            wgpu::Features::empty()
        },
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some(Gpu { device, queue })
}

fn binding(bindless: bool) -> helio_mats::MaterialBindingConfig {
    helio_mats::MaterialBindingConfig {
        mode: if bindless {
            helio_mats::MaterialBindingMode::BindingArray
        } else {
            helio_mats::MaterialBindingMode::Expanded
        },
        max_textures: SLOTS,
    }
}

const PROGRAM: &str = r#"
enable wgpu_binding_array;
//!use material_row
//!use specular_aa
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use texture_feedback
//!use frame_surface

@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
//!declare texture_demand(1, 2)
//!declare texture_feedback(1, 2)

const RECTS = array<vec4<f32>, QUAD_COUNT>(RECT_TABLE);
const DEPTHS = array<vec2<f32>, QUAD_COUNT>(DEPTH_TABLE);
const SLOT_TABLE = array<vec2<f32>, QUAD_COUNT>(SLOT_UV_TABLE);

struct Fragment {
    @invariant @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) slot: u32,
}

@vertex fn quad_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Fragment {
    let corner = vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u));
    var rects = RECTS;
    var depth_table = DEPTHS;
    var slot_table = SLOT_TABLE;
    let rect = rects[instance];
    let pixel = mix(rect.xy, rect.zw, corner);
    let depths = depth_table[instance];
    var out: Fragment;
    // The frame's pixels to clip space (y down), reversed Z: nearer is larger.
    out.position = vec4<f32>(
        pixel.x / FRAME_SIZE * 2.0 - 1.0,
        1.0 - pixel.y / FRAME_SIZE * 2.0,
        mix(depths.x, depths.y, corner.x),
        1.0,
    );
    out.uv = corner * slot_table[instance].y;
    out.slot = u32(slot_table[instance].x);
    return out;
}

@fragment fn feedback_fragment(input: Fragment) {
    texture_feedback_begin(input.position);
    _ = sample_texture(material_slot(input.slot), input.uv, vec4<f32>(1.0));
}
"#;

/// What a table slot holds: the full chain, or a view of it from `first` level.
struct Slot {
    texture: wgpu::Texture,
    first_level: u32,
}

impl Gpu {
    fn slots(&self) -> Vec<wgpu::TextureView> {
        let texture = |size: u32, levels: u32| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("table texture"),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        // The fallback, then full chains; slot 5 is a view of one from its
        // third level (what a texture the residency trimmed binds).
        let slots: Vec<Slot> = (0..SLOTS)
            .map(|slot| match slot {
                0 => Slot {
                    texture: texture(1, 1),
                    first_level: 0,
                },
                5 => Slot {
                    texture: texture(TEXTURE, LEVELS),
                    first_level: 2,
                },
                _ => Slot {
                    texture: texture(TEXTURE, LEVELS),
                    first_level: 0,
                },
            })
            .collect();
        slots
            .iter()
            .map(|slot| {
                slot.texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: slot.first_level,
                    ..Default::default()
                })
            })
            .collect()
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let words = {
            let data = readback.slice(..).get_mapped_range().unwrap();
            data.chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect()
        };
        readback.unmap();
        words
    }
}

/// What a scene reads when it is not given its own: the table's views, demand buffer
/// and feedback parameters (a real `MaterialTextureTable`'s).
struct Inputs {
    views: Vec<wgpu::TextureView>,
    demand: wgpu::Buffer,
    params: wgpu::Buffer,
    /// The texture entries the handles are read through: the table's own, or identity
    /// entries where the test binds its views by position.
    entries: wgpu::Buffer,
}

/// The frame depth a scene draws into and measures against: a texture of its
/// own (`extent` square, `layers` deep) or one the scenes of the other eyes
/// share, and the layer that is this scene's.
struct DepthSpec {
    extent: u32,
    layers: u32,
    layer: u32,
    shared: Option<wgpu::Texture>,
}

impl DepthSpec {
    /// A one-layer depth of `extent` pixels a side (larger than `FRAME`: the
    /// frame is the corner of it, as under dynamic resolution).
    fn own(extent: u32) -> Self {
        Self {
            extent,
            layers: 1,
            layer: 0,
            shared: None,
        }
    }

    /// A depth array of `layers` eyes, FRAME pixels a side, for the scene of `layer`.
    fn eyes(depth: &wgpu::Texture, layer: u32) -> Self {
        Self {
            extent: FRAME,
            layers: depth.depth_or_array_layers(),
            layer,
            shared: Some(depth.clone()),
        }
    }
}

/// A scene drawn and measured: a depth prepass of `quads`, then the feedback
/// pass over them, once per entry of `frames` (the pass's frame number, so its
/// sampled texel). Each frame returns the demand words it recorded.
struct Scene {
    layout: feedback::FeedbackLayout,
    config: feedback::FeedbackConfig,
    gpu: Gpu,
    prepass: wgpu::RenderPipeline,
    feedback: wgpu::RenderPipeline,
    empty_group: wgpu::BindGroup,
    group: wgpu::BindGroup,
    depth: wgpu::Texture,
    /// The layer of `depth` this scene is the frame of (an eye).
    layer: u32,
    demand: wgpu::Buffer,
    params: wgpu::Buffer,
    quads: usize,
}

impl Scene {
    fn new(
        gpu: Gpu,
        bindless: bool,
        quads: &[Quad],
        feedback_layout: feedback::FeedbackLayout,
        feedback_config: feedback::FeedbackConfig,
        inputs: Option<Inputs>,
    ) -> Self {
        Self::build(
            gpu,
            bindless,
            quads,
            feedback_layout,
            feedback_config,
            inputs,
            DepthSpec::own(FRAME),
        )
    }

    /// A scene whose frame depth is `depth` (see [`DepthSpec`]).
    fn build(
        gpu: Gpu,
        bindless: bool,
        quads: &[Quad],
        feedback_layout: feedback::FeedbackLayout,
        feedback_config: feedback::FeedbackConfig,
        inputs: Option<Inputs>,
        depth_spec: DepthSpec,
    ) -> Self {
        let device = &gpu.device;
        let config = binding(bindless);
        let table = quads
            .iter()
            .map(|quad| {
                format!(
                    "vec4<f32>({:?}, {:?}, {:?}, {:?})",
                    quad.rect[0], quad.rect[1], quad.rect[2], quad.rect[3]
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let depths = quads
            .iter()
            .map(|quad| format!("vec2<f32>({:?}, {:?})", quad.depth[0], quad.depth[1]))
            .collect::<Vec<_>>()
            .join(", ");
        let slots = quads
            .iter()
            .map(|quad| format!("vec2<f32>({:?}, {:?})", quad.slot as f32, quad.uv_scale))
            .collect::<Vec<_>>()
            .join(", ");
        let program = PROGRAM
            .replace("QUAD_COUNT", &quads.len().to_string())
            .replace("RECT_TABLE", &table)
            .replace("DEPTH_TABLE", &depths)
            .replace("SLOT_UV_TABLE", &slots)
            .replace("FRAME_SIZE", &format!("{:?}", FRAME as f32))
            // Not used: the struct was only a layout aid.
            .replace("struct Quads { rects: array<vec4<f32>, QUAD_COUNT> }\n", "");
        let template = helio_mats::RadiantTemplateRegistry::new();
        let source = template
            .get(helio_mats::MATERIAL_CLASS_DEFAULT)
            .unwrap()
            .compose(&program, "", config, &[]);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texture feedback test"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let visibility = wgpu::ShaderStages::FRAGMENT;
        let storage = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut layout_entries = vec![storage(0), storage(1)];
        config.append_layout_entries(&mut layout_entries, 2, visibility);
        config.append_feedback_layout_entries(&mut layout_entries, 2, visibility);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &layout_entries,
        });
        let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&empty_layout), Some(&layout)],
            immediate_size: 0,
        });
        let strip = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        };
        let vertex = wgpu::VertexState {
            module: &module,
            entry_point: Some("quad_vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        };
        // The prepass writes the depth the feedback pass samples: its layout holds
        // no group that has the depth in it.
        let prepass_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&empty_layout)],
            immediate_size: 0,
        });
        let prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("prepass"),
            layout: Some(&prepass_layout),
            vertex: vertex.clone(),
            fragment: None,
            primitive: strip,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(helio_core::depth::NEARER),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let feedback_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("feedback"),
            layout: Some(&pipeline_layout),
            vertex,
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("feedback_fragment"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &feedback::fragment_constants_for(feedback_layout),
                    ..Default::default()
                },
                targets: &[],
            }),
            primitive: strip,
            depth_stencil: Some(feedback::depth_stencil_state()),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let layer = depth_spec.layer;
        let depth = depth_spec.shared.unwrap_or_else(|| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("frame depth"),
                size: wgpu::Extent3d {
                    width: depth_spec.extent,
                    height: depth_spec.extent,
                    depth_or_array_layers: depth_spec.layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        let (views, demand, params, texture_entries) = match inputs {
            Some(inputs) => (inputs.views, inputs.demand, inputs.params, inputs.entries),
            None => (
                gpu.slots(),
                helio_mats::create_demand_buffer(device, SLOTS),
                helio_mats::create_feedback_buffer(device),
                helio_mats::create_identity_entries(device, SLOTS),
            ),
        };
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
        let depth_view = feedback::eye_depth_view(&depth, layer);
        let graph_textures = helio_mats::create_empty_graph_textures(&device);
        let textures = helio_mats::MaterialTextureBindings {
            material_textures: &rows,
            texture_views: &view_refs,
            sampler: &sampler,
            entries: &texture_entries,
            graph_textures: &graph_textures,
            demand: &demand,
            feedback: &params,
            feedback_origin: [0, 0],
            version: 0,
        };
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
        config.append_bind_group_entries(
            &mut entries,
            2,
            &view_refs,
            &sampler,
            &texture_entries,
            &graph_textures,
        );
        config.append_feedback_bind_group_entries(&mut entries, 2, &textures, &depth_view);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        let empty_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &empty_layout,
            entries: &[],
        });
        Self {
            layout: feedback_layout,
            config: feedback_config,
            quads: quads.len(),
            gpu,
            prepass,
            feedback: feedback_pipeline,
            empty_group,
            group,
            depth,
            layer,
            demand,
            params,
        }
    }

    /// The demand words after the depth prepass and the feedback pass of frame
    /// `frame` (the table's demand buffer reset first).
    fn frame(&self, sample: u64) -> Vec<u32> {
        self.frame_at(feedback::origin(
            self.config.pattern,
            self.layout.divisor,
            sample,
        ))
    }

    /// [`Self::frame`] sampling the texel `origin` of each block.
    fn frame_at(&self, origin: [u32; 2]) -> Vec<u32> {
        let gpu = &self.gpu;
        let params = TextureFeedbackParams::new(origin, self.layout, self.config);
        gpu.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        gpu.queue
            .write_buffer(&self.demand, 0, &vec![0xFFu8; SLOTS * 4]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.encode(&mut encoder, params.origin);
        gpu.queue.submit([encoder.finish()]);
        gpu.read(&self.demand)
    }

    /// The depth prepass and the feedback pass over it, sampling the texel `origin` of
    /// each block, into `encoder`. The parameters buffer must hold that origin.
    fn encode(&self, encoder: &mut wgpu::CommandEncoder, origin: [u32; 2]) {
        let depth_view = feedback::eye_depth_view(&self.depth, self.layer);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("prepass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(helio_core::depth::CLEAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // The frame is the corner of a depth that may be larger (dynamic resolution).
            pass.set_viewport(0.0, 0.0, FRAME as f32, FRAME as f32, 0.0, 1.0);
            pass.set_pipeline(&self.prepass);
            pass.set_bind_group(0, &self.empty_group, &[]);
            pass.draw(0..4, 0..self.quads as u32);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("feedback"),
                color_attachments: &[],
                depth_stencil_attachment: Some(feedback::depth_attachment(&depth_view)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let [x, y, width, height] = feedback::viewport_for(self.layout, FRAME, FRAME, origin);
            pass.set_viewport(x, y, width, height, 0.0, 1.0);
            pass.set_pipeline(&self.feedback);
            pass.set_bind_group(0, &self.empty_group, &[]);
            pass.set_bind_group(1, &self.group, &[]);
            pass.draw(0..4, 0..self.quads as u32);
        }
    }
}

/// A word's level, counted from the slot's first level.
fn level(word: u32) -> i32 {
    assert_ne!(word, UNSEEN, "slot was never noted");
    word as i32 - BIAS as i32
}

/// Runs `check` for each binding mode the adapter can run, at `layout` and `config`;
/// returns how many ran.
fn each_mode_with(
    name: &str,
    quads: &[Quad],
    layout: feedback::FeedbackLayout,
    config: feedback::FeedbackConfig,
    check: impl Fn(&Scene),
) -> usize {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let mut ran = 0;
    for bindless in [true, false] {
        let Some(gpu) = gpu(bindless) else { continue };
        let scene = Scene::new(gpu, bindless, quads, layout, config, None);
        check(&scene);
        ran += 1;
    }
    eprintln!("texture feedback [{name}]: {ran} GPU run(s)");
    ran
}

/// The divisors the tests run every check at (16 leaves a surface of 18 pixels
/// one block to be sampled in, which a run of one texel does not always hit).
const DIVISORS: [u32; 3] = [2, 4, 8];

fn layout(divisor: u32) -> feedback::FeedbackLayout {
    feedback::FeedbackLayout::new(true, divisor)
}

fn config(pattern: feedback::SamplePattern) -> feedback::FeedbackConfig {
    feedback::FeedbackConfig {
        pattern,
        ..Default::default()
    }
}

const PATTERNS: [feedback::SamplePattern; 2] = [
    feedback::SamplePattern::Bayer,
    feedback::SamplePattern::Raster,
];

/// Runs `check` for every divisor and pattern in every binding mode the adapter
/// can run; returns how many runs there were.
fn each_layout(name: &str, quads: &[Quad], check: impl Fn(&Scene)) -> usize {
    let mut ran = 0;
    for divisor in DIVISORS {
        for pattern in PATTERNS {
            ran += each_mode_with(
                &format!("{name} 1/{divisor} {pattern:?}"),
                quads,
                layout(divisor),
                config(pattern),
                &check,
            );
        }
    }
    ran
}

/// The levels of `texture_demand.rs::quads_record_exactly_the_level_they_read`,
/// through the feedback pass: quads of 24, 18, 32 and 32 frame pixels over a
/// 256-texel texture read at the same levels although the pass's pixels are 2,
/// 4 or 8 times as large. The quads sit apart, so each is visible whole.
#[test]
fn the_feedback_pass_notes_the_exact_level_the_frame_reads() {
    let quads = [
        quad([0, 0, 24, 24], 0.5, 1),
        quad([32, 0, 50, 18], 0.5, 2),
        quad([0, 32, 32, 64], 0.5, 3),
        quad([32, 32, 64, 64], 0.5, 5),
    ];
    let ran = each_layout("exact levels", &quads, |scene| {
        // Every sample of a block: each whole quad covers many blocks, so any
        // run's words are the quads'.
        for sample in 0..u64::from(scene.layout.block_texels()) {
            let words = scene.frame(sample);
            // 256 texels over 24 pixels: 10.67 a pixel, level 3 (not 4).
            assert_eq!(level(words[1]), 3, "sample {sample}");
            // 256 over 18: 14.2, level 3.
            assert_eq!(level(words[2]), 3, "sample {sample}");
            // 256 over 32: exactly 8, level 3.
            assert_eq!(level(words[3]), 3, "sample {sample}");
            // Slot 5's view starts at its third level: 64 texels over 32 pixels
            // is level 1 of the view.
            assert_eq!(level(words[5]), 1, "sample {sample}");
            assert_eq!(words[0], UNSEEN);
            assert_eq!(words[4], UNSEEN);
            assert_eq!(words[6], UNSEEN);
            assert_eq!(words[7], UNSEEN);
        }
    });
    eprintln!("exact levels: {ran} run(s)");
}

/// A surface behind a nearer one notes nothing; the same surface where it is
/// not covered notes; a nearer surface that is sloped hides what is behind it
/// all the same, and is itself noted where it is (the guard's tolerance holds
/// on a slope).
fn hidden_and_visible_scene() -> [Quad; 5] {
    // A tilted quad: its depth rises (nearer) from its left edge to its right.
    let mut slope = quad([0, 40, 64, 64], 0.0, 4);
    slope.depth = [0.2, 0.9];
    [
        // The far background, whole frame.
        quad([0, 0, 64, 64], 0.1, 1),
        // In front of the top-left quarter of the background.
        quad([0, 0, 32, 32], 0.5, 2),
        // Behind that one, inside it: hidden.
        quad([4, 4, 28, 28], 0.3, 3),
        // The sloped quad over the bottom strip, in front of the background.
        slope,
        // Behind the sloped quad, in its strip: hidden everywhere (depth below
        // its slope everywhere, 0.15 < 0.2).
        quad([8, 44, 56, 60], 0.15, 6),
    ]
}

#[test]
fn what_is_hidden_notes_nothing_and_what_is_visible_notes() {
    let quads = hidden_and_visible_scene();
    let ran = each_layout("visibility", &quads, |scene| {
        for sample in 0..u64::from(scene.layout.block_texels()) {
            let words = scene.frame(sample);
            assert_ne!(
                words[1], UNSEEN,
                "the background shows between the others (sample {sample})"
            );
            assert_ne!(words[2], UNSEEN, "the near quad shows (sample {sample})");
            assert_eq!(words[3], UNSEEN, "behind the near quad (sample {sample})");
            assert_ne!(words[4], UNSEEN, "the sloped quad shows (sample {sample})");
            assert_eq!(words[6], UNSEEN, "behind the sloped quad (sample {sample})");
        }
    });
    eprintln!("visibility: {ran} run(s)");
}

/// The guard's tolerances are the config's: a surface a hair behind a flat one is
/// hidden with the shipped relative tolerance and noted with the largest the
/// setting allows; a surface a little behind a steep one is noted with the
/// shipped slope allowance (the visible surface changes by that much across a
/// pixel) and hidden with none.
#[test]
fn the_guards_tolerances_are_the_configs() {
    let flat = [
        quad([0, 0, 64, 64], 0.5, 1),
        quad([8, 8, 56, 56], 0.4999, 2),
    ];
    let steep = Quad {
        rect: [0.0, 0.0, 64.0, 64.0],
        depth: [0.2, 0.9],
        slot: 1,
        uv_scale: 1.0,
    };
    let behind = Quad {
        rect: [0.0, 0.0, 64.0, 64.0],
        depth: [0.196, 0.896],
        slot: 2,
        uv_scale: 1.0,
    };
    let sloped = [steep, behind];
    for divisor in DIVISORS {
        let mut ran = 0;
        let cases: [(&str, &[Quad], feedback::FeedbackConfig, bool); 5] = [
            ("shipped tolerance, flat", &flat, Default::default(), true),
            (
                "the largest tolerance, flat",
                &flat,
                feedback::FeedbackConfig {
                    depth_epsilon: 1.0e-3,
                    ..Default::default()
                },
                false,
            ),
            (
                "shipped slope allowance, steep",
                &sloped,
                Default::default(),
                false,
            ),
            (
                "no slope allowance, steep",
                &sloped,
                feedback::FeedbackConfig {
                    depth_slope_scale: 0.0,
                    ..Default::default()
                },
                true,
            ),
            (
                "the largest slope allowance, steep",
                &sloped,
                feedback::FeedbackConfig {
                    depth_slope_scale: 4.0,
                    ..Default::default()
                },
                false,
            ),
        ];
        for (name, quads, config, hidden) in cases {
            ran += each_mode_with(name, quads, layout(divisor), config, |scene| {
                let words = scene.frame(0);
                assert_ne!(words[1], UNSEEN, "{name}: the visible surface notes");
                assert_eq!(
                    words[2] == UNSEEN,
                    hidden,
                    "{name}: the surface behind is {}",
                    if hidden { "hidden" } else { "noted" }
                );
            });
        }
        eprintln!("tolerance 1/{divisor}: {ran} run(s)");
    }
}

/// Quads of the pass that straddle the edge of a nearer surface (some lanes
/// hidden, some visible) read the same exact level as whole ones: the material is
/// evaluated on every lane, so the derivatives a hidden lane would have spoiled
/// are the surface's own, and only the note is gated by the guard.
#[test]
fn quads_straddling_an_edge_record_the_surfaces_exact_level() {
    let quads = [
        // 256 texels over 64 pixels: level 2, half of it covered by...
        quad([0, 0, 64, 64], 0.1, 1),
        // ... a nearer surface whose edge cuts through the pass's pixels.
        quad([0, 0, 29, 64], 0.5, 2),
        // A sloped nearer one, its edge at an angle.
        Quad {
            rect: [40.0, 0.0, 64.0, 64.0],
            depth: [0.3, 0.9],
            slot: 3,
            uv_scale: 1.0,
        },
    ];
    let ran = each_layout("edge quads", &quads, |scene| {
        for sample in 0..u64::from(scene.layout.block_texels()) {
            let words = scene.frame(sample);
            // The background is seen in the strip between them: its footprint is
            // the whole quad's (4 texels a pixel, level 2), never a finer one.
            assert_eq!(level(words[1]), 2, "sample {sample}");
            // 256 over 29 pixels: 8.8 a pixel, level 3. The sloped one: 256 over 24.
            assert_eq!(level(words[2]), 3, "sample {sample}");
            assert_eq!(level(words[3]), 3, "sample {sample}");
        }
    });
    eprintln!("edge quads: {ran} run(s)");
}

/// A surface one pixel of the frame in size is sampled by the runs whose texel
/// is its place in its block: once in a cycle of `divisor^2 + 1` runs, twice for
/// the block's middle texel (the cycle's one repeat), never by the others.
#[test]
fn every_pixel_is_sampled_within_a_cycle_of_runs() {
    let quads = [
        quad([0, 0, 64, 64], 0.1, 1),
        // One pixel of the frame.
        quad([37, 22, 38, 23], 0.5, 2),
    ];
    let ran = each_layout("coverage", &quads, |scene| {
        let divisor = scene.layout.divisor;
        let cycle = u64::from(scene.layout.block_texels()) + 1;
        let mut clock = feedback::FeedbackClock::default();
        let runs: Vec<([u32; 2], bool)> = (0..2 * cycle)
            .map(|_| {
                let origin = clock.advance(scene.layout, scene.config);
                (origin, scene.frame_at(origin)[2] != UNSEEN)
            })
            .collect();
        let texel = [37 % divisor, 22 % divisor];
        for (origin, seen) in &runs {
            assert_eq!(
                *seen,
                *origin == texel,
                "origin {origin:?} for the pixel's texel {texel:?}"
            );
        }
        let in_first_cycle = runs[..cycle as usize]
            .iter()
            .filter(|(_, seen)| *seen)
            .count();
        let middle = feedback::origin(
            scene.config.pattern,
            divisor,
            u64::from(scene.layout.block_texels() / 2),
        );
        assert_eq!(
            in_first_cycle,
            if texel == middle { 2 } else { 1 },
            "{texel:?} in a cycle of {cycle}"
        );
        // And the cycle repeats.
        let first: Vec<bool> = runs[..cycle as usize]
            .iter()
            .map(|(_, seen)| *seen)
            .collect();
        let second: Vec<bool> = runs[cycle as usize..]
            .iter()
            .map(|(_, seen)| *seen)
            .collect();
        assert_eq!(first, second);
    });
    eprintln!("coverage: {ran} run(s)");
}

/// Under dynamic resolution the frame is the corner of a larger depth (the pass is
/// given the frame's size, the attachment is the depth's). The pass must measure
/// what it measures with a depth of the frame's own size: the same levels, the same
/// hidden surfaces, word for word, at every sample, whatever the depth's size
/// (a multiple of the frame's, and one that is not a multiple of the block).
#[test]
fn a_depth_larger_than_the_frame_is_read_inside_the_frames_size() {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let scenes: [(&str, Vec<Quad>); 2] = [
        (
            "exact levels",
            vec![
                quad([0, 0, 24, 24], 0.5, 1),
                quad([32, 0, 50, 18], 0.5, 2),
                quad([0, 32, 32, 64], 0.5, 3),
                // Against the frame's last column and row, where the guard reads a neighbour.
                quad([32, 32, 64, 64], 0.5, 5),
            ],
        ),
        ("visibility", hidden_and_visible_scene().to_vec()),
    ];
    let devices = [gpu(false), gpu(true)];
    let mut ran = 0;
    for divisor in DIVISORS {
        for pattern in PATTERNS {
            for bindless in [true, false] {
                for (name, quads) in &scenes {
                    let Some(device) = devices[usize::from(bindless)].as_ref() else {
                        continue;
                    };
                    let copy = || Gpu {
                        device: device.device.clone(),
                        queue: device.queue.clone(),
                    };
                    for extent in [FRAME * 2, FRAME + 5] {
                        let own = Scene::new(
                            copy(),
                            bindless,
                            quads,
                            layout(divisor),
                            config(pattern),
                            None,
                        );
                        let larger = Scene::build(
                            copy(),
                            bindless,
                            quads,
                            layout(divisor),
                            config(pattern),
                            None,
                            DepthSpec::own(extent),
                        );
                        assert_eq!(larger.depth.width(), extent);
                        for sample in 0..u64::from(layout(divisor).block_texels()) {
                            assert_eq!(
                                own.frame(sample),
                                larger.frame(sample),
                                "{name}, 1/{divisor} {pattern:?}, a depth of {extent} under a frame of {FRAME}, sample {sample}"
                            );
                        }
                        ran += 1;
                    }
                }
            }
        }
    }
    assert!(ran > 0 || !require_gpu());
    eprintln!("depth larger than the frame: {ran} GPU run(s)");
}

// ── A frame of several eyes (a depth array) ──────────────────────────────────

/// The quads of each eye. Eye 0 sees slot 1 small and near the corner, in front of
/// everything at depth 0.9, and slot 2 far and small; eye 1 sees slot 1 large and
/// far behind, slot 3 in front of it (a texture eye 0 never draws, at a place where
/// eye 0's depth is nearer than it: reading eye 0's layer for eye 1 hides it).
fn eye_quads() -> [Vec<Quad>; 2] {
    [
        vec![
            quad([0, 0, 32, 32], 0.9, 1),
            Quad {
                uv_scale: 1.5,
                ..quad([40, 40, 48, 48], 0.5, 2)
            },
        ],
        vec![
            Quad {
                uv_scale: 1.5,
                ..quad([0, 0, 64, 64], 0.3, 1)
            },
            Quad {
                uv_scale: 1.5,
                ..quad([8, 8, 24, 24], 0.5, 3)
            },
        ],
    ]
}

/// Slots 1 and 3 and 2 as the union of both eyes names them: slot 1 at the finer
/// of the eyes' levels (256 texels over 32 pixels is level 3, 384 over 64 level 2),
/// slot 2 (eye 0 only, 384 texels over 8 pixels: level 5) and slot 3 (eye 1 only,
/// 384 over 16: level 4). The UVs of these three quads span 1.5 textures so that no level sits on a
/// power of two, where a helper lane's rounding could tip it.
const UNION: [(usize, i32); 3] = [(1, 2), (2, 5), (3, 4)];

/// Both eyes' scenes over one depth array, one demand buffer and one parameter
/// buffer: what a multiview frame's two layers are.
fn eye_scenes(
    bindless: bool,
    divisor: u32,
    pattern: feedback::SamplePattern,
) -> Option<[Scene; 2]> {
    let first = gpu(bindless)?;
    let depth = first.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("multiview frame depth"),
        size: wgpu::Extent3d {
            width: FRAME,
            height: FRAME,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let views = first.slots();
    let demand = helio_mats::create_demand_buffer(&first.device, SLOTS);
    let params = helio_mats::create_feedback_buffer(&first.device);
    let entries = helio_mats::create_identity_entries(&first.device, SLOTS);
    let quads = eye_quads();
    let make = |eye: usize| {
        Scene::build(
            Gpu {
                device: first.device.clone(),
                queue: first.queue.clone(),
            },
            bindless,
            &quads[eye],
            layout(divisor),
            config(pattern),
            Some(Inputs {
                views: views.clone(),
                demand: demand.clone(),
                params: params.clone(),
                entries: entries.clone(),
            }),
            DepthSpec::eyes(&depth, eye as u32),
        )
    };
    Some([make(0), make(1)])
}

/// Runs the eyes' passes in one submission against one reset demand buffer; `eyes`
/// names which draw, in order.
fn run_eyes(scenes: &[Scene; 2], eyes: &[usize], origin: [u32; 2]) -> Vec<u32> {
    let first = &scenes[0];
    let params = TextureFeedbackParams::new(origin, first.layout, first.config);
    first
        .gpu
        .queue
        .write_buffer(&first.params, 0, bytemuck::bytes_of(&params));
    first
        .gpu
        .queue
        .write_buffer(&first.demand, 0, &vec![0xFFu8; SLOTS * 4]);
    let mut encoder = first.gpu.device.create_command_encoder(&Default::default());
    for eye in eyes {
        scenes[*eye].encode(&mut encoder, origin);
    }
    first.gpu.queue.submit([encoder.finish()]);
    first.gpu.read(&first.demand)
}

/// Two layers, near and far textures in each, one demand buffer the eyes both
/// feed: a texture seen in one eye only is still demanded, a texture both see is
/// at the finer level of the two (the buffer is a union), and each eye is judged
/// against its own layer's depth (eye 1's slot 3 sits under eye 0's nearer
/// surface in layer 0, and would be hidden if layer 0 were read for it).
#[test]
fn both_eyes_feed_one_union_and_a_texture_one_eye_sees_is_demanded() {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let mut ran = 0;
    for divisor in DIVISORS {
        for pattern in PATTERNS {
            for bindless in [true, false] {
                let Some(scenes) = eye_scenes(bindless, divisor, pattern) else {
                    continue;
                };
                for sample in 0..u64::from(scenes[0].layout.block_texels()) {
                    let origin = feedback::origin(pattern, divisor, sample);
                    let context =
                        format!("1/{divisor} {pattern:?} bindless={bindless} sample {sample}");
                    // Both eyes in one measurement: the union.
                    let both = run_eyes(&scenes, &[0, 1], origin);
                    for (slot, expected) in UNION {
                        assert_eq!(level(both[slot]), expected, "slot {slot}, {context}");
                    }
                    assert_eq!(both[4], UNSEEN, "{context}");
                    // Eye 0 alone never names slot 3; eye 1 alone never names slot 2.
                    let left = run_eyes(&scenes, &[0], origin);
                    assert_eq!(left[3], UNSEEN, "slot 3 is eye 1's only, {context}");
                    assert_eq!(level(left[1]), 3, "eye 0 sees slot 1 at level 3, {context}");
                    assert_eq!(level(left[2]), 5, "{context}");
                    let right = run_eyes(&scenes, &[1], origin);
                    assert_eq!(right[2], UNSEEN, "slot 2 is eye 0's only, {context}");
                    assert_eq!(
                        level(right[1]),
                        2,
                        "eye 1 sees slot 1 at level 2, {context}"
                    );
                    assert_eq!(level(right[3]), 4, "{context}");
                    ran += 1;
                }
            }
        }
    }
    assert!(ran > 0 || !require_gpu());
    eprintln!("multiview union: {ran} GPU run(s)");
}

/// The clock's eyes drive the passes: one eye a run, the run's texel, the demand a
/// host would read and reset after each run. Over the bound the clock promises, the
/// measurements name every texture of both eyes at the levels the union has, and a
/// texture only the second eye shows is named within `2 * eyes - 1` runs.
#[test]
fn the_clocks_eyes_measure_every_eye_within_the_bound() {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let mut ran = 0;
    for divisor in DIVISORS {
        for pattern in PATTERNS {
            for bindless in [true, false] {
                let Some(scenes) = eye_scenes(bindless, divisor, pattern) else {
                    continue;
                };
                let mut clock = feedback::FeedbackClock::default();
                let mut measured = [i32::MAX; SLOTS];
                let mut first_seen = [None; SLOTS];
                let bound = 2 * 2 - 1;
                for run in 0..(scenes[0].layout.block_texels() as usize + 1) * 2 {
                    let (origin, eye) = clock.advance_eyes(scenes[0].layout, scenes[0].config, 2);
                    assert!(feedback::is_active(origin));
                    let words = run_eyes(&scenes, &[eye as usize], origin);
                    for (slot, word) in words.iter().enumerate() {
                        if *word != UNSEEN {
                            measured[slot] = measured[slot].min(level(*word));
                            first_seen[slot].get_or_insert(run);
                        }
                    }
                    ran += 1;
                }
                for (slot, expected) in UNION {
                    assert_eq!(
                        measured[slot], expected,
                        "slot {slot} 1/{divisor} {pattern:?} bindless={bindless}"
                    );
                    assert!(
                        first_seen[slot].unwrap() < bound,
                        "slot {slot} was first noted by run {:?}, past the bound of {bound}",
                        first_seen[slot]
                    );
                }
            }
        }
    }
    assert!(ran > 0 || !require_gpu());
    eprintln!("clock eyes: {ran} GPU run(s)");
}

// ── The whole path, over a real frame ────────────────────────────────────────

mod frame_path {
    //! A far texture is demanded coarser than a near one through everything a
    //! frame does: the materials' table (its port, its feedback clock, its
    //! parameters), the feedback pass over a depth prepass, the engine's
    //! readback ring and decode (`TextureDemandFeedback`), SceneDB's slot
    //! states, and `helio_component::texture_demand::submit`, which trims the
    //! far texture in its own slot after the delay and leaves the near one at
    //! full detail. The pass here is the test's own shader over the real
    //! material program (`sample_texture`), not a kind's drawer: the drawers'
    //! passes are run by `plugins/installed/tests/texture_feedback_end_to_end.rs`.

    use std::sync::{Arc, RwLock};
    use std::time::{Duration, Instant};

    use engine_backend::scene::texture_demand_feedback::{
        DemandEncoding, TextureDemandFeedback, live_ids,
    };
    use helio_component::cooked_texture::TextureUse;
    use helio_component::texture_assets::{
        TEXTURE_ASSET_KIND, decode_image_file, reconcile_detail, resident_slot_staged,
    };
    use pulsar_scenedb::AssetId;
    use pulsar_scenedb::gpu::{
        EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore, TextureStore,
        UploadBudget,
    };

    use super::*;

    /// Completes every staged upload and runs the completions with no lock held, as
    /// `World::advance_texture_uploads` does.
    fn finish_uploads(queue: &Arc<wgpu::Queue>, textures: &Arc<RwLock<TextureStore>>) {
        loop {
            let (staged, finished) = {
                let store = textures.read().unwrap();
                (store.staged_backlog().0 > 0, store.has_completed_uploads())
            };
            if !staged && !finished {
                break;
            }
            let completed = {
                let mut store = textures.write().unwrap();
                store.advance_uploads(
                    queue,
                    UploadBudget {
                        bytes: usize::MAX,
                        time: None,
                    },
                    None,
                );
                store.take_completed()
            };
            for upload in completed {
                upload.run();
            }
        }
    }

    fn width_at(textures: &Arc<RwLock<TextureStore>>, slot: u32) -> u32 {
        textures.read().unwrap().texture(slot).unwrap().width()
    }

    #[test]
    fn a_far_texture_is_demanded_coarser_than_a_near_one_and_trims_in_its_own_slot() {
        let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
        // A device that binds arrays: the whole-level path this test follows. On one that cannot,
        // every texture that can be tiled is, and a tiled texture has no slot of its own to trim
        // (`tests/texture_tiled.rs`).
        let Some(gpu) = gpu(true) else { return };
        let (device, queue) = (Arc::new(gpu.device.clone()), Arc::new(gpu.queue.clone()));
        let features = device.features();

        // A scene's mirror on the device, with a texture store the table reads.
        let ctx = EngineGpuContext::new(Arc::clone(&device), Arc::clone(&queue));
        let store = Arc::new(SceneGpuStore::new(
            &ctx,
            SceneGpuConfig {
                classes: vec![],
                tombstone_headroom: 0,
                max_cells_metadata: 0,
            },
        ));
        let textures = Arc::new(RwLock::new(TextureStore::with_reserved_slots(
            16,
            helio_core::TEXTURE_TABLE_RESERVED_SLOTS,
        )));
        let mirror = GpuMirrorHandle::new(store, Arc::clone(&queue))
            .with_texture_store(Arc::clone(&textures))
            .expect("a texture store on the mirror's device");

        // Three 512 x 512 images bound the way the engine binds them: the near
        // one, the far one, and one no view ever names.
        let dir = tempfile::tempdir().unwrap();
        let slots: Vec<u32> = ["near", "far", "unseen"]
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let path = dir.path().join(format!("{name}.png"));
                image::RgbImage::from_fn(512, 512, |x, y| {
                    image::Rgb([(x * 3 + index as u32) as u8, (y * 5) as u8, 30])
                })
                .save(&path)
                .unwrap();
                let image = decode_image_file(&path).unwrap();
                resident_slot_staged(
                    AssetId::of(TEXTURE_ASSET_KIND, name),
                    1,
                    &image,
                    TextureUse::Color,
                    &mirror,
                )
                .unwrap()
            })
            .collect();
        finish_uploads(&queue, &textures);
        let (near, far, unseen) = (slots[0], slots[1], slots[2]);
        assert!(
            slots.iter().all(|slot| (*slot as usize) < SLOTS),
            "the test's table holds {SLOTS} slots: {slots:?}"
        );
        assert_eq!(width_at(&textures, far), 512);

        // The materials' table over those textures, with its port: the frame's
        // parameters and the demand buffer are the table's own.
        let port = helio_mats::TextureDemandPort::default();
        let mut table = helio_mats::MaterialTextureTable::new(&device, &queue, None, Some(&port));
        // The table follows the store through its journal, as the feature does each frame.
        let refresh = |table: &mut helio_mats::MaterialTextureTable| {
            let guard = textures.read().unwrap();
            table.sync(&device, &queue, &guard).unwrap();
        };
        refresh(&mut table);
        // The scene's programs are lowered for an expanded device (below), which compiles the tiled read in: their
        // feedback buffer carries its request bitmap, which the table of this (binding array) device does not make.
        assert!(
            port.buffer().is_some(),
            "the table published its demand buffer"
        );
        let demand = helio_mats::create_demand_buffer_with_tiles(
            &device,
            table.entry_ids(),
            pulsar_scenedb::gpu::tile_pool::TILE_REQUEST_WORDS,
        );

        // Near: 64 texels over 64 pixels, level 0. Far: all 512 texels over 7 pixels,
        // level 6. The quads sit apart so each is visible whole.
        let quads = [
            Quad {
                uv_scale: 0.125,
                ..quad([0, 0, 40, 40], 0.5, near)
            },
            quad([48, 48, 55, 55], 0.5, far),
        ];
        let layout = feedback::FeedbackLayout::default();
        let build_scene = |table: &helio_mats::MaterialTextureTable| {
            let bindings = table.bindings();
            Scene::new(
                Gpu {
                    device: gpu.device.clone(),
                    queue: gpu.queue.clone(),
                },
                false,
                &quads,
                layout,
                feedback::FeedbackConfig::default(),
                Some(Inputs {
                    views: bindings.texture_views[..SLOTS]
                        .iter()
                        .map(|view| (*view).clone())
                        .collect(),
                    demand: demand.clone(),
                    params: bindings.feedback.clone(),
                    entries: bindings.entries.clone(),
                }),
            )
        };
        let mut scene = build_scene(&table);
        let mut bound: Vec<Option<wgpu::Texture>> = (0..SLOTS)
            .map(|slot| textures.read().unwrap().texture(slot as u32).cloned())
            .collect();

        let encoding = DemandEncoding {
            unseen: UNSEEN,
            vacant: helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
            bias: BIAS as i32,
        };
        let mut feedback = TextureDemandFeedback::new("frame path test", encoding);
        let mut first_report: Option<Vec<(u32, u8)>> = None;
        let deadline = Instant::now() + Duration::from_secs(40);
        let mut frames = 0u64;
        while width_at(&textures, far) == 512 {
            assert!(
                Instant::now() < deadline,
                "the far texture never trimmed after {frames} frames"
            );
            frames += 1;
            // What the last finished copy measured goes to the residency, as the
            // materials' derivation does before the frame draws.
            let measured: Option<Vec<(u32, u8)>> = feedback.poll().map(|entries| {
                entries
                    .iter()
                    .map(|entry| (entry.id, entry.needed_mip))
                    .collect()
            });
            if let Some(entries) = &measured {
                if first_report.is_none() && !entries.is_empty() {
                    first_report = Some(entries.clone());
                }
                let entries: Vec<_> = entries
                    .iter()
                    .map(|(id, mip)| helio_component::texture_demand::DemandEntry {
                        id: *id,
                        needed_mip: *mip,
                    })
                    .collect();
                helio_component::texture_demand::submit(&mirror, &entries);
            }
            // A render: the table counts it and points the pass at a texel.
            table.begin_feedback(&queue);
            refresh(&mut table);
            // A trimmed texture is another view in the same slot: the test's pass
            // binds the table's views, so it is made again over them.
            let now: Vec<Option<wgpu::Texture>> = (0..SLOTS)
                .map(|slot| textures.read().unwrap().texture(slot as u32).cloned())
                .collect();
            if now != bound {
                scene = build_scene(&table);
                bound = now;
            }
            let origin = table.bindings().feedback_origin;
            assert!(
                feedback::is_active(origin),
                "every render runs at the default period"
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            feedback.record(&device, &mut encoder, &demand, live_ids(&mirror));
            scene.encode(&mut encoder, origin);
            queue.submit([encoder.finish()]);
            feedback.after_submit();
            device.poll(wgpu::PollType::Poll).unwrap();
            finish_uploads(&queue, &textures);
            reconcile_detail(&mirror);
            std::thread::sleep(Duration::from_millis(5));
        }

        // The first measurement named the near texture at its finest level and the
        // far one many levels coarser, and never the texture nothing draws.
        let report = first_report.expect("a measurement arrived before the trim");
        let mip = |handle: u32| {
            let id = pulsar_scenedb::gpu::texture_entry::handle_id(handle);
            report.iter().find(|(s, _)| *s == id).map(|(_, mip)| *mip)
        };
        assert_eq!(mip(near), Some(0), "{report:?}");
        assert_eq!(mip(far), Some(6), "{report:?}");
        assert_eq!(mip(unseen), None, "{report:?}");
        // The far texture was trimmed in its own slot to the coarse tier (128
        // texels, level 2: the floor), the near one is still at full detail, and
        // so is the texture no view named.
        assert_eq!(
            width_at(&textures, far),
            128,
            "the coarse tier, in the same slot"
        );
        assert_eq!(width_at(&textures, near), 512);
        assert_eq!(
            width_at(&textures, unseen),
            512,
            "a texture nothing named is left alone"
        );
        eprintln!("frame path: far trimmed after {frames} frames; the first report {report:?}");
    }
}
