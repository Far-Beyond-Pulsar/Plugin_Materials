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
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok();
    let usable = adapter
        .as_ref()
        .filter(|adapter| !bindless || adapter.features().contains(helio_mats::BINDLESS_MATERIAL_FEATURES));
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
//!use texture_feedback
//!use frame_surface

@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
@group(1) @binding(2) var scene_sampler: sampler;
@group(1) @binding(3) var scene_textures: binding_array<texture_2d<f32>, 256>;
@group(1) @binding(4) var<storage, read_write> texture_demand: array<atomic<u32>>;
@group(1) @binding(5) var texture_feedback_depth: texture_depth_2d;
@group(1) @binding(6) var<storage, read> texture_feedback: TextureFeedbackParams;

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
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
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

/// A scene drawn and measured: a depth prepass of `quads`, then the feedback
/// pass over them, once per entry of `frames` (the pass's frame number, so its
/// sampled texel). Each frame returns the demand words it recorded.
struct Scene {
    gpu: Gpu,
    prepass: wgpu::RenderPipeline,
    feedback: wgpu::RenderPipeline,
    empty_group: wgpu::BindGroup,
    group: wgpu::BindGroup,
    depth: wgpu::Texture,
    demand: wgpu::Buffer,
    params: wgpu::Buffer,
    quads: usize,
}

impl Scene {
    fn new(gpu: Gpu, bindless: bool, quads: &[Quad]) -> Self {
        let device = &gpu.device;
        let config = binding(bindless);
        let table = quads
            .iter()
            .map(|quad| format!("vec4<f32>({:?}, {:?}, {:?}, {:?})", quad.rect[0], quad.rect[1], quad.rect[2], quad.rect[3]))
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
            .compose(&program, "", SLOTS, &[]);
        let source = if bindless {
            source
        } else {
            helio_mats::apply_webgpu_material_bindings(&source, SLOTS)
        };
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
                    constants: &feedback::fragment_constants(),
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

        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frame depth"),
            size: wgpu::Extent3d {
                width: FRAME,
                height: FRAME,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let views = gpu.slots();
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
        let demand = helio_mats::create_demand_buffer(device, SLOTS);
        let params = helio_mats::create_feedback_buffer(device);
        let depth_view = depth.create_view(&Default::default());
        let textures = helio_mats::MaterialTextureBindings {
            material_textures: &rows,
            texture_views: &view_refs,
            sampler: &sampler,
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
        config.append_bind_group_entries(&mut entries, 2, &view_refs, &sampler);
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
            quads: quads.len(),
            gpu,
            prepass,
            feedback: feedback_pipeline,
            empty_group,
            group,
            depth,
            demand,
            params,
        }
    }

    /// The demand words after the depth prepass and the feedback pass of frame
    /// `frame` (the table's demand buffer reset first).
    fn frame(&self, frame: u64) -> Vec<u32> {
        let gpu = &self.gpu;
        let params = TextureFeedbackParams::for_sample(frame);
        gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        gpu.queue
            .write_buffer(&self.demand, 0, &vec![0xFFu8; SLOTS * 4]);
        let depth_view = self.depth.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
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
            let [x, y, width, height] = feedback::viewport(FRAME, FRAME, params.origin);
            pass.set_viewport(x, y, width, height, 0.0, 1.0);
            pass.set_pipeline(&self.feedback);
            pass.set_bind_group(0, &self.empty_group, &[]);
            pass.set_bind_group(1, &self.group, &[]);
            pass.draw(0..4, 0..self.quads as u32);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.read(&self.demand)
    }
}

/// A word's level, counted from the slot's first level.
fn level(word: u32) -> i32 {
    assert_ne!(word, UNSEEN, "slot was never noted");
    word as i32 - BIAS as i32
}

/// Runs `check` for each binding mode the adapter can run; returns how many ran.
fn each_mode(name: &str, quads: &[Quad], check: impl Fn(&Scene)) -> usize {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let mut ran = 0;
    for bindless in [true, false] {
        let Some(gpu) = gpu(bindless) else { continue };
        let scene = Scene::new(gpu, bindless, quads);
        check(&scene);
        ran += 1;
    }
    eprintln!("texture feedback [{name}]: {ran} GPU run(s)");
    ran
}

/// The levels of `texture_demand.rs::quads_record_exactly_the_level_they_read`,
/// through the feedback pass: quads of 64, 24, 18, 32 and 32 frame pixels over
/// a 256-texel texture read at the same levels although the pass's pixels are
/// four times as large. The quads sit apart, so each is visible whole.
#[test]
fn the_feedback_pass_notes_the_exact_level_the_frame_reads() {
    let quads = [
        // 256 texels over 64 pixels: log2(4) = 2... drawn as 32 pixels below
        // for the full-resolution test's level 0 case (256 over 256 is not
        // possible in a 64-pixel frame), see the 32-pixel quads.
        quad([0, 0, 24, 24], 0.5, 1),
        quad([32, 0, 50, 18], 0.5, 2),
        quad([0, 32, 32, 64], 0.5, 3),
        quad([32, 32, 64, 64], 0.5, 5),
    ];
    let ran = each_mode("exact levels", &quads, |scene| {
        // The cycle of frames: every frame sees each whole quad (a quad covers
        // many blocks), so any frame's words are the quads'.
        for frame in 0..16 {
            let words = scene.frame(frame);
            // 256 texels over 24 pixels: 10.67 a pixel, level 3 (not 4).
            assert_eq!(level(words[1]), 3, "frame {frame}");
            // 256 over 18: 14.2, level 3.
            assert_eq!(level(words[2]), 3, "frame {frame}");
            // 256 over 32: exactly 8, level 3.
            assert_eq!(level(words[3]), 3, "frame {frame}");
            // Slot 5's view starts at its third level: 64 texels over 32 pixels
            // is level 1 of the view.
            assert_eq!(level(words[5]), 1, "frame {frame}");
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
#[test]
fn what_is_hidden_notes_nothing_and_what_is_visible_notes() {
    // A tilted quad: its depth rises (nearer) from its left edge to its right.
    let mut slope = quad([0, 40, 64, 64], 0.0, 4);
    slope.depth = [0.2, 0.9];
    let quads = [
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
    ];
    let ran = each_mode("visibility", &quads, |scene| {
        for frame in 0..16 {
            let words = scene.frame(frame);
            assert_ne!(words[1], UNSEEN, "the background shows between the others (frame {frame})");
            assert_ne!(words[2], UNSEEN, "the near quad shows (frame {frame})");
            assert_eq!(words[3], UNSEEN, "behind the near quad (frame {frame})");
            assert_ne!(words[4], UNSEEN, "the sloped quad shows (frame {frame})");
            assert_eq!(words[6], UNSEEN, "behind the sloped quad (frame {frame})");
        }
    });
    eprintln!("visibility: {ran} run(s)");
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
        Quad { rect: [40.0, 0.0, 64.0, 64.0], depth: [0.3, 0.9], slot: 3, uv_scale: 1.0 },
    ];
    let ran = each_mode("edge quads", &quads, |scene| {
        for frame in 0..16 {
            let words = scene.frame(frame);
            // The background is seen in the strip between them: its footprint is
            // the whole quad's (4 texels a pixel, level 2), never a finer one.
            assert_eq!(level(words[1]), 2, "frame {frame}");
            // 256 over 29 pixels: 8.8 a pixel, level 3. The sloped one: 256 over 24.
            assert_eq!(level(words[2]), 3, "frame {frame}");
            assert_eq!(level(words[3]), 3, "frame {frame}");
        }
    });
    eprintln!("edge quads: {ran} run(s)");
}

/// A surface one pixel of the frame in size is sampled by exactly one frame of
/// the cycle of sixteen: not missed for good, and not noted by every frame.
#[test]
fn every_pixel_is_sampled_within_a_cycle_of_frames() {
    let quads = [
        quad([0, 0, 64, 64], 0.1, 1),
        // One pixel of the frame.
        quad([37, 22, 38, 23], 0.5, 2),
    ];
    let ran = each_mode("coverage", &quads, |scene| {
        let seen: Vec<bool> = (0..16).map(|frame| scene.frame(frame)[2] != UNSEEN).collect();
        assert_eq!(
            seen.iter().filter(|seen| **seen).count(),
            1,
            "one frame of sixteen samples a given pixel: {seen:?}"
        );
        // And the cycle repeats.
        let again: Vec<bool> = (16..32).map(|frame| scene.frame(frame)[2] != UNSEEN).collect();
        assert_eq!(seen, again);
        // The sampled frame is the one whose origin is the pixel's place in its block.
        let frame = seen.iter().position(|seen| *seen).unwrap() as u64;
        assert_eq!(feedback::origin(frame), [37 % 4, 22 % 4]);
    });
    eprintln!("coverage: {ran} run(s)");
}
