//! The texture demand the shaders record (`texture_demand.wgsl`): quads of
//! known size read from table slots of known size, and the exact level each
//! slot's word says was read; a compute stage; the bounds of the buffer.
//!
//! Run: cargo test --release -p materials_plugin --test texture_demand -- --nocapture
//! The tests hold the device-creation lock and print how many GPU runs they
//! made. With no adapter they skip, unless `PULSAR_REQUIRE_GPU=1`, which makes
//! a missing adapter (or one without binding arrays, for the bindless run) a
//! failure.

use std::sync::Mutex;

// The plugin as a game links it: its root, with every registration.
use materials_plugin as _;

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const TARGET: u32 = 256;
const TEXTURE: u32 = 256;
const LEVELS: u32 = 9;
/// Slot 0 is the white fallback; 1.. hold the textures below.
const SLOTS: usize = 8;
const UNSEEN: u32 = helio_mats::TEXTURE_DEMAND_UNSEEN;
const BIAS: u32 = helio_mats::TEXTURE_DEMAND_BIAS as u32;

fn require_gpu() -> bool {
    std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1")
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// A device with the binding arrays when `bindless`; `None` where there is none
/// (a failure under `PULSAR_REQUIRE_GPU=1`).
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
        eprintln!("texture demand: no adapter for bindless={bindless}; skipped");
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

    /// The table's bind group (fragment and compute visible) and its layout, with
    /// a fresh demand buffer, which is also returned.
    fn table(
        &self,
        bindless: bool,
        views: &[wgpu::TextureView],
        first: u32,
    ) -> (wgpu::BindGroupLayout, wgpu::BindGroup, wgpu::Buffer) {
        let device = &self.device;
        let binding = binding(bindless);
        let visibility = wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let mut layout_entries = Vec::new();
        // From binding 2 the table follows the two rows buffers a material
        // program reads (`materials`, `material_textures`).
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
        if first == 2 {
            layout_entries.extend([storage(0), storage(1)]);
        }
        binding.append_layout_entries(&mut layout_entries, first, visibility);
        binding.append_demand_layout_entry(&mut layout_entries, first, visibility);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &layout_entries,
        });
        let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let demand = helio_mats::create_demand_buffer(device, SLOTS);
        let rows = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rows"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut entries = Vec::new();
        if first == 2 {
            for binding in [0, 1] {
                entries.push(wgpu::BindGroupEntry {
                    binding,
                    resource: rows.as_entire_binding(),
                });
            }
        }
        let identity_entries = helio_mats::create_identity_entries(device, view_refs.len().max(1));
        let graph_textures = helio_mats::create_empty_graph_textures(device);
        binding.append_bind_group_entries(
            &mut entries,
            first,
            &view_refs,
            &sampler,
            &identity_entries,
            &graph_textures,
        );
        binding.append_demand_bind_group_entry(&mut entries, first, &demand);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        (layout, group, demand)
    }

    fn read(&self, demand: &wgpu::Buffer) -> Vec<u32> {
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("demand readback"),
            size: demand.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(demand, 0, &readback, 0, demand.size());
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

    /// Draws one quad of `side` pixels a (slot, side) pair through
    /// `sample_texture` and returns the demand words. A slot of `u32::MAX` is
    /// `MATERIAL_NO_TEXTURE`.
    fn draw(&self, bindless: bool, quads: &[(u32, u32)]) -> Vec<u32> {
        let device = &self.device;
        let table = quads
            .iter()
            .map(|(slot, side)| format!("vec2<u32>({slot}u, {side}u)"))
            .collect::<Vec<_>>()
            .join(", ");
        let program = format!(
            r#"
enable wgpu_binding_array;
//!use material_row
//!use specular_aa
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use frame_surface

@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
//!declare texture_demand(1, 2)

const QUADS = array<vec2<u32>, {n}>({table});

struct Quad {{
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) slot: u32,
}}

@vertex fn quad_vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Quad {{
    let corner = vec2<f32>(f32(index & 1u), f32((index >> 1u) & 1u));
    // `side` pixels of the target, from its lower-left corner (a whole pixel
    // count, so the UV changes by exactly 1 / side a pixel).
    var quads = QUADS;
    let side = f32(quads[instance].y) * 2.0 / {target}.0;
    var out: Quad;
    out.position = vec4<f32>(vec2<f32>(-1.0) + corner * side, 0.0, 1.0);
    out.uv = vec2<f32>(corner.x, 1.0 - corner.y);
    out.slot = quads[instance].x;
    return out;
}}

@fragment fn quad_fragment(input: Quad) -> @location(0) vec4<f32> {{
    return sample_texture(material_slot(input.slot), input.uv, vec4<f32>(1.0));
}}
"#,
            n = quads.len(),
            target = TARGET,
        );
        let program = self.compose(&program, bindless);
        let views = self.slots();
        let (layout, group, demand) = self.table(bindless, &views, 2);
        let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let empty_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &empty,
            entries: &[],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&empty), Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texture demand probe"),
            source: wgpu::ShaderSource::Wgsl(program.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("texture demand probe"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("quad_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("quad_fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let target = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("target"),
                size: wgpu::Extent3d {
                    width: TARGET,
                    height: TARGET,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &empty_group, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.draw(0..4, 0..quads.len() as u32);
        }
        self.queue.submit([encoder.finish()]);
        self.read(&demand)
    }

    /// `program` composed with the materials' snippets and the table declared for the device (where it has
    /// no binding arrays, lowered to the expanded table).
    fn compose(&self, program: &str, bindless: bool) -> String {
        let template = helio_mats::RadiantTemplateRegistry::new();
        template
            .get(helio_mats::MATERIAL_CLASS_DEFAULT)
            .unwrap()
            .compose(program, "", binding(bindless), &[])
    }

    /// Runs a compute `program` (entry `main`, one invocation) over the table
    /// and returns the words.
    fn dispatch(&self, bindless: bool, body: &str) -> Vec<u32> {
        let device = &self.device;
        let program = format!(
            r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table

//!declare scene_texture_table(0, 0)
//!declare texture_demand(0, 0)

@compute @workgroup_size(1) fn main() {{
{body}
}}
"#
        );
        // Resolved with the demand snippet alone (a compute stage has no
        // materials), then declared and lowered like every reader's table.
        let source = binding(bindless).lower_scene_texture_table(&helio_core_resolve(&program));
        let views = self.slots();
        let (layout, group, demand) = self.table(bindless, &views, 0);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("texture demand compute"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        self.read(&demand)
    }
}

/// The program with the demand snippet resolved in.
fn helio_core_resolve(program: &str) -> String {
    // `compose` resolves every materials snippet a program names; a program that
    // names only the demand snippet gets exactly that.
    let snippets = [helio_mats::TEXTURE_DEMAND_SNIPPET];
    let mut out = String::new();
    let mut directives = String::new();
    for line in program.lines() {
        if line.trim_start().starts_with("enable ") {
            directives.push_str(line);
            directives.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    let mut text = directives;
    for snippet in snippets {
        if program.contains(snippet.marker) {
            text.push_str(snippet.source);
            text.push('\n');
        }
    }
    text.push_str(&out);
    text
}

/// A word's level, counted from the slot's first level.
fn level(word: u32) -> i32 {
    assert_ne!(word, UNSEEN, "slot was never read");
    word as i32 - BIAS as i32
}

/// Runs `check` for each binding mode the adapter can run; returns how many ran.
fn each_mode(name: &str, check: impl Fn(&Gpu, bool)) -> usize {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let mut ran = 0;
    for bindless in [true, false] {
        let Some(gpu) = gpu(bindless) else { continue };
        check(&gpu, bindless);
        ran += 1;
    }
    eprintln!("texture demand [{name}]: {ran} GPU run(s)");
    ran
}

/// Footprints chosen off the integer boundaries, and on them: the level is the
/// floor of log2(texels a pixel), counted from the bound view.
#[test]
fn quads_record_exactly_the_level_they_read() {
    let ran = each_mode("exact levels", |gpu, bindless| {
        let words = gpu.draw(
            bindless,
            &[
                // 256 texels over 256 pixels: log2(1) = 0, on the boundary.
                (1, 256),
                // 256 over 24: 10.67 texels a pixel, log2 = 3.415: floor 3,
                // where ceil and round-up would say 4.
                (2, 24),
                // 256 over 18: 14.2, log2 = 3.83: floor 3, where round says 4.
                (3, 18),
                // 256 over 32: 8, log2 = 3 exactly.
                (4, 32),
                // Slot 5's view starts at its third level: 64 texels over 32
                // pixels is level 1 *of the view* (level 3 of the chain).
                (5, 32),
                // MATERIAL_NO_TEXTURE reads the fallback and notes nothing.
                (u32::MAX, 16),
            ],
        );
        eprintln!("  bindless={bindless}: {words:?}");
        assert_eq!(level(words[1]), 0, "boundary, level 0");
        assert_eq!(level(words[2]), 3, "3.415 is level 3");
        assert_eq!(level(words[3]), 3, "3.83 is level 3");
        assert_eq!(level(words[4]), 3, "exactly 3");
        assert_eq!(level(words[5]), 1, "relative to the bound view");
        // Nothing read slots 6 and 7, and the no-texture quad touched none.
        assert_eq!(words[6], UNSEEN);
        assert_eq!(words[7], UNSEEN);
        assert_eq!(words[0], UNSEEN, "the fallback slot was not read");
    });
    eprintln!("exact levels: {ran} run(s)");
}

#[test]
fn the_fallback_id_records_nothing_and_names_no_texture_to_the_host() {
    each_mode("fallback slot", |gpu, bindless| {
        // Handle 0 is the fallback id: a read of it is the white texture, and it records
        // nothing (the host has no texture at id 0 to ask for a level of), so no word of the
        // buffer names it.
        let words = gpu.draw(bindless, &[(0, 16)]);
        assert_eq!(words[0], UNSEEN);
        for word in &words[1..] {
            assert_eq!(*word, UNSEEN);
        }
    });
}

/// A compute stage notes through explicit gradients and levels; an index at or
/// past the table is ignored, and a level outside the chain is clamped.
#[test]
fn a_compute_stage_notes_levels_and_bounds_the_slot() {
    each_mode("compute", |gpu, bindless| {
        let words = gpu.dispatch(
            bindless,
            &format!(
                r#"
    // Slot 1: an explicit level 2.7, then a coarser one (the minimum stays).
    scene_texture_note_level(1u, 2.7);
    scene_texture_note_level(1u, 5.0);
    // Slot 2: 256 texels, 1/64 of the texture a pixel: 4 texels a pixel, level 2.
    _ = scene_texture_sample_grad(2u, vec2<f32>(0.5), vec2<f32>(1.0 / 64.0, 0.0), vec2<f32>(0.0, 1.0 / 64.0));
    // Slot 3: finer than the view: -3.2 floors to -4.
    scene_texture_note_level(3u, -3.2);
    // Slot 4: far finer than the encoding holds: clamped to -16.
    scene_texture_note_level(4u, -100.0);
    // Slot 5: past anything a word holds: clamped to 30.
    scene_texture_note_level(5u, 100.0);
    // At and past the table: ignored, nothing is written out of bounds.
    scene_texture_note_level({capacity}u, 1.0);
    scene_texture_note_level({past}u, 1.0);
    scene_texture_note_level(0xffffffffu, 1.0);
    // A zero footprint says nothing.
    _ = scene_texture_sample_grad(6u, vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(0.0));
"#,
                capacity = SLOTS,
                past = SLOTS + 5,
            ),
        );
        eprintln!("  bindless={bindless}: {:?}", &words[..SLOTS]);
        // The table, and where the tiled read is compiled in (an expanded device) its tile request bitmap after it.
        let tile_words = if bindless {
            0
        } else {
            pulsar_scenedb::gpu::tile_pool::TILE_REQUEST_WORDS as usize
        };
        assert_eq!(
            words.len(),
            SLOTS + tile_words,
            "the buffer is the table and the bitmap, no larger"
        );
        assert!(
            words[SLOTS..].iter().all(|word| *word == UNSEEN),
            "whole textures ask for no tiles"
        );
        assert_eq!(level(words[1]), 2);
        assert_eq!(level(words[2]), 2);
        assert_eq!(level(words[3]), -4);
        assert_eq!(level(words[4]), -(BIAS as i32));
        assert_eq!(level(words[5]), 30);
        assert_eq!(words[0], UNSEEN);
        assert_eq!(words[6], UNSEEN);
        assert_eq!(words[7], UNSEEN);
    });
}

/// A compute stage's points take turns (`texture_demand_take_turn`): one in sixteen notes in a
/// frame, and each gets its turn within seventeen frames, also where only every second or fourth
/// frame is the view's.
#[test]
fn a_compute_stages_points_take_turns() {
    each_mode("turns", |gpu, bindless| {
        let words = gpu.dispatch(
            bindless,
            r#"
    // Slots 1 to 3: every point is reached in 17 frames of a view drawn every `step`th.
    for (var s = 0u; s < 3u; s++) {
        var reached = 0u;
        for (var point = 100u; point < 164u; point++) {
            var turns = 0u;
            for (var k = 0u; k < 17u; k++) {
                texture_demand_take_turn(point, 5u + (k << s));
                turns += select(0u, 1u, texture_demand_live);
            }
            reached += select(0u, 1u, turns >= 1u && turns <= 2u);
        }
        texture_demand_live = reached == 64u;
        scene_texture_note_level(1u + s, 1.0);
    }
    // Slot 4: one point in sixteen notes in a frame.
    var noted = 0u;
    for (var point = 0u; point < 64u; point++) {
        texture_demand_take_turn(point, 3u);
        noted += select(0u, 1u, texture_demand_live);
    }
    texture_demand_live = true;
    scene_texture_note_level(4u, f32(noted));
    // Slot 5: a point whose turn it is not notes nothing.
    texture_demand_take_turn(4u, 3u);
    scene_texture_note_level(5u, 1.0);
"#,
        );
        for slot in 1..=3 {
            assert_eq!(
                level(words[slot]),
                1,
                "every point has a turn (a view of every {}th frame)",
                1 << (slot - 1)
            );
        }
        assert_eq!(level(words[4]), 4);
        assert_eq!(words[5], UNSEEN);
    });
}
