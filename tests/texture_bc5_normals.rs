//! BC5 normal maps through the shared read (`scene_texture_*`, phase D1b): a normal map
//! stored in two channels is marked in its entry (`TEXTURE_MODE_NORMAL_RG`), and the one
//! read rebuilds the third channel and returns the layout a BC7 normal map returns (the
//! encoded normal in rgb, the spread in alpha: one for BC5).
//!
//! What this proves, on a GPU, in both binding modes:
//! - a known normal map stored as BC7 and as BC5 reads back as the same normals as the
//!   uncompressed map, to within a measured tolerance, at the base level and down the chain;
//! - the BC5 read's alpha is the constant spread (one) and its blue is rebuilt (unit length),
//!   while a BC7 read is the texel as stored (mode 0 is the plain read, unchanged);
//! - a BC5 texture without video memory (vacated) reads the white fallback, not a rebuilt
//!   normal, and comes back in BC5 form in another physical slot with its mode kept.
//!
//! Run: cargo test --release -p materials_plugin --test texture_bc5_normals -- --nocapture
//! Without an adapter (or without `TEXTURE_COMPRESSION_BC`) a test skips and says so, unless
//! `PULSAR_REQUIRE_GPU=1`, which fails it.

use std::sync::Mutex;

use helio_component::cooked_texture::{CookFormat, TextureUse, cook_as};
use materials_plugin as _;
use pulsar_scenedb::gpu::TextureStore;
use pulsar_scenedb::gpu::texture_entry::{MODE_NORMAL_RG, MODE_PLAIN};

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const SIZE: u32 = 64;
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// The most a BC7 cook of the test normal map may bend a read normal away from the uncompressed
/// one, in degrees. Measured by `bc7_and_bc5_normals_read_like_the_uncompressed_map` (it prints
/// `measured_*`): worst 4.85 over both binding modes and every level, plus a margin of a fifth
/// for the encoder and the driver's decode.
const BC7_TOLERANCE_DEGREES: f32 = 6.0;
/// The same for BC5 (worst measured 2.31: its two channels have an endpoint pair each, and
/// it stores no third channel to disagree with): plus a margin of a third.
const BC5_TOLERANCE_DEGREES: f32 = 3.1;
/// The same for the length of the rebuilt normal (BC5 only: the third channel is exact
/// up to 8-bit rounding of `z * 0.5 + 0.5`).
const LENGTH_TOLERANCE: f32 = 0.02;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bindless: bool,
}

fn require_gpu() -> bool {
    std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1")
}

fn gpu(bindless: bool) -> Option<Gpu> {
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok();
    let needed = wgpu::Features::TEXTURE_COMPRESSION_BC
        | if bindless {
            helio_mats::BINDLESS_MATERIAL_FEATURES
        } else {
            wgpu::Features::empty()
        };
    let usable = adapter
        .as_ref()
        .filter(|adapter| adapter.features().contains(needed));
    let Some(adapter) = usable else {
        assert!(
            !require_gpu(),
            "PULSAR_REQUIRE_GPU=1 and no adapter with BC (bindless={bindless})"
        );
        eprintln!("bc5 normals: no adapter with BC (bindless={bindless}); skipped");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: needed,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    eprintln!("[gpu-test] bc5 normals: ran, bindless={bindless}");
    Some(Gpu {
        device,
        queue,
        bindless,
    })
}

fn both_modes(test: impl Fn(&Gpu)) {
    for bindless in [true, false] {
        if let Some(gpu) = gpu(bindless) {
            test(&gpu);
        }
    }
}

/// A smooth height field with detail at two scales, as the unit normals it slopes: rgba8
/// in the usual encoding (`n * 0.5 + 0.5`), alpha 255.
fn normal_map() -> Vec<u8> {
    let height = |x: f32, y: f32| {
        0.6 * (x * 0.21).sin() * (y * 0.17).cos()
            + 0.25 * (x * 0.9 + y * 0.4).sin()
            + 0.1 * (y * 1.7).cos()
    };
    let mut out = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (fx, fy) = (x as f32, y as f32);
            let dx = (height(fx + 1.0, fy) - height(fx - 1.0, fy)) * 0.5;
            let dy = (height(fx, fy + 1.0) - height(fx, fy - 1.0)) * 0.5;
            let length = (dx * dx + dy * dy + 1.0).sqrt();
            let n = [-dx / length, -dy / length, 1.0 / length];
            out.extend(n.map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8));
            out.push(255);
        }
    }
    out
}

/// The map as a texture of `format`, every level.
fn texture(gpu: &Gpu, format: CookFormat) -> wgpu::Texture {
    use wgpu::util::DeviceExt;
    let cooked = cook_as(&normal_map(), SIZE, SIZE, format, TextureUse::Normal).unwrap();
    gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some("normal map"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: cooked.mip_count(),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: cooked.wgpu_format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &cooked.mips().concat(),
    )
}

const READER: &str = r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
//!declare texture_demand(0, 0)
@group(0) @binding(RESULTS) var<storage, read_write> results: array<vec4<f32>>;
@group(0) @binding(HANDLES) var<storage, read> handles: array<u32>;
@group(0) @binding(UVS) var<storage, read> uvs: array<vec2<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&handles) { return; }
    results[gid.x] = scene_texture_sample_level(handles[gid.x], uvs[gid.x], LEVEL);
}
"#;

struct Harness<'a> {
    gpu: &'a Gpu,
    config: helio_mats::MaterialBindingConfig,
    table: helio_mats::MaterialTextureTable,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl<'a> Harness<'a> {
    fn new(gpu: &'a Gpu, level: f32) -> Self {
        let config = helio_mats::MaterialBindingConfig::for_device(&gpu.device);
        assert_eq!(config.uses_binding_arrays(), gpu.bindless);
        let port = helio_mats::TextureDemandPort::default();
        let table =
            helio_mats::MaterialTextureTable::new(&gpu.device, &gpu.queue, None, Some(&port));
        let base = config.demand_binding(0);
        let source = READER
            .replace("RESULTS", &(base + 1).to_string())
            .replace("HANDLES", &(base + 2).to_string())
            .replace("UVS", &(base + 3).to_string())
            .replace("LEVEL", &format!("{level:?}"));
        let source = config.lower_scene_texture_table(&helio_mats::inline_texture_demand(&source));
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bc5 normals reader"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut entries = Vec::new();
        config.append_layout_entries(&mut entries, 0, wgpu::ShaderStages::COMPUTE);
        config.append_demand_layout_entry(&mut entries, 0, wgpu::ShaderStages::COMPUTE);
        entries.push(storage(base + 1, false));
        entries.push(storage(base + 2, true));
        entries.push(storage(base + 3, true));
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        Self {
            gpu,
            config,
            table,
            layout,
            pipeline,
        }
    }

    fn sync(&mut self, store: &TextureStore) {
        self.table
            .sync(&self.gpu.device, &self.gpu.queue, store)
            .expect("the store fits the table");
    }

    /// What each `(handle, uv)` reads.
    fn read(&self, queries: &[(u32, [f32; 2])]) -> Vec<[f32; 4]> {
        let device = &self.gpu.device;
        let bindings = self.table.bindings();
        let make = |size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let results = make(
            16 * queries.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let handles = make(
            4 * queries.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let uvs = make(
            8 * queries.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let handle_words: Vec<u32> = queries.iter().map(|(handle, _)| *handle).collect();
        let uv_words: Vec<[f32; 2]> = queries.iter().map(|(_, uv)| *uv).collect();
        self.gpu
            .queue
            .write_buffer(&handles, 0, bytemuck::cast_slice(&handle_words));
        self.gpu
            .queue
            .write_buffer(&uvs, 0, bytemuck::cast_slice(&uv_words));
        let mut entries = Vec::new();
        self.config.append_bind_group_entries(
            &mut entries,
            0,
            bindings.texture_views,
            bindings.sampler,
            bindings.entries,
            bindings.graph_textures,
        );
        self.config
            .append_demand_bind_group_entry(&mut entries, 0, bindings.demand);
        let base = self.config.demand_binding(0);
        for (offset, buffer) in [(1, &results), (2, &handles), (3, &uvs)] {
            entries.push(wgpu::BindGroupEntry {
                binding: base + offset,
                resource: buffer.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        });
        let readback = make(
            results.size(),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((queries.len() as u32).div_ceil(64).max(1), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&results, 0, &readback, 0, results.size());
        self.gpu.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let all: &[f32] = bytemuck::cast_slice(&data);
        all.chunks_exact(4)
            .map(|texel| [texel[0], texel[1], texel[2], texel[3]])
            .collect()
    }
}

/// The unit normal a read texel encodes (`rgb * 2 - 1`, normalised: what every consumer does).
fn decode(texel: [f32; 4]) -> [f32; 3] {
    let n = [
        texel[0] * 2.0 - 1.0,
        texel[1] * 2.0 - 1.0,
        texel[2] * 2.0 - 1.0,
    ];
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    n.map(|c| c / length)
}

fn encoded_length(texel: [f32; 4]) -> f32 {
    let n = [
        texel[0] * 2.0 - 1.0,
        texel[1] * 2.0 - 1.0,
        texel[2] * 2.0 - 1.0,
    ];
    (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

fn angle_degrees(a: [f32; 4], b: [f32; 4]) -> f32 {
    let (a, b) = (decode(a), decode(b));
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// The texel centres of the map, a grid of them.
fn uv_grid() -> Vec<[f32; 2]> {
    (0..SIZE / 4)
        .flat_map(|j| {
            (0..SIZE / 4).map(move |i| {
                [
                    ((i * 4 + 1) as f32 + 0.5) / SIZE as f32,
                    ((j * 4 + 2) as f32 + 0.5) / SIZE as f32,
                ]
            })
        })
        .collect()
}

#[test]
fn bc7_and_bc5_normals_read_like_the_uncompressed_map() {
    both_modes(|gpu| {
        let mut worst = [[0.0_f32; 2]; 4];
        let mut worst_length = 0.0_f32;
        for level in 0..4u32 {
            let mut harness = Harness::new(gpu, level as f32);
            let mut store = TextureStore::with_reserved_slots(8, 1);
            let rgba8 = store
                .register_shared(texture(gpu, CookFormat::Rgba8), 0)
                .unwrap();
            let bc7 = store
                .register_shared(texture(gpu, CookFormat::Bc7), 0)
                .unwrap();
            let bc5 = store
                .register_shared(texture(gpu, CookFormat::Bc5), 0)
                .unwrap();
            store.set_mode(bc5, MODE_NORMAL_RG).unwrap();
            harness.sync(&store);

            let uvs = uv_grid();
            let query = |handle: u32| -> Vec<(u32, [f32; 2])> {
                uvs.iter().map(|uv| (handle, *uv)).collect()
            };
            let reference = harness.read(&query(rgba8));
            let from_bc7 = harness.read(&query(bc7));
            let from_bc5 = harness.read(&query(bc5));
            for index in 0..uvs.len() {
                let (r, a, b) = (reference[index], from_bc7[index], from_bc5[index]);
                worst[level as usize][0] = worst[level as usize][0].max(angle_degrees(r, a));
                worst[level as usize][1] = worst[level as usize][1].max(angle_degrees(r, b));
                // BC5: the third channel is rebuilt to a unit normal, the spread is the constant.
                worst_length = worst_length.max((encoded_length(b) - 1.0).abs());
                assert_eq!(
                    b[3], 1.0,
                    "level {level}: a BC5 read's spread is the constant one"
                );
                assert!(
                    a[3] <= 1.0 + 1e-3 && a[3] > 0.0,
                    "level {level}: a BC7 read keeps its own spread: {a:?}"
                );
            }
        }
        for (level, [bc7, bc5]) in worst.iter().enumerate() {
            eprintln!(
                "bindless={}: level {level}: measured_bc7_max_degrees={bc7:.3} measured_bc5_max_degrees={bc5:.3}",
                gpu.bindless
            );
        }
        eprintln!(
            "bindless={}: measured_bc5_length_error={worst_length:.4}",
            gpu.bindless
        );
        for (level, [bc7, bc5]) in worst.iter().enumerate() {
            assert!(
                *bc7 < BC7_TOLERANCE_DEGREES && *bc5 < BC5_TOLERANCE_DEGREES,
                "level {level}: {bc7} / {bc5} degrees"
            );
        }
        assert!(
            worst_length < LENGTH_TOLERANCE,
            "the rebuilt normal has length 1 +- {LENGTH_TOLERANCE}: {worst_length}"
        );
    });
}

#[test]
fn a_plain_entry_reads_the_texel_as_stored_and_the_mode_marks_only_what_it_names() {
    both_modes(|gpu| {
        let mut harness = Harness::new(gpu, 0.0);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        let bc7 = store
            .register_shared(texture(gpu, CookFormat::Bc7), 0)
            .unwrap();
        let bc5 = store
            .register_shared(texture(gpu, CookFormat::Bc5), 0)
            .unwrap();
        // Neither marked: both read as stored. A BC5 texture read plain has no third channel.
        harness.sync(&store);
        let uv = uv_grid()[37];
        let read = harness.read(&[(bc7, uv), (bc5, uv)]);
        assert!(
            read[0][2] > 0.5,
            "a BC7 normal's blue is its own: {:?}",
            read[0]
        );
        assert_eq!(
            (read[1][2], read[1][3]),
            (0.0, 1.0),
            "BC5 read plain: blue 0, alpha 1: {:?}",
            read[1]
        );
        // Marking the BC5 texture is all it takes, and the BC7 one is untouched by it.
        store.set_mode(bc5, MODE_NORMAL_RG).unwrap();
        harness.sync(&store);
        let marked = harness.read(&[(bc7, uv), (bc5, uv)]);
        assert_eq!(marked[0], read[0], "the BC7 texture reads as before");
        assert!(marked[1][2] > 0.5 && marked[1][3] == 1.0, "{:?}", marked[1]);
        store.set_mode(bc5, MODE_PLAIN).unwrap();
        harness.sync(&store);
        assert_eq!(harness.read(&[(bc5, uv)])[0], read[1], "back to plain");
    });
}

#[test]
fn a_vacated_bc5_texture_reads_the_fallback_and_returns_in_bc5_form_with_its_mode() {
    both_modes(|gpu| {
        let mut harness = Harness::new(gpu, 0.0);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        let filler = store
            .register_shared(texture(gpu, CookFormat::Bc7), 0)
            .unwrap();
        let bc5 = store
            .register_shared(texture(gpu, CookFormat::Bc5), 0)
            .unwrap();
        store.set_mode(bc5, MODE_NORMAL_RG).unwrap();
        harness.sync(&store);
        let uv = uv_grid()[11];
        let resident = harness.read(&[(bc5, uv)])[0];
        assert!(resident[2] > 0.5, "{resident:?}");

        // Without video memory the entry keeps its mode, and the read is the fallback as
        // it always was: white, not a normal rebuilt from white.
        store.vacate(bc5).unwrap();
        harness.sync(&store);
        assert_eq!(
            store
                .entry(pulsar_scenedb::gpu::texture_entry::handle_id(bc5))
                .unwrap()
                .mode,
            MODE_NORMAL_RG
        );
        assert_eq!(harness.read(&[(bc5, uv)])[0], WHITE);

        // It comes back (another physical slot after a rotation) and reads as before.
        let other = store
            .register_shared(texture(gpu, CookFormat::Bc7), 0)
            .unwrap();
        store
            .replace(bc5, texture(gpu, CookFormat::Bc5), 0)
            .unwrap();
        harness.sync(&store);
        let back = harness.read(&[(bc5, uv), (filler, uv), (other, uv)]);
        assert_eq!(back[0], resident, "the same texels in the same read");
        assert_eq!(
            store
                .entry(pulsar_scenedb::gpu::texture_entry::handle_id(bc5))
                .unwrap()
                .mode,
            MODE_NORMAL_RG
        );
    });
}
