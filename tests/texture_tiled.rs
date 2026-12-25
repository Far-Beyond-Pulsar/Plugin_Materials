//! Tiled residency through the shared read (`scene_texture_*`, phase E1): a texture held as 128 texel
//! tiles in a shared page pool reads like the same texture held whole, falls back to a coarser
//! parent while a tile is missing, sharpens when the tile arrives, survives a pool far smaller than
//! the texture, and on a device with 16 sampled textures holds three hundred of them.
//!
//! What this proves, on a GPU (the measured numbers are printed as `measured_*`, and their limits
//! are the constants below):
//! - isotropic reads of a tiled texture are the exact trilinear read of the whole-level texture at every
//!   level, to within `ISOTROPIC_TOLERANCE` (and within `HARDWARE_TRILINEAR_TOLERANCE` of the
//!   hardware's own fractional-level read, which is not exact); a colour texture's sRGB is applied
//!   after the filter (it differs by `SRGB_TOLERANCE` at most, which is measured and stated, not hidden);
//! - an anisotropic footprint is conditioned to 4 to 1, so it matches a whole read of the same
//!   footprint only within `ANISOTROPIC_TOLERANCE`;
//! - a tile that is not resident reads the coarser level, never garbage: the value is the whole
//!   read of the coarsest resident ancestor; asking for the tile and writing it makes the pixel
//!   equal the whole read of the finest level;
//! - a pool far smaller than the texture still answers every read with a defined colour, and a
//!   replaced tile's pixel falls back instead of reading the page's new owner;
//! - the whole-level path is the plain texture read: the shared read of a whole texture equals the
//!   primitive sample bit for bit, by explicit gradients and by implicit derivatives in a fragment.
//!
//! Run: cargo test --release -p materials_plugin --test texture_tiled -- --nocapture
//! Without an adapter with BC a test skips and says so, unless `PULSAR_REQUIRE_GPU=1`.

use std::sync::{Arc, Mutex, RwLock};

use helio_component::cooked_texture::{CookFormat, CookedTexture, TextureUse, cook_as};
use helio_component::texture_tiles::{MemorySource, TileDevice, TiledId, TiledKey};
use materials_plugin as _;
use pulsar_scenedb::AssetId;
use pulsar_scenedb::gpu::texture_entry::MODE_TILED;
use pulsar_scenedb::gpu::tile_pool::{TILE_REQUEST_WORDS, requested_words};
use pulsar_scenedb::gpu::{TextureStore, UploadBudget};
use pulsar_settings::project::StreamingPolicy;

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

/// The most a tiled isotropic read may differ from the exact trilinear read of the whole texture (two
/// whole levels read at integer levels and blended linearly), per channel on 0..1. Measured
/// (`measured_tiled_vs_exact_trilinear`): 0.00000, the pages being the cooked blocks and the blend
/// the same arithmetic; one 8-bit step is the limit.
const ISOTROPIC_TOLERANCE: f32 = 0.004;
/// The most it may differ from the hardware's own read at a fractional level
/// (`measured_tiled_vs_hardware_trilinear`, the worst of the levels read): the driver's trilinear is
/// not the linear blend of its two levels (it sharpens the blend, up to 0.06 between two levels and
/// 0.24 at levels 5 and 6 of this test texture, whose levels differ by up to 0.6), so a tiled read
/// differs from it by up to that, and is the exact one.
const HARDWARE_TRILINEAR_TOLERANCE: f32 = 0.30;
/// The same for a colour texture inside one level: the pages hold sRGB bytes in a linear format and
/// the curve is applied after filtering (the whole read decodes before it). Measured
/// (`measured_srgb_after_filter_max_diff`, integer levels): 0.00375, one 8-bit step.
const SRGB_TOLERANCE: f32 = 0.01;
/// The same where two levels are blended (the blend is of encoded values in the tiled read):
/// measured 0.080 at levels 5 and 6, whose levels differ most.
const SRGB_BLEND_TOLERANCE: f32 = 0.10;
/// The same where the footprint is stretched 8 to 1: the tiled read conditions it to 4 to 1
/// (measured 0.051 at 4 to 1 and 8 to 1 over three angles).
const ANISOTROPIC_TOLERANCE: f32 = 0.15;

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: wgpu::Queue,
    bindless: bool,
}

fn require_gpu() -> bool {
    std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1")
}

/// A device with BC (and binding arrays when `bindless`); `sampled_limit` lowers the sampled
/// textures a stage may bind, as a baseline WebGPU device has.
fn gpu(bindless: bool, sampled_limit: Option<u32>) -> Option<Gpu> {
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
        eprintln!("tiled textures: no adapter with BC (bindless={bindless}); skipped");
        return None;
    };
    let mut limits = adapter.limits();
    if let Some(limit) = sampled_limit {
        limits.max_sampled_textures_per_shader_stage = limit;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: needed,
        required_limits: limits,
        ..Default::default()
    }))
    .ok()?;
    eprintln!(
        "[gpu-test] tiled textures: ran, bindless={bindless}, sampled limit {sampled_limit:?}"
    );
    Some(Gpu {
        device: Arc::new(device),
        queue,
        bindless,
    })
}

fn both_modes(test: impl Fn(&Gpu)) {
    for bindless in [true, false] {
        if let Some(gpu) = gpu(bindless, None) {
            test(&gpu);
        }
    }
}

fn unlimited() -> UploadBudget {
    UploadBudget {
        bytes: usize::MAX,
        time: None,
    }
}

/// A texture with detail at several scales and different content in each channel.
fn image(width: u32, height: u32, seed: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (x as f32 / width as f32, y as f32 / height as f32);
            let r = 0.5 + 0.5 * (u * 37.0 + seed).sin() * (v * 11.0).cos();
            let g = 0.5 + 0.5 * ((u + v) * 61.0 + seed * 2.0).sin();
            let b =
                ((u * 8.0).floor() + (v * 8.0).floor()) % 2.0 * 0.6 + 0.2 * (u * 200.0).sin().abs();
            out.extend([r, g, b].map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8));
            out.push(255);
        }
    }
    out
}

fn cook(width: u32, height: u32, seed: f32, usage: TextureUse) -> Arc<CookedTexture> {
    Arc::new(
        cook_as(
            &image(width, height, seed),
            width,
            height,
            CookFormat::Bc7,
            usage,
        )
        .unwrap(),
    )
}

/// The cooked texture as a whole GPU texture, every level.
fn whole_texture(gpu: &Gpu, cooked: &CookedTexture) -> wgpu::Texture {
    use wgpu::util::DeviceExt;
    gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some("whole texture"),
            size: wgpu::Extent3d {
                width: cooked.width,
                height: cooked.height,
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

fn policy(pool_mb: u64, hold_ms: u64) -> StreamingPolicy {
    StreamingPolicy {
        tiled_pool_mb: pool_mb,
        tiled_hold_ms: hold_ms,
        ..StreamingPolicy::default()
    }
}

fn key(name: &str) -> TiledKey {
    TiledKey {
        asset: AssetId::of("texture", name),
        variant: 0,
    }
}

const READER: &str = r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
//!declare texture_demand(0, 0)
@group(0) @binding(RESULTS) var<storage, read_write> results: array<vec4<f32>>;
@group(0) @binding(HANDLES) var<storage, read> handles: array<u32>;
@group(0) @binding(QUERIES) var<storage, read> queries: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&handles) { return; }
    let uv_dx = queries[gid.x * 2u];
    let dy = queries[gid.x * 2u + 1u];
    let handle = handles[gid.x];
    results[gid.x * 2u] = scene_texture_sample_grad(handle, uv_dx.xy, uv_dx.zw, dy.xy);
    // The primitive sample of the same slot: what a whole texture's read was before the tiled path.
    results[gid.x * 2u + 1u] = scene_texture_slot_read_grad(scene_texture_entry(handle).physical, uv_dx.xy, uv_dx.zw, dy.xy);
}
"#;

struct Harness<'a> {
    gpu: &'a Gpu,
    config: helio_mats::MaterialBindingConfig,
    table: helio_mats::MaterialTextureTable,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// The reader's own feedback buffer: the id words and the tile request bitmap after them (the tiled
    /// path is compiled in here by the test's say, not by the project's settings).
    demand: wgpu::Buffer,
    demand_ids: usize,
}

/// One read: handle, uv, and the footprint (uv per pixel along the two screen axes).
#[derive(Clone, Copy)]
struct Query {
    handle: u32,
    uv: [f32; 2],
    dx: [f32; 2],
    dy: [f32; 2],
}

/// What a query read: the shared read, and the primitive sample of the entry's physical slot.
#[derive(Clone, Copy)]
struct Read {
    shared: [f32; 4],
    primitive: [f32; 4],
}

impl<'a> Harness<'a> {
    fn new(gpu: &'a Gpu) -> Self {
        let config = helio_mats::MaterialBindingConfig::for_device(&gpu.device);
        assert_eq!(config.uses_binding_arrays(), gpu.bindless);
        let port = helio_mats::TextureDemandPort::default();
        let table =
            helio_mats::MaterialTextureTable::new(&gpu.device, &gpu.queue, None, Some(&port));
        let base = config.demand_binding(0);
        let source = READER
            .replace("RESULTS", &(base + 1).to_string())
            .replace("HANDLES", &(base + 2).to_string())
            .replace("QUERIES", &(base + 3).to_string());
        let source = config.lower_scene_texture_table_with(
            &helio_mats::sampling::SceneSampling::default(),
            true,
            &helio_mats::inline_texture_demand(&source),
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("tiled reader"),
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
        let demand_ids = helio_mats::MIN_ENTRY_IDS;
        let demand = helio_mats::create_demand_buffer_with_tiles(
            &gpu.device,
            demand_ids,
            TILE_REQUEST_WORDS,
        );
        Self {
            gpu,
            config,
            table,
            layout,
            pipeline,
            demand,
            demand_ids,
        }
    }

    fn sync(&mut self, store: &RwLock<TextureStore>) {
        let store = store.read().unwrap();
        self.table
            .sync(&self.gpu.device, &self.gpu.queue, &store)
            .expect("the store fits the table");
    }

    fn read(&self, queries: &[Query]) -> Vec<Read> {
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
            32 * queries.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let handles = make(
            4 * queries.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let words = make(
            32 * queries.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let handle_words: Vec<u32> = queries.iter().map(|query| query.handle).collect();
        let footprints: Vec<[f32; 4]> = queries
            .iter()
            .flat_map(|query| {
                [
                    [query.uv[0], query.uv[1], query.dx[0], query.dx[1]],
                    [query.dy[0], query.dy[1], 0.0, 0.0],
                ]
            })
            .collect();
        self.gpu
            .queue
            .write_buffer(&handles, 0, bytemuck::cast_slice(&handle_words));
        self.gpu
            .queue
            .write_buffer(&words, 0, bytemuck::cast_slice(&footprints));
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
            .append_demand_bind_group_entry(&mut entries, 0, &self.demand);
        let base = self.config.demand_binding(0);
        for (offset, buffer) in [(1, &results), (2, &handles), (3, &words)] {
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
        all.chunks_exact(8)
            .map(|texel| Read {
                shared: [texel[0], texel[1], texel[2], texel[3]],
                primitive: [texel[4], texel[5], texel[6], texel[7]],
            })
            .collect()
    }
}

/// A grid of uvs over the texture, away from exact tile edges.
fn uv_grid(count: u32) -> Vec<[f32; 2]> {
    (0..count)
        .flat_map(|j| {
            (0..count).map(move |i| {
                [
                    (i as f32 + 0.37) / count as f32,
                    (j as f32 + 0.61) / count as f32,
                ]
            })
        })
        .collect()
}

/// The footprint of an isotropic read at level `lod` of a texture `size` texels across.
fn isotropic(lod: f32, size: f32) -> ([f32; 2], [f32; 2]) {
    let d = lod.exp2() / size;
    ([d, 0.0], [0.0, d])
}

fn worst(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    (0..4).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
}

/// A scene with one texture held whole and the same held tiled, every tile resident.
struct Scene {
    store: Arc<RwLock<TextureStore>>,
    tiles: TileDevice,
    whole: u32,
    tiled: u32,
    id: TiledId,
    size: u32,
}

fn scene(gpu: &Gpu, size: u32, usage: TextureUse, pool_mb: u64, hold_ms: u64) -> Scene {
    let cooked = cook(size, size, 0.7, usage);
    let store = Arc::new(RwLock::new(TextureStore::with_reserved_slots(16, 1)));
    let whole = store
        .write()
        .unwrap()
        .register_shared(whole_texture(gpu, &cooked), 0)
        .unwrap();
    let mut tiles = TileDevice::new(gpu.device.clone(), &policy(pool_mb, hold_ms)).unwrap();
    let (tiled, id) = tiles
        .register(
            &store,
            key("scene"),
            1,
            Arc::new(MemorySource::new(cooked)),
            0,
        )
        .unwrap();
    tiles.advance_and_wait(&gpu.queue, unlimited(), 1);
    Scene {
        store,
        tiles,
        whole,
        tiled,
        id,
        size,
    }
}

impl Scene {
    fn request_all(&mut self, gpu: &Gpu, now: u64) {
        let layout = self.tiles.layout(self.id).unwrap().clone();
        let tiles: Vec<(u32, u32)> = (0..layout.own_levels)
            .flat_map(|level| {
                let (x, y) = layout.tiles(level);
                (0..x * y).map(move |tile| (level, tile))
            })
            .collect();
        self.tiles.request_tiles(self.id, &tiles, now);
        self.tiles.advance_and_wait(&gpu.queue, unlimited(), now);
    }
}

#[test]
fn a_tiled_texture_is_marked_in_its_entry_and_owns_no_physical_slot() {
    both_modes(|gpu| {
        let scene = scene(gpu, 512, TextureUse::Data, 8, 0);
        let store = scene.store.read().unwrap();
        let entry = store
            .entry(pulsar_scenedb::gpu::texture_entry::handle_id(scene.tiled))
            .unwrap();
        assert_eq!(entry.mode, MODE_TILED);
        assert!(!store.has_physical(scene.tiled));
        // The atlas and the page-table texture are two slots; the whole texture a third.
        assert_eq!(store.slots_in_use(), 3);
    });
}

/// What a trilinear read at `lod` of `size` texels is mathematically: the whole texture's two
/// levels read by the hardware at integer levels and blended linearly. The hardware's own
/// fractional-level read is not this (the driver sharpens the blend, see the test below).
fn exact_trilinear(
    harness: &Harness,
    handle: u32,
    grid: &[[f32; 2]],
    lod: f32,
    size: f32,
    last: f32,
) -> Vec<[f32; 4]> {
    let lod = lod.clamp(0.0, last);
    let (low, frac) = (lod.floor(), lod - lod.floor());
    let at = |level: f32| -> Vec<Read> {
        let (dx, dy) = isotropic(level, size);
        harness.read(
            &grid
                .iter()
                .map(|&uv| Query { handle, uv, dx, dy })
                .collect::<Vec<_>>(),
        )
    };
    let a = at(low);
    if frac == 0.0 || low >= last {
        return a.iter().map(|read| read.shared).collect();
    }
    let b = at(low + 1.0);
    (0..grid.len())
        .map(|i| {
            let mut texel = [0.0; 4];
            for c in 0..4 {
                texel[c] = a[i].shared[c] * (1.0 - frac) + b[i].shared[c] * frac;
            }
            texel
        })
        .collect()
}

const LODS: [f32; 10] = [0.0, 0.4, 1.0, 1.5, 2.25, 3.0, 3.8, 4.0, 5.5, 7.0];
/// The last level of a 1024 texture: its smaller side is 4 texels.
const LAST_LEVEL: f32 = 8.0;

#[test]
fn isotropic_reads_of_a_tiled_texture_are_the_exact_trilinear_read_of_the_whole_one() {
    both_modes(|gpu| {
        let mut scene = scene(gpu, 1024, TextureUse::Data, 8, 0);
        scene.request_all(gpu, 10);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let grid = uv_grid(24);
        let (mut worst_exact, mut worst_driver) = (0.0f32, 0.0f32);
        for lod in LODS {
            let (dx, dy) = isotropic(lod, scene.size as f32);
            let make = |handle| -> Vec<Query> {
                grid.iter()
                    .map(|&uv| Query { handle, uv, dx, dy })
                    .collect()
            };
            let whole = harness.read(&make(scene.whole));
            let tiled = harness.read(&make(scene.tiled));
            let exact = exact_trilinear(
                &harness,
                scene.whole,
                &grid,
                lod,
                scene.size as f32,
                LAST_LEVEL,
            );
            let (mut level_exact, mut level_driver) = (0.0f32, 0.0f32);
            for i in 0..grid.len() {
                assert_eq!(
                    whole[i].shared, whole[i].primitive,
                    "a whole texture's shared read is the primitive sample, bit for bit"
                );
                level_exact = level_exact.max(worst(&tiled[i].shared, &exact[i]));
                level_driver = level_driver.max(worst(&tiled[i].shared, &whole[i].shared));
            }
            eprintln!(
                "bindless={}: lod {lod}: measured_tiled_vs_exact_trilinear={level_exact:.5} measured_tiled_vs_hardware_trilinear={level_driver:.5}",
                gpu.bindless
            );
            worst_exact = worst_exact.max(level_exact);
            worst_driver = worst_driver.max(level_driver);
        }
        assert!(
            worst_exact < ISOTROPIC_TOLERANCE,
            "tiled against the exact trilinear read: {worst_exact}"
        );
        assert!(
            worst_driver < HARDWARE_TRILINEAR_TOLERANCE,
            "tiled against the hardware's fractional-level read: {worst_driver}"
        );
    });
}

#[test]
fn a_colour_texture_decodes_srgb_after_the_filter_and_stays_within_the_stated_tolerance() {
    both_modes(|gpu| {
        let mut scene = scene(gpu, 1024, TextureUse::Color, 8, 0);
        scene.request_all(gpu, 10);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let grid = uv_grid(24);
        let (mut worst_integer, mut worst_fractional) = (0.0f32, 0.0f32);
        for lod in LODS {
            let (dx, dy) = isotropic(lod, scene.size as f32);
            let tiled = harness.read(
                &grid
                    .iter()
                    .map(|&uv| Query {
                        handle: scene.tiled,
                        uv,
                        dx,
                        dy,
                    })
                    .collect::<Vec<_>>(),
            );
            // The whole read decodes sRGB before it filters; the tiled one filters the bytes and decodes.
            let exact = exact_trilinear(
                &harness,
                scene.whole,
                &grid,
                lod,
                scene.size as f32,
                LAST_LEVEL,
            );
            let level_worst = (0..grid.len())
                .map(|i| worst(&tiled[i].shared, &exact[i]))
                .fold(0.0, f32::max);
            eprintln!(
                "bindless={}: lod {lod}: measured_srgb_after_filter_max_diff={level_worst:.5}",
                gpu.bindless
            );
            if lod.fract() == 0.0 {
                worst_integer = worst_integer.max(level_worst);
            } else {
                worst_fractional = worst_fractional.max(level_worst);
            }
        }
        assert!(
            worst_integer < SRGB_TOLERANCE,
            "within a level: {worst_integer}"
        );
        assert!(
            worst_fractional < SRGB_BLEND_TOLERANCE,
            "blended between levels: {worst_fractional}"
        );
    });
}

#[test]
fn an_anisotropic_footprint_is_conditioned_to_four_to_one() {
    both_modes(|gpu| {
        let mut scene = scene(gpu, 1024, TextureUse::Data, 8, 0);
        scene.request_all(gpu, 10);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let grid = uv_grid(24);
        let size = scene.size as f32;
        // Two texels a pixel along one axis and 1/2 along the other (4 to 1), then 8 to 1.
        let mut worst_four = 0.0f32;
        let mut worst_eight = 0.0f32;
        for (ratio, worst_case) in [(4.0f32, &mut worst_four), (8.0, &mut worst_eight)] {
            for angle in [0.0f32, 0.6, 1.2] {
                let (major, minor) = (2.0 / size, 2.0 / ratio / size);
                let (s, c) = angle.sin_cos();
                let (dx, dy) = ([c * major, s * major], [-s * minor, c * minor]);
                let make = |handle| -> Vec<Query> {
                    grid.iter()
                        .map(|&uv| Query { handle, uv, dx, dy })
                        .collect()
                };
                let whole = harness.read(&make(scene.whole));
                let tiled = harness.read(&make(scene.tiled));
                for (w, t) in whole.iter().zip(&tiled) {
                    *worst_case = worst_case.max(worst(&w.shared, &t.shared));
                }
            }
        }
        eprintln!(
            "bindless={}: measured_aniso4_max_diff={worst_four:.5} measured_aniso8_max_diff={worst_eight:.5}",
            gpu.bindless
        );
        assert!(worst_four < ANISOTROPIC_TOLERANCE && worst_eight < ANISOTROPIC_TOLERANCE);
    });
}

#[test]
fn a_missing_tile_reads_the_parent_and_the_requested_tile_sharpens_the_pixel() {
    both_modes(|gpu| {
        // 1024: own levels 0..4 (1024, 512, 256, 128), the micro page from level 4 (64 texels).
        let mut scene = scene(gpu, 1024, TextureUse::Data, 8, 0);
        let own = scene.tiles.layout(scene.id).unwrap().own_levels;
        assert_eq!(own, 4);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let grid = uv_grid(10);
        let (dx, dy) = isotropic(0.0, scene.size as f32);
        let level0 = |handle| -> Vec<Query> {
            grid.iter()
                .map(|&uv| Query { handle, uv, dx, dy })
                .collect()
        };
        // The coarsest the tail holds is level 4 of the whole chain: with nothing else resident a
        // level 0 read is that level, magnified.
        let (dx4, dy4) = isotropic(own as f32, scene.size as f32);
        let parent_of_whole = |harness: &Harness| {
            harness.read(
                &grid
                    .iter()
                    .map(|&uv| Query {
                        handle: scene.whole,
                        uv,
                        dx: dx4,
                        dy: dy4,
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let blurry = harness.read(&level0(scene.tiled));
        let expected_parent = parent_of_whole(&harness);
        let sharp_whole = harness.read(&level0(scene.whole));
        let mut worst_parent = 0.0f32;
        let mut sharper = 0.0f32;
        for i in 0..grid.len() {
            // Defined, finite, in range: never garbage.
            assert!(
                blurry[i]
                    .shared
                    .iter()
                    .all(|c| c.is_finite() && (-0.001..=1.001).contains(c)),
                "{:?}",
                blurry[i].shared
            );
            // The parent's pixel is the whole read of that level, magnified.
            let at_level_4 = worst(&blurry[i].shared, &expected_parent[i].shared);
            worst_parent = worst_parent.max(at_level_4);
            sharper = sharper.max(worst(&blurry[i].shared, &sharp_whole[i].shared));
        }
        eprintln!(
            "bindless={}: measured_parent_fallback_max_diff={worst_parent:.5} blurry_vs_sharp={sharper:.4}",
            gpu.bindless
        );
        assert!(
            worst_parent < ISOTROPIC_TOLERANCE,
            "a missing tile reads its parent: {worst_parent}"
        );
        assert!(
            sharper > 0.05,
            "the test texture must differ between level 0 and level 4: {sharper}"
        );

        // Ask for the tiles under the grid at level 0: they are resident after one frame, and
        // the pixel is the whole level 0.
        let layout = scene.tiles.layout(scene.id).unwrap().clone();
        let (tiles_x, _) = layout.tiles(0);
        let wanted: Vec<(u32, u32)> = grid
            .iter()
            .map(|uv| (0, (uv[1] * 8.0) as u32 * tiles_x + (uv[0] * 8.0) as u32))
            .collect();
        let report = scene.tiles.request_tiles(scene.id, &wanted, 100);
        assert!(report.wanted > 0 && report.ignored == 0);
        // Before the frame that reads and writes them: still the parent.
        assert!(!scene.tiles.is_resident(scene.id, 0, wanted[0].1));
        let advanced = scene.tiles.advance_and_wait(&gpu.queue, unlimited(), 101);
        assert!(advanced.tiles_read >= 1 && advanced.pool.pages_written >= 1);
        assert!(scene.tiles.is_resident(scene.id, 0, wanted[0].1));
        // A tile is a sharp pixel only where its page is: the tiles of level 0 under the grid.
        let arrived = harness.read(&level0(scene.tiled));
        let mut worst_arrived = 0.0f32;
        for i in 0..grid.len() {
            worst_arrived = worst_arrived.max(worst(&arrived[i].shared, &sharp_whole[i].shared));
        }
        eprintln!(
            "bindless={}: measured_arrived_max_diff={worst_arrived:.5}",
            gpu.bindless
        );
        assert!(
            worst_arrived < ISOTROPIC_TOLERANCE,
            "the requested tiles read like the whole level 0: {worst_arrived}"
        );
    });
}

#[test]
fn a_pool_far_smaller_than_the_texture_always_reads_a_defined_colour() {
    both_modes(|gpu| {
        // 4096 x 4096 is 1365 tiles; the smallest pool the setting allows (1 MB) holds 56 pages, one
        // of them the pinned tail, and there is no hold time.
        let cooked = cook(4096, 4096, 1.3, TextureUse::Data);
        let store = Arc::new(RwLock::new(TextureStore::with_reserved_slots(16, 1)));
        let whole = store
            .write()
            .unwrap()
            .register_shared(whole_texture(gpu, &cooked), 0)
            .unwrap();
        let mut device = TileDevice::new(gpu.device.clone(), &policy(1, 0)).unwrap();
        assert!(
            device.pool().capacity() < 100,
            "1 MB is {} pages",
            device.pool().capacity()
        );
        let (tiled, id) = device
            .register(
                &store,
                key("huge"),
                1,
                Arc::new(MemorySource::new(cooked.clone())),
                0,
            )
            .unwrap();
        device.advance_and_wait(&gpu.queue, unlimited(), 1);
        let layout = device.layout(id).unwrap().clone();
        let mut harness = Harness::new(gpu);
        harness.sync(&store);
        let (dx, dy) = isotropic(0.0, 4096.0);
        let grid = uv_grid(9);
        let capacity = device.pool().capacity() as u64;
        // Ask for far more tiles than the pool holds, repeatedly; every read stays defined.
        let (tiles_x, tiles_y) = layout.tiles(0);
        let mut now = 10u64;
        let mut replaced_seen = false;
        for round in 0..6u32 {
            let wanted: Vec<(u32, u32)> = (0..capacity as u32 * 3)
                .map(|n| (0, (n * 37 + round * 101) % (tiles_x * tiles_y)))
                .collect();
            device.request_tiles(id, &wanted, now);
            for _ in 0..4 {
                device.advance_and_wait(
                    &gpu.queue,
                    UploadBudget {
                        bytes: 64 * 1024,
                        time: None,
                    },
                    now,
                );
                now += 1;
            }
            replaced_seen |= device.pool().stats().pages_replaced > 0;
            let reads = harness.read(
                &grid
                    .iter()
                    .map(|&uv| Query {
                        handle: tiled,
                        uv,
                        dx,
                        dy,
                    })
                    .collect::<Vec<_>>(),
            );
            for read in &reads {
                assert!(
                    read.shared
                        .iter()
                        .all(|c| c.is_finite() && (-0.001..=1.001).contains(c)),
                    "round {round}: {:?}",
                    read.shared
                );
            }
            // Where the tile under a sample is resident the read is the whole level; where it is not, a
            // coarser level of the same picture: never a different place.
            let wholes = harness.read(
                &grid
                    .iter()
                    .map(|&uv| Query {
                        handle: whole,
                        uv,
                        dx,
                        dy,
                    })
                    .collect::<Vec<_>>(),
            );
            for (i, uv) in grid.iter().enumerate() {
                let tile =
                    (uv[1] * tiles_y as f32) as u32 * tiles_x + (uv[0] * tiles_x as f32) as u32;
                if device.is_resident(id, 0, tile) {
                    assert!(
                        worst(&reads[i].shared, &wholes[i].shared) < ISOTROPIC_TOLERANCE,
                        "round {round}: a resident tile reads the whole level"
                    );
                }
            }
        }
        assert!(
            replaced_seen,
            "the pool was smaller than what was asked for: pages were replaced"
        );
        eprintln!(
            "bindless={}: pool pages {capacity}, stats {:?}",
            gpu.bindless,
            device.pool().stats()
        );
    });
}

#[test]
fn three_hundred_textures_are_held_tiled_on_a_device_with_sixteen_sampled_textures() {
    // The weak-device case: no binding arrays and 16 sampled textures a stage, less what a pass
    // reads beside the table. The pool and its table are two of them; three hundred textures cost none.
    let Some(gpu) = gpu(false, Some(16)) else {
        return;
    };
    let config = helio_mats::MaterialBindingConfig::for_device(&gpu.device);
    assert!(!config.uses_binding_arrays());
    assert_eq!(
        config.max_textures,
        16 - helio_core::TEXTURE_TABLE_RESERVE,
        "a baseline device's table"
    );
    let store = Arc::new(RwLock::new(TextureStore::with_reserved_slots(
        config.max_textures as u32,
        1,
    )));
    let mut tiles = TileDevice::new(gpu.device.clone(), &policy(32, 0)).unwrap();
    let mut handles = Vec::new();
    let mut expected = Vec::new();
    for index in 0..300u32 {
        // A solid colour of its own, in sizes from 64 to 512.
        let size = 64u32 << (index % 4);
        let colour = [
            (index * 7 % 256) as u8,
            (index * 13 % 256) as u8,
            (index * 29 % 256) as u8,
            255,
        ];
        let rgba: Vec<u8> = (0..size * size).flat_map(|_| colour).collect();
        let cooked =
            Arc::new(cook_as(&rgba, size, size, CookFormat::Bc7, TextureUse::Data).unwrap());
        let (handle, _) = tiles
            .register(
                &store,
                key(&format!("many-{index}")),
                1,
                Arc::new(MemorySource::new(cooked)),
                u64::from(index),
            )
            .unwrap_or_else(|error| panic!("texture {index}: {error}"));
        handles.push((handle, size));
        expected.push(colour.map(|c| f32::from(c) / 255.0));
    }
    // 300 tails are pending: the budget writes them over some frames.
    let mut frames = 0;
    tiles.advance_and_wait(
        &gpu.queue,
        UploadBudget {
            bytes: 256 * 1024,
            time: None,
        },
        1000,
    );
    while tiles.pool().pages_pending() > 0 {
        tiles.advance_and_wait(
            &gpu.queue,
            UploadBudget {
                bytes: 256 * 1024,
                time: None,
            },
            1000 + frames,
        );
        frames += 1;
        assert!(frames < 200);
    }
    {
        let store = store.read().unwrap();
        assert_eq!(
            store.slots_in_use(),
            2,
            "the pool and its table: two slots for three hundred textures"
        );
    }
    let mut harness = Harness::new(&gpu);
    harness.sync(&store);
    let mut queries = Vec::new();
    for &(handle, size) in &handles {
        for lod in [0.0f32, 2.0, 4.5] {
            let (dx, dy) = isotropic(lod, size as f32);
            queries.push(Query {
                handle,
                uv: [0.31, 0.77],
                dx,
                dy,
            });
        }
    }
    let reads = harness.read(&queries);
    let mut worst_colour = 0.0f32;
    for (index, chunk) in reads.chunks(3).enumerate() {
        for read in chunk {
            worst_colour = worst_colour.max(worst(
                &read.shared,
                &[
                    expected[index][0],
                    expected[index][1],
                    expected[index][2],
                    1.0,
                ],
            ));
        }
    }
    eprintln!(
        "300 tiled textures on {} slots: {frames} frames to write the tails, measured_solid_colour_max_diff={worst_colour:.5}",
        config.max_textures
    );
    assert!(
        worst_colour < 0.02,
        "every texture reads its own colour: {worst_colour}"
    );
    // A distinct colour per texture proves no two share a page: the reads differ.
    let distinct: std::collections::HashSet<[u8; 3]> = reads
        .chunks(3)
        .map(|chunk| chunk[0].shared.map(|c| (c * 255.0).round() as u8))
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    assert!(distinct.len() > 250, "{} distinct colours", distinct.len());
}

const FRAGMENT: &str = r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
struct Params { handle: u32, scale: f32, pad0: u32, pad1: u32 }
@group(1) @binding(0) var<uniform> params: Params;
struct VOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) index: u32) -> VOut {
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: VOut;
    out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
    out.uv = corner * params.scale + vec2<f32>(0.173, 0.291);
    return out;
}
struct FOut { @location(0) shared_read: vec4<f32>, @location(1) primitive: vec4<f32> }
@fragment fn fs(in: VOut) -> FOut {
    var out: FOut;
    out.shared_read = scene_texture_read(params.handle, in.uv);
    out.primitive = scene_texture_slot_read(scene_texture_entry(params.handle).physical, in.uv);
    return out;
}
"#;

/// A whole texture read by implicit derivatives in a fragment is the plain `textureSample`: the
/// default path is what it was, bit for bit, minified, magnified and across the repeat seam.
#[test]
fn the_implicit_read_of_a_whole_texture_is_the_plain_sample_bit_for_bit() {
    both_modes(|gpu| {
        let config = helio_mats::MaterialBindingConfig::for_device(&gpu.device);
        let port = helio_mats::TextureDemandPort::default();
        let mut table =
            helio_mats::MaterialTextureTable::new(&gpu.device, &gpu.queue, None, Some(&port));
        let cooked = cook(1024, 1024, 0.2, TextureUse::Color);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        let handle = store
            .register_shared(whole_texture(gpu, &cooked), 0)
            .unwrap();
        table.sync(&gpu.device, &gpu.queue, &store).unwrap();
        let source = config.lower_scene_texture_table_with(
            &helio_mats::sampling::SceneSampling::default(),
            false,
            &helio_mats::without_texture_demand(FRAGMENT),
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("implicit read"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let mut entries = Vec::new();
        config.append_layout_entries(&mut entries, 0, wgpu::ShaderStages::FRAGMENT);
        let table_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            });
        let params_layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&table_layout), Some(&params_layout)],
                immediate_size: 0,
            });
        let target = || wgpu::ColorTargetState {
            format: wgpu::TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        };
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(target()), Some(target())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
        let bindings = table.bindings();
        let mut group_entries = Vec::new();
        config.append_bind_group_entries(
            &mut group_entries,
            0,
            bindings.texture_views,
            bindings.sampler,
            bindings.entries,
            bindings.graph_textures,
        );
        let table_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &table_layout,
            entries: &group_entries,
        });
        const SIZE: u32 = 64;
        for scale in [0.04f32, 1.0, 2.0, 7.5] {
            let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue.write_buffer(
                &params,
                0,
                bytemuck::cast_slice(&[handle, scale.to_bits(), 0, 0]),
            );
            let params_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &params_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                }],
            });
            let make_target = || {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: SIZE,
                        height: SIZE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let (shared, primitive) = (make_target(), make_target());
            let views = [
                shared.create_view(&Default::default()),
                primitive.create_view(&Default::default()),
            ];
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let attachment = |view| wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(attachment(&views[0])), Some(attachment(&views[1]))],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &table_group, &[]);
                pass.set_bind_group(1, &params_group, &[]);
                pass.draw(0..3, 0..1);
            }
            let readbacks: Vec<wgpu::Buffer> = [&shared, &primitive]
                .iter()
                .map(|texture| {
                    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: u64::from(SIZE * SIZE * 4),
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    });
                    encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &buffer,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(SIZE * 4),
                                rows_per_image: Some(SIZE),
                            },
                        },
                        wgpu::Extent3d {
                            width: SIZE,
                            height: SIZE,
                            depth_or_array_layers: 1,
                        },
                    );
                    buffer
                })
                .collect();
            gpu.queue.submit([encoder.finish()]);
            for buffer in &readbacks {
                buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, |result| result.unwrap());
            }
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let a = readbacks[0].slice(..).get_mapped_range().unwrap().to_vec();
            let b = readbacks[1].slice(..).get_mapped_range().unwrap().to_vec();
            assert!(a.iter().any(|&byte| byte != 0), "the render drew something");
            assert_eq!(
                a, b,
                "bindless={}: scale {scale}: the shared implicit read is the plain sample, byte for byte",
                gpu.bindless
            );
            eprintln!(
                "bindless={}: scale {scale}: implicit read identical over {SIZE}x{SIZE}",
                gpu.bindless
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Phase E2: tile feedback. A recording program (here a compute reader; in the engine a kind's low
// resolution feedback pass) names the tiles its reads reach in the feedback buffer's request bitmap;
// the host reads the bitmap back and asks the pool for them.
// ---------------------------------------------------------------------------

impl Harness<'_> {
    /// The id words and the request bitmap back to their reset value (all ones).
    fn clear_feedback(&self) {
        let words = self.demand_ids + TILE_REQUEST_WORDS as usize;
        self.gpu
            .queue
            .write_buffer(&self.demand, 0, &vec![0xFF; words * 4]);
    }

    /// Where the request bitmap starts in the feedback buffer, in bytes.
    fn region_offset(&self) -> u64 {
        self.demand_ids as u64 * 4
    }

    /// The page-table words the bitmap names (read straight from the buffer: no ring).
    fn requested(&self, prefix_words: u32) -> Vec<u32> {
        let bytes = u64::from(prefix_words) * 4;
        let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.demand, self.region_offset(), &readback, 0, bytes);
        self.gpu.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let region: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&data).to_vec();
        let mut out = Vec::new();
        requested_words(&region, &mut out);
        out
    }
}

/// The table word of tile `(tx, ty)` of `level` of the texture `id` holds in the pool of `tiles`.
fn tile_word(tiles: &TileDevice, id: TiledId, level: u32, tx: u32, ty: u32) -> u32 {
    id.0 * pulsar_scenedb::gpu::texture_entry::TILED_BASE_UNIT
        + tiles.layout(id).unwrap().tile_word(level, tx, ty)
}

#[test]
fn a_feedback_read_names_the_tiles_its_footprint_reaches_at_the_two_levels_it_blends() {
    both_modes(|gpu| {
        // 1024: own levels 0..4 with 8x8, 4x4, 2x2 and 1x1 tiles; the micro page from level 4.
        let scene = scene(gpu, 1024, TextureUse::Data, 8, 0);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let size = scene.size as f32;
        let words_in_use = scene.tiles.table_words_in_use().div_ceil(32);
        let word = |level, tx, ty| tile_word(&scene.tiles, scene.id, level, tx, ty);
        let query = |handle, uv: [f32; 2], lod: f32| {
            let (dx, dy) = isotropic(lod, size);
            Query { handle, uv, dx, dy }
        };
        let ask = |harness: &Harness, queries: &[Query], words_in_use| {
            harness.clear_feedback();
            harness.read(queries);
            harness.requested(words_in_use)
        };

        // Inside one tile at level 0.4: that tile of level 0 and its parent tile at level 1.
        let inside = ask(
            &harness,
            &[query(scene.tiled, [0.30, 0.55], 0.4)],
            words_in_use,
        );
        let mut expected = vec![word(0, 2, 4), word(1, 1, 2)];
        expected.sort_unstable();
        assert_eq!(inside, expected, "one footprint inside one tile");

        // A footprint box over a tile edge wants the tiles on both sides, at both levels.
        let straddling = ask(
            &harness,
            &[query(scene.tiled, [0.2504, 0.55], 0.0)],
            words_in_use,
        );
        let mut expected = vec![word(0, 1, 4), word(0, 2, 4), word(1, 0, 2), word(1, 1, 2)];
        expected.sort_unstable();
        assert_eq!(
            straddling, expected,
            "the box a sample stands for reaches the neighbouring tile"
        );

        // A corner: the box over two edges wants all four.
        let corner = ask(
            &harness,
            &[query(scene.tiled, [0.2504, 0.5003], 0.0)],
            words_in_use,
        );
        let level0: Vec<u32> = [(1, 3), (2, 3), (1, 4), (2, 4)]
            .iter()
            .map(|&(x, y)| word(0, x, y))
            .collect();
        for tile in &level0 {
            assert!(
                corner.contains(tile),
                "the corner's four level 0 tiles are wanted: {corner:?}"
            );
        }

        // A level the micro page holds asks for nothing: the micro page is resident; and the last own level
        // blends with the micro page, so only its own tile is named.
        let tail = ask(
            &harness,
            &[query(scene.tiled, [0.4, 0.4], 5.0)],
            words_in_use,
        );
        assert!(
            tail.is_empty(),
            "levels in the micro page need no tile: {tail:?}"
        );
        let last_own = ask(
            &harness,
            &[query(scene.tiled, [0.4, 0.4], 3.5)],
            words_in_use,
        );
        assert_eq!(
            last_own,
            vec![word(3, 0, 0)],
            "level 3 is the last own level, level 4 is the micro page"
        );

        // A whole texture is not a tiled one: its reads name no tile, and a texture that asked for nothing
        // leaves the bitmap untouched.
        let whole = ask(
            &harness,
            &[query(scene.whole, [0.3, 0.5], 0.0)],
            words_in_use,
        );
        assert!(
            whole.is_empty(),
            "a whole texture asks for no tiles: {whole:?}"
        );
        eprintln!(
            "bindless={}: measured_tile_feedback_bits={} (exact sets asserted)",
            gpu.bindless,
            inside.len() + straddling.len()
        );
    });
}

#[test]
fn what_the_feedback_asked_for_arrives_and_sharpens_the_pixel() {
    both_modes(|gpu| {
        let mut scene = scene(gpu, 1024, TextureUse::Data, 8, 0);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let grid = uv_grid(6);
        let (dx, dy) = isotropic(0.0, scene.size as f32);
        let queries = |handle| -> Vec<Query> {
            grid.iter()
                .map(|&uv| Query { handle, uv, dx, dy })
                .collect()
        };
        let sharp = harness.read(&queries(scene.whole));

        // Only the micro page is resident: the read is blurry. It asks for what it needs.
        let blurry = harness.read(&queries(scene.tiled));
        harness.clear_feedback();
        harness.read(&queries(scene.tiled));
        let words = harness.requested(scene.tiles.table_words_in_use().div_ceil(32));
        assert!(!words.is_empty());
        let report = scene.tiles.request_words(&words, 100);
        assert_eq!(
            report.ignored, 0,
            "every word the feedback named is a tile of a texture of the pool"
        );
        assert!(report.wanted >= grid.len() / 2, "{report:?}");
        let advanced = scene.tiles.advance_and_wait(&gpu.queue, unlimited(), 101);
        assert!(advanced.pool.pages_written >= 1);

        let sharpened = harness.read(&queries(scene.tiled));
        let (mut before, mut after) = (0.0f32, 0.0f32);
        for i in 0..grid.len() {
            before = before.max(worst(&blurry[i].shared, &sharp[i].shared));
            after = after.max(worst(&sharpened[i].shared, &sharp[i].shared));
        }
        eprintln!(
            "bindless={}: measured_feedback_driven_diff_before={before:.4} after={after:.5}",
            gpu.bindless
        );
        assert!(
            before > 0.05,
            "the test texture differs between its levels: {before}"
        );
        assert!(
            after < ISOTROPIC_TOLERANCE,
            "the tiles the feedback named are the ones the read needs: {after}"
        );

        // The next measurement names the same tiles, now resident: they are refreshed, nothing new is wanted.
        harness.clear_feedback();
        harness.read(&queries(scene.tiled));
        let again = harness.requested(scene.tiles.table_words_in_use().div_ceil(32));
        let report = scene.tiles.request_words(&again, 200);
        assert_eq!((report.wanted, report.ignored), (0, 0), "{report:?}");
        assert!(report.resident >= 1);
    });
}

#[test]
fn the_host_ring_copies_the_bitmap_a_frame_late_and_resets_it() {
    use engine_backend::scene::texture_demand_feedback::{
        DemandEncoding, TextureDemandFeedback, TileRegion,
    };
    both_modes(|gpu| {
        let scene = scene(gpu, 1024, TextureUse::Data, 8, 0);
        let mut harness = Harness::new(gpu);
        harness.sync(&scene.store);
        let (dx, dy) = isotropic(0.0, scene.size as f32);
        let queries = [Query {
            handle: scene.tiled,
            uv: [0.30, 0.55],
            dx,
            dy,
        }];
        let encoding = DemandEncoding {
            unseen: helio_mats::TEXTURE_DEMAND_UNSEEN,
            vacant: helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
            bias: helio_mats::TEXTURE_DEMAND_BIAS,
        };
        let mut feedback = TextureDemandFeedback::new("test tile readback", encoding);
        let region = TileRegion {
            offset: harness.region_offset(),
            words: scene.tiles.table_words_in_use().div_ceil(32),
        };
        let record = |feedback: &mut TextureDemandFeedback| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            assert!(feedback.record_with_tiles(
                &gpu.device,
                &mut encoder,
                &harness.demand,
                4,
                Some(region)
            ));
            gpu.queue.submit([encoder.finish()]);
            feedback.after_submit();
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        };
        harness.clear_feedback();
        harness.read(&queries);
        // The frame's measurement is copied and the bitmap reset for the next.
        record(&mut feedback);
        let first = feedback
            .poll_tile_requests()
            .expect("a finished copy")
            .to_vec();
        let expected = {
            let word = |level, tx, ty| tile_word(&scene.tiles, scene.id, level, tx, ty);
            let mut tiles = vec![word(0, 2, 4), word(1, 1, 2)];
            tiles.sort_unstable();
            tiles
        };
        assert_eq!(first, expected);
        // Nothing drew since: the reset bitmap copies as nothing wanted (not as the old measurement).
        record(&mut feedback);
        let second = feedback.poll_tile_requests().expect("a finished copy");
        assert!(
            second.is_empty(),
            "the bitmap was reset by the copy: {second:?}"
        );
        // The id words were reset to unseen as before.
        let ids = feedback.poll().expect("the id words were copied too");
        assert!(ids.is_empty(), "a tiled read writes no id word: {ids:?}");
    });
}
