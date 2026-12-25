//! Virtual texture ids through the real read: a row holds a handle, the table's
//! entry buffer (kept in step with SceneDB's texture store from its change journal)
//! says which physical slot it is bound at, and `scene_texture_*` reads through both.
//!
//! What this proves, on a GPU, in both binding modes:
//! - a stale handle (its id was released, and maybe reused) reads the white fallback,
//!   never another texture, and so do a handle past the table and `NONE`;
//! - a texture that is evicted and comes back keeps its handle, so no row is touched,
//!   yet is bound in another physical slot, and every read in between is right;
//! - three hundred thousand ids over a handful of physical slots, the slots rotating
//!   between them, all read the texture their entry names;
//! - the journal drives the entry buffer with what changed only: the writes are
//!   counted, and a frame in which nothing changed writes nothing;
//! - the demand is by virtual id and absolute: a texture without video memory writes
//!   the vacant word, a bound one the level plus its first level, a stale handle nothing.
//!
//! Run: cargo test --release -p materials_plugin --test texture_entries -- --nocapture
//! Without an adapter a test skips (and says so), unless `PULSAR_REQUIRE_GPU=1`, which
//! fails it.

use std::collections::VecDeque;
use std::sync::Mutex;

use materials_plugin as _;
use pulsar_scenedb::gpu::TextureStore;
use pulsar_scenedb::gpu::texture_entry::{NONE_HANDLE, handle_generation, handle_id};

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const UNSEEN: u32 = helio_mats::TEXTURE_DEMAND_UNSEEN;
const BIAS: u32 = helio_mats::TEXTURE_DEMAND_BIAS as u32;
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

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
        eprintln!("texture entries: no adapter for bindless={bindless}; skipped");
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
    eprintln!("[gpu-test] texture entries: ran, bindless={bindless}");
    Some(Gpu {
        device,
        queue,
        bindless,
    })
}

/// A 4 x 4 texture of one colour (`rgba`, 8 bits each).
fn solid(gpu: &Gpu, rgba: [u8; 4]) -> wgpu::Texture {
    use wgpu::util::DeviceExt;
    gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some("solid"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &rgba.repeat(16),
    )
}

/// A 16 x 16 texture with five levels (nothing is read from it: its demand is).
fn mipped(gpu: &Gpu) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mipped"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 5,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn colour(rgba: [u8; 4]) -> [f32; 4] {
    rgba.map(|channel| f32::from(channel) / 255.0)
}

const READER: &str = r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
//!declare texture_demand(0, 0)
@group(0) @binding(RESULTS) var<storage, read_write> results: array<vec4<f32>>;
@group(0) @binding(HANDLES) var<storage, read> handles: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&handles) { return; }
    results[gid.x] = scene_texture_sample_level(handles[gid.x], vec2<f32>(0.5), LEVEL);
}
"#;

/// The reading harness over one table: a compute shader that reads each handle of a
/// list at its centre, noting the demand, and what came back.
struct Harness<'a> {
    gpu: &'a Gpu,
    config: helio_mats::MaterialBindingConfig,
    table: helio_mats::MaterialTextureTable,
    port: helio_mats::TextureDemandPort,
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
        let results = config.demand_binding(0) + 1;
        let handles = config.demand_binding(0) + 2;
        let source = READER
            .replace("RESULTS", &results.to_string())
            .replace("HANDLES", &handles.to_string())
            .replace("LEVEL", &format!("{level:?}"));
        let source = config.lower_scene_texture_table(&helio_mats::inline_texture_demand(&source));
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("texture entries reader"),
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
        entries.push(storage(results, false));
        entries.push(storage(handles, true));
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
            port,
            layout,
            pipeline,
        }
    }

    /// Brings the table in step with `store`.
    fn sync(&mut self, store: &TextureStore) -> helio_mats::TableSyncReport {
        self.table
            .sync(&self.gpu.device, &self.gpu.queue, store)
            .expect("the store fits the table")
    }

    fn reset_demand(&self) {
        let demand = self
            .port
            .buffer()
            .expect("the table published its demand buffer");
        let words = vec![UNSEEN; (demand.size() / 4) as usize];
        self.gpu
            .queue
            .write_buffer(&demand, 0, bytemuck::cast_slice(&words));
    }

    /// What each handle reads, and the demand words after the read.
    fn read(&self, handles: &[u32]) -> (Vec<[f32; 4]>, Vec<u32>) {
        let device = &self.gpu.device;
        let bindings = self.table.bindings();
        let make = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let results = make(
            "results",
            16 * handles.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let input = make(
            "handles",
            4 * handles.len() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        self.gpu
            .queue
            .write_buffer(&input, 0, bytemuck::cast_slice(handles));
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
        entries.push(wgpu::BindGroupEntry {
            binding: self.config.demand_binding(0) + 1,
            resource: results.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: self.config.demand_binding(0) + 2,
            resource: input.as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        });
        let result_readback = make(
            "results readback",
            results.size(),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let demand_readback = make(
            "demand readback",
            bindings.demand.size(),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((handles.len() as u32).div_ceil(64).max(1), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&results, 0, &result_readback, 0, results.size());
        encoder.copy_buffer_to_buffer(
            bindings.demand,
            0,
            &demand_readback,
            0,
            bindings.demand.size(),
        );
        self.gpu.queue.submit([encoder.finish()]);
        for buffer in [&result_readback, &demand_readback] {
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let floats = {
            let data = result_readback.slice(..).get_mapped_range().unwrap();
            let all: &[f32] = bytemuck::cast_slice(&data);
            all.chunks_exact(4)
                .map(|texel| [texel[0], texel[1], texel[2], texel[3]])
                .collect()
        };
        let words = {
            let data = demand_readback.slice(..).get_mapped_range().unwrap();
            bytemuck::cast_slice::<u8, u32>(&data).to_vec()
        };
        (floats, words)
    }
}

fn near(read: [f32; 4], expected: [f32; 4]) -> bool {
    read.iter()
        .zip(expected)
        .all(|(a, b)| (a - b).abs() < 2.0e-3)
}

fn both_modes(test: impl Fn(&Gpu)) {
    for bindless in [true, false] {
        if let Some(gpu) = gpu(bindless) {
            test(&gpu);
        }
    }
}

#[test]
fn a_stale_handle_reads_the_fallback_never_another_texture() {
    both_modes(|gpu| {
        let mut harness = Harness::new(gpu, 0.0);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        store.set_id_quarantine(2);
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        let a = store.register_shared(solid(gpu, red), 0).unwrap();
        let b = store.register_shared(solid(gpu, green), 0).unwrap();
        harness.sync(&store);
        let (read, _) = harness.read(&[a, b]);
        assert!(
            near(read[0], colour(red)) && near(read[1], colour(green)),
            "{read:?}"
        );

        // A is released: its handle is stale at once, and reads white, not the
        // texture that takes its physical slot.
        store.unregister(a).unwrap();
        let c = store.register_shared(solid(gpu, blue), 0).unwrap();
        assert_ne!(
            handle_id(c),
            handle_id(a),
            "the released id waits out its quarantine"
        );
        harness.sync(&store);
        let (read, _) = harness.read(&[a, b, c]);
        assert!(
            near(read[0], WHITE),
            "the stale handle reads the fallback: {:?}",
            read[0]
        );
        assert!(
            near(read[1], colour(green)) && near(read[2], colour(blue)),
            "{read:?}"
        );

        // The quarantine passes and the id is reused: the old handle still reads white,
        // and the new texture is read through its own handle.
        for _ in 0..3 {
            store.advance_uploads(
                &gpu.queue,
                pulsar_scenedb::gpu::UploadBudget {
                    bytes: 0,
                    time: None,
                },
                None,
            );
        }
        let d = store
            .register_shared(solid(gpu, [255, 255, 0, 255]), 0)
            .unwrap();
        assert_eq!(handle_id(d), handle_id(a), "the id is reused");
        assert_ne!(handle_generation(d), handle_generation(a));
        harness.sync(&store);
        let (read, _) = harness.read(&[a, d, NONE_HANDLE, 0x00FF_FFFE, 0]);
        assert!(
            near(read[0], WHITE),
            "a handle of the id's earlier life: {:?}",
            read[0]
        );
        assert!(near(read[1], colour([255, 255, 0, 255])), "{:?}", read[1]);
        assert!(near(read[2], WHITE), "NONE reads the fallback");
        assert!(
            near(read[3], WHITE),
            "an id past the table reads the fallback"
        );
        assert!(near(read[4], WHITE), "id 0 is the fallback");
    });
}

#[test]
fn an_evicted_texture_comes_back_under_the_same_handle_in_another_physical_slot() {
    both_modes(|gpu| {
        let mut harness = Harness::new(gpu, 0.0);
        // Seven textures bind at most: slot 0 is the fallback.
        let mut store = TextureStore::with_reserved_slots(8, 1);
        let colours: Vec<[u8; 4]> = (0..7)
            .map(|k| [30 * k as u8 + 10, 255 - 30 * k as u8, 90, 255])
            .collect();
        let textures: Vec<wgpu::Texture> = colours.iter().map(|rgba| solid(gpu, *rgba)).collect();
        let handles: Vec<u32> = textures
            .iter()
            .map(|t| store.register_shared(t.clone(), 0).unwrap())
            .collect();
        assert_eq!(store.physical_free(), 0, "the table is full");
        harness.sync(&store);
        let rows = handles.clone(); // what material rows hold: never rewritten below

        let physical_of =
            |store: &TextureStore, handle| store.entry(handle_id(handle)).unwrap().physical;
        let before = physical_of(&store, rows[3]);

        // Evict textures 3 and 4 and bind a new one: it takes a freed slot.
        store.vacate(rows[3]).unwrap();
        store.vacate(rows[4]).unwrap();
        let extra = store
            .register_shared(solid(gpu, [1, 2, 3, 255]), 0)
            .unwrap();
        harness.sync(&store);
        let (read, _) = harness.read(&rows);
        for (k, rgba) in colours.iter().enumerate() {
            let expected = if k == 3 || k == 4 {
                WHITE
            } else {
                colour(*rgba)
            };
            assert!(near(read[k], expected), "texture {k}: {:?}", read[k]);
        }
        assert!(near(harness.read(&[extra]).0[0], colour([1, 2, 3, 255])));

        // Texture 3 revives under its own handle: bound again, read right again, in a
        // slot that is not the one it had if the new texture took that one.
        store.vacate(extra).unwrap();
        store.replace(rows[3], textures[3].clone(), 0).unwrap();
        harness.sync(&store);
        assert_eq!(rows, handles, "no row was touched");
        let after = physical_of(&store, rows[3]);
        assert_ne!(after, 0, "bound again");
        eprintln!("texture 3: physical slot {before} before, {after} after");
        let (read, _) = harness.read(&rows);
        assert!(near(read[3], colour(colours[3])), "{:?}", read[3]);
        assert!(near(read[4], WHITE), "texture 4 is still evicted");

        // Rotate: every cycle vacates one and revives another, and every read of every
        // handle is the texture its entry names, or white where it holds none.
        let mut resident: Vec<bool> = (0..7).map(|k| k != 4).collect();
        for cycle in 0..40 {
            let (out, back) = (cycle % 7, (cycle * 3 + 1) % 7);
            if resident[out] {
                store.vacate(rows[out]).unwrap();
                resident[out] = false;
            }
            if !resident[back] {
                store
                    .replace(rows[back], textures[back].clone(), 0)
                    .unwrap();
                resident[back] = true;
            }
            harness.sync(&store);
            let (read, _) = harness.read(&rows);
            for k in 0..7 {
                let expected = if resident[k] {
                    colour(colours[k])
                } else {
                    WHITE
                };
                assert!(
                    near(read[k], expected),
                    "cycle {cycle}, texture {k}: {:?}",
                    read[k]
                );
            }
        }
        assert_eq!(rows, handles, "after forty rotations no row was touched");
    });
}

#[test]
fn three_hundred_thousand_ids_over_a_few_physical_slots_all_read_their_own_entry() {
    both_modes(|gpu| {
        let mut harness = Harness::new(gpu, 0.0);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        let colours: Vec<[u8; 4]> = (0..7)
            .map(|k| {
                [
                    20 + 30 * k as u8,
                    200 - 20 * k as u8,
                    40 + 10 * k as u8,
                    255,
                ]
            })
            .collect();
        let textures: Vec<wgpu::Texture> = colours.iter().map(|rgba| solid(gpu, *rgba)).collect();
        const IDS: usize = 300_000;
        // Each id is bound to one of seven textures; at most seven are bound at once, the
        // rest hold their id and no physical slot.
        let mut live: VecDeque<(u32, usize)> = VecDeque::new();
        let mut all: Vec<(u32, usize)> = Vec::with_capacity(IDS);
        let started = std::time::Instant::now();
        for i in 0..IDS {
            if live.len() == 7 {
                let (old, _) = live.pop_front().unwrap();
                store.vacate(old).unwrap();
            }
            let handle = store.register_shared(textures[i % 7].clone(), 0).unwrap();
            live.push_back((handle, i % 7));
            all.push((handle, i % 7));
            if i % 5_000 == 4_999 {
                harness.sync(&store);
            }
        }
        harness.sync(&store);
        eprintln!("{IDS} ids registered and synced in {:?}", started.elapsed());
        assert_eq!(store.ids_in_use() as usize, IDS);
        assert_eq!(store.slots_in_use(), 7);
        assert!(
            harness.table.entry_ids() > IDS,
            "the entry buffer grew with the ids"
        );
        let stats = harness.table.sync_stats();
        assert_eq!(
            stats.resyncs, 1,
            "the first sync only: every later one read the journal"
        );
        assert!(
            stats.writes < 2_000,
            "writes follow the changes, not the ids: {stats:?}"
        );

        // The seven live ids, then ids spread over the whole range (vacated: white), and a
        // handle whose generation is wrong.
        let mut probe: Vec<u32> = live.iter().map(|(handle, _)| *handle).collect();
        probe.extend(all.iter().step_by(97).map(|(handle, _)| *handle));
        probe.push(all[1234].0 ^ 0x0100_0000);
        let (read, _) = harness.read(&probe);
        for (position, handle) in probe.iter().enumerate() {
            let expected = match live.iter().find(|(h, _)| h == handle) {
                Some((_, colour_index)) => colour(colours[*colour_index]),
                None => WHITE,
            };
            assert!(
                near(read[position], expected),
                "handle {handle:#x}: {:?}",
                read[position]
            );
        }
    });
}

#[test]
fn the_journal_drives_the_entry_buffer_with_the_changes_only_and_an_idle_frame_writes_nothing() {
    both_modes(|gpu| {
        let mut harness = Harness::new(gpu, 0.0);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        let texture = solid(gpu, [9, 9, 9, 255]);
        // Plenty of ids, one physical slot in use.
        let handles: Vec<u32> = (0..2_000)
            .map(|_| {
                let handle = store.register_shared(texture.clone(), 0).unwrap();
                store.vacate(handle).unwrap();
                handle
            })
            .collect();
        let first = harness.sync(&store);
        assert!(first.resynced && first.writes == 1, "{first:?}");
        let baseline = harness.table.sync_stats();

        // A frame in which nothing changed: a thousand of them write nothing.
        for _ in 0..1_000 {
            assert_eq!(harness.sync(&store), helio_mats::TableSyncReport::default());
        }
        assert_eq!(
            harness.table.sync_stats(),
            baseline,
            "idle frames did no work at all"
        );

        // One entry changes: one write of one entry, no physical slot.
        store.set_sampler(handles[700], 2).unwrap();
        let one = harness.sync(&store);
        assert_eq!(
            (one.writes, one.entries, one.physical, one.resynced),
            (1, 1, 0, false),
            "{one:?}"
        );

        // Four entries in two runs: two writes.
        for id in [10usize, 11, 12, 1_500] {
            store.set_sampler(handles[id], 1).unwrap();
        }
        let runs = harness.sync(&store);
        assert_eq!((runs.writes, runs.entries), (2, 4), "{runs:?}");

        // A texture bound and another gone: their entries and their physical slots.
        store.replace(handles[40], texture.clone(), 0).unwrap();
        let bound = harness.sync(&store);
        assert_eq!(
            (bound.writes, bound.entries, bound.physical),
            (1, 1, 1),
            "{bound:?}"
        );
        let (read, _) = harness.read(&[handles[40], handles[41]]);
        assert!(
            near(read[0], colour([9, 9, 9, 255])) && near(read[1], WHITE),
            "{read:?}"
        );

        let stats = harness.table.sync_stats();
        assert_eq!(stats.resyncs, 1);
        assert_eq!(
            stats.writes - baseline.writes,
            4,
            "four writes for six changed entries: {stats:?}"
        );
    });
}

#[test]
fn demand_is_by_virtual_id_and_absolute() {
    both_modes(|gpu| {
        // Every handle is read at level 1 of the bound view.
        let mut harness = Harness::new(gpu, 1.0);
        let mut store = TextureStore::with_reserved_slots(8, 1);
        store.set_id_quarantine(1);
        // A texture that holds levels 3.. of its chain, one that was evicted, one released.
        let held = store.register_shared(mipped(gpu), 3).unwrap();
        let evicted = store.register_shared(mipped(gpu), 0).unwrap();
        let released = store.register_shared(mipped(gpu), 0).unwrap();
        store.vacate(evicted).unwrap();
        store.unregister(released).unwrap();
        let untouched = store.register_shared(mipped(gpu), 0).unwrap();
        harness.sync(&store);
        harness.reset_demand();
        let (_, words) = harness.read(&[held, evicted, released, NONE_HANDLE]);
        let word = |handle: u32| words[handle_id(handle) as usize];
        assert_eq!(
            word(held),
            BIAS + 3 + 1,
            "the level read of the view plus its first level, absolute"
        );
        assert_eq!(
            word(evicted),
            helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
            "named while it holds no video memory: the host brings it back"
        );
        assert_eq!(word(released), UNSEEN, "a stale handle records nothing");
        assert_eq!(word(untouched), UNSEEN, "an id no read named stays unseen");
        assert_eq!(words[0], UNSEEN, "the fallback id is never recorded");

        // The decode the host does, for those words.
        let mut out = Vec::new();
        engine_backend::scene::texture_demand_feedback::decode_demand(
            &words,
            engine_backend::scene::texture_demand_feedback::DemandEncoding {
                unseen: UNSEEN,
                vacant: helio_mats::TEXTURE_DEMAND_VACANT_NAMED,
                bias: helio_mats::TEXTURE_DEMAND_BIAS,
            },
            &mut out,
        );
        let wanted: Vec<(u32, u8)> = out
            .iter()
            .map(|entry| (entry.id, entry.needed_mip))
            .collect();
        assert_eq!(
            wanted,
            vec![(handle_id(held), 4), (handle_id(evicted), u8::MAX)]
        );
    });
}
