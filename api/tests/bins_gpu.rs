//! The program bins of a material evaluation on a device: more programs than bins, and
//! programs that lose their points and get them back. Each program paints its own number, so a
//! point evaluated by another program says so. Skips (passes) without an adapter.

use helio_mats::compute::{
    MaterialDispatch, MaterialKernel, MaterialKernels, MaterialPoints, MaterialProgram,
    MaterialPrograms, MAX_MATERIAL_BINS,
};
use helio_mats::RadiantTemplateRegistry;
use std::sync::Arc;

/// More than there are bins.
const PROGRAMS: u32 = 300;
const POINTS: u32 = 2 * PROGRAMS;
/// What the table-driven program's points read as: no program's number.
const TABLE: u32 = 0;
const NO_POINT: u32 = u32::MAX;

const KERNEL: MaterialKernel = MaterialKernel {
    label: "Bins test",
    program: "enable wgpu_binding_array;
//!use material_bin_layout
//!use material_dispatch
//!use frame_surface
//!use specular_aa
//!use material_row
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use material_gradients
@group(0) @binding(0) var<storage, read> points: array<u32>;
@group(0) @binding(1) var<storage, read_write> results: array<u32>;
@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
//!declare texture_demand(1, 2)
@compute @workgroup_size(64)
fn evaluate(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let point = material_dispatch_point(group, lane);
    if point.index == MATERIAL_POINT_NONE { return; }
    if !point.binned && (point.index >= arrayLength(&points) || points[point.index] == MATERIAL_POINT_NONE) { return; }
    let material = material_at(0u);
    let surface = radiant_eval_surface(material, material_texture_data(material, 0u), MaterialInput(
        vec4<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), 1.0,
        vec2<f32>(0.0), vec2<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u,
    ));
    // A program's red is above 1, the table's row's is not.
    results[point.index] = select(0u, u32(round(surface.albedo.r)) - 1u, surface.albedo.r > 1.5);
}
",
    entry: "evaluate",
    snippets: &[],
    points: "
@group(0) @binding(0) var<storage, read> points: array<u32>;
fn material_point_count() -> u32 { return arrayLength(&points); }
fn material_point_program(i: u32) -> u32 { return points[i]; }
",
    point_snippets: &[],
    variants: &[&[]],
};

struct Test {
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: Arc<MaterialKernels>,
    programs: MaterialPrograms,
    points: wgpu::Buffer,
    results: wgpu::Buffer,
    dispatch_args: wgpu::Buffer,
    kernel_group: wgpu::BindGroup,
    binning_group: wgpu::BindGroup,
}

impl Test {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            // The material table as the renderer binds it.
            required_features: adapter.features() & helio_mats::BINDLESS_MATERIAL_FEATURES,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;
        let buffer = |size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let points = buffer(u64::from(POINTS) * 4, storage);
        let results = buffer(
            u64::from(POINTS) * 4,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let dispatch_args = buffer(12, wgpu::BufferUsages::INDIRECT);
        let layout = |count: u32| {
            let entries: Vec<_> = (0..count)
                .map(|binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: binding == 0,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &entries,
            })
        };
        let group = |layout: &wgpu::BindGroupLayout, buffers: &[&wgpu::Buffer]| {
            let entries: Vec<_> = buffers
                .iter()
                .zip(0..)
                .map(|(buffer, binding)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            })
        };
        let (kernel_layout, binning_layout) = (layout(2), layout(1));
        let kernel_group = group(&kernel_layout, &[&points, &results]);
        let binning_group = group(&binning_layout, &[&points]);
        queue.write_buffer(
            &dispatch_args,
            0,
            bytemuck::cast_slice(&[POINTS.div_ceil(64), 1, 1]),
        );
        // A template a program, each only its colour (a graph's program would compile the
        // built-in surface around it, three hundred times).
        let mut templates = RadiantTemplateRegistry::new();
        let mut programs = MaterialPrograms::default();
        for number in 1..=PROGRAMS {
            let template = templates.register_str(
                &format!("bins test {number}"),
                format!(
                    "fn radiant_eval_surface(material: GpuMaterial, textures: MaterialTextureData, input: MaterialInput) -> SurfaceData {{
    var surface: SurfaceData;
    surface.albedo = vec4<f32>({number}.0 + 1.0, 0.0, 0.0, 1.0);
    return surface;
}}
"
                ),
            );
            programs.index(MaterialProgram {
                template,
                graph_hash: 0,
            });
        }
        let kernels = Arc::new(MaterialKernels::new(
            &device,
            &queue,
            Some(Arc::new(std::sync::RwLock::new(templates))),
            KERNEL,
            &kernel_layout,
            &binning_layout,
        ));
        // Asked for once, every program compiles.
        MaterialDispatch::new(&device, kernels.clone(), 0).set_programs(
            &device,
            Some(&programs),
            |_, _, _| {},
        );
        kernels.wait();
        Some(Self {
            device,
            queue,
            kernels,
            programs,
            points,
            results,
            dispatch_args,
            kernel_group,
            binning_group,
        })
    }

    /// One frame in which point `i` names program `named(i)`: what each point was painted.
    fn frame(&self, dispatch: &mut MaterialDispatch, named: impl Fn(u32) -> u32) -> Vec<u32> {
        let points: Vec<u32> = (0..POINTS).map(named).collect();
        self.queue
            .write_buffer(&self.points, 0, bytemuck::cast_slice(&points));
        self.queue
            .write_buffer(&self.results, 0, &vec![0xff; POINTS as usize * 4]);
        dispatch.set_programs(
            &self.device,
            Some(&self.programs),
            |buffer, offset, bytes| self.queue.write_buffer(buffer, offset, bytes),
        );
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: self.results.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        dispatch.record(
            &self.device,
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            MaterialPoints {
                capacity: u64::from(POINTS),
                kernel: &self.kernel_group,
                binning: &self.binning_group,
                dispatch: &self.dispatch_args,
            },
            None,
        );
        encoder.copy_buffer_to_buffer(&self.results, 0, &staging, 0, staging.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let view = staging.slice(..).get_mapped_range().expect("range");
        bytemuck::cast_slice(&view).to_vec()
    }

    /// Runs `named` until every point is painted by its own program; how many frames it took.
    fn settle(&self, dispatch: &mut MaterialDispatch, named: impl Fn(u32) -> u32 + Copy) -> u32 {
        for frame in 1..=6 {
            let painted = self.frame(dispatch, named);
            let mut own = true;
            for (i, painted) in (0..POINTS).zip(painted) {
                let want = named(i);
                // Never left without a surface: its own or the table's.
                assert!(
                    painted == want || (want != NO_POINT && painted == TABLE),
                    "point {i}: {painted}, want {want}"
                );
                own &= painted == want;
            }
            if own {
                return frame;
            }
        }
        panic!("some points kept the table's surface");
    }
}

#[test]
fn a_scene_may_have_more_programs_than_bins() {
    let Some(test) = Test::new() else { return };
    assert!(PROGRAMS as usize > MAX_MATERIAL_BINS);

    // Two hundred programs in view, wherever they are in the list: each point takes its own.
    for every in [false, true] {
        let mut dispatch = MaterialDispatch::new(&test.device, test.kernels.clone(), 0);
        if every {
            dispatch.bin_every_program();
        }
        test.settle(&mut dispatch, |i| 1 + i % 200);
        test.settle(&mut dispatch, |i| 101 + i % 200);
        // Every other point is none, the rest one program and the table's.
        let sparse = |i: u32| [NO_POINT, 7, NO_POINT, 0][i as usize % 4];
        test.settle(&mut dispatch, sparse);
        // Programs whose points went away get them back.
        test.settle(&mut dispatch, |_| NO_POINT);
        for _ in 0..4 {
            test.frame(&mut dispatch, |_| 0);
        }
        test.settle(&mut dispatch, |i| 1 + i % 200);
    }

    // More in view than bins: as many as there are bins take their own, no point is lost.
    let mut dispatch = MaterialDispatch::new(&test.device, test.kernels.clone(), 0);
    for _ in 0..4 {
        let painted = test.frame(&mut dispatch, |i| 1 + i % PROGRAMS);
        assert_eq!(dispatch.bin_count(), MAX_MATERIAL_BINS);
        let own = (0..POINTS)
            .filter(|&i| painted[i as usize] == 1 + i % PROGRAMS)
            .count();
        assert_eq!(own, 2 * (MAX_MATERIAL_BINS - 1));
        assert!(painted.iter().all(|&p| p <= PROGRAMS));
    }
}
