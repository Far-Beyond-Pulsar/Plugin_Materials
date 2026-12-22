//! Anisotropic texture demand (`texture_sampling.anisotropic_demand`): the
//! lowering puts the anisotropic footprint in the recording program only when
//! the setting asks for it, and the WGSL formula is the Rust one
//! (`helio_mats::sampling::demand_rho`), on a GPU.
//!
//! Without an adapter the GPU test skips (and says so), unless
//! `PULSAR_REQUIRE_GPU=1`, which fails it.

use helio_mats::sampling::{AnisotropyMethod, SceneSampling, demand_rho};
use helio_mats::{MaterialBindingConfig, MaterialBindingMode};
use materials_plugin as _;

const DEFAULT_RHO: &str = "return max(length(tx), length(ty));";

fn program() -> &'static str {
    "enable wgpu_binding_array;\n//!use texture_demand\n//!use scene_texture_table\n//!declare scene_texture_table(0, 0)\n"
}

#[test]
fn only_the_setting_changes_the_demand_footprint() {
    let off = SceneSampling::default();
    let on = SceneSampling {
        anisotropic_demand: true,
        ..off
    };
    for mode in [
        MaterialBindingMode::BindingArray,
        MaterialBindingMode::Expanded,
    ] {
        let config = MaterialBindingConfig {
            mode,
            max_textures: 4,
        };
        let plain = config.lower_scene_texture_table_sampled(&off, program());
        assert!(plain.contains(DEFAULT_RHO), "{mode:?}");
        assert!(!plain.contains("scene_texture_demand_limit"), "{mode:?}");
        for method in AnisotropyMethod::ALL {
            let sampling = SceneSampling { method, ..on };
            let source = config.lower_scene_texture_table_sampled(&sampling, program());
            assert!(!source.contains(DEFAULT_RHO), "{mode:?} {method:?}");
            assert!(
                source.contains("scene_texture_demand_limit"),
                "{mode:?} {method:?}"
            );
            assert_eq!(
                source.matches("fn scene_texture_demand_rho(").count(),
                1,
                "{mode:?} {method:?}"
            );
        }
    }
}

/// Footprints (the two derivatives in texels) across isotropic, stretched,
/// turned, sheared and degenerate shapes.
fn footprints() -> Vec<[f32; 4]> {
    let mut out = vec![
        [4.0, 0.0, 0.0, 4.0],
        [16.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 8.0, 0.0],
        [3.0, 1.0, 2.0, 5.0],
        [1.0e-4, 0.0, 0.0, 2.0e-6],
        [5.0e4, 1.0, 5.0e4, -1.0],
    ];
    for step in 0..12 {
        let (s, c) = (step as f32 * 0.27).sin_cos();
        out.push([32.0 * c, 32.0 * s, -2.0 * s, 2.0 * c]);
        out.push([32.0 * c - s, 32.0 * s + c, 32.0 * c + s, 32.0 * s - c]);
    }
    out
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let device = pollster::block_on(instance.request_adapter(&Default::default()))
        .ok()
        .and_then(|adapter| pollster::block_on(adapter.request_device(&Default::default())).ok());
    if device.is_none() {
        assert!(
            !std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1"),
            "PULSAR_REQUIRE_GPU=1 and no adapter"
        );
        eprintln!("anisotropic demand: no adapter; skipped");
    }
    device
}

#[test]
fn the_shader_formula_is_the_rust_one() {
    let Some((device, queue)) = device() else {
        return;
    };
    let footprints = footprints();
    // Every limit the sampler classes have (`gradient`: class 1 to 5; 0 the project's).
    let sampling = SceneSampling {
        method: AnisotropyMethod::Gradient,
        project: 8,
        alternative: 2,
        anisotropic_demand: true,
    };
    let classes = 6u32;
    let source = format!(
        "{}\n@group(0) @binding(0) var<storage, read> inputs: array<vec4<f32>>;\n\
         @group(0) @binding(1) var<storage, read_write> outputs: array<f32>;\n\
         @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n\
             let f = inputs[id.x];\n\
             outputs[id.y * arrayLength(&inputs) + id.x] = scene_texture_demand_rho(f.xy, f.zw, id.y);\n\
         }}\n",
        sampling.demand_wgsl()
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let count = footprints.len() as u32;
    let inputs = buffer(
        u64::from(count) * 16,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&inputs, 0, bytemuck::cast_slice(&footprints));
    let bytes = u64::from(count * classes) * 4;
    let outputs = buffer(
        bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let readback = buffer(
        bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: inputs.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: outputs.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count, classes, 1);
    }
    encoder.copy_buffer_to_buffer(&outputs, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = slice.get_mapped_range().expect("mapped");
    let values: &[f32] = bytemuck::cast_slice(&data);
    for class in 0..classes {
        for (index, f) in footprints.iter().enumerate() {
            let shader = values[(class * count) as usize + index];
            let host = demand_rho([f[0], f[1]], [f[2], f[3]], sampling.demand_limit(class));
            // A level is log2 of this: a hundredth of a level.
            assert!(
                (shader - host).abs() <= host * 0.007 + 1.0e-9,
                "class {class} footprint {f:?}: shader {shader}, host {host}"
            );
        }
    }
}
