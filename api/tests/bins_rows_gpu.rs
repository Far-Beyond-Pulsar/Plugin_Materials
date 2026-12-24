//! The points' bins past one row of workgroups: a dispatch wraps at
//! `MATERIAL_ROW_GROUPS` (32768) workgroups of 64 points, 2,097,152 points,
//! and a 2560x1440 picture has 3,686,400. Every point takes a place in its
//! program's list, once. Skipped without a GPU.
#![cfg(feature = "gpu")]

use std::future::Future;
use std::task::{Context, Poll, Waker};

const ROW_GROUPS: u32 = 32768;
const BINS: u64 = 64;
const BIN_WORDS: u64 = 8;

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(out) = future.as_mut().poll(&mut cx) {
            return out;
        }
        std::thread::yield_now();
    }
}

fn read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u32> {
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("the readback maps"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device finishes");
    let words = buffer
        .slice(..)
        .get_mapped_range()
        .expect("the readback is mapped");
    bytemuck::cast_slice(&words).to_vec()
}

/// The bins' words and lists of `points` points, point `i` of program
/// `i % 5`, every seventh of none.
fn bin(points: u32) -> Option<(Vec<u32>, Vec<u32>)> {
    let instance = wgpu::Instance::default();
    let adapter = block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    let source = format!(
        "{}\nfn material_point_count() -> u32 {{ return {points}u; }}\n\
         fn material_point_program(i: u32) -> u32 {{\n\
             return select(i % 5u, MATERIAL_POINT_NONE, i % 7u == 0u);\n}}\n{}",
        include_str!("../shaders/material_bin_layout.wgsl"),
        include_str!("../shaders/material_bins.wgsl"),
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bins"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, true),
            entry(1, false),
            entry(2, false),
            entry(3, false),
            entry(4, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&empty), Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = |entry_point| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let buffer = |words: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: words * 4,
            usage,
            mapped_at_creation: false,
        })
    };
    use wgpu::BufferUsages as U;
    let remap = buffer(5, U::STORAGE | U::COPY_DST);
    queue.write_buffer(&remap, 0, bytemuck::cast_slice(&[0u32, 1, 2, 3, 4]));
    let bins = buffer(BINS * BIN_WORDS, U::STORAGE | U::COPY_SRC);
    let ranks = buffer(u64::from(points), U::STORAGE);
    let counters = buffer(BINS, U::STORAGE);
    let list = buffer(u64::from(points), U::STORAGE | U::COPY_SRC);
    let binds = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[&remap, &bins, &ranks, &counters, &list]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    });
    let bins_back = buffer(BINS * BIN_WORDS, U::MAP_READ | U::COPY_DST);
    let list_back = buffer(u64::from(points), U::MAP_READ | U::COPY_DST);
    let groups = points.div_ceil(64);
    let mut encoder = device.create_command_encoder(&Default::default());
    for (entry, x, y) in [
        (
            "material_bin_count",
            groups.min(ROW_GROUPS),
            groups.div_ceil(ROW_GROUPS),
        ),
        ("material_bin_offsets", 1, 1),
        (
            "material_bin_scatter",
            groups.min(ROW_GROUPS),
            groups.div_ceil(ROW_GROUPS),
        ),
    ] {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline(entry));
        pass.set_bind_group(1, &binds, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    encoder.copy_buffer_to_buffer(&bins, 0, &bins_back, 0, bins.size());
    encoder.copy_buffer_to_buffer(&list, 0, &list_back, 0, list.size());
    queue.submit([encoder.finish()]);
    Some((read(&device, &bins_back), read(&device, &list_back)))
}

#[test]
fn every_point_is_binned_once_past_one_row_of_workgroups() {
    for points in [
        1000,
        ROW_GROUPS * 64,
        ROW_GROUPS * 64 + 1,
        2560 * 1440,
        3840 * 2160,
    ] {
        let Some((bins, list)) = bin(points) else {
            eprintln!("no GPU: skipped");
            return;
        };
        let mut seen = vec![false; points as usize];
        for k in 0..5u32 {
            let at = k as usize * BIN_WORDS as usize;
            let (offset, count) = (bins[at + 3] as usize, bins[at + 4] as usize);
            for &point in &list[offset..offset + count] {
                assert_eq!(
                    point % 5,
                    k,
                    "{points} points: {point} is in program {k}'s list"
                );
                assert!(
                    !std::mem::replace(&mut seen[point as usize], true),
                    "{points} points: {point} is listed twice"
                );
            }
        }
        let missing = (0..points).find(|p| (p % 7 != 0) != seen[*p as usize]);
        assert_eq!(
            missing, None,
            "{points} points: a point is missing, or binned with no program"
        );
    }
}
