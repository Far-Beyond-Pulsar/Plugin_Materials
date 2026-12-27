//! Per-group anisotropy through the real shared read (`.agents/TEXTURE_STREAMING_NEXT_PLAN.md`,
//! item 3, phase D2): the entry's sampler class, and the three methods of
//! `helio_mats::sampling` (`global`, `gradient`, `classes`), on a GPU, in both binding modes.
//!
//! A steep plane (the footprint of a pixel is 16 texels along one axis and 1 across, turned by
//! an angle, so the hardware's anisotropic filter has real work to do) is read from a noise
//! texture with a full mip chain, and what each method returns for each sampler class is
//! compared with what a hardware sampler of that limit returns for the same texture:
//!
//! - `global` reads every texture with the project's sampler whatever its class says: pixels
//!   identical to a plain `textureSampleGrad` with the pixel's derivatives (the saved project
//!   with no key);
//! - `gradient`: one 16x sampler; a texture of class 2 (2x) reads like a hardware 2x sampler, within
//!   a MEASURED tolerance (printed), and visibly blurrier along the major axis than a 16x
//!   texture, by far more than that tolerance; class 5 reads as the 16x sampler; class 0 as the
//!   project's;
//! - `classes`: the class picks the project's sampler or the alternative: pixels identical to
//!   the hardware sampler it picks.
//!
//! Run: PULSAR_REQUIRE_GPU=1 cargo test --release -p materials_plugin --test texture_anisotropy -- --nocapture
//! Without an adapter a test skips (and says so), unless `PULSAR_REQUIRE_GPU=1`, which fails it.

use std::sync::Mutex;

use helio_mats::sampling::{AnisotropyMethod, SceneSampling};
use helio_mats::{MaterialBindingConfig, MaterialBindingMode};
use materials_plugin as _;

static DEVICE_CREATION: Mutex<()> = Mutex::new(());

const SIZE: u32 = 256;
const LEVELS: u32 = 9;
const TARGET: u32 = 64;
/// The project's anisotropy and the alternative sampler's.
const PROJECT: u32 = 8;
const ALTERNATIVE: u32 = 2;
/// The sampler classes of the four textures bound: the project's, 2x, 16x and 4x.
const CLASSES: [u32; 4] = [0, 2, 5, 3];
const GENERATION: u32 = 1;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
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
        eprintln!("texture anisotropy: no adapter for bindless={bindless}; skipped");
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
    eprintln!("[gpu-test] texture anisotropy: ran, bindless={bindless}");
    Some(Gpu { device, queue })
}

/// The noise texture's levels, each the box filter of the one above (what a mip chain is).
fn noise_levels() -> Vec<(u32, Vec<u8>)> {
    let mut seed = 0x2545F491u32;
    let mut level: Vec<[f32; 4]> = (0..SIZE * SIZE)
        .map(|_| {
            let mut texel = [0.0; 4];
            for channel in texel.iter_mut().take(3) {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *channel = (seed >> 24) as f32 / 255.0;
            }
            texel[3] = 1.0;
            texel
        })
        .collect();
    let mut side = SIZE;
    let mut levels = Vec::new();
    for _ in 0..LEVELS {
        levels.push((
            side,
            level
                .iter()
                .flat_map(|t| t.map(|c| (c * 255.0 + 0.5) as u8))
                .collect(),
        ));
        if side == 1 {
            break;
        }
        let next = side / 2;
        level = (0..next * next)
            .map(|index| {
                let (x, y) = ((index % next) as usize * 2, (index / next) as usize * 2);
                let mut sum = [0.0; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let t = level[(y + dy) * side as usize + x + dx];
                    for c in 0..4 {
                        sum[c] += t[c] * 0.25;
                    }
                }
                sum
            })
            .collect();
        side = next;
    }
    levels
}

fn sampler(gpu: &Gpu, anisotropy: u32) -> wgpu::Sampler {
    gpu.device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: anisotropy as u16,
        ..Default::default()
    })
}

/// The program: a fullscreen triangle whose uv is the plane (`major` texels... see `angle`),
/// four entry points that read the textures through the shared function, four that read the
/// same slots with a plain `textureSampleGrad` of the pixel's derivatives: what the shared
/// function reads with. A `textureSample` is not the reference, as a device may filter it
/// by other derivatives than the ones `dpdx` gives (a software rasterizer: one set a quad).
fn program(angle: f32) -> String {
    let (s, c) = angle.sin_cos();
    // uv = R(angle) * (x * 16, y * 1) over the target: a pixel is 16 / TARGET of the texture
    // across the major axis (16 texels of a 256 texture... times the size, see the harness)
    let mut text = format!(
        r#"
enable wgpu_binding_array;
//!use texture_demand
//!use scene_texture_table
//!declare scene_texture_table(0, 0)
struct VOut {{ @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }}
@vertex fn vs(@builtin(vertex_index) index: u32) -> VOut {{
    let corner = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: VOut;
    out.position = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
    let plane = vec2<f32>(corner.x * 16.0, corner.y * 1.0);
    out.uv = vec2<f32>(plane.x * {c} - plane.y * {s}, plane.x * {s} + plane.y * {c});
    return out;
}}
fn handle_of(vid: u32) -> u32 {{ return vid | ({GENERATION}u << 24u); }}
"#
    );
    for (index, _) in CLASSES.iter().enumerate() {
        let vid = index as u32 + 1;
        text.push_str(&format!(
            "@fragment fn shared_{index}(input: VOut) -> @location(0) vec4<f32> {{ return scene_texture_sample(handle_of({vid}u), input.uv); }}\n\
             @fragment fn plain_{index}(input: VOut) -> @location(0) vec4<f32> {{ return scene_texture_slot_read_grad({vid}u, input.uv, dpdx(input.uv), dpdy(input.uv)); }}\n"
        ));
    }
    text
}

struct Run<'a> {
    gpu: &'a Gpu,
    config: MaterialBindingConfig,
    sampling: SceneSampling,
    first: wgpu::Sampler,
    alt: Option<wgpu::Sampler>,
    entries: wgpu::Buffer,
    views: Vec<wgpu::TextureView>,
    module: wgpu::ShaderModule,
    layout_group: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
}

impl<'a> Run<'a> {
    fn new(
        gpu: &'a Gpu,
        mode: MaterialBindingMode,
        sampling: SceneSampling,
        first_anisotropy: u32,
        angle: f32,
        textures: &[wgpu::Texture],
    ) -> Self {
        let config = MaterialBindingConfig {
            mode,
            max_textures: textures.len() + 1,
        };
        let frag = wgpu::ShaderStages::FRAGMENT;
        let mut layout_entries = Vec::new();
        config.append_layout_entries_sampled(&sampling, &mut layout_entries, 0, frag);
        let layout_group = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &layout_entries,
            });
        let pipeline_layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout_group)],
                immediate_size: 0,
            });
        // Slot 0 is the fallback; vid k names physical slot k.
        let fallback = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let views: Vec<wgpu::TextureView> = std::iter::once(&fallback)
            .chain(textures)
            .map(|t| t.create_view(&Default::default()))
            .collect();
        let mut words = vec![0u32; 2 * (CLASSES.len() + 1)];
        for (index, class) in CLASSES.iter().enumerate() {
            words[2 * (index + 1)] = (index as u32 + 1) | (GENERATION << 16) | (class << 24);
        }
        let entries = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&entries, 0, bytemuck::cast_slice(&words));
        let first = sampler(gpu, first_anisotropy);
        let alt = (sampling.extra_samplers() == 1).then(|| sampler(gpu, sampling.alternative));
        let source = config.lower_scene_texture_table_sampled(
            &sampling,
            &helio_mats::without_texture_demand(&program(angle)),
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("anisotropy"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
        let mut bind_entries = Vec::new();
        let samplers: Vec<&wgpu::Sampler> = std::iter::once(&first).chain(alt.as_ref()).collect();
        let graph_textures = helio_mats::create_empty_graph_textures(&gpu.device);
        config.append_bind_group_entries_sampled(
            &sampling,
            &mut bind_entries,
            0,
            &view_refs,
            samplers,
            &entries,
            &graph_textures,
        );
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout_group,
            entries: &bind_entries,
        });
        Self {
            gpu,
            config,
            sampling,
            first,
            alt,
            entries,
            views,
            module,
            layout_group,
            group,
            pipeline_layout,
        }
    }

    /// The target after `entry_point` drew: luma of every pixel, 0 to 1.
    fn render(&self, entry_point: &str) -> Vec<f32> {
        let device = &self.gpu.device;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: TARGET,
                height: TARGET,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(TARGET * TARGET * 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let view = target.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            pass.set_bind_group(0, &self.group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(TARGET * 4),
                    rows_per_image: Some(TARGET),
                },
            },
            wgpu::Extent3d {
                width: TARGET,
                height: TARGET,
                depth_or_array_layers: 1,
            },
        );
        self.gpu.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let luma = data
            .chunks_exact(4)
            .map(|p| {
                (0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
                    / 255.0
            })
            .collect();
        drop(data);
        readback.unmap();
        luma
    }
}

fn textures(gpu: &Gpu) -> Vec<wgpu::Texture> {
    let levels = noise_levels();
    (0..CLASSES.len())
        .map(|_| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("noise"),
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            for (level, (side, data)) in levels.iter().enumerate() {
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(side * 4),
                        rows_per_image: Some(*side),
                    },
                    wgpu::Extent3d {
                        width: *side,
                        height: *side,
                        depth_or_array_layers: 1,
                    },
                );
            }
            texture
        })
        .collect()
}

fn mean_abs_difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32
}

/// The standard deviation of the pixels: how much texture detail survived the filter.
fn contrast(pixels: &[f32]) -> f32 {
    let mean = pixels.iter().sum::<f32>() / pixels.len() as f32;
    (pixels.iter().map(|p| (p - mean).powi(2)).sum::<f32>() / pixels.len() as f32).sqrt()
}

const MODES: [(MaterialBindingMode, bool); 2] = [
    (MaterialBindingMode::BindingArray, true),
    (MaterialBindingMode::Expanded, false),
];
const ANGLES: [f32; 3] = [0.0, 0.5, 1.2];

fn sampling(method: AnisotropyMethod) -> SceneSampling {
    SceneSampling {
        method,
        project: PROJECT,
        alternative: ALTERNATIVE,
        anisotropic_demand: false,
    }
}

/// A project with no key: the global method reads every texture with the project's sampler
/// whatever its class says, pixel for pixel what a plain read with the pixel's derivatives
/// returns.
#[test]
fn global_reads_every_texture_with_the_projects_sampler() {
    for (mode, bindless) in MODES {
        let Some(gpu) = gpu(bindless) else { continue };
        let textures = textures(&gpu);
        for angle in ANGLES {
            let run = Run::new(
                &gpu,
                mode,
                sampling(AnisotropyMethod::Global),
                PROJECT,
                angle,
                &textures,
            );
            for index in 0..CLASSES.len() {
                let shared = run.render(&format!("shared_{index}"));
                let plain = run.render(&format!("plain_{index}"));
                assert_eq!(
                    shared, plain,
                    "{mode:?} angle {angle} class {}: global must not change a pixel",
                    CLASSES[index]
                );
            }
        }
    }
}

/// The gradient method against hardware samplers of each limit, and the worst error in all
/// the planes tested (printed: the measured tolerance).
#[test]
fn gradient_limits_the_footprint_like_a_hardware_sampler_of_that_limit() {
    let mut worst = 0.0f32;
    for (mode, bindless) in MODES {
        let Some(gpu) = gpu(bindless) else { continue };
        let textures = textures(&gpu);
        for angle in ANGLES {
            let gradient = Run::new(
                &gpu,
                mode,
                sampling(AnisotropyMethod::Gradient),
                16,
                angle,
                &textures,
            );
            // The references: the same plane read by hardware samplers of 8 (the project's),
            // 2, 16 and 4.
            let hardware = |limit: u32| {
                Run::new(
                    &gpu,
                    mode,
                    sampling(AnisotropyMethod::Global),
                    limit,
                    angle,
                    &textures,
                )
                .render("plain_0")
            };
            let by_limit = [(0usize, PROJECT), (1, 2), (2, 16), (3, 4)];
            let blurry = hardware(2);
            let sharp = hardware(16);
            let signal = mean_abs_difference(&blurry, &sharp);
            for (index, limit) in by_limit {
                let got = gradient.render(&format!("shared_{index}"));
                let want = hardware(limit);
                let error = mean_abs_difference(&got, &want);
                worst = worst.max(error);
                eprintln!(
                    "{mode:?} angle {angle:.1}: class {} (limit {limit}x): gradient vs hardware {limit}x mean error {error:.5}; (hardware 2x vs 16x differ by {signal:.5}); contrast {:.4} vs {:.4}",
                    CLASSES[index],
                    contrast(&got),
                    contrast(&want),
                );
                assert!(
                    error < 0.0015 && error < signal * 0.25,
                    "{mode:?} angle {angle} limit {limit}: error {error} against a signal of {signal}"
                );
            }
            // The group asking 2x is blurrier than the 16x one, by far more than the error:
            // 2x keeps more of the noise's contrast across the minor axis...
            let two = gradient.render("shared_1");
            let sixteen = gradient.render("shared_2");
            assert!(
                mean_abs_difference(&two, &sixteen) > 4.0 * worst.max(0.001),
                "{mode:?} angle {angle}: the 2x group must differ from the 16x group by more than the method's error"
            );
            assert_ne!(contrast(&two), contrast(&sixteen), "{mode:?} angle {angle}");
        }
    }
    eprintln!(
        "gradient method, worst mean error against a hardware sampler of the same limit: {worst:.5} (luma 0..1)"
    );
}

/// The classes method: the class picks the project's sampler or the alternative, and the pixels
/// are exactly the hardware sampler's.
#[test]
fn classes_pick_one_of_two_samplers() {
    for (mode, bindless) in MODES {
        let Some(gpu) = gpu(bindless) else { continue };
        let textures = textures(&gpu);
        for angle in ANGLES {
            let classes = Run::new(
                &gpu,
                mode,
                sampling(AnisotropyMethod::Classes),
                PROJECT,
                angle,
                &textures,
            );
            let project = Run::new(
                &gpu,
                mode,
                sampling(AnisotropyMethod::Global),
                PROJECT,
                angle,
                &textures,
            )
            .render("plain_0");
            let alternative = Run::new(
                &gpu,
                mode,
                sampling(AnisotropyMethod::Global),
                ALTERNATIVE,
                angle,
                &textures,
            )
            .render("plain_0");
            let mask = sampling(AnisotropyMethod::Classes).alternative_mask();
            for index in 0..CLASSES.len() {
                let got = classes.render(&format!("shared_{index}"));
                let alt = mask >> CLASSES[index] & 1 == 1;
                let want = if alt { &alternative } else { &project };
                let error = mean_abs_difference(&got, want);
                eprintln!(
                    "{mode:?} angle {angle:.1}: class {} -> {}: error {error:.6}",
                    CLASSES[index],
                    if alt { "alternative" } else { "project" }
                );
                assert!(
                    error < 1e-6,
                    "{mode:?} class {} reads with its sampler: error {error}",
                    CLASSES[index]
                );
            }
            assert_eq!(classes.sampling.method, AnisotropyMethod::Classes);
            let _ = (
                &classes.first,
                &classes.alt,
                &classes.entries,
                &classes.views,
                &classes.layout_group,
                &classes.config,
            );
        }
    }
}
