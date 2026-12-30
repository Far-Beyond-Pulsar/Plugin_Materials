//! Specular anti-aliasing over the G-buffer (`screen_specular_aa.wgsl`): the
//! widening for what a triangle's own derivatives cannot see, off unless the
//! project turns it on.

use helio_core::graph::ports::{Access, Io, Port, PortDecl, Ports, Texture};
use helio_core::{PassContext, PortReads, RenderPass, Result};
use helio_frame_api::gbuffer;
use helio_mats::SpecularAa;

/// The side of the kernels' workgroups (pixels).
const GROUP: u32 = 8;

#[derive(Clone, Copy)]
pub struct ScreenSpecularAaPorts {
    normal: Port<Texture>,
    orm: Port<Texture>,
    depth: Port<Texture>,
}

impl Ports for ScreenSpecularAaPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            normal: io.read(gbuffer::NORMAL.name, gbuffer::NORMAL),
            orm: io.modify(gbuffer::ORM.name, gbuffer::ORM, Access::StorageReadWrite),
            depth: io.read("depth", gbuffer::DEPTH),
        }
    }
}

pub struct ScreenSpecularAaPass {
    decls: Vec<PortDecl>,
    io: ScreenSpecularAaPorts,
    widen: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    widen_layout: wgpu::BindGroupLayout,
    apply_layout: wgpu::BindGroupLayout,
    widen_group: helio_core::CachedBindGroup,
    apply_group: helio_core::CachedBindGroup,
    /// The widened occlusion-roughness-metallic target, copied back (a texture
    /// cannot be read and written at once).
    widened: Option<((u32, u32), wgpu::TextureView)>,
}

fn shader_source() -> &'static str {
    include_str!("../shaders/screen_specular_aa.wgsl")
}

impl ScreenSpecularAaPass {
    pub fn new(device: &wgpu::Device, aa: SpecularAa) -> Self {
        let module = helio_core::shader::module_with(
            device,
            "Screen Specular AA",
            helio_core::include_wgsl!("../shaders/screen_specular_aa.wgsl"),
            &[helio_mats::SPECULAR_AA_SNIPPET],
        );
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let texture = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let sampled = texture(wgpu::TextureSampleType::Float { filterable: false });
        let storage = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: gbuffer::ORM_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let camera = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Screen Specular AA"),
                entries,
            })
        };
        let widen_layout = layout(&[
            entry(0, camera),
            entry(1, sampled),
            entry(2, texture(wgpu::TextureSampleType::Uint)),
            entry(3, sampled),
            entry(4, storage),
        ]);
        let apply_layout = layout(&[entry(5, sampled), entry(6, storage)]);
        let pipeline = |entry_point, layout: &wgpu::BindGroupLayout, constants: &[(&str, f64)]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Screen Specular AA"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            helio_core::shader::create_compute_pipeline(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Screen Specular AA"),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let widen = pipeline("widen", &widen_layout, &aa.constants());
        let apply = pipeline("copy_back", &apply_layout, &[]);
        let (decls, io) = ScreenSpecularAaPorts::declared(Vec::new());
        Self {
            decls,
            io,
            widen,
            apply,
            widen_layout,
            apply_layout,
            widen_group: Default::default(),
            apply_group: Default::default(),
            widened: None,
        }
    }
}

impl RenderPass for ScreenSpecularAaPass {
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn name(&self) -> &'static str {
        "ScreenSpecularAa"
    }

    fn execute(&mut self, ctx: &mut PassContext) -> Result<()> {
        let size = (ctx.width.max(1), ctx.height.max(1));
        if self.widened.as_ref().is_none_or(|(held, _)| *held != size) {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Screen Specular AA"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: gbuffer::ORM_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.widened = Some((size, texture.create_view(&Default::default())));
            self.widen_group.clear();
            self.apply_group.clear();
        }
        let depth = ctx.view(self.io.depth);
        let normal = ctx.view(self.io.normal);
        let orm = ctx.view(self.io.orm);
        let (_, widened) = self.widened.as_ref().expect("made above");
        fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        self.widen_group.get_or_create(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Screen Specular AA widen"),
                layout: &self.widen_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ctx.camera.as_entire_binding(),
                    },
                    view(1, &depth),
                    view(2, &normal),
                    view(3, &orm),
                    view(4, widened),
                ],
            },
        );
        self.apply_group.get_or_create(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("Screen Specular AA apply"),
                layout: &self.apply_layout,
                entries: &[view(5, widened), view(6, &orm)],
            },
        );
        let groups = (size.0.div_ceil(GROUP), size.1.div_ceil(GROUP));
        for (label, pipeline, group) in [
            ("ScreenSpecularAaWiden", &self.widen, &self.widen_group),
            ("ScreenSpecularAaApply", &self.apply, &self.apply_group),
        ] {
            let mut cmds = ctx.graphics_cmds();
            // The graph times the whole pass; the two dispatches get a row
            // each under it.
            ctx.begin_gpu_scope(&mut cmds, label);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, group.get().expect("made above"), &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            ctx.end_gpu_scope(&mut cmds, label);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels as compiled (the prelude and the materials' specular
    /// anti-aliasing before them) are a valid module.
    #[test]
    fn the_shader_validates_with_its_snippets() {
        let source =
            helio_core::shader::resolve_with(shader_source(), &[helio_mats::SPECULAR_AA_SNIPPET]);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{error:?}"));
    }

    /// The kernels over an 8x8 G-buffer whose columns have the normals
    /// `normals` at view depths `depths` (m), roughness 0.2 everywhere: the
    /// occlusion-roughness-metallic bytes of one row afterwards, or `None`
    /// without a GPU.
    fn widened_row(normals: [[f32; 3]; 8], depths: [f32; 8]) -> Option<[[u8; 4]; 8]> {
        const SIDE: u32 = 8;
        const NEAR: f32 = 0.1;
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).ok()?;
        let pass = ScreenSpecularAaPass::new(&device, SpecularAa::default());

        let size = wgpu::Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        };
        let texture = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let input = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let depth = texture(wgpu::TextureFormat::R32Float, input);
        let normal = texture(gbuffer::NORMAL_FORMAT, input);
        let orm = texture(
            gbuffer::ORM_FORMAT,
            input | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let widened = texture(
            gbuffer::ORM_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let write = |to: &wgpu::Texture, bytes: &[u8], texel: u32| {
            queue.write_texture(
                to.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIDE * texel),
                    rows_per_image: None,
                },
                size,
            );
        };
        let pixels = || (0..SIDE).flat_map(|_| 0..SIDE as usize);
        // A reversed infinite projection: depth = near / view depth.
        let z: Vec<f32> = pixels().map(|x| NEAR / depths[x]).collect();
        write(&depth, bytemuck::cast_slice(&z), 4);
        let n: Vec<u32> = pixels()
            .map(|x| helio_frame_api::rays::stream::pack_unit(normals[x]))
            .collect();
        write(&normal, bytemuck::cast_slice(&n), 4);
        let material: Vec<[u8; 4]> = pixels().map(|_| [200, 51, 128, 255]).collect();
        write(&orm, bytemuck::cast_slice(&material), 4);

        // Two `Camera`s of 400 bytes; only the first's `proj` is read.
        let mut cameras = [0.0f32; 200];
        let proj = &mut cameras[16..32];
        proj[0] = 1.0;
        proj[5] = 1.0;
        proj[11] = -1.0;
        proj[14] = NEAR;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let camera = buffer(
            800,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        queue.write_buffer(&camera, 0, bytemuck::cast_slice(&cameras));
        // Rows of a copy are 256 bytes apart at least.
        let readback = buffer(
            u64::from(SIDE) * 256,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let [depth, normal, orm_view, widened] =
            [&depth, &normal, &orm, &widened].map(|t| t.create_view(&Default::default()));
        fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            }
        }
        let group = |layout, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries,
            })
        };
        let widen = group(
            &pass.widen_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera.as_entire_binding(),
                },
                view(1, &depth),
                view(2, &normal),
                view(3, &orm_view),
                view(4, &widened),
            ],
        );
        let apply = group(&pass.apply_layout, &[view(5, &widened), view(6, &orm_view)]);
        let mut encoder = device.create_command_encoder(&Default::default());
        for (pipeline, bind) in [(&pass.widen, &widen), (&pass.apply, &apply)] {
            let mut compute = encoder.begin_compute_pass(&Default::default());
            compute.set_pipeline(pipeline);
            compute.set_bind_group(0, bind, &[]);
            compute.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_texture_to_buffer(
            orm.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("the readback maps"));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = readback.slice(..).get_mapped_range().unwrap();
        // A row in the middle: its neighbours above and below are on the image.
        Some(std::array::from_fn(|x| {
            std::array::from_fn(|c| mapped[4 * 256 + 4 * x + c])
        }))
    }

    /// A chamfer a pixel wide between two faces at right angles: the pixel on
    /// it faces neither neighbour, so it alone is widened. The faces beside
    /// it and a plain crease keep the roughness their material wrote. The same
    /// chamfer on an outline, with the sky or a far surface on one side, is
    /// widened too; a flat face on an outline is not.
    #[test]
    fn only_a_turn_within_a_pixel_is_widened() {
        const A: [f32; 3] = [0.0, 0.0, 1.0];
        const B: [f32; 3] = [
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            std::f32::consts::FRAC_1_SQRT_2,
        ];
        const C: [f32; 3] = [1.0, 0.0, 0.0];
        const MATERIAL: [u8; 4] = [200, 51, 128, 255];
        let flat = [10.0; 8];
        let Some(chamfer) = widened_row([A, A, A, B, C, C, C, C], flat) else {
            return;
        };
        for (x, texel) in chamfer.into_iter().enumerate() {
            if x == 3 {
                // A turn of 0.586 to either side: alpha squared 0.176,
                // roughness 0.647.
                assert!(texel[1].abs_diff(165) <= 1, "the chamfer: {texel:?}");
                assert_eq!(
                    [texel[0], texel[2], texel[3]],
                    [200, 128, 255],
                    "only roughness changes"
                );
            } else {
                assert_eq!(texel, MATERIAL, "column {x} beside the chamfer");
            }
        }
        let crease = widened_row([A, A, A, A, C, C, C, C], flat).expect("a GPU");
        assert_eq!(crease, [MATERIAL; 8], "a crease");
        // What is beyond the chamfer: a far surface, then the sky.
        for beyond in [100.0, f32::INFINITY] {
            let mut outline = flat;
            outline[4..].fill(beyond);
            let edge = widened_row([A, A, A, B, C, C, C, C], outline).expect("a GPU");
            for (x, texel) in edge.into_iter().enumerate() {
                if x == 3 {
                    assert!(texel[1].abs_diff(165) <= 1, "on an outline: {texel:?}");
                } else {
                    assert_eq!(texel, MATERIAL, "column {x} beside the outline");
                }
            }
            let face = widened_row([A, A, A, A, C, C, C, C], outline).expect("a GPU");
            assert_eq!(face, [MATERIAL; 8], "a flat face on an outline");
        }
    }
}
