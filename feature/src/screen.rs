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
        let sampled = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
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
            entry(2, sampled),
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
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group.get().expect("made above"), &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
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
}
