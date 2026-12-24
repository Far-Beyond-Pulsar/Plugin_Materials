//! The materials' preview program: a material drawn on a preview mesh as the
//! engine's drawers draw it, for the editors that show one (the mesh viewer's
//! slots, the graph editor's preview and thumbnails).
//!
//! The graph is compiled by the materials' one compiler
//! ([`crate::graph_preview`]) and composed into the default material class's
//! template exactly as a drawer composes it (`RadiantTemplate::compose`), so
//! `radiant_eval_surface` produces the albedo, emissive and alpha the engine
//! would. The program is a drawer's: a vertex stage (position, normal, UV)
//! and a small fragment stage that lights the surface with the frame's BSDF
//! (`helio_frame_api::gbuffer::BSDF_SNIPPET`, the one every lighting model
//! evaluates) under a fixed studio: one directional light and a sky-to-ground
//! environment, so roughness, metallic, occlusion, specular and the normal
//! output read as they do in a level. Opacity is not drawn (opaque).

use crate::graph_preview::GraphPreview;

/// The viewer's program. The material table's bindings are declared as every
/// drawer declares them (group 1; the viewer binds only the textures, which
/// is all its stages read); the uniforms live in group 3.
const VIEWER_PROGRAM: &str = r#"
enable wgpu_binding_array;
//!use material_row
//!use specular_aa
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use frame_surface
//!use frame_bsdf

// The viewer's clock: its frame, and the time graph `time` nodes read (the
// template's `radiant_graph_time` reads `globals.time` from the tag below).
struct ViewerClock {
    frame: u32,
    time: f32, // RADIANT_GLOBALS_TIME
}
@group(0) @binding(1) var<uniform> globals: ViewerClock;

@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
//!declare texture_demand(1, 2)

struct ViewerUniforms {
    view_proj: mat4x4<f32>,
    render_mode: vec4<u32>,
    base_color: vec4<f32>,
};
@group(3) @binding(0) var<uniform> viewer_uniforms: ViewerUniforms;

struct ViewerVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) tex_coords: vec2<f32>,
};

@vertex fn viewer_vs(v: ViewerVertex) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = viewer_uniforms.view_proj * vec4<f32>(v.position, 1.0);
    out.world_position = v.position;
    out.world_normal = v.normal;
    out.tex_coords = v.uv;
    return out;
}

// Where the eye is, from the view-projection: the point whose clip x, y and w
// are 0 (three planes, rows 0, 1 and 3, meeting). `w` of the answer is 0 for
// a parallel projection, which has no such point.
fn viewer_eye() -> vec4<f32> {
    let rows = transpose(viewer_uniforms.view_proj);
    let a = rows[0];
    let b = rows[1];
    let c = rows[3];
    let det = dot(a.xyz, cross(b.xyz, c.xyz));
    if abs(det) < 1e-8 {
        return vec4<f32>(0.0);
    }
    let p = a.w * cross(b.xyz, c.xyz) + b.w * cross(c.xyz, a.xyz) + c.w * cross(a.xyz, b.xyz);
    return vec4<f32>(-p / det, 1.0);
}

// The studio's environment radiance toward `d`, blurred toward its mean as
// `roughness` grows.
fn viewer_environment(d: vec3<f32>, roughness: f32) -> vec3<f32> {
    let ground = vec3<f32>(0.10, 0.09, 0.08);
    let horizon = vec3<f32>(0.55, 0.57, 0.60);
    let zenith = vec3<f32>(0.30, 0.36, 0.46);
    let y = clamp(d.y, -1.0, 1.0);
    let sharp = select(mix(horizon, ground, smoothstep(0.0, 0.25, -y)), mix(horizon, zenith, smoothstep(0.0, 0.8, y)), y >= 0.0);
    let mean = mix(ground, mix(horizon, zenith, 0.5), y * 0.5 + 0.5);
    return mix(sharp, mean, clamp(roughness, 0.0, 1.0));
}

fn viewer_lit(surface: SurfaceData, n_geom: vec3<f32>, world_position: vec3<f32>) -> vec3<f32> {
    var s = surface;
    s.normal = normalize(s.normal);
    let eye = viewer_eye();
    var v = n_geom;
    if eye.w > 0.0 {
        v = normalize(eye.xyz - world_position);
    }
    let cos_o = clamp(dot(s.normal, v), 1e-4, 1.0);
    let light_dir = normalize(vec3<f32>(0.5, 1.0, 0.8));
    let direct = bsdf_eval(s, v, light_dir) * 2.4;
    let diffuse = bsdf_diffuse_reflectance(s, cos_o) * viewer_environment(s.normal, 1.0);
    let alpha = bsdf_alphas(s);
    let specular = bsdf_specular_reflectance(cos_o, sqrt(alpha.x * alpha.y), s.specular_f0)
        * viewer_environment(reflect(-v, s.normal), s.roughness);
    return direct + (diffuse + specular) * s.ao;
}

@fragment fn viewer_fs(input: VertexOutput) -> @location(0) vec4<f32> {
    var material: GpuMaterial;
    material.base_color = vec4<f32>(1.0);
    material.roughness_metallic = vec4<f32>(0.5, 0.0, 1.5, 1.0);
    var textures: MaterialTextureData;
    textures.base_color.texture_index = MATERIAL_NO_TEXTURE;
    textures.normal.texture_index = MATERIAL_NO_TEXTURE;
    textures.roughness_metallic.texture_index = MATERIAL_NO_TEXTURE;
    textures.emissive.texture_index = MATERIAL_NO_TEXTURE;
    textures.occlusion.texture_index = MATERIAL_NO_TEXTURE;
    textures.specular_color.texture_index = MATERIAL_NO_TEXTURE;
    textures.specular_weight.texture_index = MATERIAL_NO_TEXTURE;
    // The preview's vertices carry no tangent: the frame a normal map is read
    // on comes from the screen's derivatives, in the engine's convention
    // (`bitangent = cross(normal, tangent) * sign`, toward decreasing V).
    let n_geom = normalize(input.world_normal);
    let dp1 = dpdx(input.world_position);
    let dp2 = dpdy(input.world_position);
    let duv1 = dpdx(input.tex_coords);
    let duv2 = dpdy(input.tex_coords);
    let turn = sign(duv1.x * duv2.y - duv2.x * duv1.y);
    let tangent = (dp1 * duv2.y - dp2 * duv1.y) * turn;
    let up_image = (dp1 * duv2.x - dp2 * duv1.x) * turn;
    let bitangent_sign = select(1.0, -1.0, dot(cross(n_geom, tangent), up_image) < 0.0);
    let eye = viewer_eye();
    let surface = radiant_eval_surface(material, textures, MaterialInput(
        input.clip_position, input.world_position, input.world_normal,
        tangent, bitangent_sign, input.tex_coords, input.tex_coords,
        eye.xyz, globals.frame,
    ));

    var rgb = surface.albedo.rgb;
    if viewer_uniforms.render_mode.x == 0u {
        rgb = viewer_lit(surface, n_geom, input.world_position);
    }
    rgb = clamp(rgb + surface.emissive, vec3<f32>(0.0), vec3<f32>(1.0));
    // Surface values are linear; the viewer's target is not sRGB.
    return vec4<f32>(pow(rgb, vec3<f32>(1.0 / 2.2)), 1.0);
}
"#;

/// Byte offsets inside the viewer program's clock (`ViewerClock`).
const GLOBALS_FRAME_OFFSET: u64 = 0;
const GLOBALS_TIME_OFFSET: u64 = 4;
/// The clock's size (a uniform block's 16-byte minimum).
pub const GLOBALS_SIZE: u64 = 16;

/// Layout of the clock buffer the program reads at group 0, binding 1.
/// Graph `time` nodes reach the clock through it.
pub fn globals_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("graph material globals layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

/// Advance the clock the graph's `time` node reads. The preview is always
/// live, so its clock is wall time since the first preview frame (the
/// renderer's passes read their host's frame clock instead).
pub fn write_globals(queue: &wgpu::Queue, buffer: &wgpu::Buffer, frame: u32) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let time = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f32();
    write_globals_at(queue, buffer, frame, time);
}

/// [`write_globals`] with an explicit clock value.
pub fn write_globals_at(queue: &wgpu::Queue, buffer: &wgpu::Buffer, frame: u32, time: f32) {
    queue.write_buffer(buffer, GLOBALS_FRAME_OFFSET, &frame.to_le_bytes());
    queue.write_buffer(buffer, GLOBALS_TIME_OFFSET, &time.to_le_bytes());
}

/// What a host writes into the uniform block at group 3 (its layout's
/// binding 0): the view-projection, the render mode (`x` 0: lit, else
/// unlit) and a base colour.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PreviewUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub render_mode: [u32; 4],
    pub base_color: [f32; 4],
}

/// A compiled graph material: its pipeline, its texture bind group (group
/// 1) and the empty bind group its layout keeps at group 2.
pub struct GraphDraw {
    pub pipeline: wgpu::RenderPipeline,
    pub textures: wgpu::BindGroup,
    pub empty: wgpu::BindGroup,
}

/// Everything a graph pipeline shares with the viewer's own mesh pipeline.
pub struct GraphContext<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub target_format: wgpu::TextureFormat,
    /// Layout of the template's `Globals` buffer (group 0, binding 1).
    pub globals_layout: &'a wgpu::BindGroupLayout,
    /// Layout of the per-draw uniform buffer (bound at group 3; a
    /// [`PreviewUniforms`]).
    pub uniform_layout: &'a wgpu::BindGroupLayout,
    /// The host's depth target, if it has one.
    pub depth_format: Option<wgpu::TextureFormat>,
    /// The winding of the host's mesh fronts.
    pub front_face: wgpu::FrontFace,
}

/// The largest side, in texels, a preview texture keeps: a preview never
/// needs a 4K image, so a graph sampling several does not put hundreds of
/// MiB on the GPU for a few hundred pixels.
const PREVIEW_MAX_TEXTURE: u32 = 1024;

/// `image` scaled down (aspect kept) so its larger side is at most
/// [`PREVIEW_MAX_TEXTURE`]; smaller images are returned as they are.
pub fn fit_preview_texture(image: image::DynamicImage) -> image::DynamicImage {
    let (width, height) = (image.width(), image.height());
    let longest = width.max(height);
    if longest <= PREVIEW_MAX_TEXTURE {
        return image;
    }
    let scale = f64::from(PREVIEW_MAX_TEXTURE) / f64::from(longest);
    image.resize_exact(
        ((f64::from(width) * scale).round() as u32).max(1),
        ((f64::from(height) * scale).round() as u32).max(1),
        image::imageops::FilterType::Triangle,
    )
}

fn load_texture(
    ctx: &GraphContext<'_>,
    path: &std::path::Path,
) -> Result<wgpu::TextureView, String> {
    let rgba = fit_preview_texture(
        helio_component::image_files::open(path)
            .map_err(|error| format!("texture {}: {error}", path.display()))?,
    )
    .to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(upload_rgba(ctx, width, height, rgba.as_raw()))
}

fn upload_rgba(ctx: &GraphContext<'_>, width: u32, height: u32, data: &[u8]) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("graph material texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    ctx.queue.write_texture(
        texture.as_image_copy(),
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Build the pipeline for `preview`. Shader or pipeline errors come back as
/// `Err` instead of reaching wgpu's panicking default handler, so a broken
/// graph leaves the viewer showing the slot's plain colour.
pub fn build(
    ctx: &GraphContext<'_>,
    preview: &GraphPreview,
    vertex_buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
) -> Result<GraphDraw, String> {
    let device = ctx.device;
    // At least one slot: the template's binding table is never empty.
    let slots = preview.textures.len().max(1);

    let mut views = Vec::with_capacity(slots);
    for path in &preview.textures {
        views.push(load_texture(ctx, path)?);
    }
    if views.is_empty() {
        views.push(upload_rgba(ctx, 1, 1, &[255, 255, 255, 255]));
    }
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    let binding = preview_binding(slots);
    let mut layout_entries = Vec::new();
    binding.append_layout_entries(&mut layout_entries, 2, wgpu::ShaderStages::FRAGMENT);
    binding.append_demand_layout_entry(&mut layout_entries, 2, wgpu::ShaderStages::FRAGMENT);
    let textures_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("graph material textures layout"),
        entries: &layout_entries,
    });
    let view_refs: Vec<&wgpu::TextureView> = views.iter().collect();
    let mut entries = Vec::new();
    // The preview's own table: a handle is the index of its view (identity entries),
    // and nothing reads its demand back.
    let texture_entries = helio_mats::create_identity_entries(device, slots);
    // A preview's graph names its views by ordinal (`TextureSource::Dense`),
    // so it keeps no texture lists.
    let graph_textures = helio_mats::create_empty_graph_textures(device);
    binding.append_bind_group_entries(
        &mut entries,
        2,
        &view_refs,
        &sampler,
        &texture_entries,
        &graph_textures,
    );
    let demand = helio_mats::create_demand_buffer(device, slots);
    binding.append_demand_bind_group_entry(&mut entries, 2, &demand);
    let textures = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("graph material textures"),
        layout: &textures_layout,
        entries: &entries,
    });

    let source = program_source(preview)?;

    let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("graph material empty layout"),
        entries: &[],
    });
    let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("graph material empty"),
        layout: &empty_layout,
        entries: &[],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("graph material pipeline layout"),
        bind_group_layouts: &[
            Some(ctx.globals_layout),
            Some(&textures_layout),
            Some(&empty_layout),
            Some(ctx.uniform_layout),
        ],
        immediate_size: 0,
    });

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("graph material shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("graph material pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("viewer_vs"),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("viewer_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: ctx.target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: ctx.front_face,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: ctx.depth_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(helio_core::depth::NEARER),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(error.to_string());
    }
    Ok(GraphDraw {
        pipeline,
        textures,
        empty,
    })
}

/// The preview's material binding: the table expanded to one binding per slot (its
/// own table, bound by [`build`]).
fn preview_binding(slots: usize) -> helio_mats::MaterialBindingConfig {
    helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::Expanded,
        max_textures: slots,
    }
}

/// The program `preview` draws with: the preview program with the graph
/// composed into the default material class's template, as a drawer
/// composes it. An editor validates a graph by compiling this.
pub fn program_source(preview: &GraphPreview) -> Result<String, String> {
    let slots = preview.textures.len().max(1);
    let template = helio_mats::RadiantTemplateRegistry::new();
    let template = template
        .get(helio_mats::MATERIAL_CLASS_DEFAULT)
        .ok_or("the default Radiant template is missing")?;
    Ok(template.compose(
        VIEWER_PROGRAM,
        &preview.snippet,
        preview_binding(slots),
        &[helio_frame_api::gbuffer::BSDF_SNIPPET],
    ))
}
