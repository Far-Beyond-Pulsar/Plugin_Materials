//! Regression coverage across PSGC, the runtime adapter, Radiant and GPU sampling.
//! Run: cargo test -p materials_plugin --test material_graph_rendering -- --nocapture
//! GPU tests require an adapter; absence is a failure, never a silent pass.

// The plugin as a game links it: its root, with every registration.
use materials_plugin as _;

// The materials' graph compiler, as material assets compile their graphs.
use materials_component::graph as material_graph;

use psgc::*;
use std::collections::HashMap;

fn node(id: &str, kind: &str) -> NodeInstance {
    let meta = get_shader_nodes()
        .into_iter()
        .find(|m| m.name == kind)
        .unwrap();
    let mut node = NodeInstance::new(id, kind, Position { x: 0.0, y: 0.0 });
    for p in meta.params {
        node.inputs.push(PinInstance::new(
            &p.name,
            Pin::new(
                &p.name,
                &p.name,
                DataType::Data(TypeInfo::new(&p.param_type)),
                PinType::Input,
            ),
        ));
    }
    node
}

fn connect(graph: &mut GraphDescription, from: &str, to: &str, pin: &str) {
    graph.add_connection(Connection::new(
        from,
        "result",
        to,
        pin,
        ConnectionType::Data,
    ));
}

fn texture_graph(factor: f64, opacity: Option<f64>, emissive: bool) -> GraphDescription {
    let mut graph = GraphDescription::new("texture regression");
    let mut output = node("output", "fragment_output");
    if let Some(value) = opacity {
        output
            .properties
            .insert("opacity".into(), serde_json::json!(value));
    }
    graph.add_node(output);
    graph.add_node(node("uv", "frag_uv"));
    let mut texture = node("texture", "sample_texture");
    texture
        .properties
        .insert("texture".into(), serde_json::json!("test.png"));
    graph.add_node(texture);
    let mut multiply = node("multiply", "color_multiply");
    multiply
        .properties
        .insert("factor".into(), serde_json::json!(factor));
    graph.add_node(multiply);
    connect(&mut graph, "uv", "texture", "uv");
    connect(&mut graph, "texture", "multiply", "color");
    connect(&mut graph, "multiply", "output", "base_color");
    if emissive {
        graph.add_node(node("rainbow", "rainbow"));
        connect(&mut graph, "uv", "rainbow", "uv");
        connect(&mut graph, "rainbow", "output", "emissive_color");
    }
    graph
}

fn graph_ordinals(graph: &GraphDescription) -> HashMap<String, u32> {
    material_graph::texture_assets(graph)
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(ordinal, asset)| (asset, ordinal as u32))
        .collect()
}

fn adapted(graph: &GraphDescription, _scene_slot: u32) -> String {
    material_graph::compile_material_graph(graph, &graph_ordinals(graph)).unwrap()
}

/// The graph's texture list, as a material instance would store it:
/// `test.png` in `test_slot`, every other texture in the other fixture.
fn graph_texture_list(graph: &GraphDescription, test_slot: u32) -> Vec<u32> {
    let ordinals = graph_ordinals(graph);
    let mut list = vec![0; ordinals.len()];
    for (asset, ordinal) in ordinals {
        list[ordinal as usize] = if asset == "test.png" {
            test_slot
        } else {
            1 - test_slot
        };
    }
    list
}

#[test]
fn defaults_and_explicit_zero_are_distinct() {
    let mut graph = GraphDescription::new("defaults");
    graph.add_node(node("output", "fragment_output"));
    let source = compile_shader(&graph).unwrap();
    assert!(source.contains("return FragmentOutput(vec4<f32>(1.0, 1.0, 1.0, 1.0), 0.0, 0.5, vec4<f32>(0.0, 0.0, 0.0, 0.0), normal, 1.0, 1.0, 1.0)"), "{source}");
    graph
        .nodes
        .get_mut("output")
        .unwrap()
        .properties
        .insert("opacity".into(), serde_json::json!(0.0));
    let source = compile_shader(&graph).unwrap();
    assert!(source.contains("normal, 1.0, 0, 1.0)"), "{source}");
}

#[test]
fn connected_outputs_override_defaults() {
    let graph = texture_graph(2.0, Some(0.25), true);
    let source = adapted(&graph, 1);
    assert_eq!(source, adapted(&graph, 0));
    assert_ne!(graph_texture_list(&graph, 0), graph_texture_list(&graph, 1));
    // The graph's reads go through the helpers that note their demand.
    assert!(source.contains("material_graph_sample"));
    assert!(source.contains("material_graph_texture(material_graph_list, 0u)"));
    assert!(!source.contains("scene_textures["));
    assert!(!source.contains("scene_samplers"));
    assert!(!source.contains("texture_sampler"));
    assert!(!source.contains("test.png"));
    assert!(source.contains("let uv = input.tex_coords"));
    assert!(source.contains("graph_surface.emissive_color"));
}

#[test]
fn every_texture_sampling_variant_reads_the_material_sampler() {
    for kind in [
        "sample_texture",
        "sample_texture_level",
        "sample_texture_grad",
    ] {
        let mut graph = texture_graph(1.0, None, false);
        let mut texture = node("texture", kind);
        texture
            .properties
            .insert("texture".into(), serde_json::json!("test.png"));
        graph.nodes.insert("texture".into(), texture);
        let source = adapted(&graph, 1);
        // Every variant reads through the helpers, which read the table's one sampler.
        assert!(source.contains("material_graph_sample"), "{kind}: {source}");
        assert!(!source.contains("texture_sampler"), "{kind}: {source}");
    }
}

#[test]
fn missing_live_texture_is_an_error_but_disconnected_texture_is_not_loaded() {
    let mut graph = texture_graph(1.0, None, false);
    assert!(
        material_graph::compile_material_graph(&graph, &HashMap::new())
            .unwrap_err()
            .contains("no material texture binding")
    );
    graph.add_node(node("unused", "sample_texture"));
    assert_eq!(
        material_graph::texture_assets(&graph).unwrap(),
        vec!["test.png"]
    );
    adapted(&graph, 0);
    graph.nodes.get_mut("texture").unwrap().properties.clear();
    assert!(
        material_graph::texture_assets(&graph)
            .unwrap_err()
            .contains("no texture asset")
    );
}

#[test]
fn texture_asset_names_cannot_rewrite_shader_identifiers() {
    let mut graph = texture_graph(1.0, None, false);
    graph
        .nodes
        .get_mut("texture")
        .unwrap()
        .properties
        .insert("texture".into(), serde_json::json!("normal"));
    let source =
        material_graph::compile_material_graph(&graph, &HashMap::from([("normal".into(), 1)]))
            .unwrap();
    assert!(source.contains("let normal = input.world_normal;"));
    assert!(
        source.contains("material_graph_sample")
            && source.contains("material_graph_texture(material_graph_list, ")
    );
}

#[test]
fn overlapping_asset_names_are_not_replaced_inside_each_other() {
    let mut graph = texture_graph(1.0, None, false);
    let mut second = node("second", "sample_texture");
    second
        .properties
        .insert("texture".into(), serde_json::json!("folder/test.png"));
    graph.add_node(second);
    connect(&mut graph, "uv", "second", "uv");
    connect(&mut graph, "second", "output", "emissive_color");
    for _ in 0..32 {
        let bindings = HashMap::from([("test.png".into(), 0), ("folder/test.png".into(), 1)]);
        let source = material_graph::compile_material_graph(&graph, &bindings).unwrap();
        assert!(
            !source.contains("folder/"),
            "corrupted texture expression: {source}"
        );
        assert!(
            source.contains("material_graph_sample")
                && source.contains("material_graph_texture(material_graph_list, ")
        );
    }
}

/// A drawer's program that renders the material's surface fields into a
/// float target, one field a row; the default material class is composed
/// into it (`RadiantTemplate::compose`), as into every drawer's.
const PROBE: &str = r#"
enable wgpu_binding_array;
//!use material_row
//!use specular_aa
//!use material_surface
//!use texture_demand
//!use scene_texture_table
//!use frame_surface

@group(1) @binding(0) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(1) var<storage, read> material_textures: array<MaterialTextureData>;
//!declare scene_texture_table(1, 2)
//!declare texture_demand(1, 2)

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) tex_coords: vec2<f32>,
    @location(3) world_tangent: vec3<f32>,
    @location(4) bitangent_sign: f32,
}

fn material_input(input: VertexOutput) -> MaterialInput {
    return MaterialInput(input.clip_position, input.world_position, input.world_normal,
        input.world_tangent, input.bitangent_sign, input.tex_coords, input.tex_coords, vec3<f32>(0.0), 0u);
}

@vertex fn probe_vertex(@builtin(vertex_index) index: u32) -> VertexOutput {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    var result: VertexOutput;
    result.clip_position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    result.tex_coords = vec2<f32>(x, y);
    result.world_normal = vec3<f32>(0.0, 1.0, 0.0);
    result.world_position = vec3<f32>(x, 0.0, y);
    result.world_tangent = vec3<f32>(1.0, 0.0, 0.0);
    result.bitangent_sign = 1.0;
    return result;
}
@fragment fn probe_fragment(input: VertexOutput) -> @location(0) vec4<f32> {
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
    let surface = radiant_eval_surface(material, textures, material_input(input));
    switch u32(input.clip_position.y) {
        case 0u: { return vec4<f32>(surface.albedo.rgb, surface.alpha); }
        case 1u: { return vec4<f32>(surface.ao, surface.roughness, surface.metallic, surface.alpha); }
        case 2u: { return vec4<f32>(surface.normal, surface.alpha); }
        default: { return vec4<f32>(surface.emissive, surface.alpha); }
    }
}
"#;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// The device holds BC5 and BC7 (the normal map fixtures need it).
    has_bc: bool,
}

/// The format a normal map fixture is stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NormalForm {
    /// Uncompressed: the texels as authored (the reference).
    Rgba8,
    /// BC7: three channels and the mean normal's length in alpha (the default).
    Bc7,
    /// BC5: two channels; the entry says so and the shared read rebuilds the third.
    Bc5,
}

/// Four unit normals of a 4 x 4 normal map, one per column, in texel encoding
/// (`n * 0.5 + 0.5`), every row alike: tilts toward +X, -X, +Y and -Y of different
/// strengths, and no two the same.
fn fixture_normals() -> [[f32; 3]; 4] {
    [[0.5, -0.25], [-0.4, 0.3], [0.2, 0.6], [-0.6, -0.5]].map(|[x, y]: [f32; 2]| {
        let z = (1.0 - x * x - y * y).sqrt();
        [x, y, z]
    })
}

fn fixture_rgba() -> Vec<u8> {
    let normals = fixture_normals();
    (0..16)
        .flat_map(|texel| {
            let [x, y, z] = normals[texel % 4];
            [x, y, z]
                .map(|c| ((c * 0.5 + 0.5) * 255.0).round() as u8)
                .into_iter()
                .chain([255])
        })
        .collect()
}
impl Gpu {
    fn new(bindless: bool) -> Self {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        if let Ok(backend) = std::env::var("PULSAR_MATERIAL_TEST_BACKEND") {
            descriptor.backends = match backend.as_str() {
                "dx12" => wgpu::Backends::DX12,
                "vulkan" => wgpu::Backends::VULKAN,
                _ => panic!("PULSAR_MATERIAL_TEST_BACKEND must be dx12 or vulkan"),
            };
        }
        let instance = wgpu::Instance::new(descriptor);
        // `WGPU_FORCE_FALLBACK_ADAPTER` set: the software adapter (a machine whose GPU is busy).
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            force_fallback_adapter: std::env::var_os("WGPU_FORCE_FALLBACK_ADAPTER").is_some(),
            ..Default::default()
        }))
        .expect("GPU adapter required");
        eprintln!(
            "material regression adapter: {:?}; bindless={bindless}",
            adapter.get_info()
        );
        let features = if bindless {
            helio_mats::BINDLESS_MATERIAL_FEATURES
        } else {
            wgpu::Features::empty()
        };
        let has_bc = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: if has_bc {
                features | wgpu::Features::TEXTURE_COMPRESSION_BC
            } else {
                features
            },
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .unwrap();
        Self {
            device,
            queue,
            has_bc,
        }
    }

    fn render(&self, graph: &GraphDescription, slot: u32, bindless: bool) -> Vec<[f32; 4]> {
        self.render_with_uvs(graph, slot, bindless, false)
    }

    fn render_with_uvs(
        &self,
        graph: &GraphDescription,
        slot: u32,
        bindless: bool,
        missing_uvs: bool,
    ) -> Vec<[f32; 4]> {
        self.render_inner(graph, slot, bindless, missing_uvs, None, [0.0; 3])
    }

    /// `graph` seen from `eye` (the probe's plane is y = 0, its UV its x and z).
    fn render_from(
        &self,
        graph: &GraphDescription,
        slot: u32,
        bindless: bool,
        eye: [f32; 3],
    ) -> Vec<[f32; 4]> {
        self.render_inner(graph, slot, bindless, false, None, eye)
    }

    /// `graph` drawn with `test.png` bound to the 4 x 4 unit-normal fixture
    /// ([`fixture_normals`]) in `form`: as BC5 the texture's entry says
    /// "normal from two channels", as every other form it is plain.
    fn render_normals(
        &self,
        graph: &GraphDescription,
        bindless: bool,
        form: NormalForm,
    ) -> Vec<[f32; 4]> {
        self.render_inner(graph, 1, bindless, false, Some(form), [0.0; 3])
    }

    /// The fixture's texture in `form`, every level.
    fn normal_fixture(&self, form: NormalForm) -> wgpu::Texture {
        use helio_component::cooked_texture::{CookFormat, TextureUse, cook_as};
        use wgpu::util::DeviceExt;
        let format = match form {
            NormalForm::Rgba8 => CookFormat::Rgba8,
            NormalForm::Bc7 => CookFormat::Bc7,
            NormalForm::Bc5 => CookFormat::Bc5,
        };
        let cooked = cook_as(&fixture_rgba(), 4, 4, format, TextureUse::Normal).unwrap();
        let data: Vec<u8> = cooked.mips().concat();
        self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("normal map fixture"),
                size: wgpu::Extent3d {
                    width: 4,
                    height: 4,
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
            &data,
        )
    }

    fn render_inner(
        &self,
        graph: &GraphDescription,
        slot: u32,
        bindless: bool,
        missing_uvs: bool,
        normals: Option<NormalForm>,
        eye: [f32; 3],
    ) -> Vec<[f32; 4]> {
        let probe = if missing_uvs {
            PROBE.replace(
                "result.tex_coords = vec2<f32>(x, y);",
                "result.tex_coords = vec2<f32>(0.0);",
            )
        } else {
            PROBE.to_string()
        };
        let [ex, ey, ez] = eye;
        let probe = probe.replace(
            "input.tex_coords, input.tex_coords, vec3<f32>(0.0), 0u)",
            &format!("input.tex_coords, input.tex_coords, vec3<f32>({ex:?}, {ey:?}, {ez:?}), 0u)"),
        );
        let binding_config = helio_mats::MaterialBindingConfig {
            mode: if bindless {
                helio_mats::MaterialBindingMode::BindingArray
            } else {
                helio_mats::MaterialBindingMode::Expanded
            },
            max_textures: 2,
        };
        let template = helio_mats::RadiantTemplateRegistry::new();
        let source = template
            .get(helio_mats::MATERIAL_CLASS_DEFAULT)
            .unwrap()
            .compose(&probe, &adapted(graph, slot), binding_config, &[]);
        let device = &self.device;
        let mut layout_entries = Vec::new();
        binding_config.append_layout_entries(&mut layout_entries, 2, wgpu::ShaderStages::FRAGMENT);
        binding_config.append_demand_layout_entry(
            &mut layout_entries,
            2,
            wgpu::ShaderStages::FRAGMENT,
        );
        let textures_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &layout_entries,
        });
        let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&empty_layout), Some(&textures_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("real Radiant material with readback probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("material pixel regression"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("probe_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("probe_fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let size = wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("float readback"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut views = Vec::new();
        // A normal map fixture takes slot 1 (slot 0 is a plain white texel); the
        // two texel fixtures otherwise.
        let fixtures: Vec<Vec<u8>> = if normals.is_some() {
            Vec::new()
        } else {
            vec![
                vec![128, 128, 128, 255, 255, 255, 0, 128],
                vec![255, 0, 0, 255, 0, 255, 0, 128],
            ]
        };
        for pixels in fixtures {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("two texel fixture"),
                size: wgpu::Extent3d {
                    width: 2,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.queue.write_texture(
                texture.as_image_copy(),
                &pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8),
                    rows_per_image: Some(1),
                },
                texture.size(),
            );
            views.push(texture.create_view(&Default::default()));
        }
        if let Some(form) = normals {
            let white = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("white"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.queue.write_texture(
                white.as_image_copy(),
                &[255; 4],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                white.size(),
            );
            views.push(white.create_view(&Default::default()));
            views.push(self.normal_fixture(form).create_view(&Default::default()));
        }
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
        let view_refs = [&views[0], &views[1]];
        let mut entries = Vec::new();
        let identity_entries = helio_mats::create_identity_entries(&device, view_refs.len().max(1));
        if normals == Some(NormalForm::Bc5) {
            // What the owner writes when it binds a BC5 normal map: mode 1 in the entry of
            // id 1 (physical slot 1, generation 0: the handle is 1).
            use pulsar_scenedb::gpu::texture_entry::{MODE_NORMAL_RG, TextureEntry};
            let entry = TextureEntry {
                physical: 1,
                mode: MODE_NORMAL_RG,
                ..Default::default()
            }
            .pack();
            self.queue
                .write_buffer(&identity_entries, 8, bytemuck::cast_slice(&entry));
        }
        let mut list = graph_texture_list(graph, slot);
        list.resize(list.len().max(1), 0);
        let graph_textures = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("graph texture list"),
                contents: bytemuck::cast_slice(&list),
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        binding_config.append_bind_group_entries(
            &mut entries,
            2,
            &view_refs,
            &sampler,
            &identity_entries,
            &graph_textures,
        );
        let demand = helio_mats::create_demand_buffer(&device, 2);
        binding_config.append_demand_bind_group_entry(&mut entries, 2, &demand);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(1),
            entries: &entries,
        });
        let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[],
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let target = output.create_view(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &empty, &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = staging.slice(..).get_mapped_range().unwrap();
        let pixels = (0..4)
            .flat_map(|y| (0..4).map(move |x| (y, x)))
            .map(|(y, x)| {
                std::array::from_fn(|c| {
                    f32::from_le_bytes(
                        data[y * 256 + x * 16 + c * 4..y * 256 + x * 16 + c * 4 + 4]
                            .try_into()
                            .unwrap(),
                    )
                })
            })
            .collect();
        drop(data);
        staging.unmap();
        pixels
    }
}

fn close(actual: [f32; 4], expected: [f32; 4]) {
    for (a, e) in actual.into_iter().zip(expected) {
        assert!(
            (a - e).abs() < 0.006,
            "actual {actual:?}, expected {expected:?}"
        );
    }
}

fn pixel_suite(bindless: bool) {
    let gpu = Gpu::new(bindless);
    for slot in [0, 1] {
        for factor in [0.5, 1.0, 2.0] {
            for opacity in [None, Some(0.0), Some(0.25), Some(-1.0), Some(2.0)] {
                let pixels = gpu.render(&texture_graph(factor, opacity, false), slot, bindless);
                let opacity = opacity.unwrap_or(1.0).clamp(0.0, 1.0) as f32;
                let factor = factor as f32;
                let alpha = factor.min(1.0) * opacity;
                let gray = 0.21586 * factor; // sRGB 128 decoded to linear, before multiplication.
                let left = if slot == 0 {
                    [gray, gray, gray, alpha]
                } else {
                    [factor, 0.0, 0.0, alpha]
                };
                let right_alpha = (128.0 / 255.0 * factor).min(1.0) * opacity;
                let right = if slot == 0 {
                    [factor, factor, 0.0, right_alpha]
                } else {
                    [0.0, factor, 0.0, right_alpha]
                };
                close(pixels[0], left);
                close(pixels[3], right);
                close(pixels[4], [1.0, 0.5, 0.0, alpha]);
                close(pixels[8], [0.0, 1.0, 0.0, alpha]);
                close(pixels[12], [0.0, 0.0, 0.0, alpha]);
            }
        }
    }
    let pixels = gpu.render(&texture_graph(1.0, None, true), 1, bindless);
    close(pixels[0], [1.0, 0.0, 0.0, 1.0]);
    assert_ne!(pixels[12], pixels[15], "emissive must vary with mesh UV");
    assert!(pixels[12][..3].iter().any(|v| *v > 0.1));
    let missing = gpu.render_with_uvs(&texture_graph(1.0, None, true), 1, bindless, true);
    close(missing[0], missing[3]);
    close(missing[12], missing[15]);
    // rainbow(uv.x=0, shift=0) = .5 + .5*cos([0, 2*pi/3, 4*pi/3]).
    close(missing[12], [1.0, 0.25, 0.25, 1.0]); // The reported flat pink emission.
    for kind in ["sample_texture_level", "sample_texture_grad"] {
        let mut graph = texture_graph(1.0, None, false);
        let mut texture = node("texture", kind);
        texture
            .properties
            .insert("texture".into(), serde_json::json!("test.png"));
        graph.nodes.insert("texture".into(), texture);
        let pixels = gpu.render(&graph, 1, bindless);
        close(pixels[0], [1.0, 0.0, 0.0, 1.0]);
        close(pixels[3], [0.0, 1.0, 0.0, 128.0 / 255.0]);
    }
    let mut graph = texture_graph(1.0, None, false);
    let mut second = node("second", "sample_texture");
    second
        .properties
        .insert("texture".into(), serde_json::json!("second.png"));
    graph.add_node(second);
    connect(&mut graph, "uv", "second", "uv");
    connect(&mut graph, "second", "output", "emissive_color");
    let pixels = gpu.render(&graph, 1, bindless);
    close(pixels[0], [1.0, 0.0, 0.0, 1.0]);
    close(pixels[12], [0.21586, 0.21586, 0.21586, 1.0]);
}

#[test]
fn malformed_vector_properties_fail_during_graph_compilation() {
    for value in [
        serde_json::json!([1, 2]),
        serde_json::json!([1, 2, 3, "bad"]),
    ] {
        let mut graph = GraphDescription::new("invalid vector");
        let mut output = node("output", "fragment_output");
        output.properties.insert("base_color".into(), value);
        graph.add_node(output);
        assert!(
            compile_shader(&graph)
                .unwrap_err()
                .to_string()
                .contains("numeric components")
        );
    }
}

#[test]
fn gpu_expanded_material_pixels() {
    pixel_suite(false);
}
#[test]
fn gpu_bindless_material_pixels() {
    pixel_suite(true);
}

/// A relief read by parallax: `second.png` (the albedo) sampled at the UV a
/// `parallax_occlusion_uv` node finds in the height map `test.png`, `depth` deep.
fn parallax_graph(depth: f64) -> GraphDescription {
    let mut graph = GraphDescription::new("parallax");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("uv", "frag_uv"));
    let mut height = node("height", "parallax_occlusion_uv");
    height
        .properties
        .insert("texture".into(), serde_json::json!("test.png"));
    height
        .properties
        .insert("depth".into(), serde_json::json!(depth));
    graph.add_node(height);
    let mut albedo = node("albedo", "sample_texture");
    albedo
        .properties
        .insert("texture".into(), serde_json::json!("second.png"));
    graph.add_node(albedo);
    connect(&mut graph, "uv", "height", "uv");
    connect(&mut graph, "height", "albedo", "uv");
    connect(&mut graph, "albedo", "output", "base_color");
    graph
}

/// The march's program is in every stage's form a program a device takes: the
/// raster's (implicit derivatives, both binding modes) and a compute stage's
/// (`explicit_gradients`), for one height map and two blended; and only a
/// graph that calls it carries it.
#[test]
fn a_parallax_program_validates_in_every_stage_form() {
    let registry = helio_mats::RadiantTemplateRegistry::new();
    let template = registry.get(helio_mats::MATERIAL_CLASS_DEFAULT).unwrap();
    let expanded = helio_mats::MaterialBindingConfig {
        mode: helio_mats::MaterialBindingMode::Expanded,
        max_textures: 2,
    };
    let plain = template.compose(
        PROBE,
        &adapted(&texture_graph(1.0, None, false), 0),
        expanded,
        &[],
    );
    assert!(
        !plain.contains("fn material_parallax_uv("),
        "only a graph that reads a relief carries the march"
    );
    // The blended node: two height maps (`test.png` to `second.png`), half way.
    let mut blended = parallax_graph(0.1);
    let mut height = node("height", "parallax_occlusion_blend_uv");
    height.properties = blended.nodes["height"].properties.clone();
    height
        .properties
        .insert("texture_b".into(), serde_json::json!("second.png"));
    height
        .properties
        .insert("blend".into(), serde_json::json!(0.5));
    blended.nodes.insert("height".into(), height);
    // The probe with the gradients a compute stage sets (`//!use material_gradients`).
    let probe = PROBE.replace(
        "//!use frame_surface",
        "//!use frame_surface\n//!use material_gradients",
    );
    let validate = |label: &str, text: &str| {
        let text = helio_core::shader::resolve(text);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    };
    for (mode, bindless) in [
        (helio_mats::MaterialBindingMode::Expanded, false),
        (helio_mats::MaterialBindingMode::BindingArray, true),
    ] {
        let binding = helio_mats::MaterialBindingConfig {
            mode,
            max_textures: 2,
        };
        for (graph, call) in [
            (
                parallax_graph(0.1),
                "material_parallax_uv(material_graph_texture(",
            ),
            (
                blended.clone(),
                "material_parallax_blend_uv(material_graph_texture(",
            ),
        ] {
            let source = template.compose(&probe, &adapted(&graph, 0), binding, &[]);
            assert!(
                source.contains("const MATERIAL_PARALLAX_STEPS: f32 = "),
                "{source}"
            );
            assert!(
                source.contains(call),
                "the height maps are routed: {source}"
            );
            let lowered = helio_mats::shader::explicit_gradients(&source, bindless);
            assert!(lowered.contains("let dx = material_duv_dx;"));
            validate(&format!("raster {mode:?} {call}"), &source);
            validate(&format!("compute {mode:?} {call}"), &lowered);
        }
    }
}

/// On the GPU, in both binding modes: no relief reads the plain UV, and a relief
/// seen at a slant moves what the surface shows.
fn parallax_suite(bindless: bool) {
    let gpu = Gpu::new(bindless);
    // The eye over the probe's plane (y = 0, UV = its x and z), off to one side.
    let eye = [-0.5, 0.6, 0.5];
    let plain = {
        let mut graph = parallax_graph(0.0);
        graph.connections.retain(|c| c.source_node != "height");
        graph.connections.retain(|c| c.target_node != "height");
        connect(&mut graph, "uv", "albedo", "uv");
        gpu.render_from(&graph, 1, bindless, eye)
    };
    let flat = gpu.render_from(&parallax_graph(0.0), 1, bindless, eye);
    for (a, b) in plain.iter().zip(&flat).take(4) {
        close(*a, *b);
    }
    let relief = gpu.render_from(&parallax_graph(1.0), 1, bindless, eye);
    assert!(
        relief.iter().all(|p| p.iter().all(|c| c.is_finite())),
        "{relief:?}"
    );
    assert!(
        plain
            .iter()
            .zip(&relief)
            .take(4)
            .any(|(a, b)| a.iter().zip(b).any(|(x, y)| (x - y).abs() > 0.02)),
        "the relief moves what the surface shows: plain {plain:?}, relief {relief:?}"
    );
}

#[test]
fn gpu_expanded_parallax() {
    parallax_suite(false);
}
#[test]
fn gpu_bindless_parallax() {
    parallax_suite(true);
}

#[test]
fn gpu_authored_vector_constants_and_pbr_ranges() {
    let gpu = Gpu::new(false);
    let mut graph = GraphDescription::new("authored constants");
    let mut output = node("output", "fragment_output");
    for (name, value) in [
        ("base_color", serde_json::json!([0.25, 0.5, 0.75, 0.5])),
        ("normal", serde_json::json!([0.0, 0.0, 2.0])),
        ("emissive_color", serde_json::json!([2.0, 3.0, 4.0, 0.5])),
        ("roughness", serde_json::json!(2.0)),
        ("metallic", serde_json::json!(-1.0)),
        ("ambient_occlusion", serde_json::json!(2.0)),
    ] {
        output.properties.insert(name.into(), value);
    }
    graph.add_node(output);
    let pixels = gpu.render(&graph, 0, false);
    close(pixels[0], [0.25, 0.5, 0.75, 0.5]);
    close(pixels[4], [1.0, 1.0, 0.0, 0.5]);
    close(pixels[8], [0.0, 0.0, 1.0, 0.5]);
    close(pixels[12], [1.0, 1.5, 2.0, 0.5]);
}

/// `sample -> normal_map -> normal`: the graph a normal map imports as. The
/// decode takes the surface normal and world position, so the fragment gets a
/// tangent frame from derivatives and the output pin receives a world-space
/// unit `vec3`, not a raw texel.
fn normal_map_graph() -> GraphDescription {
    let mut graph = GraphDescription::new("normal map");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("uv", "frag_uv"));
    graph.add_node(node("surface_normal", "frag_normal"));
    graph.add_node(node("position", "world_position"));
    let mut texture = node("texture", "sample_texture");
    texture
        .properties
        .insert("texture".into(), serde_json::json!("test.png"));
    graph.add_node(texture);
    graph.add_node(node("decode", "normal_map"));
    connect(&mut graph, "uv", "texture", "uv");
    connect(&mut graph, "texture", "decode", "texel");
    connect(&mut graph, "uv", "decode", "uv");
    connect(&mut graph, "surface_normal", "decode", "normal");
    connect(&mut graph, "position", "decode", "position");
    connect(&mut graph, "decode", "output", "normal");
    graph
}

#[test]
fn a_normal_map_graph_compiles_with_its_helper_and_feeds_the_normal_pin() {
    let graph = normal_map_graph();
    let source = adapted(&graph, 0);
    // PSGC's derivative-frame decode is replaced by the materials' mesh-frame
    // one (`material_graph_normal_map`, in the material snippets): a stage
    // without screen derivatives zeroed the former into the geometric normal.
    assert!(!source.contains("pn_normal_map"), "{source}");
    assert!(source.contains("material_graph_normal_map("), "{source}");
    assert!(!source.contains("fn material_graph_normal_map"), "{source}");
    // The mesh's frame and the specular anti-aliasing reach the graph body.
    assert!(
        source.contains("material_graph_tangent = input.world_tangent;"),
        "{source}"
    );
    assert!(source.contains("specular_aa_roughness("), "{source}");
    // No derivative is left in it: it reads the same in every stage.
    assert!(!source.contains("dpdx("), "{source}");
    let uses = material_graph::texture_uses(&graph);
    assert_eq!(
        uses["test.png"],
        helio_component::cooked_texture::TextureUse::Normal
    );
}

#[test]
fn a_normal_map_renders_unit_world_space_normals_on_the_gpu() {
    let gpu = Gpu::new(false);
    let pixels = gpu.render(&normal_map_graph(), 1, false);
    let geometric = [0.0, 1.0, 0.0];
    // Row 2 of the 4x4 probe is `surface.normal`.
    for column in 0..4 {
        let [x, y, z, _] = pixels[8 + column];
        let length = (x * x + y * y + z * z).sqrt();
        assert!(
            length.is_finite() && (length - 1.0).abs() < 0.01,
            "column {column}: {x} {y} {z}"
        );
    }
    let left = pixels[8];
    assert!(
        (left[0] - geometric[0]).abs()
            + (left[1] - geometric[1]).abs()
            + (left[2] - geometric[2]).abs()
            > 0.1,
        "a non-flat texel must bend the normal away from the geometric one: {left:?}"
    );
}

/// The decode reads an OpenGL normal map (green up the image). The probe is a
/// +Y plane with U along +X and V (down the image) along +Z, so red tilts
/// toward +X and green toward -Z.
#[test]
fn a_normal_map_tilts_toward_the_axes_its_texels_name_on_the_gpu() {
    let gpu = Gpu::new(false);
    let pixels = gpu.render(&normal_map_graph(), 1, false);
    let third = 1.0 / 3.0_f32.sqrt();
    // Texel (1, 0, 0): x = +1, y = -1, z = -1.
    close(pixels[8], [third, -third, third, pixels[8][3]]);
    // Texel (0, 1, 0): x = -1, y = +1, z = -1.
    close(pixels[11], [-third, -third, -third, pixels[11][3]]);
}

/// The angle, in degrees, between two world normals read from the probe.
fn angle_degrees(a: [f32; 4], b: [f32; 4]) -> f32 {
    let length = |v: [f32; 4]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    (dot / (length(a) * length(b)))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// The most a BC7 or BC5 cook of the 4 x 4 fixture may bend a normal away from its uncompressed
/// form, in degrees. Measured (the test prints `measured_*`, both binding modes alike): BC7
/// 0.44, BC5 3.42 (the fixture is one block whose four distinct tilts span a wide range: BC5's
/// palette of eight values a channel cannot hit all four, a worst case for it; the 64 x 64
/// map of `texture_bc5_normals.rs` is the realistic one, BC5 2.31 against BC7 4.85), each plus
/// a margin of a third.
const BC7_NORMAL_TOLERANCE_DEGREES: f32 = 0.6;
const BC5_NORMAL_TOLERANCE_DEGREES: f32 = 4.5;

/// A normal map graph on a texture stored as BC7, as BC5 (read from two channels through
/// the entry's mode) and uncompressed gives the same tilt: each column's world normal
/// within the compression's error of the uncompressed one, and as far from the
/// geometric normal as it.
fn normal_forms_suite(bindless: bool) {
    let gpu = Gpu::new(bindless);
    if !gpu.has_bc {
        assert!(
            std::env::var("PULSAR_REQUIRE_GPU").map_or(true, |value| value != "1"),
            "PULSAR_REQUIRE_GPU=1 and the adapter has no TEXTURE_COMPRESSION_BC"
        );
        eprintln!("no TEXTURE_COMPRESSION_BC; skipped");
        return;
    }
    let graph = normal_map_graph();
    let reference = gpu.render_normals(&graph, bindless, NormalForm::Rgba8);
    let bc7 = gpu.render_normals(&graph, bindless, NormalForm::Bc7);
    let bc5 = gpu.render_normals(&graph, bindless, NormalForm::Bc5);
    let mut measured = [0.0_f32; 2];
    for column in 0..4 {
        let (r, a, b) = (reference[8 + column], bc7[8 + column], bc5[8 + column]);
        let geometric = [0.0, 1.0, 0.0, 1.0];
        assert!(
            angle_degrees(r, geometric) > 5.0,
            "column {column}: the fixture bends the normal: {r:?}"
        );
        let (error_bc7, error_bc5) = (angle_degrees(r, a), angle_degrees(r, b));
        measured[0] = measured[0].max(error_bc7);
        measured[1] = measured[1].max(error_bc5);
        // The same tilt: the angle from the geometric normal agrees with the reference's.
        for (name, got, tolerance) in [
            ("bc7", a, BC7_NORMAL_TOLERANCE_DEGREES),
            ("bc5", b, BC5_NORMAL_TOLERANCE_DEGREES),
        ] {
            let (tilt, wanted) = (angle_degrees(got, geometric), angle_degrees(r, geometric));
            assert!(
                (tilt - wanted).abs() < tolerance,
                "column {column}: {name} tilts {tilt} degrees, the uncompressed map {wanted}"
            );
        }
    }
    eprintln!(
        "bindless={bindless}: measured_bc7_max_error_degrees={:.3} measured_bc5_max_error_degrees={:.3}",
        measured[0], measured[1]
    );
    for (name, error, tolerance) in [
        ("bc7", measured[0], BC7_NORMAL_TOLERANCE_DEGREES),
        ("bc5", measured[1], BC5_NORMAL_TOLERANCE_DEGREES),
    ] {
        assert!(
            error < tolerance,
            "{name}: {error} degrees from the uncompressed normal map"
        );
    }
}

#[test]
fn a_bc5_normal_map_graph_tilts_like_bc7_and_uncompressed_expanded() {
    normal_forms_suite(false);
}

#[test]
fn a_bc5_normal_map_graph_tilts_like_bc7_and_uncompressed_bindless() {
    normal_forms_suite(true);
}

/// `uv -> texture_transform -> ...`: the node the import companion writes
/// for a glTF `KHR_texture_transform` slot, its inputs as a `.material`
/// stores them (`rotation` left unset: the node's default, 0).
fn transformed_uv(
    graph: &mut GraphDescription,
    offset: [f64; 2],
    scale: [f64; 2],
    rotation: Option<f64>,
) {
    graph.add_node(node("uv", "frag_uv"));
    let mut transform = node(
        "transform",
        materials_component::graph_nodes::TEXTURE_TRANSFORM,
    );
    transform
        .properties
        .insert("offset".into(), serde_json::json!(offset));
    transform
        .properties
        .insert("scale".into(), serde_json::json!(scale));
    if let Some(rotation) = rotation {
        transform
            .properties
            .insert("rotation".into(), serde_json::json!(rotation));
    }
    graph.add_node(transform);
    connect(graph, "uv", "transform", "uv");
}

/// The texture transform node evaluates, through the real template and
/// drawer path, the UV `helio_mats::TextureTransform::apply` gives (glTF's
/// convention, the material rows' `material_uv_transform`).
#[test]
fn gpu_texture_transform_node_matches_khr_texture_transform() {
    let gpu = Gpu::new(false);
    for (offset, scale, rotation) in [
        ([0.25, 0.5], [2.0, 0.5], Some(-0.4)),
        ([0.1, 0.2], [0.5, 1.5], None),
    ] {
        let mut graph = GraphDescription::new("texture transform");
        graph.add_node(node("output", "fragment_output"));
        transformed_uv(&mut graph, offset, scale, rotation);
        graph.add_node(node("widen", "vec2_to_vec4"));
        connect(&mut graph, "transform", "widen", "input");
        connect(&mut graph, "widen", "output", "base_color");
        let pixels = gpu.render(&graph, 0, false);

        let transform = helio_mats::TextureTransform {
            offset: offset.map(|v| v as f32),
            scale: scale.map(|v| v as f32),
            rotation_radians: rotation.unwrap_or(0.0) as f32,
        };
        // Row 0 is the albedo; pixel centres sit at UV ((x + 0.5) / 4, 1 / 8).
        for column in 0..4 {
            let [u, v] = transform.apply([(column as f32 + 0.5) / 4.0, 0.125]);
            close(pixels[column], [u, v, 0.0, 1.0]);
        }
    }
}

/// A texture sampled through the node reads the transformed texel, in the
/// bindless and the expanded binding alike: the fixture's 2x1 texture moved
/// half a texture left shows its right texel where the mesh UV is on the
/// left one.
fn transformed_sample_suite(bindless: bool) {
    let gpu = Gpu::new(bindless);
    let mut graph = GraphDescription::new("transformed sample");
    graph.add_node(node("output", "fragment_output"));
    transformed_uv(&mut graph, [0.5, 0.0], [1.0, 1.0], Some(0.0));
    let mut texture = node("texture", "sample_texture");
    texture
        .properties
        .insert("texture".into(), serde_json::json!("test.png"));
    graph.add_node(texture);
    connect(&mut graph, "transform", "texture", "uv");
    connect(&mut graph, "texture", "output", "base_color");
    let pixels = gpu.render(&graph, 0, bindless);
    // Slot 0's right texel (255, 255, 0, 128) at the left edge.
    close(pixels[0], [1.0, 1.0, 0.0, 128.0 / 255.0]);
    // Its read takes the transform's gradients (`uv_transform_gradients`).
    assert!(adapted(&graph, 0).contains("material_graph_sample_grad("));
}

#[test]
fn gpu_expanded_transformed_sample() {
    transformed_sample_suite(false);
}

#[test]
fn gpu_bindless_transformed_sample() {
    transformed_sample_suite(true);
}

/// Where a stage has no derivatives (`explicit_gradients`: a visibility
/// buffer's shade, a ray's hit), a sample through texture transforms reads
/// at UV0's gradients through each transform's linear part, so a texture
/// tiled 15 times still reads the mip its footprint covers.
#[test]
fn a_transformed_sample_chains_its_gradients_where_a_stage_has_no_derivatives() {
    let mut graph = GraphDescription::new("tiled");
    graph.add_node(node("output", "fragment_output"));
    transformed_uv(&mut graph, [0.0, -2.4], [15.0, 3.4], None);
    // A second transform after the first: the chain rule composes.
    let mut second = node(
        "second",
        materials_component::graph_nodes::TEXTURE_TRANSFORM,
    );
    second
        .properties
        .insert("rotation".into(), serde_json::json!(0.5));
    graph.add_node(second);
    connect(&mut graph, "transform", "second", "uv");
    let mut texture = node("texture", "sample_texture");
    texture
        .properties
        .insert("texture".into(), serde_json::json!("test.png"));
    graph.add_node(texture);
    connect(&mut graph, "second", "texture", "uv");
    connect(&mut graph, "texture", "output", "base_color");

    let source = adapted(&graph, 0);
    assert_eq!(
        source.matches("material_uv_transform_linear(").count(),
        4,
        "{source}"
    );
    let lowered = helio_mats::shader::explicit_gradients(&source, true);
    assert!(
        !lowered.contains("dpdx(") && !lowered.contains("dpdy("),
        "{lowered}"
    );
    assert!(lowered.contains("= material_duv_dx;"), "{lowered}");
    let sample = lowered
        .lines()
        .find(|line| line.contains("material_graph_sample_grad("))
        .expect("the sample reads at explicit gradients");
    assert!(
        sample.contains("_ddx") && sample.contains("_ddy"),
        "{sample}"
    );
    assert!(
        !sample.contains("material_duv_dx"),
        "not UV0's own gradients: {sample}"
    );
}

/// A graph samples as many textures as it likes, each from its own entry of
/// the material's list: the material row's five roles do not bound them.
#[test]
fn gpu_a_graph_samples_more_textures_than_the_row_has_roles() {
    let mut graph = GraphDescription::new("seven textures");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("uv", "frag_uv"));
    let sample = |graph: &mut GraphDescription, id: &str, asset: &str| {
        let mut texture = node(id, "sample_texture");
        texture
            .properties
            .insert("texture".into(), serde_json::json!(asset));
        graph.add_node(texture);
        connect(graph, "uv", id, "uv");
    };
    for (id, asset) in [
        ("t0", "a0"),
        ("t1", "a1"),
        ("t2", "a2"),
        ("t3", "a3"),
        ("t4", "a4"),
        ("t5", "a5"),
    ] {
        sample(&mut graph, id, asset);
    }
    // Last in the graph's order: past every role the row has.
    sample(&mut graph, "last", "test.png");
    connect(&mut graph, "t0", "output", "base_color");
    connect(&mut graph, "t1", "output", "normal");
    for (id, kind, from, pin) in [
        ("g", "component_g", "t2", "roughness"),
        ("b", "component_b", "t3", "metallic"),
        ("r", "component_r", "t4", "ambient_occlusion"),
        ("a", "component_a", "t5", "opacity"),
    ] {
        graph.add_node(node(id, kind));
        connect(&mut graph, from, id, "vec");
        connect(&mut graph, id, "output", pin);
    }
    connect(&mut graph, "last", "output", "emissive_color");

    assert_eq!(graph_ordinals(&graph).len(), 7);
    assert_eq!(graph_ordinals(&graph)["test.png"], 6);
    let source = adapted(&graph, 0);
    for ordinal in 0..7 {
        assert!(
            source.contains(&format!(
                "material_graph_texture(material_graph_list, {ordinal}u)"
            )),
            "texture {ordinal}: {source}"
        );
    }
    let gpu = Gpu::new(false);
    // Row 3 is the emission: the seventh texture, from whichever fixture the
    // list's seventh entry names.
    let red = gpu.render(&graph, 1, false)[12];
    assert!(red[0] > 0.99 && red[1] < 0.01, "{red:?}");
    let grey = gpu.render(&graph, 0, false)[12];
    assert!(
        (grey[0] - grey[1]).abs() < 0.01 && grey[0] > 0.1 && grey[0] < 0.3,
        "{grey:?}"
    );
}

/// A node's inputs given as constants, its result on the output's `roughness` (row 1 of the probe,
/// whose green is the surface roughness, clamped to 0.045..=1).
fn roughness_of(gpu: &Gpu, kind: &str, inputs: &[(&str, f64)]) -> f32 {
    let mut graph = GraphDescription::new("scalar node");
    graph.add_node(node("output", "fragment_output"));
    let mut subject = node("subject", kind);
    for (pin, value) in inputs {
        subject
            .properties
            .insert((*pin).into(), serde_json::json!(value));
    }
    graph.add_node(subject);
    connect(&mut graph, "subject", "output", "roughness");
    gpu.render(&graph, 0, false)[4][1]
}

/// The surface nodes on the GPU: a grazing view lowers the roughness by its fraction and a
/// face-on one does not; a detail normal tilts the normal along the tangent its texel names (the
/// probe's tangent is +X, its normal +Y); a bare per-instance colour (no drawer key) is the
/// colour itself, and noise roughness with no amount is the roughness.
#[test]
fn gpu_surface_nodes_detail_gloss_and_instance_variation() {
    let gpu = Gpu::new(false);
    let gloss = |view: serde_json::Value| {
        let mut graph = GraphDescription::new("gloss");
        graph.add_node(node("output", "fragment_output"));
        let mut subject = node("subject", "grazing_gloss");
        subject
            .properties
            .insert("roughness".into(), serde_json::json!(0.8));
        subject
            .properties
            .insert("normal".into(), serde_json::json!([0.0, 1.0, 0.0]));
        subject.properties.insert("view".into(), view);
        subject
            .properties
            .insert("amount".into(), serde_json::json!(0.5));
        graph.add_node(subject);
        connect(&mut graph, "subject", "output", "roughness");
        gpu.render(&graph, 0, false)[4][1]
    };
    assert!(
        (gloss(serde_json::json!([1.0, 0.0, 0.0])) - 0.4).abs() < 0.01,
        "edge-on view"
    );
    assert!(
        (gloss(serde_json::json!([0.0, 1.0, 0.0])) - 0.8).abs() < 0.01,
        "face-on view"
    );

    let mut graph = GraphDescription::new("detail");
    graph.add_node(node("output", "fragment_output"));
    let mut subject = node("subject", "detail_normal");
    subject
        .properties
        .insert("normal".into(), serde_json::json!([0.0, 1.0, 0.0]));
    subject
        .properties
        .insert("overlay".into(), serde_json::json!([1.0, 0.5, 0.5, 1.0]));
    subject
        .properties
        .insert("strength".into(), serde_json::json!(1.0));
    graph.add_node(subject);
    connect(&mut graph, "subject", "output", "normal");
    let half = std::f32::consts::FRAC_1_SQRT_2;
    close(gpu.render(&graph, 0, false)[8], [half, half, 0.0, 1.0]);

    let mut graph = GraphDescription::new("instance");
    graph.add_node(node("output", "fragment_output"));
    let mut subject = node("subject", "instance_color");
    subject
        .properties
        .insert("color".into(), serde_json::json!([0.2, 0.4, 0.6, 1.0]));
    subject
        .properties
        .insert("amount".into(), serde_json::json!(0.5));
    graph.add_node(subject);
    connect(&mut graph, "subject", "output", "base_color");
    close(gpu.render(&graph, 0, false)[0], [0.2, 0.4, 0.6, 1.0]);
}

/// A divisor left unset is 1 (the bare node is valid and passes `a` through); one the user sets,
/// whatever it is, is the one used.
#[test]
fn gpu_divide_defaults_to_a_divisor_of_one_and_keeps_a_set_divisor() {
    let gpu = Gpu::new(false);
    assert!((roughness_of(&gpu, "divide", &[("a", 0.8)]) - 0.8).abs() < 0.006);
    assert!((roughness_of(&gpu, "divide", &[("a", 0.8), ("b", 2.0)]) - 0.4).abs() < 0.006);
    assert!((roughness_of(&gpu, "modulo", &[("a", 0.8)]) - 0.8).abs() < 0.006);
    assert!((roughness_of(&gpu, "modulo", &[("a", 0.8), ("b", 0.5)]) - 0.3).abs() < 0.006);
}

/// A bare `pow` is its base (exponent 1); a set exponent is used.
#[test]
fn gpu_pow_defaults_to_an_exponent_of_one() {
    let gpu = Gpu::new(false);
    assert!((roughness_of(&gpu, "pow", &[("base", 0.6)]) - 0.6).abs() < 0.006);
    assert!((roughness_of(&gpu, "pow", &[("base", 0.5), ("exponent", 2.0)]) - 0.25).abs() < 0.006);
}

/// `lerp` and `smoothstep` with constant arguments are concrete f32 values, and give their values.
#[test]
fn gpu_lerp_and_smoothstep_evaluate_constant_arguments() {
    let gpu = Gpu::new(false);
    let lerp = |t: f64| roughness_of(&gpu, "lerp", &[("a", 0.2), ("b", 0.8), ("t", t)]);
    assert!((lerp(0.25) - 0.35).abs() < 0.006);
    assert!((lerp(1.0) - 0.8).abs() < 0.006);
    // An unset `t` is 0: the first value.
    assert!((roughness_of(&gpu, "lerp", &[("a", 0.2), ("b", 0.8)]) - 0.2).abs() < 0.006);
    // An unconnected bare node is valid (it clamps to the minimum roughness).
    assert!((roughness_of(&gpu, "lerp", &[]) - 0.045).abs() < 0.006);
    let smooth = |x: f64| {
        roughness_of(
            &gpu,
            "smoothstep",
            &[("edge0", 0.0), ("edge1", 1.0), ("x", x)],
        )
    };
    assert!((smooth(0.5) - 0.5).abs() < 0.006);
    assert!((smooth(0.25) - 0.15625).abs() < 0.006);
    assert!((roughness_of(&gpu, "smoothstep", &[]) - 0.045).abs() < 0.006);
}

/// `camera_vector` is the unit vector from the surface to the view (`MaterialInput::view_position`,
/// the origin in this probe): the probe's world position at pixel (x, y) is (u, 0, v).
#[test]
fn gpu_camera_vector_points_from_the_surface_to_the_view() {
    let gpu = Gpu::new(false);
    let mut graph = GraphDescription::new("camera vector");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("camera", "camera_vector"));
    graph.add_node(node("widen", "vec3_to_vec4"));
    connect(&mut graph, "camera", "widen", "input");
    connect(&mut graph, "widen", "output", "emissive_color");
    let pixels = gpu.render(&graph, 0, false);
    for x in 0..4 {
        let (u, v) = ((x as f32 + 0.5) / 4.0, 3.5 / 4.0);
        let length = (u * u + v * v).sqrt();
        close(pixels[12 + x], [-u / length, 0.0, -v / length, 1.0]);
    }
}

/// The graph's program has the view position and the object position its nodes read, and no
/// private copy of the host's uniforms.
#[test]
fn the_camera_and_object_inputs_come_from_the_material_input() {
    let mut graph = GraphDescription::new("coordinates");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("camera", "camera_vector"));
    graph.add_node(node("object", "object_position"));
    graph.add_node(node("widen", "vec3_to_vec4"));
    graph.add_node(node("add", "cross"));
    connect(&mut graph, "camera", "add", "a");
    connect(&mut graph, "object", "add", "b");
    connect(&mut graph, "add", "widen", "input");
    connect(&mut graph, "widen", "output", "emissive_color");
    let source = adapted(&graph, 0);
    assert!(
        source.contains("let camera_pos = input.view_position;"),
        "{source}"
    );
    assert!(!source.contains("uniforms"), "{source}");
}

/// `rotator` is one expression (it was statements, which no `let` accepts) and turns the UV a quarter
/// turn about its centre: (u, v) becomes (-v, u).
#[test]
fn gpu_rotator_turns_the_uv_about_its_centre() {
    let gpu = Gpu::new(false);
    let mut graph = GraphDescription::new("rotator");
    graph.add_node(node("output", "fragment_output"));
    graph.add_node(node("uv", "frag_uv"));
    let mut rotator = node("rotator", "rotator");
    rotator
        .properties
        .insert("center".into(), serde_json::json!([0.0, 0.0]));
    rotator.properties.insert(
        "angle".into(),
        serde_json::json!(std::f64::consts::FRAC_PI_2),
    );
    graph.add_node(rotator);
    graph.add_node(node("widen", "vec2_to_vec4"));
    connect(&mut graph, "uv", "rotator", "uv");
    connect(&mut graph, "rotator", "widen", "input");
    connect(&mut graph, "widen", "output", "emissive_color");
    let pixels = gpu.render(&graph, 0, false);
    for x in 0..4 {
        let (u, v) = ((x as f32 + 0.5) / 4.0, 3.5 / 4.0);
        close(pixels[12 + x], [-v, u, 0.0, 1.0]);
    }
}
