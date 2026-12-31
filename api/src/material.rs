//! GPU material types: the material row's ABI, its flags and classes, and
//! how a device binds the material texture table. Every kind that draws a
//! material (the meshes' drawers, the voxel terrain, decals, sprites,
//! portals) reads them from here.

use bytemuck::{Pod, Zeroable};

use crate::sampling::SceneSampling;

/// Most material textures a table holds on this platform, whatever the
/// device offers ([`helio_core::TEXTURE_TABLE_LIMIT`]); a device's own table
/// is [`MaterialBindingConfig::max_textures`], often smaller.
pub const MAX_MATERIAL_TEXTURES: usize = helio_core::TEXTURE_TABLE_LIMIT;

/// Native features the descriptor-indexed material table needs: the
/// device's texture binding arrays ([`helio_core::TEXTURE_BINDING_ARRAYS`],
/// which a host asks for). A partial set uses the baseline bindings.
pub const BINDLESS_MATERIAL_FEATURES: wgpu::Features = helio_core::TEXTURE_BINDING_ARRAYS;

/// GPU material texture binding implementation selected for one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialBindingMode {
    BindingArray,
    Expanded,
}

/// One authoritative material binding contract shared by the scene and every
/// pass that reads material textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialBindingConfig {
    pub mode: MaterialBindingMode,
    pub max_textures: usize,
}

impl MaterialBindingConfig {
    pub fn for_device(device: &wgpu::Device) -> Self {
        Self::from_capabilities(device.features(), device.limits())
    }

    /// The material binding for adapter/device capabilities: the texture
    /// table's, which Helio core decides
    /// ([`helio_core::texture_table_uses_binding_arrays`],
    /// [`helio_core::texture_table_capacity`]), so the scene's texture store
    /// and every pass that reads the table agree on its size.
    pub fn from_capabilities(features: wgpu::Features, limits: wgpu::Limits) -> Self {
        let mode = if helio_core::texture_table_uses_binding_arrays(features) {
            MaterialBindingMode::BindingArray
        } else {
            MaterialBindingMode::Expanded
        };
        Self {
            mode,
            max_textures: helio_core::texture_table_capacity(features, &limits),
        }
    }

    pub fn uses_binding_arrays(self) -> bool {
        self.mode == MaterialBindingMode::BindingArray
    }

    /// Bindings the table takes from `first_binding`: the sampler, the
    /// textures (one binding array, or one binding per texture), then the
    /// entry buffer (`scene_texture_entries`, [`Self::entries_binding`]) and
    /// the graph materials' texture lists ([`Self::graph_textures_binding`]).
    pub fn binding_count(self) -> u32 {
        self.binding_count_sampled(&SceneSampling::default())
    }

    /// [`Self::binding_count`] for a table that also binds `sampling.extra_samplers()` more
    /// samplers (the `classes` method), right after the first sampler.
    pub fn binding_count_sampled(self, sampling: &SceneSampling) -> u32 {
        let base = match self.mode {
            MaterialBindingMode::BindingArray => 4,
            MaterialBindingMode::Expanded => 3 + self.max_textures as u32,
        };
        base + sampling.extra_samplers()
    }

    /// The binding of the texture entry buffer, after the textures. Read-only storage, two words per virtual id
    /// (`pulsar_scenedb::gpu::texture_entry`), visible to every stage that
    /// reads the table.
    pub fn entries_binding(self, first_binding: u32) -> u32 {
        self.entries_binding_sampled(&SceneSampling::default(), first_binding)
    }

    /// [`Self::entries_binding`] under `sampling`.
    pub fn entries_binding_sampled(self, sampling: &SceneSampling, first_binding: u32) -> u32 {
        first_binding + self.binding_count_sampled(sampling) - 2
    }

    /// The binding of the graph materials' texture lists
    /// ([`crate::MATERIAL_GRAPH_TEXTURES`], `material_graph_textures`): the
    /// last of the table's own, read-only storage.
    pub fn graph_textures_binding(self, first_binding: u32) -> u32 {
        self.graph_textures_binding_sampled(&SceneSampling::default(), first_binding)
    }

    /// [`Self::graph_textures_binding`] under `sampling`.
    pub fn graph_textures_binding_sampled(
        self,
        sampling: &SceneSampling,
        first_binding: u32,
    ) -> u32 {
        first_binding + self.binding_count_sampled(sampling) - 1
    }

    /// The binding of the first texture (the binding array, or texture 0): after the sampler
    /// and the extra ones.
    pub fn textures_binding_sampled(self, sampling: &SceneSampling, first_binding: u32) -> u32 {
        first_binding + 1 + sampling.extra_samplers()
    }

    /// The table's layout from `first_binding`: the material sampler (one,
    /// whatever the table's size: samplers are filter states, not
    /// per-texture resources, so the table never counts against a device's
    /// sampler limits), then the textures, one binding array at
    /// `first_binding + 1` or one binding each from there.
    pub fn append_layout_entries(
        self,
        entries: &mut Vec<wgpu::BindGroupLayoutEntry>,
        first_binding: u32,
        visibility: wgpu::ShaderStages,
    ) {
        self.append_layout_entries_sampled(
            &SceneSampling::default(),
            entries,
            first_binding,
            visibility,
        );
    }

    /// [`Self::append_layout_entries`] for a table with `sampling.extra_samplers()` more
    /// samplers (the `classes` method), at `first_binding + 1`; the textures follow them.
    pub fn append_layout_entries_sampled(
        self,
        sampling: &SceneSampling,
        entries: &mut Vec<wgpu::BindGroupLayoutEntry>,
        first_binding: u32,
        visibility: wgpu::ShaderStages,
    ) {
        let textures = self.textures_binding_sampled(sampling, first_binding);
        let texture_entry = |binding, count| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count,
        };
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: first_binding,
            visibility,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        if sampling.extra_samplers() == 1 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: first_binding + 1,
                visibility,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        match self.mode {
            MaterialBindingMode::BindingArray => {
                let count = std::num::NonZeroU32::new(self.max_textures as u32)
                    .expect("material texture table is non-empty");
                entries.push(texture_entry(textures, Some(count)));
            }
            MaterialBindingMode::Expanded => {
                for index in 0..self.max_textures as u32 {
                    entries.push(texture_entry(textures + index, None));
                }
            }
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: self.entries_binding_sampled(sampling, first_binding),
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(8),
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: self.graph_textures_binding_sampled(sampling, first_binding),
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        });
    }

    /// The table's bind group entries, in [`Self::append_layout_entries`]'
    /// layout.
    pub fn append_bind_group_entries<'a>(
        self,
        entries: &mut Vec<wgpu::BindGroupEntry<'a>>,
        first_binding: u32,
        texture_views: &'a [&'a wgpu::TextureView],
        sampler: &'a wgpu::Sampler,
        texture_entries: &'a wgpu::Buffer,
        graph_textures: &'a wgpu::Buffer,
    ) {
        self.append_bind_group_entries_sampled(
            &SceneSampling::default(),
            entries,
            first_binding,
            texture_views,
            [sampler],
            texture_entries,
            graph_textures,
        );
    }

    /// [`Self::append_bind_group_entries`] for a table with `sampling.extra_samplers()` more
    /// samplers: `samplers` holds the first sampler and then the extra ones.
    pub fn append_bind_group_entries_sampled<'a>(
        self,
        sampling: &SceneSampling,
        entries: &mut Vec<wgpu::BindGroupEntry<'a>>,
        first_binding: u32,
        texture_views: &'a [&'a wgpu::TextureView],
        samplers: impl IntoIterator<Item = &'a wgpu::Sampler>,
        texture_entries: &'a wgpu::Buffer,
        graph_textures: &'a wgpu::Buffer,
    ) {
        let textures = self.textures_binding_sampled(sampling, first_binding);
        let samplers: Vec<&wgpu::Sampler> = samplers.into_iter().collect();
        assert_eq!(
            samplers.len() as u32,
            1 + sampling.extra_samplers(),
            "the table's samplers: the first and the extra ones"
        );
        // A binding array may be given only its first slots (a table that
        // binds partially, `MaterialTextureTable::bindings`); one binding
        // per texture needs them all.
        match self.mode {
            MaterialBindingMode::BindingArray => {
                assert!(
                    (1..=self.max_textures).contains(&texture_views.len()),
                    "{} views for a texture table of {} slots",
                    texture_views.len(),
                    self.max_textures
                );
            }
            MaterialBindingMode::Expanded => assert_eq!(texture_views.len(), self.max_textures),
        }
        for (index, sampler) in samplers.into_iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: first_binding + index as u32,
                resource: wgpu::BindingResource::Sampler(sampler),
            });
        }
        match self.mode {
            MaterialBindingMode::BindingArray => {
                entries.push(wgpu::BindGroupEntry {
                    binding: textures,
                    resource: wgpu::BindingResource::TextureViewArray(texture_views),
                });
            }
            MaterialBindingMode::Expanded => {
                for (index, view) in texture_views.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry {
                        binding: textures + index as u32,
                        resource: wgpu::BindingResource::TextureView(view),
                    });
                }
            }
        }
        entries.push(wgpu::BindGroupEntry {
            binding: self.entries_binding_sampled(sampling, first_binding),
            resource: texture_entries.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: self.graph_textures_binding_sampled(sampling, first_binding),
            resource: graph_textures.as_entire_binding(),
        });
    }
}

/// What a texture-demand word holds before any pixel read its slot
/// (`TEXTURE_DEMAND_UNSEEN` in `material_surface.wgsl`): the host fills the
/// buffer with it before each frame.
pub const TEXTURE_DEMAND_UNSEEN: u32 = u32::MAX;

/// The offset a texture-demand word adds to the level so a level finer than
/// the slot's first resident one (negative) is an unsigned value
/// (`TEXTURE_DEMAND_BIAS` in `material_surface.wgsl`, tested to agree). A
/// word `w` below [`TEXTURE_DEMAND_UNSEEN`] means level `w - BIAS`, counted
/// from the slot's first resident level.
pub const TEXTURE_DEMAND_BIAS: i32 = 16;

/// What an id's demand word holds when a read named it while it had no texture in
/// video memory (evicted, or its first upload not whole): not a level, only "a view
/// still names this texture, bring it back" (`TEXTURE_DEMAND_VACANT_NAMED` in
/// `texture_demand.wgsl`, tested to agree). Below [`TEXTURE_DEMAND_UNSEEN`] and above
/// every level, so a real measurement of the same id wins the `atomicMin`.
pub const TEXTURE_DEMAND_VACANT_NAMED: u32 = u32::MAX - 1;

/// Bytes of a texture-demand buffer for `ids` virtual ids (one `u32` each): 400 KB
/// for a hundred thousand textures.
pub const fn texture_demand_bytes(ids: usize) -> u64 {
    ids as u64 * 4
}

impl MaterialBindingConfig {
    /// The binding of the texture-demand buffer, after the table's own
    /// ([`Self::binding_count`]): the drawer's `texture_demand` declaration
    /// sits there (`material_surface.wgsl`).
    pub fn demand_binding(self, first_binding: u32) -> u32 {
        first_binding + self.binding_count()
    }

    /// The binding of the frame's depth for a feedback pass's guard
    /// (`texture_feedback_depth`, `texture_feedback.wgsl`), after the demand
    /// buffer.
    pub fn feedback_depth_binding(self, first_binding: u32) -> u32 {
        self.demand_binding(first_binding) + 1
    }

    /// The binding of the feedback pass's [`crate::feedback::TextureFeedbackParams`]
    /// (`texture_feedback`), after the depth.
    pub fn feedback_params_binding(self, first_binding: u32) -> u32 {
        self.demand_binding(first_binding) + 2
    }

    /// The layout of a feedback pass's material group: the demand buffer
    /// ([`Self::append_demand_layout_entry`]) and the guard's inputs, which only
    /// the feedback pass binds (a shading pass's group stops at the table).
    pub fn append_feedback_layout_entries(
        self,
        entries: &mut Vec<wgpu::BindGroupLayoutEntry>,
        first_binding: u32,
        visibility: wgpu::ShaderStages,
    ) {
        self.append_demand_layout_entry(entries, first_binding, visibility);
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: self.feedback_depth_binding(first_binding),
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: self.feedback_params_binding(first_binding),
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                    crate::feedback::TextureFeedbackParams,
                >() as u64),
            },
            count: None,
        });
    }

    /// The bind group entries of [`Self::append_feedback_layout_entries`]: the
    /// table's demand buffer and feedback parameters
    /// ([`MaterialTextureBindings`]) and `depth`, the frame's depth view.
    pub fn append_feedback_bind_group_entries<'a>(
        self,
        entries: &mut Vec<wgpu::BindGroupEntry<'a>>,
        first_binding: u32,
        textures: &MaterialTextureBindings<'a>,
        depth: &'a wgpu::TextureView,
    ) {
        self.append_demand_bind_group_entry(entries, first_binding, textures.demand);
        entries.push(wgpu::BindGroupEntry {
            binding: self.feedback_depth_binding(first_binding),
            resource: wgpu::BindingResource::TextureView(depth),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: self.feedback_params_binding(first_binding),
            resource: textures.feedback.as_entire_binding(),
        });
    }

    /// The texture-demand buffer's layout entry ([`Self::demand_binding`]):
    /// written by every stage that records the textures it reads
    /// (`texture_demand.wgsl`: a feedback pass, a compute reader), so a
    /// read-write storage buffer.
    pub fn append_demand_layout_entry(
        self,
        entries: &mut Vec<wgpu::BindGroupLayoutEntry>,
        first_binding: u32,
        visibility: wgpu::ShaderStages,
    ) {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: self.demand_binding(first_binding),
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        });
    }

    /// The texture-demand buffer's bind group entry
    /// ([`MaterialTextureBindings::demand`]).
    pub fn append_demand_bind_group_entry<'a>(
        self,
        entries: &mut Vec<wgpu::BindGroupEntry<'a>>,
        first_binding: u32,
        demand: &'a wgpu::Buffer,
    ) {
        entries.push(wgpu::BindGroupEntry {
            binding: self.demand_binding(first_binding),
            resource: demand.as_entire_binding(),
        });
    }
}

/// Material workflow discriminant.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialWorkflow {
    Metallic = 0,
    Specular = 1,
}

/// Feature flags for [`GpuMaterial::flags`].
///
/// Each flag toggles a warp-uniform branch in the generated WGSL; disabled
/// features cost zero instructions via constant-condition elimination.
pub const FLAG_DOUBLE_SIDED: u32 = 1 << 0;
pub const FLAG_ALPHA_BLEND: u32 = 1 << 1;
pub const FLAG_ALPHA_TEST: u32 = 1 << 2;
pub const FLAG_HAS_NORMAL_MAP: u32 = 1 << 3;
pub const FLAG_HAS_CLEAR_COAT: u32 = 1 << 4;
pub const FLAG_HAS_SUBSURFACE: u32 = 1 << 5;
pub const FLAG_HAS_ANISOTROPY: u32 = 1 << 6;
pub const FLAG_HAS_CUSTOM_SHADER: u32 = 1 << 7;
pub const FLAG_TRANSPARENT_ONLY: u32 = 1 << 8;
pub const FLAG_FORWARD_SHADING: u32 = 1 << 9;
/// The material's texture slots, UV transforms and texture parameters are
/// its [`crate::MaterialTextureData`] row (same row index, under
/// [`crate::MATERIAL_TEXTURE_DATA`]). Without it the shaders derive them
/// from the row's `tex_*` slots with identity UVs, so a row written by
/// someone who authors no texture data never reads a stale one.
pub const FLAG_TEXTURE_DATA: u32 = 1 << 10;
/// The material may emit light: a surface with a non-zero emission, or a
/// graph that feeds its emissive output. Which surfaces can light others, for
/// what lists emitters (the meshes' ray-traced scene). What it emits where is
/// the material's evaluation, never this bit.
pub const FLAG_EMITS: u32 = 1 << 11;
/// The surface glows without lighting the scene: it carries emission but is no
/// light (never [`FLAG_EMITS`], so no emitter) and a diffuse consumer's ray
/// hit reads no emission from it (no bounce light). The raster and reflection
/// hits still show the glow. WGSL: `material_emission_lights`.
pub const FLAG_GLOW_ONLY: u32 = 1 << 14;

/// The base colour is multiplied by the vertex colour of the mesh it is drawn
/// on (glTF's `COLOR_0`), and by its alpha where the surface is blended. A
/// graph material reads the colour itself (its `vertex_color` node) and does
/// not look at this.
pub const FLAG_VERTEX_COLOR: u32 = 1 << 15;

/// The emission flags of a material row: `glows` whether it may emit,
/// `lights_scene` whether that emission lights other surfaces.
pub const fn emission_flags(glows: bool, lights_scene: bool) -> u32 {
    match (glows, lights_scene) {
        (false, _) => 0,
        (true, true) => FLAG_EMITS,
        (true, false) => FLAG_GLOW_ONLY,
    }
}
/// A thin two-sided surface lets light through: `class_params[0]` is the share
/// of the light on one side that leaves the other, whatever the class (a
/// material graph that sets its `transmission` pin, whose class is the
/// graph's own; [`MATERIAL_CLASS_FOLIAGE`] needs no flag). What a reader that
/// cannot run the graph (a ray's hit, the impostor bake) reads
/// (`material_transmission`).
pub const FLAG_TRANSMISSIVE: u32 = 1 << 12;
/// The largest transmission share a material holds (`class_params[0]`, a multiple of its colour). A leaf's
/// colour is dark and the light it lets through can be several times it; what bounds it is energy, what it
/// reflects and lets through together never above what reaches it (`surface_transmission_bound` of the
/// frame's surface), not its colour. Eight is where that bound holds for any leaf colour darker than 0.11.
pub const TRANSMISSION_MAX: f32 = 8.0;
/// Glass and liquids (`KHR_materials_transmission`, `_volume`, `_ior`): the
/// surface lets the scene behind it through by refraction, not by scattering
/// (that is [`FLAG_TRANSMISSIVE`]). `class_params[1]` is the share of the light
/// that is transmitted (0 to 1); `class_params[2]` and `[3]` hold the volume
/// under the surface (thickness in metres and the absorption coefficient per
/// metre by colour, packed as half floats: [`crate::MaterialGlass`]); the
/// index of refraction is `roughness_metallic[2]`. Read through
/// [`crate::MaterialRow::glass`] and the WGSL `material_glass`.
pub const FLAG_SPECULAR_TRANSMISSION: u32 = 1 << 13;

/// Material class shader archetypes.
pub const MATERIAL_CLASS_DEFAULT: u32 = 0;
pub const MATERIAL_CLASS_CLEAR_COAT: u32 = 1;
pub const MATERIAL_CLASS_SUBSURFACE: u32 = 2;
pub const MATERIAL_CLASS_ANISOTROPIC: u32 = 3;
pub const MATERIAL_CLASS_SKIN: u32 = 4;
/// Two-sided foliage: light from behind passes through, tinted by the
/// colour; `class_params[0]` is the share of light that passes
/// ([`crate::MaterialRow::foliage`]).
pub const MATERIAL_CLASS_FOLIAGE: u32 = 5;
/// The first class a host registers its own templates at
/// (`RadiantTemplateRegistry::register_str`); the built-ins are below it.
pub const FIRST_CUSTOM_MATERIAL_CLASS: u32 = 6;
pub const MATERIAL_CLASS_CUSTOM: u32 = 0xFFFF;

/// GPU material data. 96 bytes.
///
/// All texture indices reference the global material texture table. Depending
/// on device capabilities, that table is either descriptor-indexed or expanded
/// into ordinary texture/sampler bindings.
/// If a texture is not present, the index is u32::MAX.
///
/// # WGSL equivalent
/// ```wgsl
/// struct GpuMaterial {
///     base_color:           vec4<f32>,
///     emissive:             vec4<f32>,
///     roughness_metallic:   vec4<f32>,   // x=roughness, y=metallic, z=ior, w=specular
///     tex_base_color:       u32,
///     tex_normal:           u32,
///     tex_roughness:        u32,
///     tex_emissive:         u32,
///     tex_occlusion:        u32,
///     workflow:             u32,
///     flags:                u32,
///     material_class:       u32,
///     class_params:         vec4<f32>,
/// }
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    /// Base color (RGBA linear)
    pub base_color: [f32; 4],
    /// Emissive color (RGB) + unused (w)
    pub emissive: [f32; 4],
    /// x=roughness, y=metallic/specular_strength, z=IOR, w=specular_tint
    pub roughness_metallic: [f32; 4],
    /// Bindless texture indices
    pub tex_base_color: u32,
    pub tex_normal: u32,
    pub tex_roughness: u32,
    pub tex_emissive: u32,
    pub tex_occlusion: u32,
    /// MaterialWorkflow discriminant
    pub workflow: u32,
    /// Feature flags (see `FLAG_*` constants)
    pub flags: u32,
    /// Material class selector (see `MATERIAL_CLASS_*` constants)
    pub material_class: u32,
    /// Class-specific parameters interpreted by the active Radiant template.
    /// The default PBR template ignores these; custom templates can use them
    /// for any purpose (e.g. clear-coat strength, subsurface colour, anisotropy direction).
    pub class_params: [f32; 4],
}

impl GpuMaterial {
    /// Index used to indicate "no texture bound"
    pub const NO_TEXTURE: u32 = u32::MAX;
}

/// Borrowed material-texture state for passes that sample the material
/// texture table.
#[derive(Clone, Copy)]
pub struct MaterialTextureBindings<'a> {
    /// The materials' [`crate::MaterialTextureData`] rows
    /// ([`crate::MATERIAL_TEXTURE_DATA`]; one zero row where the scene keeps
    /// none), read for a material with [`FLAG_TEXTURE_DATA`].
    pub material_textures: &'a wgpu::Buffer,
    /// The table's views from physical slot 0: every slot, or where the device binds
    /// texture arrays partially ([`helio_core::texture_table_binds_partially`])
    /// the slots the scene's textures occupy (at least one), which a binding
    /// array takes as it is (`MaterialBindingConfig::append_bind_group_entries`).
    /// A slot past it holds no texture.
    pub texture_views: &'a [&'a wgpu::TextureView],
    /// The one sampler every texture is read through (`scene_sampler`).
    pub sampler: &'a wgpu::Sampler,
    /// The texture entries, two words per virtual id (`scene_texture_entries`): what
    /// turns a row's handle into a physical slot, kept in step with the scene's
    /// texture store from its change journal ([`MaterialTextureTable::sync`]).
    pub entries: &'a wgpu::Buffer,
    /// The graph materials' texture lists ([`crate::MATERIAL_GRAPH_TEXTURES`];
    /// one zero word where the scene keeps none).
    pub graph_textures: &'a wgpu::Buffer,
    /// The texture-demand buffer, one `atomic<u32>` per virtual id
    /// ([`texture_demand_bytes`]), which the recording stages lower with the
    /// mip each slot is read at ([`TEXTURE_DEMAND_BIAS`]): a kind's feedback
    /// pass and the compute readers bind it beside the table
    /// ([`MaterialBindingConfig::append_demand_layout_entry`]); a shading pass
    /// does not. The host resets it each frame and reads it back
    /// ([`crate::TextureDemandPort`]).
    pub demand: &'a wgpu::Buffer,
    /// The feedback pass's parameters for this frame
    /// ([`crate::feedback::TextureFeedbackParams`]: which texel of each block
    /// it samples), a read-only storage buffer (a uniform buffer cannot share a group with the binding array) the table's publisher writes once a frame.
    pub feedback: &'a wgpu::Buffer,
    /// The texel of each block the feedback pass samples this frame (the
    /// contents of [`Self::feedback`]), which the pass's viewport follows
    /// ([`crate::feedback::viewport`]).
    pub feedback_origin: [u32; 2],
    pub version: u64,
}

#[cfg(test)]
mod material_binding_tests {
    use super::{
        MaterialBindingConfig, MaterialBindingMode, BINDLESS_MATERIAL_FEATURES,
        MAX_MATERIAL_TEXTURES,
    };

    fn limits(sampled_textures: u32, samplers: u32, bindings: u32) -> wgpu::Limits {
        wgpu::Limits {
            max_sampled_textures_per_shader_stage: sampled_textures,
            max_samplers_per_shader_stage: samplers,
            max_bindings_per_bind_group: bindings,
            ..wgpu::Limits::default()
        }
    }

    #[test]
    fn missing_or_partial_binding_array_features_select_expanded_bindings() {
        for features in [
            wgpu::Features::empty(),
            wgpu::Features::TEXTURE_BINDING_ARRAY,
            wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ] {
            let config = MaterialBindingConfig::from_capabilities(features, limits(16, 16, 64));
            assert_eq!(config.mode, MaterialBindingMode::Expanded);
            assert_eq!(
                config.max_textures,
                (16 - helio_core::TEXTURE_TABLE_RESERVE).min(MAX_MATERIAL_TEXTURES)
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn complete_binding_array_feature_pair_selects_descriptor_indexing() {
        // A D3D12 tier-2 device: a million descriptors, 2048 samplers in its
        // shader-visible heap, which the table's one sampler does not count
        // against.
        let limits = wgpu::Limits {
            max_binding_array_elements_per_shader_stage: 1_000_000,
            max_binding_array_sampler_elements_per_shader_stage: 2048,
            ..limits(16, 16, 8)
        };
        let config = MaterialBindingConfig::from_capabilities(BINDLESS_MATERIAL_FEATURES, limits);
        assert_eq!(config.mode, MaterialBindingMode::BindingArray);
        // The table follows the binding-array limits, not the per-stage
        // ones: thousands of textures on a desktop GPU.
        assert_eq!(config.max_textures, MAX_MATERIAL_TEXTURES);

        let mut entries = Vec::new();
        config.append_layout_entries(&mut entries, 2, wgpu::ShaderStages::FRAGMENT);
        assert_eq!(entries.len() as u32, config.binding_count());
        // One sampler at the first binding, then one texture array.
        assert_eq!(entries[0].binding, 2);
        assert!(matches!(entries[0].ty, wgpu::BindingType::Sampler(_)));
        assert_eq!(entries[0].count, None);
        assert_eq!(entries[1].binding, 3);
        assert!(matches!(entries[1].ty, wgpu::BindingType::Texture { .. }));
        assert_eq!(
            entries[1].count.map(|count| count.get() as usize),
            Some(config.max_textures)
        );
    }

    #[test]
    fn expanded_binding_count_is_bounded_by_the_bind_group() {
        // 20 bindings: two of the reader's, the sampler, the entry buffer, the graph lists
        // and 15 textures; the device's two samplers do not bound it.
        let config =
            MaterialBindingConfig::from_capabilities(wgpu::Features::empty(), limits(64, 2, 20));
        assert_eq!(config.mode, MaterialBindingMode::Expanded);
        assert_eq!(config.max_textures, 15);

        let mut entries = Vec::new();
        config.append_layout_entries(&mut entries, 2, wgpu::ShaderStages::FRAGMENT);
        assert_eq!(entries.len(), 18);
        assert_eq!(entries.len() as u32, config.binding_count());
        assert_eq!(entries.first().map(|entry| entry.binding), Some(2));
        assert!(matches!(entries[0].ty, wgpu::BindingType::Sampler(_)));
        // The entry buffer and the graph lists are the last of the table's bindings.
        assert_eq!(config.entries_binding(2), 18);
        assert_eq!(entries.last().map(|entry| entry.binding), Some(19));
        assert_eq!(
            entries.last().map(|entry| entry.binding),
            Some(config.graph_textures_binding(2))
        );
        assert!(matches!(
            entries.last().unwrap().ty,
            wgpu::BindingType::Buffer { .. }
        ));
        assert_eq!(
            entries
                .iter()
                .filter(|entry| matches!(entry.ty, wgpu::BindingType::Sampler(_)))
                .count(),
            1
        );
        assert!(entries.iter().all(|entry| entry.count.is_none()));
    }
}

#[cfg(test)]
mod no_texture_tests {
    /// The shader repeats the number for "no texture".
    #[test]
    fn the_shaders_no_texture_is_the_hosts() {
        assert_eq!(super::GpuMaterial::NO_TEXTURE, 0xffff_ffff);
        assert!(include_str!("../shaders/material_row.wgsl")
            .contains("const MATERIAL_NO_TEXTURE: u32 = 0xffffffffu;"));
    }

    /// The shader repeats the largest transmission share.
    #[test]
    fn the_shaders_transmission_max_is_the_hosts() {
        assert_eq!(super::TRANSMISSION_MAX, 8.0);
        assert!(include_str!("../shaders/material_row.wgsl")
            .contains("const MATERIAL_TRANSMISSION_MAX: f32 = 8.0;"));
    }
}
