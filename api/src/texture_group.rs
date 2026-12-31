//! The scene's texture table as a bind group of its own, for a program that
//! reads the table and no material rows ([`SceneTextureGroup`]).

use crate::{
    without_texture_demand, MaterialBindingConfig, MaterialStandIn, MaterialTable,
    SCENE_TEXTURE_TABLE_SNIPPET, TEXTURE_DEMAND_SNIPPET,
};

/// The table, bound at 0 and up of one group. A program with it can call
/// `scene_texture_sample*` and records no demand
/// ([`without_texture_demand`]): what a forward drawer without materials needs
/// for what other kinds paint on its surfaces.
pub struct SceneTextureGroup {
    binding: MaterialBindingConfig,
    layout: wgpu::BindGroupLayout,
    /// For a frame without the materials' table.
    stand_in: Option<MaterialStandIn>,
    /// The table's version and its group.
    bound: Option<(u64, wgpu::BindGroup)>,
}

impl SceneTextureGroup {
    /// Storage buffers the group adds to each stage that sees it.
    pub const STORAGE_BUFFERS: u32 = 2;

    /// The device's table, seen by `stages`.
    pub fn new(device: &wgpu::Device, stages: wgpu::ShaderStages) -> Self {
        let binding = MaterialBindingConfig::for_device(device);
        let mut entries = Vec::new();
        binding.append_layout_entries(&mut entries, 0, stages);
        Self {
            binding,
            layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Scene textures BGL"),
                entries: &entries,
            }),
            stand_in: None,
            bound: None,
        }
    }

    /// Sampled textures `binding`'s table adds to a stage: none where it is one
    /// binding array.
    pub fn sampled_textures(binding: MaterialBindingConfig) -> u32 {
        if binding.uses_binding_arrays() {
            0
        } else {
            binding.max_textures as u32
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// `source` with the device's table in `group`.
    pub fn program(&self, source: &str, group: u32) -> String {
        Self::program_with(self.binding, source, group)
    }

    /// [`Self::program`] for the table `binding` describes, on no device.
    pub fn program_with(binding: MaterialBindingConfig, source: &str, group: u32) -> String {
        let table = SCENE_TEXTURE_TABLE_SNIPPET.marker;
        let demand = TEXTURE_DEMAND_SNIPPET.marker;
        let text = format!(
            "enable wgpu_binding_array;\n{source}\n{demand}\n{table}\n//!declare scene_texture_table({group}, 0)\n"
        );
        binding.lower_scene_texture_table(&without_texture_demand(&text))
    }

    /// The group of this frame's `table`, or of white textures without one.
    pub fn bind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        table: Option<&MaterialTable>,
    ) -> &wgpu::BindGroup {
        let views = table.map(MaterialTable::view_refs);
        let textures = match (table, &views) {
            (Some(table), Some(views)) => table.bindings(views),
            _ => self
                .stand_in
                .get_or_insert_with(|| MaterialStandIn::new(device, queue))
                .textures(),
        };
        if self
            .bound
            .as_ref()
            .is_none_or(|(version, _)| *version != textures.version)
        {
            let mut entries = Vec::new();
            self.binding.append_bind_group_entries(
                &mut entries,
                0,
                textures.texture_views,
                textures.sampler,
                textures.entries,
                textures.graph_textures,
            );
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Scene textures BG"),
                layout: &self.layout,
                entries: &entries,
            });
            self.bound = Some((textures.version, group));
        }
        &self.bound.as_ref().expect("just bound").1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MaterialBindingMode;

    #[test]
    fn a_program_gets_the_table_and_records_nothing() {
        for mode in [
            MaterialBindingMode::BindingArray,
            MaterialBindingMode::Expanded,
        ] {
            let binding = MaterialBindingConfig {
                mode,
                max_textures: 4,
            };
            let source = "@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return scene_texture_sample_grad(1u, uv, vec2<f32>(0.1, 0.0), vec2<f32>(0.0, 0.1));
}";
            let text = SceneTextureGroup::program_with(binding, source, 2);
            assert!(text.contains("@group(2) @binding(0) var scene_sampler"));
            assert!(!text.contains("var<storage, read_write>"));
            naga::front::wgsl::parse_str(&text)
                .unwrap_or_else(|error| panic!("{mode:?}: {}", error.emit_to_string(&text)));
        }
    }
}
