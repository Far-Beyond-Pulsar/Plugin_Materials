//! The sampler every scene material texture is read through.
//!
//! The material texture table shares one sampler across its slots. Left alone
//! it is wgpu's default: nearest filtering and clamp-to-edge, which makes mips
//! pick a level by screen footprint but then read it with point sampling, and
//! stops a texture tiling past `[0, 1]`. The engine sets a better default
//! here, and projects can change it in their `texture_sampling` settings
//! (registered by the plugin root through [`register`]):
//!
//! | project setting (`texture_sampling`) | default | meaning |
//! |---|---|---|
//! | `filter` | `"trilinear"` | `"trilinear"`, `"bilinear"` (no blend between mips) or `"nearest"` (pixel art) |
//! | `anisotropy` | `8` | 1 to 16; only applies to `"trilinear"` |
//! | `anisotropic_demand` | `false` | whether the texture demand asks for the finer mip an anisotropic read takes (more video memory) |
//! | `wrap` | `"repeat"` | `"repeat"` or `"clamp"` |
//! | `parallax_steps` | `"64"` | the parallax occlusion march's step cap (`helio_mats::Parallax`): `"0"` (off), `"16"`, `"32"`, `"64"`, `"128"` |

use engine_state::settings::{
    ConfigManager, ConfigValue, DropdownOption, FieldType, NS_PROJECT, NamespaceSchema,
    SchemaEntry, Validator,
};

/// The project settings owner of the material sampler (the key names are the materials api's:
/// the shared read follows the same settings, `helio_mats::sampling`).
pub const OWNER: &str = helio_mats::sampling::OWNER;

/// Register the `project.texture_sampling` settings (the plugin root submits
/// this through `ProjectSettingsRegistration`).
pub fn register(cfg: &'static ConfigManager) {
    let defaults = SamplerSettings::default();
    let schema = NamespaceSchema::new("Texture Sampling", "How material textures are read")
        .setting(
            "filter",
            SchemaEntry::new("How material textures are filtered", "trilinear")
                .label("Texture Filtering")
                .page("Sampling")
                .field_type(FieldType::Dropdown {
                    options: vec![
                        DropdownOption::new("Trilinear (smooth, anisotropic)", "trilinear"),
                        DropdownOption::new("Bilinear", "bilinear"),
                        DropdownOption::new("Nearest (pixel art)", "nearest"),
                    ],
                })
                .validator(Validator::string_one_of(["trilinear", "bilinear", "nearest"])),
        )
        .setting(
            "anisotropy",
            SchemaEntry::new(
                "Anisotropic filtering level; only applies to trilinear filtering",
                i64::from(defaults.anisotropy),
            )
            .label("Anisotropy")
            .page("Sampling")
            .field_type(FieldType::NumberInput {
                min: Some(1.0),
                max: Some(16.0),
                step: Some(1.0),
            })
            .validator(Validator::int_range(1, 16)),
        )
        .setting(
            helio_mats::sampling::keys::ANISOTROPY_METHOD,
            SchemaEntry::new(
                "How a texture group's own anisotropy (Texture Quality, <group>_anisotropy) is applied: `global` ignores it (every texture reads with the Anisotropy above, no cost); `gradient` reads all textures with one 16x sampler and limits the footprint of each in the shader (a few arithmetic operations a sample). Applies when the renderer is rebuilt, as the other keys of this page",
                "global",
            )
            .label("Anisotropy Method")
            .page("Sampling")
            .field_type(FieldType::Dropdown {
                options: vec![
                    DropdownOption::new("Global (one value, no cost)", "global"),
                    DropdownOption::new("Per group by gradient (one sampler)", "gradient"),
                ],
            })
            .validator(Validator::string_one_of(["global", "gradient"])),
        )
        .setting(
            helio_mats::sampling::keys::ANISOTROPIC_DEMAND,
            SchemaEntry::new(
                "Keep the finer mip levels anisotropic filtering reads on surfaces seen at an angle. Off, texture streaming keeps the level an unfiltered read takes, so such surfaces can be blurrier than the sampler allows. On, those textures can hold finer levels and use more video memory, within the streaming budget. Trilinear filtering only; applies when the renderer is rebuilt",
                false,
            )
            .label("Anisotropic Texture Demand")
            .page("Sampling")
            .field_type(FieldType::Checkbox),
        )
        .setting(
            "wrap",
            SchemaEntry::new("What happens to texture coordinates outside 0 to 1", "repeat")
                .label("Texture Wrap")
                .page("Sampling")
                .field_type(FieldType::Dropdown {
                    options: vec![
                        DropdownOption::new("Repeat", "repeat"),
                        DropdownOption::new("Clamp to edge", "clamp"),
                    ],
                })
                .validator(Validator::string_one_of(["repeat", "clamp"])),
        )
        .setting(
            helio_mats::parallax::STEPS_KEY,
            SchemaEntry::new(
                "The most steps a pixel's parallax occlusion march takes, for materials whose graph reads a relief with a Parallax Occlusion UV node. A pixel takes one step per two pixels its relief moves the texture on screen, so the limit only binds up close at grazing views; a surface whose relief moves it by less than a pixel takes none. Off reads every texture at its plain UV (flat relief, no cost)",
                helio_mats::Parallax::default().steps.to_string(),
            )
            .label("Parallax Occlusion Steps")
            .page("Parallax")
            .field_type(FieldType::Dropdown {
                options: helio_mats::parallax::STEP_CHOICES
                    .iter()
                    .map(|steps| match steps {
                        0 => DropdownOption::new("Off", "0"),
                        steps => DropdownOption::new(format!("Up to {steps}"), steps.to_string()),
                    })
                    .collect(),
            })
            .validator(Validator::string_one_of(
                helio_mats::parallax::STEP_CHOICES.map(|steps| steps.to_string()),
            )),
        );
    let _ = cfg.register(NS_PROJECT, OWNER, schema);
}

/// How texture coordinates outside `[0, 1]` are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Repeat,
    Clamp,
}

pub use helio_mats::sampling::{AnisotropyMethod, Filter};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplerSettings {
    pub filter: Filter,
    /// Requested anisotropy, 1 to 16. Honoured only for trilinear filtering.
    pub anisotropy: u16,
    pub wrap: Wrap,
    /// How a texture group's anisotropy reaches the read (`anisotropy_method`): with
    /// `gradient` the one sampler is 16x and the read limits each texture.
    pub method: AnisotropyMethod,
}

impl Default for SamplerSettings {
    fn default() -> Self {
        Self {
            filter: Filter::Trilinear,
            anisotropy: 8,
            wrap: Wrap::Repeat,
            method: AnisotropyMethod::Global,
        }
    }
}

impl SamplerSettings {
    /// Read the project's `texture_sampling` settings, falling back to the
    /// defaults for anything missing or unrecognised.
    pub fn from_project() -> Self {
        let get = |key: &str| {
            engine_state::settings::global_config()
                .get(NS_PROJECT, OWNER, key)
                .ok()
        };
        let text = |key: &str| match get(key) {
            Some(ConfigValue::String(value)) => Some(value),
            _ => None,
        };
        let anisotropy = match get(helio_mats::sampling::keys::ANISOTROPY) {
            Some(ConfigValue::Int(value)) => Some(value),
            _ => None,
        };
        let mut settings = Self::from_values(
            text(helio_mats::sampling::keys::FILTER).as_deref(),
            anisotropy,
            text(helio_mats::sampling::keys::WRAP).as_deref(),
        );
        // The method is the shared read's too: one reading of it, the api's.
        settings.method = helio_mats::sampling::SceneSampling::current().method;
        settings
    }

    /// The settings the given raw values mean.
    pub fn from_values(filter: Option<&str>, anisotropy: Option<i64>, wrap: Option<&str>) -> Self {
        let defaults = Self::default();
        Self {
            filter: filter.and_then(Filter::parse).unwrap_or(defaults.filter),
            anisotropy: anisotropy.map_or(defaults.anisotropy, |n| n.clamp(1, 16) as u16),
            wrap: match wrap.map(str::to_ascii_lowercase).as_deref() {
                Some("clamp") => Wrap::Clamp,
                Some("repeat") => Wrap::Repeat,
                _ => defaults.wrap,
            },
            method: defaults.method,
        }
    }

    /// These settings with the anisotropy method the word names (case-insensitive; one the
    /// shared read cannot follow with this filter, or an unknown word, is `global`).
    pub fn with_method(mut self, word: &str) -> Self {
        self.method = helio_mats::sampling::SceneSampling::from_values(
            Some(match self.filter {
                Filter::Trilinear => "trilinear",
                Filter::Bilinear => "bilinear",
                Filter::Nearest => "nearest",
            }),
            None,
            Some(word),
            None,
        )
        .method;
        self
    }

    /// The wgpu sampler these settings describe.
    ///
    /// wgpu rejects an anisotropy above 1 unless the magnification, minification
    /// and mipmap filters are all linear, so anisotropy is applied only for
    /// trilinear filtering.
    pub fn descriptor(&self) -> wgpu::SamplerDescriptor<'static> {
        let (texel, mip, anisotropy) = match self.filter {
            Filter::Trilinear => (
                wgpu::FilterMode::Linear,
                wgpu::MipmapFilterMode::Linear,
                helio_mats::sampling::SceneSampling {
                    method: self.method,
                    project: u32::from(self.anisotropy),
                    ..Default::default()
                }
                .sampler_anisotropy() as u16,
            ),
            Filter::Bilinear => (wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Nearest, 1),
            Filter::Nearest => (
                wgpu::FilterMode::Nearest,
                wgpu::MipmapFilterMode::Nearest,
                1,
            ),
        };
        let address = match self.wrap {
            Wrap::Repeat => wgpu::AddressMode::Repeat,
            Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
        };
        wgpu::SamplerDescriptor {
            label: Some("Scene Material Sampler"),
            address_mode_u: address,
            address_mode_v: address,
            address_mode_w: address,
            mag_filter: texel,
            min_filter: texel,
            mipmap_filter: mip,
            anisotropy_clamp: anisotropy,
            ..Default::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_trilinear_anisotropic_and_repeating() {
        let descriptor = SamplerSettings::default().descriptor();
        assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Linear);
        assert_eq!(descriptor.min_filter, wgpu::FilterMode::Linear);
        assert_eq!(descriptor.mipmap_filter, wgpu::MipmapFilterMode::Linear);
        assert_eq!(descriptor.anisotropy_clamp, 8);
        assert_eq!(descriptor.address_mode_u, wgpu::AddressMode::Repeat);
        assert_eq!(descriptor.address_mode_v, wgpu::AddressMode::Repeat);
    }

    #[test]
    fn settings_are_read_case_insensitively_and_unknown_values_fall_back() {
        let nearest = SamplerSettings::from_values(Some("NEAREST"), Some(4), Some("Clamp"));
        assert_eq!(nearest.filter, Filter::Nearest);
        assert_eq!(nearest.wrap, Wrap::Clamp);
        assert_eq!(
            SamplerSettings::from_values(Some("sparkly"), None, Some("mirror")),
            SamplerSettings::default(),
            "unknown words mean the defaults"
        );
        assert_eq!(
            SamplerSettings::from_values(None, Some(0), None).anisotropy,
            1
        );
        assert_eq!(
            SamplerSettings::from_values(None, Some(99), None).anisotropy,
            16
        );
    }

    #[test]
    fn anisotropy_only_goes_with_filters_wgpu_accepts_it_for() {
        for filter in [Filter::Bilinear, Filter::Nearest] {
            let descriptor = SamplerSettings {
                filter,
                anisotropy: 16,
                wrap: Wrap::Repeat,
                ..Default::default()
            }
            .descriptor();
            assert_eq!(
                descriptor.anisotropy_clamp, 1,
                "{filter:?} cannot be anisotropic"
            );
        }
        let nearest = SamplerSettings {
            filter: Filter::Nearest,
            ..Default::default()
        }
        .descriptor();
        assert_eq!(nearest.mag_filter, wgpu::FilterMode::Nearest);
        let bilinear = SamplerSettings {
            filter: Filter::Bilinear,
            ..Default::default()
        }
        .descriptor();
        assert_eq!(
            bilinear.mipmap_filter,
            wgpu::MipmapFilterMode::Nearest,
            "no blend between mips"
        );
    }

    /// Every combination must be a sampler a real device accepts: wgpu panics
    /// on an invalid descriptor, and a default that does that would stop the
    /// editor at startup.
    #[test]
    fn every_combination_is_a_valid_sampler_on_a_real_device() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let Ok((device, _queue)) = pollster::block_on(adapter.request_device(&Default::default()))
        else {
            eprintln!("no GPU device; skipping");
            return;
        };
        for filter in [Filter::Trilinear, Filter::Bilinear, Filter::Nearest] {
            for wrap in [Wrap::Repeat, Wrap::Clamp] {
                for anisotropy in [1, 2, 8, 16] {
                    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let _sampler = device.create_sampler(
                        &SamplerSettings {
                            filter,
                            anisotropy,
                            wrap,
                            ..Default::default()
                        }
                        .descriptor(),
                    );
                    let error = pollster::block_on(scope.pop());
                    assert!(
                        error.is_none(),
                        "{filter:?}/{wrap:?}/{anisotropy}: {error:?}"
                    );
                }
            }
        }
    }

    /// Every value the settings' dropdowns store is one the sampler reads, and
    /// each picks a different sampler (a dropdown that stored its labels made
    /// Nearest and Clamp unreachable).
    #[test]
    fn every_stored_choice_reaches_the_sampler() {
        let cfg: &'static ConfigManager = Box::leak(Box::new(ConfigManager::new()));
        register(cfg);
        let settings = cfg.list_settings(NS_PROJECT, OWNER).expect("registered");
        let values = |key: &str| -> Vec<String> {
            match settings
                .iter()
                .find(|info| info.key == key)
                .and_then(|info| info.field_type.clone())
            {
                Some(FieldType::Dropdown { options }) => {
                    options.into_iter().map(|o| o.value).collect()
                }
                other => panic!("{key} is not a dropdown: {other:?}"),
            }
        };
        let filters: Vec<Filter> = values("filter")
            .iter()
            .map(|v| SamplerSettings::from_values(Some(v), None, None).filter)
            .collect();
        assert_eq!(
            filters,
            [Filter::Trilinear, Filter::Bilinear, Filter::Nearest]
        );
        let wraps: Vec<Wrap> = values("wrap")
            .iter()
            .map(|v| SamplerSettings::from_values(None, None, Some(v)).wrap)
            .collect();
        assert_eq!(wraps, [Wrap::Repeat, Wrap::Clamp]);
    }
}

#[cfg(test)]
mod anisotropy_method_tests {
    use super::*;

    /// A project with none of the new keys: the default is the global method, the sampler is the
    /// project's and the schema says the same.
    #[test]
    fn anisotropic_demand_is_registered_off() {
        let cfg: &'static ConfigManager = Box::leak(Box::new(ConfigManager::new()));
        register(cfg);
        let settings = cfg.list_settings(NS_PROJECT, OWNER).expect("registered");
        let demand = settings
            .iter()
            .find(|info| info.key == helio_mats::sampling::keys::ANISOTROPIC_DEMAND)
            .expect("the key is registered");
        assert_eq!(demand.default_value, ConfigValue::Bool(false));
    }

    #[test]
    fn the_schema_default_is_the_typed_default_and_global() {
        let cfg: &'static ConfigManager = Box::leak(Box::new(ConfigManager::new()));
        register(cfg);
        let settings = cfg.list_settings(NS_PROJECT, OWNER).expect("registered");
        let method = settings
            .iter()
            .find(|info| info.key == helio_mats::sampling::keys::ANISOTROPY_METHOD)
            .expect("the method key is registered");
        assert_eq!(method.default_value, ConfigValue::String("global".into()));
        assert_eq!(SamplerSettings::default().method, AnisotropyMethod::Global);
        assert_eq!(SamplerSettings::default().descriptor().anisotropy_clamp, 8);
    }

    /// Every value the dropdown stores is a method the read follows, each a different one, and
    /// the method changes the sampler: `gradient` is 16x whatever the project's value.
    #[test]
    fn every_stored_method_reaches_the_sampler() {
        let cfg: &'static ConfigManager = Box::leak(Box::new(ConfigManager::new()));
        register(cfg);
        let settings = cfg.list_settings(NS_PROJECT, OWNER).expect("registered");
        let options = match settings
            .iter()
            .find(|info| info.key == helio_mats::sampling::keys::ANISOTROPY_METHOD)
            .and_then(|info| info.field_type.clone())
        {
            Some(FieldType::Dropdown { options }) => {
                options.into_iter().map(|o| o.value).collect::<Vec<_>>()
            }
            other => panic!("not a dropdown: {other:?}"),
        };
        assert_eq!(
            options,
            ["global", "gradient"],
            "`classes` waits for every reader to bind its second sampler"
        );
        let methods: Vec<AnisotropyMethod> = options
            .iter()
            .map(|word| SamplerSettings::default().with_method(word).method)
            .collect();
        assert_eq!(
            methods,
            [AnisotropyMethod::Global, AnisotropyMethod::Gradient]
        );
        let anisotropic = |word: &str, anisotropy: u16| {
            SamplerSettings {
                anisotropy,
                ..Default::default()
            }
            .with_method(word)
            .descriptor()
            .anisotropy_clamp
        };
        assert_eq!(
            (anisotropic("global", 4), anisotropic("gradient", 4)),
            (4, 16)
        );
        // Nothing to limit without trilinear filtering: global, and wgpu's own rule (1).
        let nearest = SamplerSettings {
            filter: Filter::Nearest,
            ..Default::default()
        }
        .with_method("gradient");
        assert_eq!(
            (nearest.method, nearest.descriptor().anisotropy_clamp),
            (AnisotropyMethod::Global, 1)
        );
    }

    /// The component's reading of the settings and the shared read's are one: the sampler the table
    /// is built with is the one the shader's text assumes.
    #[test]
    fn the_sampler_and_the_shared_read_agree_on_the_method() {
        for (word, filter) in [
            ("global", "trilinear"),
            ("gradient", "trilinear"),
            ("gradient", "bilinear"),
        ] {
            let own = SamplerSettings::from_values(Some(filter), Some(4), None).with_method(word);
            let shared = helio_mats::sampling::SceneSampling::from_values(
                Some(filter),
                Some(4),
                Some(word),
                None,
            );
            assert_eq!(own.method, shared.method, "{word} {filter}");
            assert_eq!(
                u32::from(own.descriptor().anisotropy_clamp),
                if own.filter == Filter::Trilinear {
                    shared.sampler_anisotropy()
                } else {
                    1
                }
            );
        }
    }
}
