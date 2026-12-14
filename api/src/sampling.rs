//! How the scene texture table is sampled: the filter, the project's anisotropy and the
//! per-texture-group anisotropy method (`.agents/TEXTURE_STREAMING_NEXT_PLAN.md`, item 3,
//! phase D2).
//!
//! One shared sampler serves every texture of the table. A texture group may still ask for
//! its own anisotropy (`texture_quality.<group>_anisotropy`, written into the texture's entry
//! as its sampler class by the owner of the texture, SceneDB `set_sampler`); the method says
//! how the shared read honours it:
//!
//! | `anisotropy_method` | what the read does | cost |
//! |---|---|---|
//! | `global` (default) | nothing: every texture is read with the project's `anisotropy` | none, the shader is the one a project without the key has |
//! | `gradient` | the sampler is the highest the hardware has (16x) and the read stretches the *minor* axis of the footprint so its ratio never exceeds the group's limit; see `scene_texture_anisotropy.wgsl` | a few ALU per read, no binding, no branch |
//! | `classes` | two samplers (the project's and an alternative); the entry's class selects one | one more binding and one branch per read (see the plan's Issues log, D2-5) |
//!
//! Only the methods that read the entry's class change the shader. The text of a reader's
//! program therefore depends on the method, which is a project setting: the lowering
//! ([`crate::MaterialBindingConfig::lower_scene_texture_table`]) reads it from the project
//! settings ([`SceneSampling::current`]); a host or a test that wants a method explicitly
//! uses the `*_sampled` functions with a [`SceneSampling`] it built.

use engine_state::settings::{global_config, ConfigValue, NS_PROJECT};

/// The project settings owner of the material sampler (the materials component registers its
/// schema).
pub const OWNER: &str = "texture_sampling";

/// The keys of [`OWNER`].
pub mod keys {
    pub const FILTER: &str = "filter";
    pub const ANISOTROPY: &str = "anisotropy";
    pub const WRAP: &str = "wrap";
    pub const ANISOTROPY_METHOD: &str = "anisotropy_method";
    pub const ANISOTROPY_ALTERNATIVE: &str = "anisotropy_alternative";
}

/// How texels, and the mip levels between them, are filtered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Trilinear,
    Bilinear,
    Nearest,
}

impl Filter {
    /// The filter a stored word means (case-insensitive; `None` for a word it does not know).
    pub fn parse(word: &str) -> Option<Self> {
        match word.to_ascii_lowercase().as_str() {
            "nearest" | "point" => Some(Self::Nearest),
            "bilinear" | "linear" => Some(Self::Bilinear),
            "trilinear" => Some(Self::Trilinear),
            _ => None,
        }
    }
}

/// How a texture group's anisotropy reaches the sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnisotropyMethod {
    /// Every texture is read with the project's anisotropy: group values are not read.
    #[default]
    Global,
    /// One 16x sampler; the read limits the footprint's ratio to the group's value.
    Gradient,
    /// Two samplers, the project's and one alternative; the entry's class selects.
    Classes,
}

impl AnisotropyMethod {
    pub const ALL: [Self; 3] = [Self::Global, Self::Gradient, Self::Classes];

    /// The word the setting stores.
    pub fn word(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Gradient => "gradient",
            Self::Classes => "classes",
        }
    }

    pub fn parse(word: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|method| method.word().eq_ignore_ascii_case(word))
    }
}

/// The highest anisotropy any sampler has (wgpu validates 1 to 16).
pub const MAX_ANISOTROPY: u32 = 16;

/// What the table is sampled with: the inputs of the shared read's text and of the table's
/// layout. `Copy`, built once from the settings, never read per sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneSampling {
    pub method: AnisotropyMethod,
    /// The project's anisotropy (`texture_sampling.anisotropy`, 1 to 16): what a texture whose
    /// group has no value of its own is read with (sampler class 0).
    pub project: u32,
    /// The alternative sampler of [`AnisotropyMethod::Classes`] (1 to 16).
    pub alternative: u32,
}

impl Default for SceneSampling {
    /// What a project with none of the keys has.
    fn default() -> Self {
        Self { method: AnisotropyMethod::Global, project: 8, alternative: 2 }
    }
}

impl SceneSampling {
    /// The sampling the given raw settings mean. Anisotropy needs trilinear filtering (wgpu
    /// rejects a sampler that is anisotropic with another), so any other filter means
    /// [`AnisotropyMethod::Global`]: there is nothing to limit.
    pub fn from_values(
        filter: Option<&str>,
        anisotropy: Option<i64>,
        method: Option<&str>,
        alternative: Option<i64>,
    ) -> Self {
        let defaults = Self::default();
        let trilinear = filter
            .and_then(Filter::parse)
            .map_or(true, |filter| filter == Filter::Trilinear);
        let clamp = |value: i64| value.clamp(1, i64::from(MAX_ANISOTROPY)) as u32;
        Self {
            method: if trilinear {
                method.and_then(AnisotropyMethod::parse).unwrap_or_default()
            } else {
                AnisotropyMethod::Global
            },
            project: anisotropy.map_or(defaults.project, clamp),
            alternative: alternative.map_or(defaults.alternative, clamp),
        }
    }

    /// The project's settings now (`project.texture_sampling`), read from the database: call
    /// it where a pipeline or a table is built, never per frame. `classes` reads as `gradient`
    /// until every reader binds the second sampler (plan, D2-5).
    pub fn current() -> Self {
        let get = |key: &str| global_config().get(NS_PROJECT, OWNER, key).ok();
        let text = |key: &str| match get(key) {
            Some(ConfigValue::String(value)) => Some(value),
            _ => None,
        };
        let int = |key: &str| match get(key) {
            Some(ConfigValue::Int(value)) => Some(value),
            _ => None,
        };
        let mut sampling = Self::from_values(
            text(keys::FILTER).as_deref(),
            int(keys::ANISOTROPY),
            text(keys::ANISOTROPY_METHOD).as_deref(),
            int(keys::ANISOTROPY_ALTERNATIVE),
        );
        if sampling.method == AnisotropyMethod::Classes {
            log::warn!(
                "texture_sampling.anisotropy_method `classes` needs every texture reader to bind the second sampler; reading as `gradient`"
            );
            sampling.method = AnisotropyMethod::Gradient;
        }
        sampling
    }

    /// Samplers bound beyond the first.
    pub fn extra_samplers(self) -> u32 {
        u32::from(self.method == AnisotropyMethod::Classes)
    }

    /// The anisotropy of the table's first sampler (`scene_sampler`): the project's, except
    /// for `gradient`, whose one sampler is as anisotropic as the hardware goes and whose
    /// reads limit the footprint themselves.
    pub fn sampler_anisotropy(self) -> u32 {
        match self.method {
            AnisotropyMethod::Gradient => MAX_ANISOTROPY,
            AnisotropyMethod::Global | AnisotropyMethod::Classes => self.project,
        }
    }

    /// Whether sampler class `class` (0 the project's, 1 to 5 anisotropy 1, 2, 4, 8, 16)
    /// reads with the alternative sampler under `classes`: the class whose value is nearer the
    /// alternative than the project's, counted in octaves (ties keep the project's). Class 0
    /// never does. One bit a class.
    pub fn alternative_mask(self) -> u32 {
        let octaves = |anisotropy: u32| (anisotropy.max(1) as f32).log2();
        let (project, alternative) = (octaves(self.project), octaves(self.alternative));
        (1..=5u32)
            .filter(|class| {
                let value = (*class - 1) as f32;
                (value - alternative).abs() < (value - project).abs()
            })
            .fold(0, |mask, class| mask | (1 << class))
    }

    /// The WGSL constants the method's read uses, declared once with its functions.
    pub(crate) fn constants(self) -> String {
        match self.method {
            AnisotropyMethod::Global => String::new(),
            AnisotropyMethod::Gradient => {
                format!("const SCENE_ANISOTROPY_PROJECT: f32 = {}.0;\n", self.project)
            }
            AnisotropyMethod::Classes => {
                format!("const SCENE_ANISOTROPY_ALTERNATIVE_MASK: u32 = {}u;\n", self.alternative_mask())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_keys_is_the_global_method_with_the_projects_default() {
        let sampling = SceneSampling::from_values(None, None, None, None);
        assert_eq!(sampling, SceneSampling::default());
        assert_eq!(sampling.method, AnisotropyMethod::Global);
        assert_eq!(sampling.sampler_anisotropy(), 8);
        assert_eq!(sampling.extra_samplers(), 0);
        assert!(sampling.constants().is_empty());
    }

    #[test]
    fn only_trilinear_filtering_can_limit_anisotropy() {
        for filter in ["bilinear", "nearest", "point", "linear"] {
            let sampling = SceneSampling::from_values(Some(filter), Some(16), Some("gradient"), None);
            assert_eq!(sampling.method, AnisotropyMethod::Global, "{filter}");
        }
        let sampling = SceneSampling::from_values(Some("TRILINEAR"), None, Some("Gradient"), None);
        assert_eq!(sampling.method, AnisotropyMethod::Gradient);
        assert_eq!(sampling.sampler_anisotropy(), 16);
        assert_eq!(
            SceneSampling::from_values(None, Some(4), Some("sparkly"), None).method,
            AnisotropyMethod::Global,
            "an unknown word means the default"
        );
    }

    #[test]
    fn values_clamp_like_the_samplers() {
        let sampling = SceneSampling::from_values(None, Some(99), None, Some(0));
        assert_eq!((sampling.project, sampling.alternative), (16, 1));
    }

    #[test]
    fn the_alternative_mask_picks_the_nearer_sampler_in_octaves() {
        // Project 8 (octave 3), alternative 2 (octave 1): classes 1, 2 (1x, 2x) go to the
        // alternative, 4x (octave 2) ties and keeps the project's, 8x and 16x too.
        let sampling = SceneSampling { method: AnisotropyMethod::Classes, project: 8, alternative: 2 };
        assert_eq!(sampling.alternative_mask(), 0b000110);
        let sampling = SceneSampling { method: AnisotropyMethod::Classes, project: 16, alternative: 1 };
        assert_eq!(sampling.alternative_mask(), 0b000110, "1x and 2x are nearer 1x than 16x; 4x is level and keeps the project's");
        assert_eq!(sampling.alternative_mask() & 1, 0, "class 0 is never the alternative");
    }
}
