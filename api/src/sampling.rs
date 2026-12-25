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
    pub const ANISOTROPIC_DEMAND: &str = "anisotropic_demand";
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
    /// Whether the texture demand asks for the finer level an anisotropic read
    /// takes (`texture_sampling.anisotropic_demand`, trilinear filtering only). Off:
    /// the level of the longer derivative.
    pub anisotropic_demand: bool,
}

impl Default for SceneSampling {
    /// What a project with none of the keys has.
    fn default() -> Self {
        Self {
            method: AnisotropyMethod::Global,
            project: 8,
            alternative: 2,
            anisotropic_demand: false,
        }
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
            anisotropic_demand: false,
        }
    }

    /// This sampling with anisotropic demand as the setting says, for the raw
    /// filter word: a filter that is not trilinear has no anisotropic sampler,
    /// so there is nothing to follow.
    pub fn with_anisotropic_demand(mut self, enabled: bool, filter: Option<&str>) -> Self {
        self.anisotropic_demand = enabled
            && filter
                .and_then(Filter::parse)
                .map_or(true, |filter| filter == Filter::Trilinear);
        self
    }

    /// The anisotropy a texture of sampler class `class` is read with: what
    /// `scene_texture_demand_limit` returns in WGSL.
    pub fn demand_limit(self, class: u32) -> u32 {
        match self.method {
            AnisotropyMethod::Global => self.project,
            AnisotropyMethod::Gradient if class != 0 => 1 << (class - 1).min(4),
            AnisotropyMethod::Gradient => self.project,
            AnisotropyMethod::Classes if (self.alternative_mask() >> class) & 1 != 0 => {
                self.alternative
            }
            AnisotropyMethod::Classes => self.project,
        }
    }

    /// The WGSL that replaces the table's demand footprint when anisotropic
    /// demand is on: the limit of each sampler class, and the formula.
    pub fn demand_wgsl(self) -> String {
        let project = self.project;
        let limit = match self.method {
            AnisotropyMethod::Global => format!("return {project}.0;"),
            AnisotropyMethod::Gradient => format!(
                "return select({project}.0, exp2(f32(sampler_class) - 1.0), sampler_class != 0u);"
            ),
            AnisotropyMethod::Classes => format!(
                "return select({project}.0, {}.0, (({}u >> sampler_class) & 1u) != 0u);",
                self.alternative,
                self.alternative_mask()
            ),
        };
        format!(
            "fn scene_texture_demand_limit(sampler_class: u32) -> f32 {{\n    {limit}\n}}\n{}",
            include_str!("../shaders/scene_texture_demand_anisotropic.wgsl")
        )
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
        let filter = text(keys::FILTER);
        let mut sampling = Self::from_values(
            filter.as_deref(),
            int(keys::ANISOTROPY),
            text(keys::ANISOTROPY_METHOD).as_deref(),
            int(keys::ANISOTROPY_ALTERNATIVE),
        )
        .with_anisotropic_demand(
            matches!(get(keys::ANISOTROPIC_DEMAND), Some(ConfigValue::Bool(true))),
            filter.as_deref(),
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
                format!(
                    "const SCENE_ANISOTROPY_PROJECT: f32 = {}.0;\n",
                    self.project
                )
            }
            AnisotropyMethod::Classes => {
                format!(
                    "const SCENE_ANISOTROPY_ALTERNATIVE_MASK: u32 = {}u;\n",
                    self.alternative_mask()
                )
            }
        }
    }
}

/// The texel footprint the demand takes the mip level of, for the derivatives
/// `tx`, `ty` (in texels) read by a sampler of anisotropy `limit`: the longer
/// derivative over at most `limit`, or the minor axis of the ellipse the two
/// span where that is longer. A limit of 1 is the longer derivative. The same
/// formula as `scene_texture_demand_anisotropic.wgsl`.
pub fn demand_rho(tx: [f32; 2], ty: [f32; 2], limit: u32) -> f32 {
    let length = |v: [f32; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();
    let longest = length(tx).max(length(ty));
    if !(longest > 0.0) || longest > 1.0e30 {
        return longest;
    }
    let u = [tx[0] / longest, tx[1] / longest];
    let v = [ty[0] / longest, ty[1] / longest];
    let sum = u[0] * u[0] + u[1] * u[1] + v[0] * v[0] + v[1] * v[1];
    let area = (u[0] * v[1] - u[1] * v[0]).abs();
    let major = ((sum + (sum * sum - 4.0 * area * area).max(0.0).sqrt()) * 0.5).sqrt();
    longest * (area / major).max(1.0 / limit.max(1) as f32)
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
            let sampling =
                SceneSampling::from_values(Some(filter), Some(16), Some("gradient"), None);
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
    fn anisotropic_demand_is_off_by_default_and_needs_trilinear_filtering() {
        assert!(!SceneSampling::default().anisotropic_demand);
        let from = SceneSampling::from_values(None, Some(8), None, None);
        assert!(!from.anisotropic_demand);
        assert!(from.with_anisotropic_demand(true, None).anisotropic_demand);
        assert!(
            !from
                .with_anisotropic_demand(true, Some("bilinear"))
                .anisotropic_demand
        );
        assert!(!from.with_anisotropic_demand(false, None).anisotropic_demand);
    }

    #[test]
    fn the_demand_footprint_follows_the_minor_axis_down_to_the_limit() {
        let close = |a: f32, b: f32| assert!((a - b).abs() < 1.0e-4 * b.max(1.0), "{a} is not {b}");
        // Isotropic: the longer derivative whatever the limit.
        close(demand_rho([4.0, 0.0], [0.0, 4.0], 16), 4.0);
        // 16 by 1: an 8x sampler reads level log2(2), a 16x one level 0.
        close(demand_rho([16.0, 0.0], [0.0, 1.0], 1), 16.0);
        close(demand_rho([16.0, 0.0], [0.0, 1.0], 8), 2.0);
        close(demand_rho([16.0, 0.0], [0.0, 1.0], 16), 1.0);
        // The same ellipse turned 45 degrees on screen: both derivatives are long
        // and nearly parallel, the minor axis is still 1.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let tx = [16.0 * h, 1.0 * h];
        let ty = [16.0 * h, -1.0 * h];
        let longest = (tx[0] * tx[0] + tx[1] * tx[1]).sqrt();
        close(demand_rho(tx, ty, 1), longest);
        close(demand_rho(tx, ty, 16), 1.0);
        // A degenerate footprint is a line: the limit bounds it.
        close(demand_rho([0.0, 0.0], [8.0, 0.0], 4), 2.0);
        assert_eq!(demand_rho([0.0, 0.0], [0.0, 0.0], 8), 0.0);
    }

    #[test]
    fn a_classes_limit_is_the_groups_only_where_the_method_reads_it() {
        let sampling = |method| SceneSampling {
            method,
            project: 8,
            alternative: 2,
            anisotropic_demand: true,
        };
        assert_eq!(sampling(AnisotropyMethod::Global).demand_limit(2), 8);
        let gradient = sampling(AnisotropyMethod::Gradient);
        assert_eq!(
            [0, 1, 2, 3, 4, 5].map(|class| gradient.demand_limit(class)),
            [8, 1, 2, 4, 8, 16]
        );
        let classes = sampling(AnisotropyMethod::Classes);
        assert_eq!(
            [0, 1, 2, 3].map(|class| classes.demand_limit(class)),
            [8, 2, 2, 8]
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
        let sampling = SceneSampling {
            method: AnisotropyMethod::Classes,
            project: 8,
            alternative: 2,
            ..Default::default()
        };
        assert_eq!(sampling.alternative_mask(), 0b000110);
        let sampling = SceneSampling {
            method: AnisotropyMethod::Classes,
            project: 16,
            alternative: 1,
            ..Default::default()
        };
        assert_eq!(
            sampling.alternative_mask(),
            0b000110,
            "1x and 2x are nearer 1x than 16x; 4x is level and keeps the project's"
        );
        assert_eq!(
            sampling.alternative_mask() & 1,
            0,
            "class 0 is never the alternative"
        );
    }
}
