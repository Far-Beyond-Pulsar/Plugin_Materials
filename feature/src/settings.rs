//! Specular anti-aliasing's host settings, described once (as
//! `helio_settings` describes the renderer's): the geometric widening of
//! [`helio_mats::SPECULAR_AA`], which every pass shading materials builds its
//! pipelines with.

use helio_mats::SpecularAa;
use helio_settings::{number, toggle, Group, Resolved};

/// The specular anti-aliasing settings. A host lists it with its other
/// settings groups.
pub static SPECULAR_AA_SETTINGS: Group = Group {
    key: "specular_aa",
    title: "Specular Anti-Aliasing",
    description: "How much roughness widens where a surface curves within a pixel",
    settings: &[
        toggle(
            "enabled",
            "Geometric Specular Anti-Aliasing",
            "Materials",
            true,
            "Widen roughness where curved or finely tessellated surfaces would sparkle. Normal \
             map detail is anti-aliased either way",
        ),
        number(
            "variance",
            "Widening Strength",
            "Materials",
            (0.01, 0.5, 0.01),
            0.15,
            "How much of the normal's turn across a pixel becomes roughness: more removes more \
             sparkle and dulls small highlights",
        ),
        number(
            "clamp",
            "Widening Limit",
            "Materials",
            (0.01, 0.5, 0.01),
            0.2,
            "The most roughness (as GGX alpha squared) the widening may add",
        ),
    ],
};

/// The overrides `settings` (of [`SPECULAR_AA_SETTINGS`]) ask for.
pub fn specular_aa(settings: &Resolved) -> SpecularAa {
    debug_assert!(std::ptr::eq(settings.group(), &SPECULAR_AA_SETTINGS));
    SpecularAa {
        variance: if settings.bool("enabled") {
            settings.number("variance") as f32
        } else {
            0.0
        },
        clamp: settings.number("clamp") as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn host_defaults_are_the_shaders_defaults() {
        assert_eq!(specular_aa(&SPECULAR_AA_SETTINGS.defaults()), SpecularAa::default());
        for (name, value) in SpecularAa::default().constants() {
            let declared = format!("override {name}: f32 = {:?};", value as f32);
            assert!(helio_mats::SPECULAR_AA.contains(&declared), "{declared}");
        }
    }

    #[test]
    fn every_setting_reaches_the_overrides() {
        for setting in SPECULAR_AA_SETTINGS.settings {
            let other = match setting.kind {
                Kind::Toggle => Value::Bool(false),
                Kind::Number { max, .. } => Value::Number(max),
                _ => panic!("`{}`: a kind this test does not vary", setting.key),
            };
            let changed = SPECULAR_AA_SETTINGS
                .resolve(|key| (key == setting.key).then(|| other.clone()));
            assert_ne!(
                specular_aa(&changed),
                SpecularAa::default(),
                "`{}` reaches nothing",
                setting.key
            );
        }
    }
}
