//! Parallax occlusion mapping: a material graph's relief read from a height map
//! (`material_parallax.wgsl`, the graph node `parallax_occlusion_uv`).
//!
//! The WGSL is appended to a program only where its material graph calls
//! [`CALL`] ([`crate::RadiantTemplate::compose`]), with the march's step cap as a
//! constant from the project's `texture_sampling.parallax_steps`
//! ([`Parallax::current`]). The key belongs to the sampler's owner, whose change
//! rebuilds the renderer, and so recomposes every program with the new cap.

use engine_state::settings::{global_config, ConfigValue, NS_PROJECT};

/// The calls a material graph makes (the nodes' sources): one height map, and
/// two blended (a terrain's layers). What the composition looks for to append
/// [`Parallax::wgsl`].
pub const CALL: &str = "material_parallax_uv(";
pub const BLEND_CALL: &str = "material_parallax_blend_uv(";

/// Whether a graph's WGSL reads a relief by parallax.
pub fn called_by(graph_wgsl: &str) -> bool {
    graph_wgsl.contains(CALL) || graph_wgsl.contains(BLEND_CALL)
}

/// The key under the sampler's owner ([`crate::sampling::OWNER`]).
pub const STEPS_KEY: &str = "parallax_steps";

/// The step caps the setting offers, in the setting's order; 0 is off.
pub const STEP_CHOICES: [u32; 5] = [0, 16, 32, 64, 128];

/// The parallax march's helper, before its constant.
const WGSL: &str = include_str!("../shaders/material_parallax.wgsl");

/// How far the march may go (a project setting, read where programs are built).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parallax {
    /// The most steps one pixel's march takes (0: no parallax; the UV as it is).
    /// A pixel takes one step per two pixels its relief shifts, so the cap binds
    /// only up close at grazing views.
    pub steps: u32,
}

impl Default for Parallax {
    /// Quality first: the cap is rarely reached (relief shifted by over 128
    /// pixels), so the default costs what the relief on screen needs.
    fn default() -> Self {
        Self { steps: 64 }
    }
}

impl Parallax {
    /// The setting's stored value: one of [`STEP_CHOICES`] as text, or any whole
    /// number (clamped to the largest choice); the default where it is none.
    pub fn from_value(value: Option<&ConfigValue>) -> Self {
        let max = STEP_CHOICES[STEP_CHOICES.len() - 1];
        let steps = match value {
            Some(ConfigValue::String(text)) => text.trim().parse::<u32>().ok(),
            Some(ConfigValue::Int(number)) => u32::try_from(*number).ok(),
            _ => None,
        };
        steps.map_or_else(Self::default, |steps| Self {
            steps: steps.min(max),
        })
    }

    /// The project's setting now: call it where programs are built, never per frame.
    pub fn current() -> Self {
        Self::from_value(
            global_config()
                .get(NS_PROJECT, crate::sampling::OWNER, STEPS_KEY)
                .ok()
                .as_ref(),
        )
    }

    /// The helper with its cap: module-scope WGSL for a program whose graph calls [`CALL`].
    pub fn wgsl(self) -> String {
        format!(
            "const MATERIAL_PARALLAX_STEPS: f32 = {}.0;\n{WGSL}",
            self.steps
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_values_read_back_and_unknown_ones_are_the_default() {
        assert_eq!(Parallax::from_value(None), Parallax::default());
        assert_eq!(
            Parallax::from_value(Some(&ConfigValue::String("0".into()))).steps,
            0
        );
        assert_eq!(
            Parallax::from_value(Some(&ConfigValue::String("32".into()))).steps,
            32
        );
        assert_eq!(
            Parallax::from_value(Some(&ConfigValue::Int(4096))).steps,
            128
        );
        assert_eq!(
            Parallax::from_value(Some(&ConfigValue::String("lots".into()))),
            Parallax::default()
        );
        assert!(STEP_CHOICES.contains(&Parallax::default().steps));
    }

    #[test]
    fn the_helper_carries_its_cap() {
        let text = Parallax { steps: 16 }.wgsl();
        assert!(text.starts_with("const MATERIAL_PARALLAX_STEPS: f32 = 16.0;\n"));
        assert!(text.contains(&format!("fn {CALL}")) && text.contains(&format!("fn {BLEND_CALL}")));
        assert!(called_by(
            "let p = material_parallax_blend_uv(a, b, 0.5, uv, n, v, 0.02);"
        ));
        assert!(!called_by("let p = uv;"));
    }

    /// The march's trip count is a pixel count from the data, so it is capped by
    /// the constant above, which no setting puts past the largest choice
    /// (`.agents/SHADER_LOOP_AUDIT.md`).
    #[test]
    fn the_march_is_bounded_by_the_cap() {
        assert!(WGSL.contains(
            "let count = u32(min(max(ceil(pixels * 0.5), 4.0), MATERIAL_PARALLAX_STEPS));"
        ));
        assert!(WGSL.contains("for (var i = 1u; i <= count; i = i + 1u) {"));
        let largest = STEP_CHOICES.into_iter().max().unwrap();
        let asked = ConfigValue::Int(i32::MAX.into());
        assert_eq!(Parallax::from_value(Some(&asked)).steps, largest);
    }
}
