//! Specular anti-aliasing's host settings, described once (as
//! `helio_settings` describes the renderer's): the geometric widening of
//! [`helio_mats::SPECULAR_AA`], which every pass shading materials builds its
//! pipelines with.

use helio_mats::SpecularAa;
use helio_settings::{choice, integer, live, number, pick, toggle, Group, Resolved};
use helio_settings::{following, quality_preset};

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
        toggle(
            "screen_space",
            "Sub-Pixel Edge Anti-Aliasing",
            "Materials",
            false,
            "Also widen roughness where the surface turns within a pixel but the triangle drawn \
             there is flat, such as a bevel thinner than a pixel, which otherwise breaks into \
             white dots at a distance. Fine normal map detail, foliage and voxel sides one pixel \
             wide get smoother, dimmer highlights too. Costs two compute passes over the screen \
             and 4 bytes of video memory per rendered pixel. Deferred pipelines only. Uses the \
             strength and limit below",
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

/// The widening over the G-buffer `settings` (of [`SPECULAR_AA_SETTINGS`]) ask
/// for (`screen_space`): a renderer config's feature setting, none unless the
/// project turns it on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScreenSpecularAa(pub Option<SpecularAa>);

pub fn screen_specular_aa(settings: &Resolved) -> ScreenSpecularAa {
    debug_assert!(std::ptr::eq(settings.group(), &SPECULAR_AA_SETTINGS));
    ScreenSpecularAa(settings.bool("screen_space").then(|| SpecularAa {
        variance: settings.number("variance") as f32,
        clamp: settings.number("clamp") as f32,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Kind, Value};

    #[test]
    fn host_defaults_are_the_shaders_defaults() {
        assert_eq!(
            specular_aa(&SPECULAR_AA_SETTINGS.defaults()),
            SpecularAa::default()
        );
        for (name, value) in SpecularAa::default().constants() {
            let declared = format!("override {name}: f32 = {:?};", value as f32);
            assert!(helio_mats::SPECULAR_AA.contains(&declared), "{declared}");
        }
    }

    #[test]
    fn every_setting_reaches_the_overrides() {
        let defaults = SPECULAR_AA_SETTINGS.defaults();
        assert_eq!(screen_specular_aa(&defaults), ScreenSpecularAa(None));
        for setting in SPECULAR_AA_SETTINGS.settings {
            let other = match setting.kind {
                Kind::Toggle => Value::Bool(!defaults.bool(setting.key)),
                Kind::Number { max, .. } => Value::Number(max),
                _ => panic!("`{}`: a kind this test does not vary", setting.key),
            };
            let changed =
                SPECULAR_AA_SETTINGS.resolve(|key| (key == setting.key).then(|| other.clone()));
            assert!(
                specular_aa(&changed) != SpecularAa::default()
                    || screen_specular_aa(&changed) != ScreenSpecularAa(None),
                "`{}` reaches nothing",
                setting.key
            );
        }
    }
}

/// The texture feedback pass's settings (`helio_mats::feedback`): which kinds
/// measure what their visible surfaces read, how often, and how strictly the
/// guard decides "visible". Every default is the constant the pass was built
/// with (`helio_mats::feedback::{DECIMATE, PERIOD, SHARE, DEPTH_EPSILON,
/// DEPTH_SLOPE_SCALE}`, the host's `DEMAND_RING`).
///
/// What a key changes, and when: `enabled` and `resolution_divisor` are baked
/// into the graph (the passes exist, their pipelines' footprint constant, the
/// attachment viewport) and rebuild it ([`texture_feedback_layout`]); the
/// others are live ([`texture_feedback_config`], handed to the table through
/// `TextureDemandPort::set_config`, and [`texture_feedback_ring_depth`] to the
/// host's readback ring).
pub static TEXTURE_FEEDBACK_SETTINGS: Group = Group {
    key: "texture_feedback",
    title: "Texture Feedback",
    description:
        "How the renderer measures which mip of each texture the frame reads, for texture streaming",
    settings: &[
        toggle(
            "enabled",
            "Measure Texture Use",
            "Feedback",
            true,
            "Draw the low-resolution feedback passes that tell texture streaming which mip each \
             texture is read at. Off: nothing is measured, and every texture stays at the level \
             the video memory budget gives it",
        ),
        following(quality_preset!(Text: "8", "4", "4", "2"), pick(
            "resolution_divisor",
            "Feedback Resolution",
            "Feedback",
            &[
                choice("1", "Full resolution"),
                choice("2", "1/2 on each axis"),
                choice("4", "1/4 on each axis"),
                choice("8", "1/8 on each axis"),
                choice("16", "1/16 on each axis"),
            ],
            "4",
            "How much smaller than the frame the feedback passes draw. Each pixel stands for one \
             texel of its block, and the texel moves from run to run, so a smaller pass costs \
             less and takes longer to see a surface a pixel wide",
        )),
        live(integer(
            "period_frames",
            "Feedback Interval (Renders)",
            "Feedback",
            (1, 64),
            1,
            "Renders between two feedback runs. 1 runs every render; a larger number runs \
             less often, and costs a spike on the renders it runs in when a scene's geometry is \
             heavy",
        )),
        live(integer(
            "share",
            "Feedback Share (1/N Of The Instances)",
            "Feedback",
            (1, 16),
            4,
            "Runs that together measure every visible mesh instance: each draws another part of \
             them, so the pass costs that much less in every frame. A larger number takes that \
             many renders longer to measure a mesh that has just come into view",
        )),
        live(pick(
            "sample_pattern",
            "Sample Order",
            "Feedback",
            &[
                choice("bayer", "Bayer (spread)"),
                choice("raster", "Raster (row by row)"),
            ],
            "bayer",
            "Which texel of each block a run samples: Bayer spreads any few runs over the block, \
             raster sweeps it row by row",
        )),
        live(number(
            "depth_epsilon",
            "Depth Tolerance",
            "Guard",
            (1.0e-7, 1.0e-3, 1.0e-7),
            1.0e-5,
            "How close to the frame's depth, as a fraction of it, a fragment must be to count as \
             the visible surface. Too small misses surfaces to rounding; too large notes \
             surfaces hidden just behind others",
        )),
        live(number(
            "depth_slope_scale",
            "Depth Slope Allowance",
            "Guard",
            (0.0, 4.0, 0.05),
            0.5,
            "How much of the visible surface's own depth change across a pixel the guard allows \
             on top of the tolerance (a sloped surface sampled off its texel's centre)",
        )),
        live(integer(
            "readback_ring_depth",
            "Readback Ring Depth",
            "Feedback",
            (1, 16),
            3,
            "How many measurements may be in flight to the CPU at once. A deeper ring loses \
             fewer measurements to a slow readback and reads them later",
        )),
    ],
};

/// What the graph is built with (`enabled` and `resolution_divisor`).
pub fn texture_feedback_layout(settings: &Resolved) -> helio_mats::FeedbackLayout {
    debug_assert!(std::ptr::eq(settings.group(), &TEXTURE_FEEDBACK_SETTINGS));
    helio_mats::FeedbackLayout::new(
        settings.bool("enabled"),
        settings
            .text("resolution_divisor")
            .parse()
            .unwrap_or(helio_mats::feedback::DECIMATE),
    )
}

/// What changes while the renderer runs.
pub fn texture_feedback_config(settings: &Resolved) -> helio_mats::FeedbackConfig {
    debug_assert!(std::ptr::eq(settings.group(), &TEXTURE_FEEDBACK_SETTINGS));
    helio_mats::FeedbackConfig {
        period: settings.number("period_frames") as u32,
        share: settings.number("share") as u32,
        pattern: helio_mats::SamplePattern::from_key(settings.text("sample_pattern"))
            .unwrap_or_default(),
        depth_epsilon: settings.number("depth_epsilon") as f32,
        depth_slope_scale: settings.number("depth_slope_scale") as f32,
    }
    .clamped()
}

/// The host's readback ring depth (`readback_ring_depth`).
pub fn texture_feedback_ring_depth(settings: &Resolved) -> usize {
    debug_assert!(std::ptr::eq(settings.group(), &TEXTURE_FEEDBACK_SETTINGS));
    settings.number("readback_ring_depth").max(1.0) as usize
}

#[cfg(test)]
mod feedback_tests {
    use super::*;
    use helio_mats::feedback::{DECIMATE, DEPTH_EPSILON, DEPTH_SLOPE_SCALE, PERIOD, SHARE};
    use helio_settings::{Applies, Kind, Value};

    fn with(key: &'static str, value: Value) -> Resolved {
        TEXTURE_FEEDBACK_SETTINGS.resolve(|asked| (asked == key).then(|| value.clone()))
    }

    #[test]
    fn the_defaults_are_the_typed_defaults_and_the_constants() {
        let defaults = TEXTURE_FEEDBACK_SETTINGS.defaults();
        assert_eq!(
            texture_feedback_layout(&defaults),
            helio_mats::FeedbackLayout::default()
        );
        assert_eq!(
            texture_feedback_config(&defaults),
            helio_mats::FeedbackConfig::default()
        );
        assert_eq!(texture_feedback_layout(&defaults).divisor, DECIMATE);
        let config = texture_feedback_config(&defaults);
        assert_eq!(
            (
                config.period,
                config.share,
                config.depth_epsilon,
                config.depth_slope_scale
            ),
            (PERIOD, SHARE, DEPTH_EPSILON, DEPTH_SLOPE_SCALE)
        );
        // The host's ring (`engine_backend::...::DEMAND_RING`) is asserted equal to this
        // in the plugin root, which can name it.
        assert_eq!(texture_feedback_ring_depth(&defaults), 3);
    }

    #[test]
    fn every_dropdown_value_is_one_the_readers_take() {
        let Kind::Choice(options) = TEXTURE_FEEDBACK_SETTINGS
            .setting("resolution_divisor")
            .unwrap()
            .kind
        else {
            panic!("a dropdown");
        };
        let divisors: Vec<u32> = options
            .iter()
            .map(|choice| {
                texture_feedback_layout(&with(
                    "resolution_divisor",
                    Value::Text(choice.value.into()),
                ))
                .divisor
            })
            .collect();
        assert_eq!(divisors, helio_mats::feedback::DIVISORS);
        let Kind::Choice(options) = TEXTURE_FEEDBACK_SETTINGS
            .setting("sample_pattern")
            .unwrap()
            .kind
        else {
            panic!("a dropdown");
        };
        let patterns: Vec<_> = options
            .iter()
            .map(|choice| {
                texture_feedback_config(&with("sample_pattern", Value::Text(choice.value.into())))
                    .pattern
            })
            .collect();
        assert_eq!(
            patterns,
            [
                helio_mats::SamplePattern::Bayer,
                helio_mats::SamplePattern::Raster
            ]
        );
    }

    /// Every key reaches a reader, and changes what that reader returns and
    /// nothing else's.
    #[test]
    fn every_key_changes_what_reads_it() {
        let layout = |s: &Resolved| texture_feedback_layout(s);
        let config = |s: &Resolved| texture_feedback_config(s);
        let ring = |s: &Resolved| texture_feedback_ring_depth(s);
        let base = TEXTURE_FEEDBACK_SETTINGS.defaults();
        for setting in TEXTURE_FEEDBACK_SETTINGS.settings {
            let other = match (setting.key, setting.kind) {
                (_, Kind::Toggle) => Value::Bool(false),
                ("resolution_divisor", _) => Value::Text("16".into()),
                ("sample_pattern", _) => Value::Text("raster".into()),
                (_, Kind::Number { max, .. }) => Value::Number(max),
                (_, Kind::Integer { max, .. }) => Value::Number(max as f64),
                other => panic!("a kind this test does not vary: {other:?}"),
            };
            let changed = with(setting.key, other);
            let (layout_moved, config_moved, ring_moved) = (
                layout(&changed) != layout(&base),
                config(&changed) != config(&base),
                ring(&changed) != ring(&base),
            );
            assert_eq!(
                [layout_moved, config_moved, ring_moved].iter().filter(|moved| **moved).count(),
                1,
                "`{}` reaches exactly one reader (layout {layout_moved}, config {config_moved}, ring {ring_moved})",
                setting.key
            );
            // A key the graph is baked from rebuilds it; the others do not.
            let rebuilds = !base.same_graph(&changed);
            assert_eq!(
                rebuilds, layout_moved,
                "`{}`: rebuild {rebuilds}",
                setting.key
            );
            assert_eq!(
                setting.applies == Applies::Rebuild,
                layout_moved,
                "`{}` declares when it applies",
                setting.key
            );
        }
    }

    #[test]
    fn a_stored_value_outside_its_range_is_brought_in() {
        let wild = TEXTURE_FEEDBACK_SETTINGS.resolve(|key| match key {
            "period_frames" => Some(Value::Number(1.0e9)),
            "depth_epsilon" => Some(Value::Number(-3.0)),
            "depth_slope_scale" => Some(Value::Number(1.0e9)),
            "readback_ring_depth" => Some(Value::Number(0.0)),
            _ => None,
        });
        let config = texture_feedback_config(&wild);
        assert!(config.period >= 1 && config.period <= helio_mats::feedback::MAX_PERIOD);
        assert!(config.depth_epsilon >= 1.0e-7 && config.depth_slope_scale <= 4.0);
        assert!(texture_feedback_ring_depth(&wild) >= 1);
    }
}
