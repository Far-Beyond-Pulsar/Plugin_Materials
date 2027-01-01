//! The material row engines author ([`MaterialRow`], under [`MATERIALS`]):
//! the GPU material ABI ([`crate::GpuMaterial`]) as a SceneDB row. Every
//! surface a kind draws reads it by the material index its own rows carry.

/// A material authored as a SceneDB component.
///
/// The row deliberately keeps the existing G-buffer shader ABI for this
/// migration step, but its lifetime and updates are now owned by the World.
/// Render passes resolve the packed `"materials"` buffer by key; no renderer
/// material table publication is required for the row itself.
#[derive(bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct MaterialRow {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],
    pub roughness_metallic: [f32; 4],
    pub tex_base_color: u32,
    pub tex_normal: u32,
    pub tex_roughness: u32,
    pub tex_emissive: u32,
    pub tex_occlusion: u32,
    pub workflow: u32,
    pub flags: u32,
    pub material_class: u32,
    pub class_params: [f32; 4],
}

// SAFETY: a `#[repr(C)]` bytemuck `Pod` row: no padding bytes, any bit
// pattern valid. Lets an engine's SceneDB component embed it.
unsafe impl pulsar_scenedb::Pod for MaterialRow {}

/// The buffer the renderer reads [`MaterialRow`]s from. Engines produce it
/// (a SceneDB component stored under this key, or a scene derivation).
pub const MATERIALS: helio_core::BufferContract<MaterialRow> =
    helio_core::BufferContract::new("materials");

impl From<crate::GpuMaterial> for MaterialRow {
    fn from(value: crate::GpuMaterial) -> Self {
        bytemuck::cast(value)
    }
}

impl From<MaterialRow> for crate::GpuMaterial {
    fn from(value: MaterialRow) -> Self {
        bytemuck::cast(value)
    }
}

impl MaterialRow {
    /// The stand-in material: default grey PBR (rough, dielectric, no
    /// textures). What a drawer draws where no material row is (the
    /// materials plugin absent, a material not loaded yet); the shaders'
    /// `material_stand_in()` (`MATERIAL_ROW_SNIPPET`) is the same row.
    pub const STAND_IN: Self = Self {
        base_color: [0.5, 0.5, 0.5, 1.0],
        emissive: [0.0; 4],
        roughness_metallic: [0.5, 0.0, 1.5, 0.5],
        tex_base_color: crate::GpuMaterial::NO_TEXTURE,
        tex_normal: crate::GpuMaterial::NO_TEXTURE,
        tex_roughness: crate::GpuMaterial::NO_TEXTURE,
        tex_emissive: crate::GpuMaterial::NO_TEXTURE,
        tex_occlusion: crate::GpuMaterial::NO_TEXTURE,
        workflow: 0,
        flags: 0,
        material_class: 0,
        class_params: [0.0; 4],
    };

    /// Construct a material row without involving a renderer or an asset
    /// registry. Texture values are SceneDB texture-store slot indices.
    pub fn new(
        base_color: [f32; 4],
        roughness: f32,
        metallic: f32,
        emissive: [f32; 3],
        emissive_strength: f32,
    ) -> Self {
        let missing = crate::GpuMaterial::NO_TEXTURE;
        Self {
            base_color,
            emissive: [emissive[0], emissive[1], emissive[2], emissive_strength],
            roughness_metallic: [roughness, metallic, 1.5, 0.5],
            tex_base_color: missing,
            tex_normal: missing,
            tex_roughness: missing,
            tex_emissive: missing,
            tex_occlusion: missing,
            workflow: 0,
            // A row that glows says it may emit (what lists emitters reads
            // the bit, never the emission).
            flags: if emissive_strength > 0.0 && emissive.iter().any(|c| *c > 0.0) {
                crate::FLAG_EMITS
            } else {
                0
            },
            material_class: 0,
            class_params: [0.0; 4],
        }
    }

    /// This material as two-sided foliage ([`crate::MATERIAL_CLASS_FOLIAGE`]):
    /// `transmission` (0 to [`crate::TRANSMISSION_MAX`], a multiple of its
    /// colour) is the light on one side that leaves the other, tinted by its
    /// colour.
    pub fn foliage(mut self, transmission: f32) -> Self {
        self.material_class = crate::MATERIAL_CLASS_FOLIAGE;
        self.class_params = [
            transmission.clamp(0.0, crate::TRANSMISSION_MAX),
            0.0,
            0.0,
            0.0,
        ];
        self
    }

    /// A thin transmissive surface whose light through is, by `share` (0 to 1), directional: a lobe toward
    /// where the light was going, the leaf aglow where one looks toward the sun through it, in place of an even
    /// glow. Glass keeps the field for its own weight: on it this does nothing.
    pub fn with_directional_transmission(mut self, share: f32) -> Self {
        if self.transmission() > 0.0 && self.flags & crate::FLAG_SPECULAR_TRANSMISSION == 0 {
            self.class_params[1] = share.clamp(0.0, 1.0);
        }
        self
    }

    /// The directional share of the light a thin surface lets through, else 0.
    pub fn directional_transmission(&self) -> f32 {
        if self.transmission() > 0.0 && self.flags & crate::FLAG_SPECULAR_TRANSMISSION == 0 {
            self.class_params[1].clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// This material as glass ([`crate::FLAG_SPECULAR_TRANSMISSION`]): `glass`
    /// says how much it transmits, its index of refraction and the volume under
    /// it. A glass weight of 0 clears the flag (an opaque dielectric).
    pub fn with_glass(mut self, glass: MaterialGlass) -> Self {
        let glass = glass.sanitized();
        self.flags &= !crate::FLAG_SPECULAR_TRANSMISSION;
        self.class_params[1] = 0.0;
        self.class_params[2] = 0.0;
        self.class_params[3] = 0.0;
        if glass.weight <= 0.0 {
            return self;
        }
        self.flags |= crate::FLAG_SPECULAR_TRANSMISSION;
        self.roughness_metallic[2] = glass.ior;
        self.class_params[1] = glass.weight;
        self.class_params[2] = f32::from_bits(pack_halves(glass.thickness, glass.absorption[0]));
        self.class_params[3] =
            f32::from_bits(pack_halves(glass.absorption[1], glass.absorption[2]));
        self
    }

    /// The glass this row describes ([`Self::with_glass`]), `None` for a
    /// material that transmits nothing by refraction.
    pub fn glass(&self) -> Option<MaterialGlass> {
        if self.flags & crate::FLAG_SPECULAR_TRANSMISSION == 0 {
            return None;
        }
        let (thickness, r) = unpack_halves(self.class_params[2].to_bits());
        let (g, b) = unpack_halves(self.class_params[3].to_bits());
        Some(MaterialGlass {
            weight: self.class_params[1].clamp(0.0, 1.0),
            ior: self.roughness_metallic[2],
            thickness,
            absorption: [r, g, b],
        })
    }

    /// The share of light passing through (two-sided foliage), else 0.
    pub fn transmission(&self) -> f32 {
        if self.material_class == crate::MATERIAL_CLASS_FOLIAGE
            || self.flags & crate::FLAG_TRANSMISSIVE != 0
        {
            self.class_params[0].clamp(0.0, crate::TRANSMISSION_MAX)
        } else {
            0.0
        }
    }

    /// A surface material with an opacity. `alpha < 1` selects the blended,
    /// transparent-only path (glass); the alpha rides in `base_color.w`.
    pub fn from_surface(
        base_color: [f32; 3],
        alpha: f32,
        roughness: f32,
        metallic: f32,
        emissive: [f32; 3],
        emissive_strength: f32,
    ) -> Self {
        let alpha = alpha.clamp(0.0, 1.0);
        let mut material = Self::new(
            [base_color[0], base_color[1], base_color[2], alpha],
            roughness,
            metallic,
            emissive,
            emissive_strength,
        );
        if alpha < 1.0 {
            material.flags |= crate::FLAG_ALPHA_BLEND | crate::FLAG_TRANSPARENT_ONLY;
        }
        material
    }
}

/// What a glass material transmits ([`crate::FLAG_SPECULAR_TRANSMISSION`]):
/// the glTF `KHR_materials_transmission`, `_ior` and `_volume` of a surface.
/// The scene behind shows through it, refracted and tinted, while its
/// reflections stay; a leaf's diffuse transmission is another thing
/// ([`crate::FLAG_TRANSMISSIVE`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialGlass {
    /// The share of the light that is not reflected and passes through
    /// (0: an opaque dielectric, 1: clear glass), tinted by the base colour.
    pub weight: f32,
    /// Index of refraction (1.5 for glass, 1.33 for water).
    pub ior: f32,
    /// How thick the volume under the surface is where light crosses it
    /// straight through, in metres; 0: a thin wall (a pane, a bubble): no
    /// refraction offset and no absorption.
    pub thickness: f32,
    /// What the volume absorbs per metre crossed, by colour (Beer-Lambert:
    /// `-ln(attenuation_colour) / attenuation_distance`); 0: clear.
    pub absorption: [f32; 3],
}

impl Default for MaterialGlass {
    fn default() -> Self {
        Self {
            weight: 0.0,
            ior: 1.5,
            thickness: 0.0,
            absorption: [0.0; 3],
        }
    }
}

impl MaterialGlass {
    /// The largest absorption coefficient kept (per metre); anything denser is
    /// opaque at a millimetre either way, and the row stores half floats.
    pub const MAX_ABSORPTION: f32 = 60_000.0;
    /// The indices of refraction kept.
    pub const MIN_IOR: f32 = 1.0;
    pub const MAX_IOR: f32 = 4.0;
    /// The thickest volume kept, in metres.
    pub const MAX_THICKNESS: f32 = 60_000.0;

    /// The absorption of a volume that leaves `colour` of the light after
    /// `distance` metres (`KHR_materials_volume`'s attenuation colour and
    /// distance); an infinite or non-positive distance absorbs nothing.
    pub fn absorption_of(colour: [f32; 3], distance: f32) -> [f32; 3] {
        if !(distance.is_finite() && distance > 0.0) {
            return [0.0; 3];
        }
        colour.map(|c| {
            let c = c.clamp(0.0, 1.0);
            if c <= 0.0 {
                Self::MAX_ABSORPTION
            } else {
                (-c.ln() / distance).clamp(0.0, Self::MAX_ABSORPTION)
            }
        })
    }

    /// What a pane of this glass of colour `albedo` lets through at normal
    /// incidence for a reader that does not trace into it (a shadow ray, a
    /// shadow map): its share, tinted by its colour, the reflection of its
    /// two faces taken out. The volume's absorption is not in it: the length
    /// a shadow ray crosses is not known there (a hollow vase is thin, a
    /// solid ball thick). The WGSL `material_glass_transmittance`.
    pub fn shadow_transmittance(&self, albedo: [f32; 3]) -> [f32; 3] {
        let f0 = ((self.ior - 1.0) / (self.ior + 1.0)).powi(2);
        let through = self.weight * (1.0 - f0) * (1.0 - f0);
        albedo.map(|c| through * c.clamp(0.0, 1.0))
    }

    /// Clamped to what the row stores.
    pub fn sanitized(self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        Self {
            weight: finite(self.weight, 0.0).clamp(0.0, 1.0),
            ior: finite(self.ior, 1.5).clamp(Self::MIN_IOR, Self::MAX_IOR),
            thickness: finite(self.thickness, 0.0).clamp(0.0, Self::MAX_THICKNESS),
            absorption: self
                .absorption
                .map(|a| finite(a, 0.0).clamp(0.0, Self::MAX_ABSORPTION)),
        }
    }
}

/// Two values as IEEE half floats in one word (`a` low, `b` high), as WGSL's
/// `pack2x16float` does: finite halves never make the word a NaN as an `f32`.
fn pack_halves(a: f32, b: f32) -> u32 {
    u32::from(f32_to_half(a)) | (u32::from(f32_to_half(b)) << 16)
}

fn unpack_halves(word: u32) -> (f32, f32) {
    (half_to_f32(word as u16), half_to_f32((word >> 16) as u16))
}

/// Round-to-nearest-even f32 to half for the non-negative finite values the
/// row stores (larger values saturate at the largest half).
fn f32_to_half(value: f32) -> u16 {
    let value = value.clamp(0.0, 65_504.0);
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent <= 0 {
        // Subnormal half (or zero).
        if exponent < -10 {
            return 0;
        }
        let mantissa = mantissa | 0x80_0000;
        let shift = (14 - exponent) as u32;
        let half = mantissa >> shift;
        let rest = mantissa & ((1 << shift) - 1);
        let midpoint = 1 << (shift - 1);
        let round = u32::from(rest > midpoint || (rest == midpoint && half & 1 == 1));
        return (half + round) as u16;
    }
    let half = ((exponent as u32) << 10) | (mantissa >> 13);
    let rest = mantissa & 0x1fff;
    let round = u32::from(rest > 0x1000 || (rest == 0x1000 && half & 1 == 1));
    (half + round).min(0x7bff) as u16
}

fn half_to_f32(half: u16) -> f32 {
    let exponent = u32::from((half >> 10) & 0x1f);
    let mantissa = u32::from(half & 0x3ff);
    let magnitude = match exponent {
        0 => mantissa as f32 * (1.0 / 16_777_216.0),
        31 => f32::INFINITY,
        _ => f32::from_bits(((exponent + 112) << 23) | (mantissa << 13)),
    };
    if half & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn glass_round_trips_through_the_row() {
        let glass = super::MaterialGlass {
            weight: 0.8,
            ior: 1.33,
            thickness: 0.22,
            absorption: super::MaterialGlass::absorption_of([0.921, 0.64, 0.064], 0.155),
        };
        let row = super::MaterialRow::STAND_IN.with_glass(glass);
        assert_ne!(row.flags & crate::FLAG_SPECULAR_TRANSMISSION, 0);
        let back = row.glass().expect("glass");
        assert_eq!(back.weight, 0.8);
        assert_eq!(back.ior, 1.33);
        assert!((back.thickness - 0.22).abs() < 1e-3, "{back:?}");
        for (a, b) in back.absorption.iter().zip(glass.absorption) {
            assert!((a - b).abs() <= b * 1e-3 + 1e-3, "{back:?} vs {glass:?}");
        }
        // Every packed word is a finite f32 (SceneDB diffs rows bitwise, the
        // GPU reads them as floats before unpacking).
        assert!(row.class_params[2].is_normal() && row.class_params[3].is_normal());
        // No weight: no glass, and the leaf share is untouched.
        let leaf = super::MaterialRow::STAND_IN
            .foliage(0.3)
            .with_glass(Default::default());
        assert_eq!(leaf.glass(), None);
        assert_eq!(leaf.transmission(), 0.3);
    }

    #[test]
    fn absorption_follows_beer_lambert_and_clear_volumes_absorb_nothing() {
        let sigma = super::MaterialGlass::absorption_of([0.5, 1.0, 0.0], 2.0);
        assert!((sigma[0] - std::f32::consts::LN_2 / 2.0).abs() < 1e-6);
        assert_eq!(sigma[1], 0.0);
        assert_eq!(sigma[2], super::MaterialGlass::MAX_ABSORPTION);
        assert_eq!(
            super::MaterialGlass::absorption_of([0.5; 3], f32::INFINITY),
            [0.0; 3]
        );
        assert_eq!(super::MaterialGlass::absorption_of([0.5; 3], 0.0), [0.0; 3]);
    }

    #[test]
    fn halves_match_wgsl_pack2x16float() {
        for value in [0.0f32, 1e-6, 0.075, 0.22, 1.0, 2.27, 223.1, 60_000.0] {
            let (back, _) = super::unpack_halves(super::pack_halves(value, 0.0));
            assert!(
                (back - value).abs() <= value * 1e-3 + 1e-7,
                "{value} -> {back}"
            );
        }
    }

    #[test]
    fn only_foliage_or_a_transmissive_row_lets_light_through() {
        let plain = super::MaterialRow::STAND_IN;
        assert_eq!(plain.transmission(), 0.0);
        let mut with_params = plain;
        with_params.class_params = [0.6, 0.0, 0.0, 0.0];
        assert_eq!(
            with_params.transmission(),
            0.0,
            "a class_params nobody reads as transmission"
        );
        with_params.flags |= crate::FLAG_TRANSMISSIVE;
        assert_eq!(with_params.transmission(), 0.6);
        assert_eq!(plain.foliage(0.3).transmission(), 0.3);
    }

    #[test]
    fn only_a_thin_transmissive_row_has_a_directional_share() {
        let plain = super::MaterialRow::STAND_IN;
        assert_eq!(
            plain.with_directional_transmission(1.0),
            plain,
            "an opaque row is unchanged"
        );
        let leaf = plain.foliage(0.3);
        assert_eq!(leaf.directional_transmission(), 0.0, "off unless asked for");
        assert_eq!(
            leaf.with_directional_transmission(0.7)
                .directional_transmission(),
            0.7
        );
        assert_eq!(
            leaf.with_directional_transmission(3.0)
                .directional_transmission(),
            1.0
        );
        // Glass keeps its weight in the field.
        let glass = super::MaterialGlass {
            weight: 0.8,
            ..Default::default()
        };
        let pane = leaf.with_glass(glass);
        assert_eq!(pane.directional_transmission(), 0.0);
        assert_eq!(
            pane.with_directional_transmission(0.2)
                .glass()
                .unwrap()
                .weight,
            0.8
        );
    }

    #[test]
    fn the_row_is_the_gpu_material() {
        assert_eq!(std::mem::size_of::<super::MaterialRow>(), 96);
        assert_eq!(
            std::mem::size_of::<super::MaterialRow>(),
            std::mem::size_of::<crate::GpuMaterial>()
        );
    }
}
