//! A cut-out material's alpha test decided ahead of the rays: which small
//! parts of its triangles always pass it and which never do, as the opacity
//! micromaps ([`OpacityMicromaps`]) of the triangles' BLAS.
//!
//! A ray that meets a leaf card asks its shader for the alpha there
//! (`helio_mesh_api::RAY_CUT_OUT_SNIPPET`), and a canopy asks it many times a
//! ray. With micromaps the hardware stops the ray on the parts that are there,
//! passes the ones that are not, and asks only about the parts on the leaf's
//! edge.
//!
//! [`CutOutAlpha`] mirrors on the CPU the test [`crate::vg_alpha`] makes on
//! the GPU (`material.a * texture.a` against the cutoff, bilinear at the
//! finest mip, the texture repeating), and is never wrong about a part it
//! decides: every texel a sample in that part may read agrees.

use std::collections::HashMap;

use helio_core::OpacityMicromaps;
use wgpu::{BlasTriangleOpacity, OpacityMicromapFormat, OpacityMicromapTriangle};

use crate::{GpuMaterial, MaterialTextureData, FLAG_ALPHA_TEST, FLAG_TEXTURE_DATA};

/// How far a texel's alpha must be from the cutoff to be decided: what block
/// compression may move it by.
const ALPHA_MARGIN: f32 = 4.0 / 255.0;
/// Alpha at or below which `vga_rejects` rejects whatever the cutoff.
const ALPHA_NOTHING: f32 = 0.001;
/// A triangle over more repeats of its texture than this is left undecided.
const MOST_REPEATS: i64 = 64;

/// A cut-out material's alpha test, as the shaders load it
/// (`vga_load` in `vg_alpha.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutOutTest {
    /// The handle of the texture its alpha is read from.
    pub texture: u32,
    /// The material's own alpha, times the texture's.
    pub factor: f32,
    /// Alpha below this is not there.
    pub cutoff: f32,
    /// Where the texture is sampled ([`crate::MaterialTextureSlot`]).
    pub offset_scale: [f32; 4],
    /// The sine and cosine of its rotation.
    pub rotation: [f32; 2],
}

impl CutOutTest {
    /// The test of the material `row`, with its texture `data` when it has any
    /// ([`crate::FLAG_TEXTURE_DATA`]). `None` for a material that is not a
    /// cut-out or cuts by no texture.
    pub fn of(row: &GpuMaterial, data: Option<&MaterialTextureData>) -> Option<Self> {
        if row.flags & FLAG_ALPHA_TEST == 0 {
            return None;
        }
        let derived;
        let data = if row.flags & FLAG_TEXTURE_DATA != 0 {
            data?
        } else {
            derived = MaterialTextureData::derived(row);
            &derived
        };
        let slot = &data.base_color;
        (slot.texture_index != GpuMaterial::NO_TEXTURE).then_some(Self {
            texture: slot.texture_index,
            factor: row.base_color[3],
            cutoff: data.params[2],
            offset_scale: slot.offset_scale,
            rotation: [slot.rotation[0], slot.rotation[1]],
        })
    }

    /// Where the texture is sampled for surface UV `uv` (`vga_uv`).
    pub fn uv(&self, uv: [f32; 2]) -> [f32; 2] {
        let [ox, oy, sx, sy] = self.offset_scale;
        let [sin, cos] = self.rotation;
        let (u, v) = (uv[0] * sx, uv[1] * sy);
        [cos * u + sin * v + ox, -sin * u + cos * v + oy]
    }
}

/// What the alpha test answers over a part of a surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutOutPart {
    /// Not there: every sample is rejected.
    Hole,
    /// There: every sample passes.
    Solid,
    /// Either, by the sample.
    Edge,
}

impl CutOutPart {
    fn with(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Edge
        }
    }

    /// Its state in a four-state micromap.
    fn state(self) -> u8 {
        match self {
            Self::Hole => 0,
            Self::Solid => 1,
            Self::Edge => 3,
        }
    }

    /// The micromap index of a triangle that is this everywhere.
    fn index(self) -> i32 {
        match self {
            Self::Hole => BlasTriangleOpacity::ALL_TRANSPARENT,
            Self::Solid => BlasTriangleOpacity::ALL_OPAQUE,
            Self::Edge => BlasTriangleOpacity::ALL_UNKNOWN_OPAQUE,
        }
    }
}

/// The alpha test of one cut-out material over its texture.
pub struct CutOutAlpha {
    /// Level 0 has a cell between each four neighbouring texel centres: cell
    /// (x, y) runs from the centre of texel (x, y) to that of
    /// (x + 1, y + 1), and a bilinear sample in it lies between those four
    /// texels. A cell of each further level joins four (fewer at the ends) of
    /// the level before it.
    levels: Vec<Cells>,
}

struct Cells {
    width: u32,
    height: u32,
    parts: Vec<CutOutPart>,
}

impl Cells {
    fn at(&self, x: u32, y: u32) -> CutOutPart {
        self.parts[(y * self.width + x) as usize]
    }
}

impl CutOutAlpha {
    /// From the texture's finest mip, a byte a texel (`width * height` of
    /// them), the material's own alpha (`base_color[3]`) and its cutoff.
    pub fn new(width: u32, height: u32, alpha: &[u8], factor: f32, cutoff: f32) -> Self {
        assert!(width > 0 && height > 0);
        assert_eq!(alpha.len(), width as usize * height as usize);
        let decided: [CutOutPart; 256] = std::array::from_fn(|byte| {
            let alpha = factor * byte as f32 / 255.0;
            if alpha >= cutoff + ALPHA_MARGIN && alpha > ALPHA_NOTHING {
                CutOutPart::Solid
            } else if alpha < cutoff - ALPHA_MARGIN || alpha <= ALPHA_NOTHING {
                CutOutPart::Hole
            } else {
                CutOutPart::Edge
            }
        });
        let texel = |x: u32, y: u32| {
            let (x, y) = ((x % width) as usize, (y % height) as usize);
            decided[usize::from(alpha[y * width as usize + x])]
        };
        let mut levels = vec![Cells {
            width,
            height,
            parts: (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .map(|(x, y)| {
                    texel(x, y)
                        .with(texel(x + 1, y))
                        .with(texel(x, y + 1))
                        .with(texel(x + 1, y + 1))
                })
                .collect(),
        }];
        while let Some(fine) = levels.last().filter(|l| l.width > 1 || l.height > 1) {
            let (width, height) = (fine.width.div_ceil(2), fine.height.div_ceil(2));
            let parts = (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let (x1, y1) = (
                        (2 * x + 1).min(fine.width - 1),
                        (2 * y + 1).min(fine.height - 1),
                    );
                    fine.at(2 * x, 2 * y)
                        .with(fine.at(x1, 2 * y))
                        .with(fine.at(2 * x, y1))
                        .with(fine.at(x1, y1))
                })
                .collect();
            levels.push(Cells {
                width,
                height,
                parts,
            });
        }
        Self { levels }
    }

    /// `uv` in cells: a texel's centre is at half a texel.
    fn cells(&self, uv: [[f32; 2]; 3]) -> [[f32; 2]; 3] {
        let size = [self.levels[0].width as f32, self.levels[0].height as f32];
        uv.map(|uv| std::array::from_fn(|k| uv[k] * size[k] - 0.5))
    }

    /// What the test answers over the triangle of texture coordinates `uv`
    /// (the material's transform applied).
    pub fn part(&self, uv: [[f32; 2]; 3]) -> CutOutPart {
        self.part_of_cells(self.cells(uv))
    }

    fn part_of_cells(&self, corners: [[f32; 2]; 3]) -> CutOutPart {
        let whole = &self.levels[self.levels.len() - 1];
        if whole.at(0, 0) != CutOutPart::Edge {
            return whole.at(0, 0);
        }
        let triangle = Triangle::new(corners);
        let size = [self.levels[0].width as f32, self.levels[0].height as f32];
        let tile = |v: f32, axis: usize| (v / size[axis]).floor() as i64;
        let first = [tile(triangle.low[0], 0), tile(triangle.low[1], 1)];
        let last = [tile(triangle.high[0], 0), tile(triangle.high[1], 1)];
        let repeats = |axis: usize| last[axis].saturating_sub(first[axis]).saturating_add(1);
        if !corners.iter().flatten().all(|v| v.is_finite())
            || repeats(0).saturating_mul(repeats(1)) > MOST_REPEATS
        {
            return CutOutPart::Edge;
        }
        // The coarsest level whose cells are no larger than the triangle: it
        // touches few of them, and starting higher only walks down to it.
        let extent = (triangle.high[0] - triangle.low[0])
            .max(triangle.high[1] - triangle.low[1])
            .max(1.0);
        let start = (extent.log2() as usize).min(self.levels.len() - 1);
        let mut found = None;
        for y in first[1]..=last[1] {
            for x in first[0]..=last[0] {
                let origin = [x as f32 * size[0], y as f32 * size[1]];
                let level = &self.levels[start];
                let cell = (1u32 << start) as f32;
                let range = |axis: usize, count: u32| {
                    let at = |v: f32| ((v - origin[axis]) / cell).floor().max(0.0) as u32;
                    at(triangle.low[axis])..=at(triangle.high[axis]).min(count - 1)
                };
                for cy in range(1, level.height) {
                    for cx in range(0, level.width) {
                        self.gather(&triangle, origin, start, cx, cy, &mut found);
                        if found == Some(CutOutPart::Edge) {
                            return CutOutPart::Edge;
                        }
                    }
                }
            }
        }
        found.unwrap_or(CutOutPart::Edge)
    }

    /// Joins into `found` what the test answers where `triangle` touches cell
    /// (`x`, `y`) of `level`, in the repeat of the texture at `origin`.
    fn gather(
        &self,
        triangle: &Triangle,
        origin: [f32; 2],
        level: usize,
        x: u32,
        y: u32,
        found: &mut Option<CutOutPart>,
    ) {
        let half = (1u32 << level) as f32 * 0.5;
        let centre = [
            origin[0] + (2 * x + 1) as f32 * half,
            origin[1] + (2 * y + 1) as f32 * half,
        ];
        if !triangle.touches(centre, half) {
            return;
        }
        let part = self.levels[level].at(x, y);
        if part != CutOutPart::Edge || level == 0 {
            *found = Some(found.map_or(part, |found| found.with(part)));
            return;
        }
        let fine = &self.levels[level - 1];
        for y in 2 * y..(2 * y + 2).min(fine.height) {
            for x in 2 * x..(2 * x + 2).min(fine.width) {
                self.gather(triangle, origin, level - 1, x, y, found);
                if *found == Some(CutOutPart::Edge) {
                    return;
                }
            }
        }
    }
}

/// A triangle in cells, widened a little against rounding.
struct Triangle {
    low: [f32; 2],
    high: [f32; 2],
    /// Its edges: (a, b, c) with a point `p` outside where
    /// `a * p.x + b * p.y + c` is negative.
    edges: [[f32; 3]; 3],
}

impl Triangle {
    fn new(corners: [[f32; 2]; 3]) -> Self {
        let [a, b, c] = corners;
        let largest = corners.iter().flatten().fold(1.0f32, |m, v| m.max(v.abs()));
        let slack = 1e-3 + largest * 4.0 * f32::EPSILON;
        let turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let edge = |p: [f32; 2], q: [f32; 2]| {
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            let long = (dx * dx + dy * dy).sqrt();
            if turn == 0.0 || long == 0.0 {
                return [0.0; 3];
            }
            let (nx, ny) = (-dy * turn.signum() / long, dx * turn.signum() / long);
            [nx, ny, slack - nx * p[0] - ny * p[1]]
        };
        let bound = |axis: usize, by: fn(f32, f32) -> f32| by(by(a[axis], b[axis]), c[axis]);
        Self {
            low: [bound(0, f32::min) - slack, bound(1, f32::min) - slack],
            high: [bound(0, f32::max) + slack, bound(1, f32::max) + slack],
            edges: [edge(a, b), edge(b, c), edge(c, a)],
        }
    }

    /// Whether it may touch the square of half side `half` about `centre`.
    fn touches(&self, centre: [f32; 2], half: f32) -> bool {
        (0..2).all(|k| centre[k] + half >= self.low[k] && centre[k] - half <= self.high[k])
            && self
                .edges
                .iter()
                .all(|[a, b, c]| a * centre[0] + b * centre[1] + c >= -half * (a.abs() + b.abs()))
    }
}

/// How finely [`cut_out_opacity`] divides a triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutOutDetail {
    /// Halvings of a triangle's edges at most (a micromap's subdivision level:
    /// `4^level` parts).
    pub most_levels: u16,
    /// Texels a part covers at least: a finer one decides little more.
    pub part_texels: f32,
}

/// The micromaps of a cut-out geometry.
pub struct CutOutOpacity {
    pub micromaps: OpacityMicromaps,
    /// The share of the triangles' texture area the hardware decides alone.
    pub decided: f32,
}

/// The micromaps of the triangles whose texture coordinates (the material's
/// transform applied) are `triangles`. `seen_from_behind` is whether the
/// surface stops a ray from both sides; one that does not never stops a ray by
/// itself, since the hardware cannot tell its sides. `None` when nothing is
/// decided.
pub fn cut_out_opacity(
    alpha: &CutOutAlpha,
    triangles: impl Iterator<Item = [[f32; 2]; 3]>,
    seen_from_behind: bool,
    detail: CutOutDetail,
) -> Option<CutOutOpacity> {
    let mut bake = Bake {
        alpha,
        seen_from_behind,
        data: Vec::new(),
        byte: 0,
        parts: 0,
        edges: 0,
    };
    let mut micromaps = Vec::new();
    let mut indices = Vec::new();
    // Cards share their texture coordinates: each distinct triangle once, its
    // index and the share of it that is decided.
    let mut known = HashMap::<[[u32; 2]; 3], (i32, f32)>::new();
    let (mut area, mut decided) = (0.0f64, 0.0f64);
    for uv in triangles {
        let corners = alpha.cells(uv);
        let [a, b, c] = corners;
        let texels = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() * 0.5;
        let (index, share) = *known
            .entry(uv.map(|c| c.map(f32::to_bits)))
            .or_insert_with(|| {
                let whole = alpha.part_of_cells(corners);
                if whole != CutOutPart::Edge {
                    let whole = bake.answer(whole);
                    let decided = whole != CutOutPart::Edge;
                    return (whole.index(), f32::from(u8::from(decided)));
                }
                let level = ((texels / detail.part_texels.max(1e-6)).max(1.0).log2() * 0.5) as u16;
                let level = level.min(detail.most_levels);
                if level == 0 {
                    return (CutOutPart::Edge.index(), 0.0);
                }
                let offset = bake.data.len();
                (bake.parts, bake.edges) = (0, 0);
                bake.divide(corners, level);
                if bake.edges == bake.parts {
                    bake.data.truncate(offset);
                    return (CutOutPart::Edge.index(), 0.0);
                }
                micromaps.push(OpacityMicromapTriangle {
                    data_offset: offset as u32,
                    subdivision_level: level,
                    format: OpacityMicromapFormat::FourState,
                });
                let share = 1.0 - bake.edges as f32 / bake.parts as f32;
                (micromaps.len() as i32 - 1, share)
            });
        indices.push(index);
        area += f64::from(texels);
        decided += f64::from(texels * share);
    }
    (decided > 0.0).then(|| CutOutOpacity {
        micromaps: OpacityMicromaps::new(micromaps, bake.data, indices),
        decided: (decided / area) as f32,
    })
}

impl CutOutOpacity {
    /// Its bytes, for a cache on disk.
    pub fn to_bytes(&self) -> Vec<u8> {
        let opacity = self.micromaps.as_wgpu();
        let mut bytes = Vec::with_capacity(self.micromaps.bytes() as usize + 16);
        bytes.extend(self.decided.to_le_bytes());
        for count in [
            opacity.micromaps.len(),
            opacity.data.len(),
            opacity.indices.len(),
        ] {
            bytes.extend((count as u32).to_le_bytes());
        }
        for micromap in opacity.micromaps {
            bytes.extend(micromap.data_offset.to_le_bytes());
            bytes.extend(u32::from(micromap.subdivision_level).to_le_bytes());
        }
        bytes.extend(opacity.indices.iter().flat_map(|i| i.to_le_bytes()));
        bytes.extend(opacity.data);
        bytes
    }

    /// What [`Self::to_bytes`] wrote; `None` for anything else.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let word = |i: usize| {
            let word = bytes.get(4 * i..4 * i + 4)?;
            Some(u32::from_le_bytes(word.try_into().ok()?))
        };
        let count = |i| word(i).map(|n| n as usize);
        let (micromaps, data, indices) = (count(1)?, count(2)?, count(3)?);
        let (first_index, first_byte) = (4 + 2 * micromaps, 4 * (4 + 2 * micromaps + indices));
        if bytes.len() != first_byte + data {
            return None;
        }
        let micromaps = (0..micromaps)
            .map(|i| {
                Some(OpacityMicromapTriangle {
                    data_offset: word(4 + 2 * i)?,
                    subdivision_level: word(5 + 2 * i)?.try_into().ok()?,
                    format: OpacityMicromapFormat::FourState,
                })
            })
            .collect::<Option<_>>()?;
        let indices = (first_index..first_index + indices)
            .map(|i| word(i).map(|index| index as i32))
            .collect::<Option<_>>()?;
        Some(Self {
            decided: f32::from_bits(word(0)?),
            micromaps: OpacityMicromaps::new(micromaps, bytes[first_byte..].to_vec(), indices),
        })
    }
}

struct Bake<'a> {
    alpha: &'a CutOutAlpha,
    seen_from_behind: bool,
    data: Vec<u8>,
    /// The parts of the byte being filled.
    byte: u8,
    /// Parts of the present triangle, and those of them that are edges.
    parts: u32,
    edges: u32,
}

impl Bake<'_> {
    /// What the hardware is told of `part`.
    fn answer(&self, part: CutOutPart) -> CutOutPart {
        match part {
            CutOutPart::Solid if !self.seen_from_behind => CutOutPart::Edge,
            part => part,
        }
    }

    /// Appends the states of the triangle's `4^level` parts, in the order a
    /// micromap has them.
    fn divide(&mut self, corners: [[f32; 2]; 3], level: u16) {
        let whole = self.alpha.part_of_cells(corners);
        if level == 0 || whole != CutOutPart::Edge {
            self.fill(self.answer(whole), 1 << (2 * u32::from(level)));
        } else {
            for part in OpacityMicromapTriangle::split(corners) {
                self.divide(part, level - 1);
            }
        }
    }

    fn fill(&mut self, part: CutOutPart, count: u32) {
        if part == CutOutPart::Edge {
            self.edges += count;
        }
        let state = part.state();
        if count >= 4 {
            // Runs of four or more start on a byte: a part's place is a
            // multiple of its size.
            self.data
                .extend(std::iter::repeat_n(state * 0b0101_0101, count as usize / 4));
        } else {
            let place = self.parts % 4;
            self.byte |= state << (2 * place);
            if place == 3 {
                self.data.push(std::mem::take(&mut self.byte));
            }
        }
        self.parts += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DETAIL: CutOutDetail = CutOutDetail {
        most_levels: 6,
        part_texels: 1.0,
    };

    /// Discs of holes and leaf, with a soft edge.
    fn blobs(width: u32, height: u32) -> Vec<u8> {
        (0..width * height)
            .map(|i| {
                let (x, y) = ((i % width) as f32, (i / width) as f32);
                let wave = (x * 0.21).sin() * (y * 0.17).cos() + 0.3 * (x * 0.05 + y * 0.09).sin();
                (127.5 + 400.0 * wave).clamp(0.0, 255.0) as u8
            })
            .collect()
    }

    /// `alpha` at `uv` as the sampler reads it.
    fn sample(width: u32, height: u32, alpha: &[u8], uv: [f32; 2]) -> f32 {
        let (x, y) = (uv[0] * width as f32 - 0.5, uv[1] * height as f32 - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let texel = |dx: i64, dy: i64| {
            let x = (x.floor() as i64 + dx).rem_euclid(i64::from(width));
            let y = (y.floor() as i64 + dy).rem_euclid(i64::from(height));
            f32::from(alpha[(y * i64::from(width) + x) as usize]) / 255.0
        };
        let row = |dy| texel(0, dy) * (1.0 - fx) + texel(1, dy) * fx;
        row(0) * (1.0 - fy) + row(1) * fy
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }

        /// A point of the triangle.
        fn inside(&mut self, corners: [[f32; 2]; 3]) -> [f32; 2] {
            let (mut u, mut v) = (self.next(), self.next());
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let [a, b, c] = corners;
            std::array::from_fn(|k| a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]))
        }
    }

    #[test]
    fn a_decided_part_answers_as_the_sampler_does() {
        for (width, height) in [(64, 64), (96, 40), (33, 1)] {
            let texels = blobs(width, height);
            let (factor, cutoff) = (0.9, 0.4);
            let alpha = CutOutAlpha::new(width, height, &texels, factor, cutoff);
            let mut lcg = Lcg(5);
            let mut seen = [0; 3];
            for _ in 0..4000 {
                // Small and large, across the repeats, some of them slivers.
                let at = [4.0 * lcg.next() - 2.0, 4.0 * lcg.next() - 2.0];
                let reach = 0.6 * lcg.next().powi(4);
                let mut uv = [at; 3];
                for corner in uv.iter_mut().skip(1) {
                    corner[0] += reach * (lcg.next() - 0.5);
                    corner[1] += reach * (lcg.next() - 0.5);
                }
                let part = alpha.part(uv);
                seen[part.state() as usize % 3] += 1;
                if part == CutOutPart::Edge {
                    continue;
                }
                for _ in 0..50 {
                    let passes = factor * sample(width, height, &texels, lcg.inside(uv)) >= cutoff;
                    assert_eq!(passes, part == CutOutPart::Solid, "{uv:?}");
                }
            }
            assert!(height == 1 || seen[1] > 100, "{seen:?}");
        }
    }

    #[test]
    fn a_micromap_has_its_parts_in_the_hardware_order() {
        let (width, height) = (128, 128);
        let texels = blobs(width, height);
        let alpha = CutOutAlpha::new(width, height, &texels, 1.0, 0.5);
        let uv = [[0.05, 0.1], [0.9, 0.2], [0.3, 0.95]];
        let baked = cut_out_opacity(&alpha, [uv, uv].into_iter(), true, DETAIL).unwrap();
        let opacity = baked.micromaps.as_wgpu();
        assert_eq!(opacity.indices, [0, 0]);
        let micromap = opacity.micromaps[0];
        assert_eq!(micromap.data_offset, 0);
        let level = micromap.subdivision_level;
        assert_eq!(level, 6);
        assert_eq!(
            opacity.data.len() as u32,
            micromap.format.triangle_size(level)
        );
        let mut parts = vec![alpha.cells(uv)];
        for _ in 0..level {
            parts = parts
                .into_iter()
                .flat_map(OpacityMicromapTriangle::split)
                .collect();
        }
        let bytes = baked.to_bytes();
        let kept = CutOutOpacity::from_bytes(&bytes).unwrap();
        assert_eq!(kept.micromaps, baked.micromaps);
        assert_eq!(kept.decided, baked.decided);
        assert!(CutOutOpacity::from_bytes(&bytes[1..]).is_none());
        let mut edges = 0;
        for (i, part) in parts.iter().enumerate() {
            let state = (opacity.data[i / 4] >> (2 * (i % 4))) & 3;
            assert_eq!(state, alpha.part_of_cells(*part).state(), "part {i}");
            edges += u32::from(state == 3);
        }
        let decided = 1.0 - edges as f32 / parts.len() as f32;
        assert!((decided - baked.decided).abs() < 1e-6);
        assert!(decided > 0.3, "{decided}");
    }

    #[test]
    fn the_test_is_the_one_the_material_draws_with() {
        let mut row: GpuMaterial = bytemuck::Zeroable::zeroed();
        row.base_color[3] = 0.8;
        row.tex_base_color = 7;
        assert_eq!(CutOutTest::of(&row, None), None, "not a cut-out");
        row.flags = FLAG_ALPHA_TEST;
        let plain = CutOutTest::of(&row, None).unwrap();
        assert_eq!((plain.texture, plain.factor, plain.cutoff), (7, 0.8, 0.5));
        assert_eq!(plain.uv([0.3, 0.7]), [0.3, 0.7]);

        let transform = crate::TextureTransform {
            offset: [0.25, -1.5],
            scale: [2.0, 3.0],
            rotation_radians: 0.7,
        };
        let mut data = MaterialTextureData::derived(&row);
        data.base_color = crate::MaterialTextureSlot::new(9, 0, &transform);
        data.params[2] = 0.3;
        row = data.bind(row);
        assert_eq!(CutOutTest::of(&row, None), None, "its data is not known");
        let placed = CutOutTest::of(&row, Some(&data)).unwrap();
        assert_eq!((placed.texture, placed.cutoff), (9, 0.3));
        let (a, b) = (placed.uv([0.3, 0.7]), transform.apply([0.3, 0.7]));
        assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
        row.tex_base_color = GpuMaterial::NO_TEXTURE;
        row.flags = FLAG_ALPHA_TEST;
        assert_eq!(CutOutTest::of(&row, None), None, "no texture");
    }

    #[test]
    fn whole_triangles_need_no_micromap() {
        let mut texels = vec![0u8; 64 * 64];
        for row in texels.chunks_mut(64) {
            row[32..].fill(255);
        }
        let alpha = CutOutAlpha::new(64, 64, &texels, 1.0, 0.5);
        let hole = [[0.1, 0.1], [0.4, 0.1], [0.1, 0.9]];
        let solid = hole.map(|[u, v]| [u + 0.5, v]);
        let both = [hole, solid];
        let of = |seen_from_behind| {
            cut_out_opacity(&alpha, both.into_iter(), seen_from_behind, DETAIL).unwrap()
        };
        let two_sided = of(true);
        assert_eq!(two_sided.decided, 1.0);
        let opacity = two_sided.micromaps.as_wgpu();
        assert!(opacity.micromaps.is_empty() && opacity.data.is_empty());
        assert_eq!(
            opacity.indices,
            [
                BlasTriangleOpacity::ALL_TRANSPARENT,
                BlasTriangleOpacity::ALL_OPAQUE
            ]
        );
        // From behind it is not there, which only the shader can tell.
        let one_sided = of(false);
        assert_eq!(
            one_sided.micromaps.as_wgpu().indices,
            [
                BlasTriangleOpacity::ALL_TRANSPARENT,
                BlasTriangleOpacity::ALL_UNKNOWN_OPAQUE
            ]
        );
        assert!((one_sided.decided - 0.5).abs() < 1e-6);
        // Alpha at the cutoff decides nothing.
        let faint = CutOutAlpha::new(4, 4, &[128; 16], 1.0, 0.5);
        assert!(cut_out_opacity(&faint, both.into_iter(), true, DETAIL).is_none());
    }
}
