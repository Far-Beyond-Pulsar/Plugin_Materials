//!use helio_prelude
//!use specular_aa
//! Specular anti-aliasing over the G-buffer (Tokuyoshi and Kaplanyan 2019,
//! the deferred form): roughness widened where the surface turns within a
//! pixel that no triangle's derivatives show. A chamfer thinner than a pixel
//! is flat where it is drawn, so `geometric_roughness` sees no turn, while the
//! pixels on each side of it face elsewhere: each pixel centre that lands on
//! it shows the whole highlight and the next none of it.
//!
//! Per screen axis the turn is the lesser of the two sides': a normal that
//! turns on both sides of a pixel is detail within it, one that turns on one
//! side only is an edge of a surface the pixel belongs to and is left alone.
//! A side that shows the sky or another surface says nothing either way, and
//! the other side's turn counts alone: what is one pixel wide there and faces
//! away from its only neighbour is a bevel on an outline, which would else
//! keep its dots. A side off the image is unknown and widens nothing.
//! The roughness is widened to the turn's, not by it, so a curved surface the
//! material already widened by the same turn stays as it is.

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var scene_depth: texture_2d<f32>;
@group(0) @binding(2) var gbuf_normal: texture_2d<u32>;
@group(0) @binding(3) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(4) var out_orm: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var widened_orm: texture_2d<f32>;
@group(0) @binding(6) var back_orm: texture_storage_2d<rgba8unorm, write>;

// A neighbour is the same surface within this many pixel footprints of view
// depth: a surface tilted up to 76 degrees from the view.
const SAME_SURFACE_PIXELS: f32 = 4.0;

// A side that shows nothing of this surface.
const APART: f32 = -1.0;

// The squared turn from normal `n` to pixel `q`'s: 0 off the image, `APART`
// on the sky or on another surface (more than `reach` from view depth `z`).
fn turn_to(q: vec2<i32>, n: vec3<f32>, z: f32, reach: f32) -> f32 {
    if any(q < vec2<i32>(0)) || any(q >= vec2<i32>(textureDimensions(scene_depth))) { return 0.0; }
    let depth = textureLoad(scene_depth, q, 0).x;
    if helio_is_sky(depth) || abs(helio_view_depth(cameras[0].proj, depth) - z) > reach { return APART; }
    let m = textureLoad(gbuf_normal, q, 0);
    if !helio_gbuffer_has_normal(m) { return APART; }
    let d = helio_gbuffer_normal(m) - n;
    return dot(d, d);
}

// The turn along one axis from its two sides' (`turn_to`).
fn axis_turn(a: f32, b: f32) -> f32 {
    if a == APART { return max(b, 0.0); }
    if b == APART { return a; }
    return min(a, b);
}

@compute @workgroup_size(8, 8)
fn widen(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(gbuf_orm);
    if any(id.xy >= size) { return; }
    let p = vec2<i32>(id.xy);
    var orm = textureLoad(gbuf_orm, p, 0);
    let depth = textureLoad(scene_depth, p, 0).x;
    let normal = textureLoad(gbuf_normal, p, 0);
    if !helio_is_sky(depth) && helio_gbuffer_has_normal(normal) {
        let n = helio_gbuffer_normal(normal);
        let proj = cameras[0].proj;
        let z = helio_view_depth(proj, depth);
        // A pixel's height at that depth (an orthographic view's: at any).
        let across = select(1.0, abs(z), proj[3][3] == 0.0);
        let reach = SAME_SURFACE_PIXELS * 2.0 * across / (abs(proj[1][1]) * f32(size.y));
        let x = axis_turn(turn_to(p - vec2<i32>(1, 0), n, z, reach), turn_to(p + vec2<i32>(1, 0), n, z, reach));
        let y = axis_turn(turn_to(p - vec2<i32>(0, 1), n, z, reach), turn_to(p + vec2<i32>(0, 1), n, z, reach));
        let kernel = specular_aa_kernel(x + y);
        let alpha = orm.g * orm.g;
        if kernel > alpha * alpha { orm.g = sqrt(sqrt(min(kernel, 1.0))); }
    }
    textureStore(out_orm, p, orm);
}

@compute @workgroup_size(8, 8)
fn copy_back(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(widened_orm)) { return; }
    let p = vec2<i32>(id.xy);
    textureStore(back_orm, p, textureLoad(widened_orm, p, 0));
}
