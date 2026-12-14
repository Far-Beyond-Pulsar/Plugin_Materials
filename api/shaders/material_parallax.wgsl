// Parallax occlusion mapping: a material graph's `parallax_occlusion_uv` node
// (`materials_component::graph_nodes`). Not a snippet: `RadiantTemplate::compose`
// appends this file, after `const MATERIAL_PARALLAX_STEPS` (the project's
// `texture_sampling.parallax_steps`, `helio_mats::Parallax`), to a program whose
// material graph calls `material_parallax_uv`, so no other program changes. It
// reads `material_surface`'s graph state (the mesh's tangent frame) and the
// texture table's read API.
//
// The UV where the eye's ray through this point of the flat surface first meets
// a height field sunk below it (Tatarchuk 2006, "Dynamic parallax occlusion
// mapping with approximate soft shadows"): a linear march down the relief, then
// one secant step between the last sample above the field and the first below
// it (Policarpo, Oliveira and Comba 2005; Risser, Shah and Pattanaik's interval
// mapping), which finds the crossing to a fraction of a step.
//
// Cost follows what can be seen. The march takes one step per two pixels the
// relief shifts the texture on screen (at least four, at most
// `MATERIAL_PARALLAX_STEPS`): a surface whose relief shifts it by less than a
// pixel (far away, or seen from straight above at a distance) takes no step and
// reads its UV as it is, and the shift grows from nothing over the next three
// pixels so the change from flat is not a line on the ground. A stage that
// shades for a diffuse consumer (`MATERIAL_SURFACE_DIFFUSE`: a bounce of
// global illumination) takes no step either.

// Views more grazing than this cosine (about 78 degrees from the normal) march
// as if at it. The march length grows as 1 / cos toward the horizon; a height
// field on a flat polygon cannot show the relief's own silhouette there, and
// an unbounded march only spreads its steps into visible slices.
const MATERIAL_PARALLAX_MIN_COS: f32 = 0.2;

// The relief's height at `uv`: height map `a`'s red, or `blend` of the way to
// `b`'s (two layers of a terrain, blended as their colours are). Reads that
// note nothing.
fn material_parallax_height(a: u32, b: u32, blend: f32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> f32 {
    let height = scene_texture_read_grad(a, uv, dx, dy).r;
    if blend <= 0.0 {
        return height;
    }
    return mix(height, scene_texture_read_grad(b, uv, dx, dy).r, blend);
}

// `index`: the height map (the texture table's handle; red is height, 1 at the
// top of the relief). `uv`: where the surface reads its textures. `n`: the
// geometric normal; `view`: toward the eye (both world space, as the graph
// sees them). `depth`: how far the relief's bottom lies below its top, in UV
// units (5 cm of relief on a 2.5 m tile: 0.02). Returns the UV to read every
// texture of the relief at.
fn material_parallax_uv(index: u32, uv: vec2<f32>, n: vec3<f32>, view: vec3<f32>, depth: f32) -> vec2<f32> {
    return material_parallax_blend_uv(index, index, 0.0, uv, n, view, depth);
}

// `material_parallax_uv` over two height maps: `a`'s relief, `blend` of the way
// (0 to 1, as the layers' colours blend) to `b`'s.
fn material_parallax_blend_uv(a: u32, b: u32, blend: f32, uv: vec2<f32>, n: vec3<f32>, view: vec3<f32>, depth: f32) -> vec2<f32> {
    // The footprint, taken before any branch: implicit derivatives need uniform
    // control flow. A stage without them reads UV0's
    // (`helio_mats::shader::explicit_gradients`).
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    if MATERIAL_SURFACE_DIFFUSE || MATERIAL_PARALLAX_STEPS < 1.0 || depth <= 0.0 || dot(n, n) < 1e-12 || dot(view, view) < 1e-12 {
        return uv;
    }
    let frame = material_normal_frame(normalize(n), material_graph_tangent, material_graph_sign);
    let v = normalize(view);
    let cos_view = dot(v, frame[2]);
    if cos_view <= 0.0 {
        return uv;
    }
    // The UV runs along the tangent (u) and against the bitangent (v): a normal
    // map's green, which the bitangent follows, points up the image.
    let along = vec2<f32>(dot(v, frame[0]), -dot(v, frame[1]));
    let travel = along / max(cos_view, MATERIAL_PARALLAX_MIN_COS) * depth;
    let footprint = max(max(length(dx), length(dy)), 1e-10);
    let pixels = length(travel) / footprint;
    if pixels < 1.0 {
        return uv;
    }
    let shift = travel * smoothstep(1.0, 4.0, pixels);
    let count = u32(min(max(ceil(pixels * 0.5), 4.0), MATERIAL_PARALLAX_STEPS));
    let step = 1.0 / f32(count);
    // The ray's depth below the top minus the field's (1 - height): negative
    // while the ray is above the field. The march reads without noting demand
    // (`scene_texture_read_grad`); the one read at the hit notes it.
    let mixed = clamp(blend, 0.0, 1.0);
    var above_t = 0.0;
    var above_gap = material_parallax_height(a, b, mixed, uv, dx, dy) - 1.0;
    var hit = 1.0;
    for (var i = 1u; i <= count; i = i + 1u) {
        let t = f32(i) * step;
        let gap = t - 1.0 + material_parallax_height(a, b, mixed, uv - shift * t, dx, dy);
        if gap >= 0.0 {
            hit = mix(above_t, t, above_gap / min(above_gap - gap, -1e-6));
            break;
        }
        above_t = t;
        above_gap = gap;
    }
    let at = uv - shift * hit;
    _ = material_graph_sample_grad(a, at, dx, dy);
    if mixed > 0.0 {
        _ = material_graph_sample_grad(b, at, dx, dy);
    }
    return at;
}
