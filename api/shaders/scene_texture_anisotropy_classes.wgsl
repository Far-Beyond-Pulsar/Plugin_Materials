// The `classes` anisotropy method of the scene texture table (`SceneSampling`, appended by
// the lowering after the table snippet; `SCENE_ANISOTROPY_ALTERNATIVE_MASK` is generated).
//
// Two samplers: `scene_sampler` (the project's anisotropy) and `scene_sampler_alt`. The
// entry's sampler class picks one: bit `class` of the mask says the alternative. A sampler
// cannot be chosen with `select`, so the read takes its gradients first (no implicit
// derivative inside a branch) and branches on the class, which is the same for every pixel
// of a draw that shows one texture.

fn scene_texture_aniso_read_grad(entry: SceneTextureEntry, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    if ((SCENE_ANISOTROPY_ALTERNATIVE_MASK >> entry.sampler) & 1u) != 0u {
        return scene_texture_slot_read_grad_alt(entry.physical, uv, dx, dy);
    }
    return scene_texture_slot_read_grad(entry.physical, uv, dx, dy);
}

// Implicit derivatives: a fragment stage.
fn scene_texture_aniso_read(entry: SceneTextureEntry, uv: vec2<f32>) -> vec4<f32> {
    return scene_texture_aniso_read_grad(entry, uv, dpdx(uv), dpdy(uv));
}

// The statement that names the table with the alternative sampler (a lowered primitive
// like the other `scene_texture_slot_*`).
fn scene_texture_slot_read_grad_alt(slot: u32, uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(scene_textures[slot], scene_sampler_alt, uv, dx, dy);
}
