// What is drawn behind the point a material shades (helio-mats
// `depth_behind`, the graph node `depth_behind`), for a drawer that has the
// opaque scene's depth: its program declares `scene_depth`, at the
// resolution it draws at, and `cameras`.
//
// The distance is in metres along the view's axis, never negative.
fn material_depth_behind(frag_coord: vec4<f32>) -> f32 {
    let seen = textureLoad(scene_depth, vec2<i32>(frag_coord.xy), 0);
    if helio_is_sky(seen) { return MATERIAL_NOTHING_BEHIND; }
    let proj = cameras[helio_view].proj;
    return max(helio_view_depth(proj, seen) - helio_view_depth(proj, frag_coord.z), 0.0);
}
