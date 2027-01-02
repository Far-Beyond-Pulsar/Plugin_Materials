# Materials

Decide how surfaces look: their colour, roughness, shine and glow. You build a material as a graph of nodes and see the result in a preview.

## Get started

1. Import a model. The import can make a material for each of its surfaces.
2. In Files, double-click a `.material` file to open its graph.
3. Change the nodes, click **Compile** (F7) to update the preview, then save.

The guide [Materials](https://github.com/Far-Beyond-Pulsar/docs/blob/main/public/docs/guides/game-dev/materials.md) walks through one example.

The plugin comes with Pulsar and is on by default, so there is nothing to add to your project. To turn it off for a project, add this to the project's `Pulsar.toml`:

```toml
[plugins]
"pulsar.materials" = false
```

## What you need

- The Pulsar editor.

## For developers

Materials: the material row and texture table every kind draws with, the PBR evaluation and the Radiant material templates.

`pulsar.materials` ("Materials") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/materials`.

### What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods; the editor calls the same methods scripts do),
the contracts other kinds read (its `api` crate: graph keys, row ABIs, WGSL
snippets), the Helio feature that renders it (passes, scene derivations,
settings), its file formats and its editor UI. Helio knows no object kind,
and other kinds meet this one only through frame contracts, extension points,
draw phases and api crates.

| Crate | Path | What |
|---|---|---|
| `materials_plugin` | `.` | Materials (`pulsar.materials`): the plugin's root crate, the one place it registers everything it contributes (runtime registrations always, the editor's with `editor`) |
| `helio-mats` | `api/` | The materials' public contract (pulsar.materials): the GPU material row and table, the material texture table and its binding modes, texture uploads, PBR evaluation and specular AA WGSL, and the Radiant material templates. The one crate another kind reads a material concept from. |
| `materials_component` | `component/` | Materials (pulsar.materials): the material assets (loader and reloads), the material graph compiler and the plugin's Helio feature set (the material texture table and its sampler); the root crate registers them |
| `materials_editor` | `editor/` | Materials (pulsar.materials): the editor crate -- the material graph editor as a linked editor provider; the root crate registers it |
| `helio-pass-materials` | `feature/` | The materials' Helio feature (pulsar.materials): the material texture table, built every frame from the scene's texture store and published for every kind's drawers; specular anti-aliasing over the G-buffer (Sub-Pixel Edge Anti-Aliasing, off by default) |
| `materials_graph_editor` | `graph_editor/` | Materials (pulsar.materials): the material graph editor -- the node canvas, PSGC compilation, live previews and the .material asset's save/load (formerly Plugin_Shaders' shader_editor) |

The root crate (`materials_plugin`, this directory) is the one place the
plugin registers its contributions through its `build`: the Helio feature, the asset loader and
reloads, the material instances' SceneDB attachments and, with its `editor`
feature, the material graph editor's provider. The other crates register
nothing (`helio-mats`, an api crate, holds no registration). A game links the
root without `editor`; the editor links it with.

- **Root crate**: `materials_plugin` (runtime registrations always, the
  editor's with the `editor` feature).
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: none.
- **Its standalone hosts also compose**: none (demos and GPU tests
  draw a whole scene; the plugin itself does not depend on these).

### Materials outside a fragment stage

A material is one evaluator (`material_surface`, the templates, the graphs)
for every drawer and every ray hit. A compute stage, which has no implicit
derivatives (virtual geometry's visibility-buffer shade, the meshes' hit
surfaces), opts into `//!use material_gradients`, sets the footprint's
gradients for each point and lowers its composed program with
`helio_mats::shader::explicit_gradients`. `MATERIAL_SURFACE_DIFFUSE` (a
pipeline constant, false for drawers) makes `default_pbr_surface` read only
what a diffuse consumer needs (a ray stream's `SurfaceDetail::Diffuse`).
A thin two-sided surface lets `material_transmitted` through (its
transmission share of its colour), the one description the raster's leaves
and a hit's share. A reader that must not resolve an instance (a ray-traced
scene's projection) reads its mirrored row and key with
`instance::resolved_row` / `resolved_key`.

#### Evaluating materials at points

`helio_mats::compute` is the one way anything outside the raster drawers
evaluates a material class or graph. A user writes a kernel
(`MaterialKernel`): WGSL that takes its point from `material_dispatch_point`,
calls the evaluator and stores what it wants, and WGSL that says which
program each point names. The module owns the rest: the program list
(`MaterialPrograms`), compiles off the frame, the sort by program
(`material_bins.wgsl`), the material bindings and the indirect dispatches
(`MaterialDispatch`). A program that is not ready, or one of more than
`MAX_MATERIAL_BINS` with points in one frame, is evaluated by the table-driven
one unless the user waits for it (`MaterialKernels::outstanding`). Its users are
the meshes' ray hits, their virtual geometry and their impostor bake.

### Texture slots and their UV transforms

A material row (`MaterialRow`, `"materials"`) names its textures by table
slot (`tex_*`). A material that needs more (a UV transform per slot, the
specular textures, normal scale, occlusion strength, an alpha cutoff) also
has a `MaterialTextureData` row at the same row index of
`MATERIAL_TEXTURE_DATA` (`"material_texture_data"`, the SceneDB component
`host_rows::MaterialTexturesComponent`) and sets `FLAG_TEXTURE_DATA` on its
row; without the flag the shaders derive the slots from `tex_*` with
identity UVs (`MaterialTextureData::derived`), so a row reused by another
material never reads a stale data row. A host writes both with
`host_rows::material_rows` (an imported material: `ConvertedMaterial::rows`
in the meshes' asset-compat). The feature binds the SceneDB column as the
table's `material_textures`, rebinding only when SceneDB reallocates it.

The transform is glTF's `KHR_texture_transform` (`TextureTransform`): the
texture is sampled at `offset + R(rotation) * (scale * uv)`,
`R(θ)(u, v) = (cos θ u + sin θ v, -sin θ u + cos θ v)`, the UV origin at the
image's top-left. `TextureTransform::apply` is the CPU form (the snapshot
renderer samples through it); `material_uv_transform` and
`material_uv_transform_linear` (`//!use material_row`) the shaders' form,
which `select_uv` and `material_slot_gradient` use in every drawer, the
visibility-buffer shade and a ray hit's surface. The virtual-geometry alpha
test (`vg_alpha.wgsl`, spliced into modules that do not resolve
`material_row`) keeps its own `vga_uv`; `tests/texture_transform.rs` holds
both WGSL forms to `TextureTransform::apply` on the GPU.

#### Cut-outs off the GPU

`cut_out_opacity` says which parts of a triangle are solid, a hole or neither
for the alpha test, from the base colour's alpha (`CutOutAlpha`) and the
material's row (`CutOutTest`, the CPU form of `vg_alpha.wgsl`'s). The meshes
build the opacity micromaps of their ray-tracing structures from it.

#### In material graphs

A material graph applies the same transform with the `texture_transform`
node (`materials_component::graph_nodes`, which the materials add to PSGC's
node catalogue): inputs `uv`, `offset`, `scale` (default 1) and `rotation`
(radians), WGSL `material_uv_transform` itself, so a graph and a row read a
transformed texture alike. The editor's import companion writes one for each
distinct `KHR_texture_transform` of an imported model's images, between
`frag_uv` and the samples, so the transform is saved in the `.material` and
editable there (a normal map's tangent frame keeps the mesh UV, as the rows'
vertex tangents do). A graph reads UV set 0 only (`MaterialInput::tex_coords`):
a slot on another set is read from set 0, with a warning at import.

- **Gradients.** The graph compiler chains a transformed sample's gradients
  through the transforms' linear parts
  (`helio_mats::shader::uv_transform_gradients`): a `textureSampleGrad` at
  `material_uv_transform_linear` of UV0's gradients. In a fragment stage that
  equals the implicit derivatives; in a stage without them
  (`explicit_gradients`: the visibility-buffer shade, a ray's hit) a texture
  tiled 15 times reads its own mip instead of one 15 times too sharp.
- **Masks.** A graph whose `opacity_mask` is a texture's alpha read through
  one texture transform of constant inputs is still a texture-alpha mask
  (`graph::GraphMask::TextureAlpha { texture, transform }`): its resolved
  material carries a `MaterialTextureData` row whose base colour slot has the
  transform (`ResolvedMaterial::texture_data`, written beside the row by the
  material instances), so the depth, shadow and virtual-geometry passes cut
  out where the graph does. A wired transform input is per pixel and makes
  the mask `Other` (not cut out).

`tests/material_graph_rendering.rs` renders the node through the real
template and both bindings against `TextureTransform::apply`, and checks the
chained gradients of the lowering.

#### Light through a leaf

The output's `transmission` lets a share of the light behind a thin surface
through, by default in its base colour. Two things refine it:

- **`light_through`** (`base_color`, `light_through`) hands the base colour on
  and gives the light a colour of its own, per point: a texture, a constant or
  any maths. Wire it between the base colour and the output. It is an
  absolute linear colour, times `transmission` (1 where none is set); berries on
  a leaf's sheet can be dark in it and stay opaque. The colour reaches the
  G-buffer, virtual geometry, a ray's hit and an impostor's bake alike, because
  each evaluates the graph (`helio_mats::light_through`).
- **`transmission_directional`** (0 to 1, default 0) is the share of that light
  that follows its direction: a lobe about the way the light was going,
  wrapped past the leaf's edge, in place of an even glow
  (`frame_bsdf`'s `bsdf_through_light`). It is the row's `class_params.y`
  (`MaterialRow::with_directional_transmission`).

What a surface reflects and lets through is at most what reaches it: base
colour and light through are bounded to 1 by colour, and with a directional
share under every sky (`helio-frame-api/tests/through_furnace.rs`). A reader that
cannot run the graph takes the base colour times `transmission`.

#### Fading where a surface meets the scene

`depth_behind` (no inputs) is the distance from the surface to the opaque
scene behind it, in metres along the view's axis
(`helio_mats::depth_behind`). A blended card divides it by the distance it
fades over, clamps to 0..1 and multiplies its opacity with it.

- **Where it is known.** The transparent drawer, which has the scene's depth
  (its program carries `RADIANT_SCENE_DEPTH`). Transparent surfaces behind the
  card are not in that depth.
- **Where it is not.** Behind the sky, in shadows, in a ray's hit (reflections,
  GI), in an impostor's bake, in the preview and on an opaque material the
  distance is a million metres: the surface keeps its opacity.
- **Cost.** One depth read where a graph uses it. The template appends the
  function only to a graph that calls it, so no other material's program
  changes.

#### Parallax occlusion

`parallax_occlusion_uv` (inputs `texture`, a height map, white high; `uv`;
`depth`, the relief's depth in UV units, default 0.02) and
`parallax_occlusion_blend_uv` (two height maps, `texture` and `texture_b`,
mixed by `blend`, for a graph that blends two layers) give the UV at which
the view ray meets the relief; a graph wires it into the `uv` of the samples
it moves (`materials_component::graph_nodes`). The helper is
`api/shaders/material_parallax.wgsl` (`helio_mats::parallax`); the template
appends it only to a graph that calls it, so no other material's program
changes.

- **March.** A linear search from the top of the relief along the view in
  tangent space, then one secant step between the last two samples. The
  steps follow the shift on screen (half a step a pixel, at least 4, at most
  the setting); under one pixel of shift there is no march at all and the
  shift fades in over the next three, so distant ground pays nothing. The
  view's cosine is clamped at 0.2, which bounds the shift at grazing angles.
- **Reads.** Gradients are taken once, before the loop, from the
  undisplaced UV (`dpdx`, which the explicit-gradient stages lower to the
  chained `material_duv_*`), and every height read is a `textureSampleGrad`
  of the table (`scene_texture_read_grad`), so the loop is uniform-safe and
  compiles in every stage. The height maps are classed as data
  (`TextureUse::Data`) and never fill a row's role. A diffuse-only consumer
  (`MATERIAL_SURFACE_DIFFUSE`: GI bounces) skips the march.
- **Setting.** `texture_sampling.parallax_steps` (Project Settings >
  Parallax): `0` (off: the node returns its UV), `16`, `32`, `64` (default),
  `128`, the cap on steps; written into the helper as a constant, so a
  change rebuilds the programs as the other keys of `texture_sampling` do.

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p materials_plugin -p helio-mats -p materials_component -p materials_editor -p helio-pass-materials -p materials_graph_editor --features materials_plugin/editor --tests
cargo test -p materials_plugin -p helio-mats -p materials_component -p helio-pass-materials
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/materials` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`.agents/CRATES.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `.agents/PLUGIN_SYSTEM.md` and `.agents/CRATES.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/materials`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
