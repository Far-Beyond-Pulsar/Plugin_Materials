//! The material texture table ([`MaterialTextureTable`]) and the stand-in a
//! drawer binds when no materials plugin publishes one ([`MaterialStandIn`]).
//!
//! A table holds one view per slot (a white texture where a slot is empty),
//! the one material sampler every slot is read through and the materials'
//! texture data rows ([`crate::MATERIAL_TEXTURE_DATA`], the scene's; one
//! zero row without them); its
//! [`MaterialTextureBindings`] are what every drawer binds
//! (`MaterialBindingConfig::append_bind_group_entries`). The materials'
//! feature (`helio-pass-materials`) keeps one in step with the scene's
//! texture store and publishes it as [`crate::MATERIAL_TEXTURES`].

use std::sync::{Arc, Mutex};

use crate::{
    MaterialBindingConfig, MaterialRow, MaterialSampler, MaterialTextureBindings,
    TEXTURE_DEMAND_UNSEEN,
};

/// How the host reaches a table's texture-demand buffer
/// ([`MaterialTextureBindings::demand`]) without naming the table: the host
/// part of the plugin makes a port and puts it in the renderer's config, the
/// table (made when the graph is built) publishes its buffer into it, and the
/// host's per-frame derivation reads the buffer from it (to copy it back and
/// reset it). A renderer without a port has a table that keeps its buffer to
/// itself: the kinds' feedback passes write to it and nobody reads.
///
/// The feedback passes run on some frames only (`FeedbackConfig::period`);
/// the port says which frames wrote the buffer, so the host copies and resets
/// it once per measurement and never reads a frame's emptiness as demand.
///
/// It also carries the live feedback settings
/// ([`Self::set_config`], [`crate::feedback::FeedbackConfig`]): the host
/// writes them when the project's settings change, the table reads them once a
/// render.
#[derive(Clone, Default)]
pub struct TextureDemandPort {
    buffer: Arc<Mutex<Option<wgpu::Buffer>>>,
    tile_words: Arc<std::sync::atomic::AtomicU32>,
    measurements: Arc<std::sync::atomic::AtomicU64>,
    config: Arc<std::sync::RwLock<crate::feedback::FeedbackConfig>>,
}

impl TextureDemandPort {
    /// The feedback settings the table runs with from its next render.
    pub fn set_config(&self, config: crate::feedback::FeedbackConfig) {
        if let Ok(mut held) = self.config.write() {
            *held = config.clamped();
        }
    }

    /// The feedback settings in force.
    pub fn config(&self) -> crate::feedback::FeedbackConfig {
        self.config.read().map(|held| *held).unwrap_or_default()
    }

    /// The current table's demand buffer, once a table has been built.
    pub fn buffer(&self) -> Option<wgpu::Buffer> {
        self.buffer.lock().ok()?.clone()
    }

    /// Words of tile request bitmap at the end of [`Self::buffer`] (0: it has none, the tiled read is not
    /// compiled in): the host reads the bitmap's prefix a texture pool uses and resets it.
    pub fn tile_words(&self) -> u32 {
        self.tile_words.load(std::sync::atomic::Ordering::Acquire)
    }

    /// How many feedback passes have drawn so far (`feedback::FeedbackFrame::note_drawn`,
    /// called by a pass that encoded draws). The host copies and resets the buffer
    /// when this moved since the copy it made last: a frame in which no pass drew
    /// (not a frame the passes run in, no feedback pass in the preset, every one
    /// returning early or still compiling its pipeline) wrote nothing, and an empty
    /// copy would read as "nothing is needed".
    pub fn measurements(&self) -> u64 {
        self.measurements.load(std::sync::atomic::Ordering::Acquire)
    }

    fn publish(&self, buffer: &wgpu::Buffer, tile_words: u32) {
        self.tile_words
            .store(tile_words, std::sync::atomic::Ordering::Release);
        if let Ok(mut slot) = self.buffer.lock() {
            *slot = Some(buffer.clone());
        }
    }

    /// The counter a table's passes count their draws in.
    pub(crate) fn counter(&self) -> Arc<std::sync::atomic::AtomicU64> {
        self.measurements.clone()
    }
}

/// Words of one `MaterialTextureData` row (seven 48-byte slots and a 16-byte
/// parameter vector, `material_surface.wgsl`).
pub const MATERIAL_TEXTURE_DATA_WORDS: usize =
    std::mem::size_of::<crate::MaterialTextureData>() / 4;

/// Words of tile request bitmap at the end of `device`'s demand buffers: [`TILE_REQUEST_WORDS`] where the programs
/// of this device have the tiled read compiled in (`MaterialBindingConfig::tiled_read_needed`, the one
/// predicate the lowering uses), none otherwise, so a project that tiles nothing pays nothing.
pub fn demand_tile_words(device: &wgpu::Device) -> u32 {
    if crate::MaterialBindingConfig::for_device(device).tiled_read_needed() {
        pulsar_scenedb::gpu::tile_pool::TILE_REQUEST_WORDS
    } else {
        0
    }
}

/// A texture-demand buffer for `ids` virtual ids, every word
/// [`TEXTURE_DEMAND_UNSEEN`], and the device's tile request bitmap after them ([`demand_tile_words`]; its bits
/// are cleared by what a pass wants, so the reset value is all ones, the id words' too).
pub fn create_demand_buffer(device: &wgpu::Device, ids: usize) -> wgpu::Buffer {
    create_demand_buffer_with_tiles(device, ids, demand_tile_words(device))
}

/// [`create_demand_buffer`] with `tile_words` words of tile request bitmap after the id words: for a host or
/// test that compiles the tiled read in by its own say (`lower_scene_texture_table_with`) instead of by the
/// project's settings.
pub fn create_demand_buffer_with_tiles(
    device: &wgpu::Device,
    ids: usize,
    tile_words: u32,
) -> wgpu::Buffer {
    let tile_words = tile_words as usize;
    let demand = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Material texture demand"),
        size: crate::texture_demand_bytes(ids + tile_words),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let words: Vec<u8> = (0..ids + tile_words)
            .flat_map(|_| TEXTURE_DEMAND_UNSEEN.to_le_bytes())
            .collect();
        demand
            .slice(..)
            .get_mapped_range_mut()
            .expect("a buffer mapped at creation")
            .copy_from_slice(&words);
    }
    demand.unmap();
    demand
}

/// Ids a table's entry and demand buffers hold when it is made: they double from here
/// as the scene's store allocates ids (8 KB of entries).
pub const MIN_ENTRY_IDS: usize = 1024;

/// An entry buffer for `ids` virtual ids, every entry empty (physical slot 0, the
/// fallback; generation 0): what a table starts with and a store's journal fills.
pub fn create_entry_buffer(device: &wgpu::Device, ids: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Material texture entries"),
        size: ids as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// An entry buffer in which id `i` is physical slot `i` at generation 0, for `ids`
/// ids: what a host that binds the materials' shaders with views it chose itself,
/// without a scene texture store (a test, a preview), binds. A handle `h` of
/// generation 0 then reads `texture_views[h]`.
pub fn create_identity_entries(device: &wgpu::Device, ids: usize) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Material texture entries (identity)"),
        size: ids as u64 * 8,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    {
        let words: Vec<u8> = (0..ids as u32)
            .flat_map(|id| [id.to_le_bytes(), 0u32.to_le_bytes()].concat())
            .collect();
        buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("a buffer mapped at creation")
            .copy_from_slice(&words);
    }
    buffer.unmap();
    buffer
}

/// One zero word: the graph texture lists' binding
/// ([`MaterialTextureBindings::graph_textures`]) of a table with no graph
/// material, and of a host that binds the materials' shaders without a scene.
pub fn create_empty_graph_textures(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Material graph textures (none)"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

/// What one [`MaterialTextureTable::sync`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableSyncReport {
    /// Writes to the entry buffer (one per run of consecutive changed ids, or one for
    /// all of them after a resync or a growth).
    pub writes: usize,
    /// Entries those writes carried.
    pub entries: usize,
    /// Physical slots whose view was looked at (a resync looks at all of them).
    pub physical: usize,
    /// The table was new, or fell behind the journal, and read everything.
    pub resynced: bool,
    /// The entry and demand buffers were made larger.
    pub grew: bool,
}

/// What a table's syncs did in total ([`MaterialTextureTable::sync_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableSyncStats {
    /// Syncs that found the store changed (the others are one comparison).
    pub syncs: u64,
    /// Syncs that read everything.
    pub resyncs: u64,
    /// Writes to the entry buffer.
    pub writes: u64,
    /// Entries those writes carried.
    pub entries: u64,
    /// Physical slots looked at.
    pub physical: u64,
}

/// A feedback-parameters buffer holding the first run's
/// ([`crate::feedback::TextureFeedbackParams`]) at the default layout and
/// settings: what a table owns, and what a host that binds the materials'
/// shaders without a table (a test) binds.
pub fn create_feedback_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    let layout = crate::feedback::FeedbackLayout::default();
    let config = crate::feedback::FeedbackConfig::default();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Material texture feedback parameters"),
        contents: bytemuck::bytes_of(&crate::feedback::TextureFeedbackParams::new(
            crate::feedback::origin(config.pattern, layout.divisor, 0),
            layout,
            config,
        )),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

/// A material texture table: one view per slot, its sampler and metadata.
pub struct MaterialTextureTable {
    _fallback_texture: wgpu::Texture,
    // Boxed (as the slots' views are, in `slots`' heap buffer): its
    // address never changes when the table moves.
    fallback_view: Box<wgpu::TextureView>,
    /// The one sampler every slot is read through (`scene_sampler`).
    sampler: wgpu::Sampler,
    /// One zero `MaterialTextureData` row: what the table binds where the
    /// scene keeps no texture data rows (no material reads it: only a row
    /// with `FLAG_TEXTURE_DATA` does, and such a row has its data).
    empty_texture_data: wgpu::Buffer,
    /// The scene's texture data rows and their buffer's epoch
    /// ([`Self::set_texture_data`]).
    texture_data: Option<(wgpu::Buffer, u64)>,
    /// One zero word: the graph lists' binding where the scene keeps none.
    empty_graph_textures: wgpu::Buffer,
    /// The scene's graph texture lists and their buffer's epoch
    /// ([`Self::set_graph_textures`]).
    graph_textures: Option<(wgpu::Buffer, u64)>,
    /// One `atomic<u32>` per virtual id: the mip each texture was read at this frame
    /// (`texture_demand`, [`MaterialTextureBindings::demand`]); as many ids as
    /// `entries` holds.
    demand: wgpu::Buffer,
    /// Two words per virtual id: the entry each handle is read through
    /// (`scene_texture_entries`), a copy of the scene store's own made from its
    /// change journal ([`Self::sync`]).
    entries: wgpu::Buffer,
    /// Ids `entries` and `demand` hold: a power of two, never shrinking.
    entry_ids: usize,
    /// The most ids the device's storage binding can hold (past them a handle reads
    /// the fallback).
    max_entry_ids: usize,
    /// Where the table is in the store's change journal, and the store version it
    /// last found nothing new at.
    cursor: pulsar_scenedb::gpu::TextureCursor,
    synced_version: Option<u64>,
    /// The journal's changes and the entry runs they become, reused.
    changes: Vec<pulsar_scenedb::gpu::TextureChange>,
    run: Vec<[u32; 2]>,
    pending: Vec<(u32, [u32; 2])>,
    /// What every sync did, in total ([`Self::sync_stats`]).
    stats: TableSyncStats,
    /// The log line for ids past the device's binding has been said.
    warned_ids: bool,
    /// The feedback pass's parameters for this frame (a read-only storage buffer,
    /// [`crate::feedback::TextureFeedbackParams`]) and the origin they hold.
    feedback: wgpu::Buffer,
    feedback_origin: [u32; 2],
    /// The part of their draws this run's passes measure.
    feedback_slice: crate::feedback::FeedbackSlice,
    /// Which renders run the feedback passes, and the texel they sample
    /// ([`Self::begin_feedback`]).
    clock: crate::feedback::FeedbackClock,
    /// What the graph was built with ([`Self::with_feedback_layout`]).
    layout: crate::feedback::FeedbackLayout,
    /// The settings the host last handed over ([`TextureDemandPort::config`]);
    /// the default without a port.
    port: Option<TextureDemandPort>,
    /// The parameters the buffer holds (written again only when they change).
    written: crate::feedback::TextureFeedbackParams,
    /// Feedback passes that drew, counted for the host (see [`TextureDemandPort`]).
    drawn: Arc<std::sync::atomic::AtomicU64>,
    /// Whether a feedback pass drawing at another resolution has been logged.
    mismatch_logged: Arc<std::sync::atomic::AtomicBool>,
    /// One entry per slot; never resized, so the views' addresses are
    /// stable until an entry is replaced (then `view_refs` is rebuilt).
    slots: Vec<Option<(wgpu::Texture, wgpu::TextureView)>>,
    /// The table's views (a slot's or the fallback), pointing into `self`.
    view_refs: Vec<&'static wgpu::TextureView>,
    /// The views [`Self::snapshot`] hands out, until an entry changes.
    shared_views: Option<Arc<[wgpu::TextureView]>>,
    /// Whether [`Self::bindings`] hands out only the live prefix of the views
    /// (the device binds arrays partially: `helio_core::texture_table_binds_partially`).
    partial: bool,
    /// Slots from the first that may hold a texture: one past the highest slot
    /// the scene's texture store has handed out or that was ever set. Never
    /// shrinks (a row still naming a released slot reads the fallback, as it
    /// always did); at least 1.
    live: usize,
    version: u64,
}

impl MaterialTextureTable {
    /// An empty table as large as `device` binds ([`MaterialBindingConfig`]),
    /// read with `sampler` (the default sampler without). Its demand buffer
    /// is published to `port`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sampler: Option<&MaterialSampler>,
        port: Option<&TextureDemandPort>,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let binding = MaterialBindingConfig::for_device(device);
        let fallback_texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("Default Material Texture"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255, 255, 255, 255],
        );
        let fallback_view =
            Box::new(fallback_texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let sampler = device.create_sampler(&sampler.map(|s| s.0.clone()).unwrap_or(
            wgpu::SamplerDescriptor {
                label: Some("Default Material Sampler"),
                ..Default::default()
            },
        ));
        let empty_texture_data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Material Texture Data (none)"),
            contents: bytemuck::bytes_of(
                &<crate::MaterialTextureData as bytemuck::Zeroable>::zeroed(),
            ),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let empty_graph_textures = create_empty_graph_textures(device);
        let entry_ids = MIN_ENTRY_IDS;
        let max_entry_ids = (device.limits().max_storage_buffer_binding_size as usize / 8)
            .min(pulsar_scenedb::gpu::MAX_TEXTURE_IDS as usize + 1)
            .max(entry_ids);
        let demand = create_demand_buffer(device, entry_ids);
        let entries = create_entry_buffer(device, entry_ids);
        let feedback = create_feedback_buffer(device);
        if let Some(port) = port {
            port.publish(&demand, demand_tile_words(device));
        }
        let mut table = Self {
            _fallback_texture: fallback_texture,
            fallback_view,
            sampler,
            empty_texture_data,
            texture_data: None,
            empty_graph_textures,
            graph_textures: None,
            demand,
            entries,
            entry_ids,
            max_entry_ids,
            cursor: pulsar_scenedb::gpu::TextureCursor::NEW,
            synced_version: None,
            changes: Vec::new(),
            run: Vec::new(),
            pending: Vec::new(),
            stats: TableSyncStats::default(),
            warned_ids: false,
            feedback,
            feedback_origin: crate::feedback::origin(
                crate::feedback::SamplePattern::default(),
                crate::feedback::DECIMATE,
                0,
            ),
            feedback_slice: Default::default(),
            clock: Default::default(),
            layout: Default::default(),
            port: port.cloned(),
            written: crate::feedback::TextureFeedbackParams::new(
                crate::feedback::origin(
                    crate::feedback::SamplePattern::default(),
                    crate::feedback::DECIMATE,
                    0,
                ),
                Default::default(),
                Default::default(),
            ),
            drawn: port.map(TextureDemandPort::counter).unwrap_or_default(),
            mismatch_logged: Default::default(),
            slots: vec![None; binding.max_textures],
            view_refs: Vec::with_capacity(binding.max_textures),
            shared_views: None,
            partial: helio_core::texture_table_binds_partially(device.features()),
            live: 1,
            version: 0,
        };
        table.refresh_refs();
        table
    }

    /// Slots the table holds.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Puts `texture` (`None`: the white fallback) in `slot`. Returns whether
    /// the slot changed (the bindings' version then moves); an error for a
    /// texture the table cannot bind (not a filterable, single-layer,
    /// single-sample 2D texture) or a slot past the table.
    pub fn set(
        &mut self,
        device_features: wgpu::Features,
        slot: usize,
        texture: Option<&wgpu::Texture>,
    ) -> Result<bool, String> {
        let changed = self.set_view(device_features, slot, texture)?;
        if changed {
            self.refresh_refs();
        }
        Ok(changed)
    }

    /// [`Self::set_view`] inside a batch: a refusal must not leave `view_refs`
    /// on slots that the batch has already emptied.
    fn set_view_in_batch(
        &mut self,
        device_features: wgpu::Features,
        slot: usize,
        texture: Option<&wgpu::Texture>,
    ) -> Result<bool, String> {
        self.set_view(device_features, slot, texture)
            .inspect_err(|_| self.refresh_refs())
    }

    /// [`Self::set`] without pointing the bindings at the new view yet: a sync that
    /// changes many slots refreshes once ([`Self::refresh_refs`]), not once each.
    fn set_view(
        &mut self,
        device_features: wgpu::Features,
        slot: usize,
        texture: Option<&wgpu::Texture>,
    ) -> Result<bool, String> {
        let Some(cached) = self.slots.get_mut(slot) else {
            return Err(format!(
                "material texture slot {slot} is past the table's {} slots",
                self.slots.len()
            ));
        };
        if cached.as_ref().map(|(texture, _)| texture) == texture {
            return Ok(false);
        }
        if let Some(texture) = texture {
            if (slot as u32) < helio_core::TEXTURE_TABLE_RESERVED_SLOTS {
                return Err(format!(
                    "material texture slot {slot} is reserved for the white fallback; the texture store must be created with `TextureStore::with_reserved_slots(.., helio_core::TEXTURE_TABLE_RESERVED_SLOTS)`"
                ));
            }
            if texture.dimension() != wgpu::TextureDimension::D2
                || texture.depth_or_array_layers() != 1
                || texture.sample_count() != 1
                || !texture
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING)
                || texture.format().sample_type(None, Some(device_features))
                    != Some(wgpu::TextureSampleType::Float { filterable: true })
            {
                return Err(format!(
                    "material texture slot {slot} requires a filterable, single-layer, single-sample 2D texture"
                ));
            }
            *cached = Some((texture.clone(), texture.create_view(&Default::default())));
            self.live = self.live.max(slot + 1);
        } else {
            *cached = None;
        }
        self.version = self.version.wrapping_add(1);
        Ok(true)
    }

    /// Binds `rows` (the scene's [`crate::MATERIAL_TEXTURE_DATA`] buffer and
    /// its epoch, which moves when the buffer is reallocated; `None`: the
    /// scene keeps none) as the materials' texture data. Returns whether the
    /// binding changed (the bindings' version then moves). New contents of
    /// the same buffer change nothing: drawers read it every frame.
    pub fn set_texture_data(&mut self, rows: Option<(&wgpu::Buffer, u64)>) -> bool {
        let same = match (&self.texture_data, rows) {
            (None, None) => true,
            (Some((buffer, epoch)), Some((new, new_epoch))) => buffer == new && *epoch == new_epoch,
            _ => false,
        };
        if same {
            return false;
        }
        self.texture_data = rows.map(|(buffer, epoch)| (buffer.clone(), epoch));
        self.version = self.version.wrapping_add(1);
        true
    }

    /// Binds `lists` (the scene's [`crate::MATERIAL_GRAPH_TEXTURES`] buffer and
    /// its epoch; `None`: the scene has no graph material yet), as
    /// [`Self::set_texture_data`] does the rows.
    pub fn set_graph_textures(&mut self, lists: Option<(&wgpu::Buffer, u64)>) -> bool {
        let same = match (&self.graph_textures, lists) {
            (None, None) => true,
            (Some((buffer, epoch)), Some((new, new_epoch))) => buffer == new && *epoch == new_epoch,
            _ => false,
        };
        if same {
            return false;
        }
        self.graph_textures = lists.map(|(buffer, epoch)| (buffer.clone(), epoch));
        self.version = self.version.wrapping_add(1);
        true
    }

    /// Tells the table the texture store has handed out slots below `count`,
    /// so none past it is in use: where a device binds arrays partially the
    /// table binds that many views, not its whole capacity. Only grows;
    /// returns whether it did (the bindings' version then moves).
    pub fn set_live_slots(&mut self, count: usize) -> bool {
        let count = count.clamp(1, self.slots.len());
        if count <= self.live {
            return false;
        }
        self.live = count;
        self.version = self.version.wrapping_add(1);
        true
    }

    /// Brings the table in step with `store`, the scene's texture store, from the
    /// store's change journal: the entry of every id that changed is copied to the
    /// entry buffer (one write per run of consecutive ids), and the views of the
    /// physical slots that changed are replaced. A frame in which the store did not
    /// change does nothing at all (one comparison of its version), and one in which
    /// it did costs what changed, never the number of ids or slots.
    ///
    /// The entry buffer and the demand buffer grow (doubling) with the store's ids; a
    /// store with more ids than the device's storage binding holds is served up to
    /// that many, and a handle past them reads the fallback. A reader that is new, or
    /// fell further behind the journal than it keeps, is told to resync: every entry
    /// and every physical slot is read once.
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        store: &pulsar_scenedb::gpu::TextureStore,
    ) -> Result<TableSyncReport, String> {
        use pulsar_scenedb::gpu::TextureChange;
        let mut report = TableSyncReport::default();
        if self.synced_version == Some(store.version()) {
            return Ok(report);
        }
        if store.physical_extent() as usize > self.slots.len() {
            return Err(format!(
                "the texture store's {} physical slots exceed the device material binding capacity of {}",
                store.physical_extent(),
                self.slots.len()
            ));
        }
        let features = device.features();
        let wanted = (store.id_count() as usize).min(self.max_entry_ids);
        let mut rewrite_entries = false;
        if wanted > self.entry_ids {
            self.grow_entries(device, wanted);
            report.grew = true;
            rewrite_entries = true;
        }
        if (store.id_count() as usize) > self.max_entry_ids && !self.warned_ids {
            self.warned_ids = true;
            log::error!(
                "the texture store has {} ids and this device's storage binding holds {}: handles past them read the fallback texture",
                store.id_count(),
                self.max_entry_ids
            );
        }
        let mut views_changed = false;
        let mut changes = std::mem::take(&mut self.changes);
        changes.clear();
        self.cursor = store.changes_since(self.cursor, &mut changes);
        let resync = changes
            .iter()
            .any(|change| matches!(change, TextureChange::Resync));
        if resync {
            report.resynced = true;
            rewrite_entries = true;
            self.stats.resyncs += 1;
            for slot in 0..store.physical_extent() as usize {
                views_changed |=
                    self.set_view_in_batch(features, slot, store.texture_at(slot as u32))?;
                report.physical += 1;
            }
        } else {
            // The entries of the ids that changed, in id order, as runs of consecutive ids.
            let mut ids = std::mem::take(&mut self.pending);
            ids.clear();
            for change in &changes {
                match change {
                    TextureChange::Entry { id, words } if (*id as usize) < self.entry_ids => {
                        ids.push((*id, *words));
                    }
                    TextureChange::Physical { slot, texture } => {
                        views_changed |=
                            self.set_view_in_batch(features, *slot as usize, texture.as_ref())?;
                        report.physical += 1;
                    }
                    _ => {}
                }
            }
            if !rewrite_entries && !ids.is_empty() {
                ids.sort_unstable_by_key(|(id, _)| *id);
                let mut start = 0;
                while start < ids.len() {
                    let first = ids[start].0;
                    let mut end = start + 1;
                    while end < ids.len() && ids[end].0 == ids[end - 1].0 + 1 {
                        end += 1;
                    }
                    self.run.clear();
                    self.run
                        .extend(ids[start..end].iter().map(|(_, words)| *words));
                    queue.write_buffer(
                        &self.entries,
                        u64::from(first) * 8,
                        bytemuck::cast_slice(&self.run),
                    );
                    report.writes += 1;
                    report.entries += end - start;
                    start = end;
                }
            }
            self.pending = ids;
        }
        self.changes = changes;
        if rewrite_entries {
            let count = (store.id_count() as usize).min(self.entry_ids);
            queue.write_buffer(
                &self.entries,
                0,
                bytemuck::cast_slice(&store.entries()[..count]),
            );
            report.writes += 1;
            report.entries += count;
        }
        if views_changed {
            self.refresh_refs();
        }
        self.set_live_slots(store.physical_extent() as usize);
        self.synced_version = Some(store.version());
        self.stats.writes += report.writes as u64;
        self.stats.entries += report.entries as u64;
        self.stats.physical += report.physical as u64;
        self.stats.syncs += 1;
        Ok(report)
    }

    /// New entry and demand buffers for `ids` ids (rounded up to a power of two, at
    /// most what the device binds). The entries are written again by the caller; the
    /// demand buffer starts unseen and is published to the host's port (a
    /// measurement in flight in the old one is lost, as a growth is rare).
    fn grow_entries(&mut self, device: &wgpu::Device, ids: usize) {
        let ids = ids
            .next_power_of_two()
            .min(self.max_entry_ids)
            .max(self.entry_ids);
        self.entries = create_entry_buffer(device, ids);
        self.demand = create_demand_buffer(device, ids);
        if let Some(port) = &self.port {
            port.publish(&self.demand, demand_tile_words(device));
        }
        self.entry_ids = ids;
        self.version = self.version.wrapping_add(1);
    }

    /// Ids the entry and demand buffers hold now.
    pub fn entry_ids(&self) -> usize {
        self.entry_ids
    }

    /// What every [`Self::sync`] did so far, in total: how many times the table
    /// wrote to the GPU, and how many entries and physical slots it changed.
    pub fn sync_stats(&self) -> TableSyncStats {
        self.stats
    }

    /// The table of a graph built with `layout` (the feedback passes' resolution,
    /// and whether they run at all: [`crate::feedback::FeedbackLayout`]).
    pub fn with_feedback_layout(mut self, layout: crate::feedback::FeedbackLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Counts one render and points the feedback pass at the texel of each block
    /// it samples in it ([`crate::feedback::FeedbackClock`]): writes the
    /// parameters its guard reads (32 bytes, in the renders it runs in, when
    /// they changed) and moves the origin the pass's viewport follows
    /// ([`MaterialTextureBindings::feedback_origin`]), which is
    /// [`crate::feedback::INACTIVE`] in the renders it does not run in. The
    /// counter is the table's own: a host's frame number is not read.
    pub fn begin_feedback(&mut self, queue: &wgpu::Queue) {
        let config = self
            .port
            .as_ref()
            .map(TextureDemandPort::config)
            .unwrap_or_default();
        let origin = self.clock.advance(self.layout, config);
        if crate::feedback::is_active(origin) {
            let params = crate::feedback::TextureFeedbackParams::new(origin, self.layout, config);
            if params != self.written {
                queue.write_buffer(&self.feedback, 0, bytemuck::bytes_of(&params));
                self.written = params;
            }
        }
        self.feedback_origin = origin;
        self.feedback_slice = self.clock.slice(self.layout, config, 1);
    }

    /// What the feedback passes of this frame count their draws in
    /// ([`crate::feedback::FeedbackFrame`]), published beside the table.
    pub fn feedback_frame(&self) -> crate::feedback::FeedbackFrame {
        crate::feedback::FeedbackFrame::new(&self.drawn, &self.mismatch_logged, self.layout)
    }

    /// This frame's table as the graph carries it ([`crate::MATERIAL_TABLE`]):
    /// handles to what [`Self::bindings`] borrows. A frame in which no view
    /// changed shares the last frame's views.
    pub fn snapshot(&mut self) -> MaterialTable {
        let bound = if self.partial {
            self.live
        } else {
            self.view_refs.len()
        };
        if self.shared_views.as_ref().is_none_or(|v| v.len() != bound) {
            self.shared_views = Some(
                self.view_refs[..bound]
                    .iter()
                    .map(|v| (*v).clone())
                    .collect(),
            );
        }
        let frame = self.feedback_frame();
        let texture_views = self.shared_views.clone().expect("set above");
        let bindings = self.bindings();
        MaterialTable {
            material_textures: bindings.material_textures.clone(),
            texture_views,
            sampler: bindings.sampler.clone(),
            entries: bindings.entries.clone(),
            graph_textures: bindings.graph_textures.clone(),
            demand: bindings.demand.clone(),
            feedback: bindings.feedback.clone(),
            feedback_origin: bindings.feedback_origin,
            feedback_slice: self.feedback_slice,
            version: bindings.version,
            frame,
        }
    }

    /// The table as drawers bind it: every slot, or where the device binds
    /// arrays partially the first [`Self::set_live_slots`] ones (a drawer's
    /// layout and shader keep the full capacity).
    pub fn bindings(&self) -> MaterialTextureBindings<'_> {
        let bound = if self.partial {
            self.live
        } else {
            self.view_refs.len()
        };
        MaterialTextureBindings {
            material_textures: self
                .texture_data
                .as_ref()
                .map_or(&self.empty_texture_data, |(buffer, _)| buffer),
            texture_views: &self.view_refs[..bound],
            sampler: &self.sampler,
            entries: &self.entries,
            graph_textures: self
                .graph_textures
                .as_ref()
                .map_or(&self.empty_graph_textures, |(buffer, _)| buffer),
            demand: &self.demand,
            feedback: &self.feedback,
            feedback_origin: self.feedback_origin,
            version: self.version,
        }
    }

    /// Points `view_refs` at this table's current views.
    fn refresh_refs(&mut self) {
        // SAFETY: the views are owned by `self` on the heap (the box,
        // `slots`' buffer), so they stay where they are when the
        // table moves, and live as long as it does; `slots` is never resized
        // and an entry replaced in `set` calls this again. The `'static`
        // references never leave `self` but as borrows of it (`bindings`).
        let fallback: &'static wgpu::TextureView =
            unsafe { &*(&*self.fallback_view as *const wgpu::TextureView) };
        self.view_refs.clear();
        self.shared_views = None;
        for entry in &self.slots {
            self.view_refs.push(match entry {
                // SAFETY: as for `fallback`.
                Some((_, view)) => unsafe { &*(view as *const wgpu::TextureView) },
                None => fallback,
            });
        }
    }
}

/// The material texture table of one frame, as the graph carries it
/// ([`crate::MATERIAL_TABLE`]). A pass binds [`Self::bindings`] of
/// [`Self::view_refs`].
#[derive(Clone)]
pub struct MaterialTable {
    pub material_textures: wgpu::Buffer,
    pub texture_views: Arc<[wgpu::TextureView]>,
    pub sampler: wgpu::Sampler,
    pub entries: wgpu::Buffer,
    pub graph_textures: wgpu::Buffer,
    pub demand: wgpu::Buffer,
    pub feedback: wgpu::Buffer,
    pub feedback_origin: [u32; 2],
    /// The part of its draws a feedback pass measures this frame.
    pub feedback_slice: crate::feedback::FeedbackSlice,
    pub version: u64,
    /// Where this frame's feedback passes count their draws
    /// ([`crate::feedback::note_drawn_at`]).
    pub frame: crate::feedback::FeedbackFrame,
}

impl MaterialTable {
    /// The views as a binding array takes them.
    pub fn view_refs(&self) -> Vec<&wgpu::TextureView> {
        self.texture_views.iter().collect()
    }

    /// The table as drawers bind it, over `views` ([`Self::view_refs`]).
    pub fn bindings<'a>(
        &'a self,
        views: &'a [&'a wgpu::TextureView],
    ) -> MaterialTextureBindings<'a> {
        MaterialTextureBindings {
            material_textures: &self.material_textures,
            texture_views: views,
            sampler: &self.sampler,
            entries: &self.entries,
            graph_textures: &self.graph_textures,
            demand: &self.demand,
            feedback: &self.feedback,
            feedback_origin: self.feedback_origin,
            version: self.version,
        }
    }
}

/// What a drawer binds where no materials plugin publishes the material
/// table: the grey stand-in material (`MaterialRow::STAND_IN`, which the
/// shaders' `material_at` also returns for a row the table lacks) and a
/// texture table of white fallbacks. A kind's drawer keeps one and binds
/// it when `MATERIAL_TEXTURES` is not in the frame or no `materials` rows
/// are; without the materials plugin every surface draws default grey PBR.
pub struct MaterialStandIn {
    table: MaterialTextureTable,
    rows: wgpu::Buffer,
}

impl MaterialStandIn {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        use wgpu::util::DeviceExt;
        let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Stand-in material row"),
            contents: bytemuck::bytes_of(&MaterialRow::STAND_IN),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self {
            table: MaterialTextureTable::new(device, queue, None, None),
            rows,
        }
    }

    /// The stand-in texture table (white fallbacks). Its version is
    /// `u64::MAX`, which a published table never reaches, so a drawer
    /// caching bind groups by version rebuilds when it switches.
    pub fn textures(&self) -> MaterialTextureBindings<'_> {
        MaterialTextureBindings {
            version: u64::MAX,
            ..self.table.bindings()
        }
    }

    /// One stand-in material row (the `materials` table's stand-in).
    pub fn rows(&self) -> &wgpu::Buffer {
        &self.rows
    }
}
