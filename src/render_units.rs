//! Custom instanced rendering for units: one draw call for all 100k cubes.
//! Adapted from bevy 0.19's `shader_advanced/custom_shader_instancing` example.
//! Per-instance data is copied from the `Units` SoA buffers each frame and
//! uploaded as an instance-rate vertex buffer.

use bevy::core_pipeline::core_3d::TransparentSortingInfo3d;
use bevy::pbr::{
    self, MeshInputUniform, MeshPipelineSystems, MeshUniform, SetMeshViewBindingArrayBindGroup,
    ViewKeyCache,
};
use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::core_3d::Transparent3d,
    ecs::system::{SystemParamItem, lifetimeless::*},
    mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout},
    pbr::{
        MeshPipeline, MeshPipelineKey, RenderMeshInstances, SetMeshBindGroup, SetMeshViewBindGroup,
    },
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
        batching::{NoAutomaticBatching, gpu_preprocessing::BatchedInstanceBuffers},
        mesh::{RenderMesh, RenderMeshBufferInfo, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_phase::{
            AddRenderCommand, DrawFunctions, PhaseItem, PhaseItemExtraIndex, RenderCommand,
            RenderCommandResult, SetItemPipeline, TrackedRenderPass, ViewSortedRenderPhases,
        },
        render_resource::*,
        renderer::{RenderDevice, RenderQueue},
        sync_component::{SyncComponent, SyncComponentPlugin},
        sync_world::{MainEntity, RenderEntity},
        texture::GpuImage,
        view::ExtractedView,
    },
};
use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::camera::primitives::{Frustum, Sphere};
use bevy::math::primitives::ViewFrustum;
use bytemuck::{Pod, Zeroable};

use crate::render_units_gpu::{
    DrawShape, GpuSyncConfig, GpuUnitBuffers, GpuUnitInput, PullMeshGpu, PulledBucketGpu,
    cpu_sweep, pull_mesh_for,
};
use crate::render_units_phase::{Units3d, units_first};
use crate::units::Units;

/// Bounding-sphere radius for per-instance frustum culling: cube diagonal
/// plus a generous margin so nothing pops inside the screen edge.
pub(crate) const CULL_RADIUS: f32 = 2.5;

/// Instances drawn this frame after culling (overlay diagnostics).
#[derive(Resource, Default)]
pub struct RenderCounts {
    pub drawn: usize,
    pub total: usize,
    /// Drawn counts per unit kind (summed over detail levels).
    pub bucket_drawn: Vec<usize>,
    /// Drawn counts per detail level (summed over kinds).
    pub lod_drawn: [usize; NUM_LODS],
    /// Fallen soldiers drawn this frame. The counts above are the living.
    pub corpses_drawn: usize,
    /// Per detail level, the soldiers and bodies in the frustum the
    /// occlusion test hid (render_units_occlusion.rs). In count mode they
    /// are drawn all the same.
    pub hidden: [usize; NUM_LODS],
    /// Per held level, the living drawn a level coarser because the men in
    /// front hid their body (`FL_LOD_HIDDEN`, render_units_occlusion.rs).
    pub coarser: [usize; NUM_LODS],
    /// The soldiers the same rule sent coarser or back, summed over the
    /// frames read back since the overlay's last log line, and those frames.
    pub flips: usize,
    pub flip_frames: usize,
    /// Cost of sync_instance_data this frame (cull + bucket build).
    pub sync_ms: f32,
    /// FL_GPU_CHECK: what the CPU sweep would have drawn on recent frames,
    /// as (frame, living per bucket, fallen per bucket), for the GPU
    /// readback to compare against.
    pub check: std::collections::VecDeque<(u32, [u32; NUM_BUCKETS], [u32; NUM_BUCKETS])>,
}

impl RenderCounts {
    /// The display counts from per-bucket living and fallen counts.
    /// Buckets are kind-major: per-kind counts sum each run of levels,
    /// per-level counts sum across kinds.
    pub(crate) fn set_from_buckets(
        &mut self,
        living: &[u32; NUM_BUCKETS],
        fallen: &[u32; NUM_BUCKETS],
    ) {
        self.drawn = living.iter().map(|&n| n as usize).sum();
        self.bucket_drawn.clear();
        self.bucket_drawn.extend(
            living
                .chunks(NUM_LODS)
                .map(|levels| levels.iter().map(|&n| n as usize).sum::<usize>()),
        );
        self.lod_drawn = std::array::from_fn(|lod| {
            living.iter().skip(lod).step_by(NUM_LODS).map(|&n| n as usize).sum()
        });
        self.corpses_drawn = fallen.iter().map(|&n| n as usize).sum();
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct InstanceData {
    pub position: Vec3,
    /// An arrow's uniform scale. For a soldier, how far his bow is up
    /// from the carry toward the drawn ready pose, 0 to 1: `Smooth::bow`,
    /// 0 for every kind without a bow rig.
    pub w: f32,
    /// rgb = team color; a = stable per-unit anim seed (NOT opacity).
    pub color: [f32; 4],
    /// x = yaw, y = ground speed m/s, z = attack or cheer
    /// (CELEBRATE_BASE), w = fx: [0,1] hit flash, (1,2] death.
    pub anim: [f32; 4],
    /// x = stance band (`stance_tier`, smoothed), y = wall 0..1
    /// (shieldwall shield-front / spearwall leveled spears), z = gait
    /// phase in cycles (gait.rs), w = stagger progress.
    pub anim2: [f32; 4],
}

#[derive(Component, Deref, DerefMut, Default)]
pub struct InstanceMaterialData(pub Vec<InstanceData>);

/// One instanced draw per bucket. Buckets are keyed by unit kind AND
/// detail level (`bucket_of`): one mesh per pair, team identity stays
/// per-instance color.
#[derive(Component)]
pub struct InstanceBucket(pub usize);

/// Render world: the bucket a unit draw entity holds. Arrows have none.
#[derive(Component, Clone, Copy)]
pub(crate) struct ExtractedBucket(pub usize);

/// Detail levels per unit kind: L0 is the full mesh, the last level a
/// couple of blocks for soldiers a few pixels tall.
pub const NUM_LODS: usize = 4;

/// Starting level thresholds for L0, L1 and L2: the minimum on-screen
/// pixels one metre of a soldier's height covers. Anything smaller draws
/// the last level. Per metre, so the switch distances do not move with
/// the soldier's height: a taller man kept at a fixed pixel height would
/// hold each finer mesh further out and cost the frame rate.
const LOD_PX_PER_M: [f32; NUM_LODS - 1] = [28.0, 12.0, 3.0];
/// Per-soldier threshold spread (+-10% of distance, from the stable anim
/// seed): a regiment changes level as a scattered band, never as a line
/// sweeping across the ranks.
const LOD_JITTER: f32 = 0.2;
/// Hysteresis around each threshold: a soldier jostling right at a
/// boundary keeps his level instead of flickering between two meshes.
const LOD_HYSTERESIS: f32 = 0.04;
/// FL_LOD_DEBUG tints for L1..L3 (L0 stays untinted).
const LOD_DEBUG_TINT: [[f32; 3]; NUM_LODS] =
    [[1.0, 1.0, 1.0], [0.2, 1.0, 0.3], [1.0, 0.9, 0.1], [1.0, 0.15, 0.1]];

/// Level-of-detail settings. A level is picked from the soldier's
/// projected HEIGHT IN PIXELS, not raw distance, so the cost follows the
/// pixels a player actually has: resolution and field of view need no
/// retuning.
#[derive(Resource)]
pub struct LodConfig {
    /// Per kind: minimum on-screen height (px) for L0, L1, L2. A zero
    /// disables that switch. Per kind so an authored mesh set can carry
    /// its own numbers next to a code-built one.
    pub px: [[f32; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
    /// FL_LOD_DEBUG=1: tint soldiers by level.
    pub debug: bool,
    /// `FL_SPRITE_FROM`: with `FL_SPRITE` on and no `FL_LOD_PX`, the camera
    /// distance in metres from which a soldier draws the last level, the
    /// card (unit_glb.rs `sprites`). Default 400.
    ///
    /// The level pick works in pixels (a soldier's projected height against
    /// `px`), so `LodBands::new` turns these metres into the last switch's
    /// pixel height every frame from the camera's own projection: the height
    /// of a soldier of the kind at this distance in the current window (rows
    /// over twice the tangent of half the vertical field of view). The card
    /// so begins at the same metres at any window size or field of view; at
    /// 1360 rows and the 45 degree view, 400 m is a 1.7 m man about 7.0 px
    /// tall, at 2160 rows about 11.1 px. The nearer switches keep their pixel
    /// heights, so they move with the window as they do without it. The
    /// shadow casters' level per cascade (`shadow_level`) keeps the plain
    /// thresholds.
    pub sprite_from: Option<f32>,
}

impl Default for LodConfig {
    /// FL_LOD=0 draws everything at L0 (the pre-LOD renderer, for A/B
    /// checks). FL_LOD_PX=a,b,c overrides the thresholds, as soldier
    /// heights in pixels, for feel passes, and `FL_LOD_PX=0` keeps the
    /// defaults; `FL_PERF=2` sets it (util.rs `perf_str`).
    fn default() -> Self {
        let mut px: [[f32; NUM_LODS - 1]; crate::unit_types::NUM_KINDS] =
            std::array::from_fn(|kind| {
                let height = 2.0 * crate::unit_types::half_height(kind);
                LOD_PX_PER_M.map(|per_m| per_m * height)
            });
        if let Some(v) = crate::util::perf_str("FL_LOD_PX").filter(|v| v.trim() != "0") {
            let parsed: Vec<f32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
            match <[f32; NUM_LODS - 1]>::try_from(parsed) {
                Ok(p) => px = [p; crate::unit_types::NUM_KINDS],
                Err(_) => warn!("FL_LOD_PX wants {} comma-separated numbers", NUM_LODS - 1),
            }
        }
        let lod_px = crate::util::perf_str("FL_LOD_PX").is_some_and(|v| v.trim() != "0");
        let sprite_from = (crate::unit_glb::sprites() && !lod_px).then(|| {
            let m = crate::util::env_or("FL_SPRITE_FROM", 400.0_f32);
            if m > 0.0 {
                m
            } else {
                warn!("FL_SPRITE_FROM wants a distance in metres above 0, not {m}; the card begins at 400 m");
                400.0
            }
        });
        if let Some(m) = sprite_from {
            info!("FL_SPRITE: the card begins {m} m from the camera (FL_SPRITE_FROM)");
        }
        if std::env::var("FL_LOD").is_ok_and(|v| v == "0") {
            px = [[0.0; NUM_LODS - 1]; crate::unit_types::NUM_KINDS];
        }
        Self { px, debug: std::env::var("FL_LOD_DEBUG").is_ok(), sprite_from }
    }
}

/// This frame's level switch distances, squared, per kind. Two extra
/// sets widened and narrowed by the hysteresis bound the level a moving
/// soldier may hold.
pub(crate) struct LodBands {
    pub(crate) plain: [[f32; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
    pub(crate) fine: [[f32; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
    pub(crate) coarse: [[f32; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
}

/// Per-soldier multiplier on the level switch distance, from the stable
/// anim seed in `color.a`.
#[inline]
fn lod_jitter(seed: f32) -> f32 {
    1.0 - 0.5 * LOD_JITTER + LOD_JITTER * seed
}

/// FL_LOD_DEBUG: tint rgb by level. Alpha is the anim seed, not opacity.
#[inline]
fn lod_debug_tint(color: &mut [f32; 4], lod: usize) {
    if lod > 0 {
        for (c, tint) in color.iter_mut().zip(LOD_DEBUG_TINT[lod]) {
            *c = *c * 0.4 + tint * 0.6;
        }
    }
}

impl LodBands {
    /// `px_per_unit` = pixels covered by 1 m at 1 m distance (0 when the
    /// projection has no perspective: everything stays L0).
    pub(crate) fn new(cfg: &LodConfig, px_per_unit: f32) -> Self {
        let mut bands = Self {
            plain: [[f32::INFINITY; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
            fine: [[f32::INFINITY; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
            coarse: [[f32::INFINITY; NUM_LODS - 1]; crate::unit_types::NUM_KINDS],
        };
        for (kind, px) in cfg.px.iter().enumerate() {
            let height = 2.0 * crate::unit_types::half_height(kind);
            for (j, px) in px.iter().enumerate() {
                // FL_SPRITE_FROM: the last switch's pixel height is that of
                // this kind at the card's distance in this projection.
                let from = cfg.sprite_from.filter(|_| j == NUM_LODS - 2 && *px > 0.0);
                let px = from.map_or(*px, |m| height * px_per_unit / m);
                if px_per_unit > 0.0 && px > 0.0 {
                    // A soldier is `px` tall at this distance.
                    let d = height * px_per_unit / px;
                    bands.plain[kind][j] = d * d;
                    bands.fine[kind][j] = (d * (1.0 + LOD_HYSTERESIS)).powi(2);
                    bands.coarse[kind][j] = (d * (1.0 - LOD_HYSTERESIS)).powi(2);
                }
            }
        }
        bands
    }

    /// The nearest distance at which any kind can show level `lod`: its
    /// switch distance for the kind that switches soonest, less the
    /// jitter that pulls a soldier's switch in. Infinite when no kind
    /// ever reaches the level.
    pub(crate) fn level_start(&self, lod: usize) -> f32 {
        if lod == 0 {
            return 0.0;
        }
        self.plain
            .iter()
            .map(|t| t[lod - 1].sqrt() / (1.0 + 0.5 * LOD_JITTER))
            .fold(f32::INFINITY, f32::min)
    }

    /// Level for a squared distance: the farthest threshold passed wins.
    #[inline]
    fn level(thresholds: &[f32; NUM_LODS - 1], d2: f32) -> u8 {
        let mut lod = 0;
        for (j, t2) in thresholds.iter().enumerate() {
            if d2 > *t2 {
                lod = j as u8 + 1;
            }
        }
        lod
    }
}

/// Width of Bevy's default shadow filter in shadow texels: its Gaussian
/// PCF (`sample_shadow_map_castano_thirteen`) takes taps from two texels
/// either side of the pixel's own, so an outline detail narrower than
/// five texels is smeared before it reaches the screen.
const SHADOW_FILTER_TEXELS: f32 = 5.0;

/// The level a soldier of `kind` casts his shadow with into a sun cascade
/// of `texel` metres per shadow texel: the level the camera picks for a
/// soldier as many pixels tall as his shadow can show detail, his height
/// in shadow texels over the filter's width. As in `LodBands::level`, the
/// farthest threshold passed wins. In the 40 m view that is L2 into the
/// first cascade and L3 into the second; crops of the foreground knights
/// at L1 and L2 look the same, and the shadow pass costs a third
/// (devlog 0147). `FL_SHADOW_FILTER_TEXELS=2` casts a level finer, for
/// A/B passes.
pub(crate) fn shadow_level(cfg: &LodConfig, kind: usize, texel: f32) -> usize {
    static FILTER: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let filter = *FILTER.get_or_init(|| {
        crate::util::env_or("FL_SHADOW_FILTER_TEXELS", SHADOW_FILTER_TEXELS).max(0.25)
    });
    let px = 2.0 * crate::unit_types::half_height(kind) / (texel * filter).max(1e-6);
    cfg.px[kind]
        .iter()
        .enumerate()
        .filter(|(_, t)| **t > 0.0 && px < **t)
        .map(|(j, _)| j + 1)
        .max()
        .unwrap_or(0)
}

/// `FL_FALLEN_FAR=1`: a body whose level by the plain thresholds is 2 (137 m
/// and farther at 1360 rows, 5 to 21 px) draws at level 3. A look change,
/// off by default: late in a battle the fallen are the largest share of
/// what is drawn. Bodies at levels 0 and 1 and every shadow are as without
/// it. Read once.
pub(crate) fn fallen_far() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_FALLEN_FAR", 0_u32) != 0)
}

/// `FL_FALLEN_COARSE`: 1 draws a body whose distance gives him level 1 or
/// 2 one level coarser and a level-0 body at his own level, since near the
/// camera the coarser body is plainly cruder; 2 draws every body one level
/// coarser, the last level at most, for measuring; 0, the default, none
/// (`FL_PERF` can set it, util.rs `perf_or`).
/// A look change. A body casts by the level his distance gives him, and a
/// casting body is posed for it. With `FL_FALLEN_FAR` on too, a level-2
/// body draws at level 3 as with this alone. Read once.
pub(crate) fn fallen_coarse() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| crate::util::perf_or("FL_FALLEN_COARSE", 0_u32).min(2))
}

/// Per-kind corpse cap (ring-buffered: oldest bodies fade from the field).
pub const CORPSE_CAP: usize = 25_000;

/// Fallen soldiers left where they died: their final topple pose, frozen.
/// Fed by the death sweep, never simulated: the battlefield keeps the
/// story of where the lines stood. A body is an ordinary instance with
/// its death played out, so each frame the instance sync culls the
/// fallen, picks their detail level and draws them from the same
/// kind-by-level buckets as the living.
#[derive(Resource, Default)]
pub struct Corpses {
    data: [Vec<InstanceData>; crate::unit_types::NUM_KINDS],
    cursor: [usize; crate::unit_types::NUM_KINDS],
    /// GPU path: bodies added since the last extract, as the slot they
    /// took in the GPU corpse region (`kind * CORPSE_CAP + ring index`)
    /// and the frozen record. Drained every frame.
    pub(crate) pending: Vec<(u32, InstanceData)>,
}

impl Corpses {
    pub fn push(&mut self, kind: usize, inst: InstanceData) {
        let v = &mut self.data[kind];
        let index = if v.len() < CORPSE_CAP {
            v.push(inst);
            v.len() - 1
        } else {
            let index = self.cursor[kind];
            v[index] = inst;
            self.cursor[kind] = (index + 1) % CORPSE_CAP;
            index
        };
        self.pending.push(((kind * CORPSE_CAP + index) as u32, inst));
    }

    pub fn clear(&mut self) {
        for v in &mut self.data {
            v.clear();
        }
        self.cursor = [0; crate::unit_types::NUM_KINDS];
        self.pending.clear();
    }

    /// Bodies of a kind on the field, at most `CORPSE_CAP`.
    pub(crate) fn len(&self, kind: usize) -> usize {
        self.data[kind].len()
    }
}

/// Number of instance buckets (== instance entities == draw calls).
pub const NUM_BUCKETS: usize = crate::unit_types::NUM_KINDS * NUM_LODS;

/// Which bucket a soldier of `kind` renders in at detail level `lod`.
#[inline]
fn bucket_of(kind: usize, lod: usize) -> usize {
    kind * NUM_LODS + lod
}

impl SyncComponent for InstanceMaterialData {
    type Target = Self;
}

/// Render-world copy of the instance data. Persistent component: the Vec's
/// allocation is reused every frame (extraction copies into it, no clone).
#[derive(Component, Default)]
pub(crate) struct ExtractedInstances(Vec<InstanceData>);

/// Last frame's cost of the two instance data copies, in microseconds,
/// for the overlay's frame breakdown. Extract runs on the main thread at
/// the render sync point, prepare on the render thread.
pub static EXTRACT_US: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub static PREPARE_US: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Wall time of the render thread's frame, first render system to last,
/// in microseconds. Under pipelined rendering the main thread waits for
/// this at the end of its own frame, so it is the other half of the
/// `extract+wait render` leg.
pub static RENDER_US: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[derive(Resource, Default)]
pub(crate) struct RenderFrameClock(Option<std::time::Instant>);

fn render_frame_begin(mut clock: ResMut<RenderFrameClock>) {
    clock.0 = Some(std::time::Instant::now());
    crate::frame_log::render_begin();
}

pub(crate) fn render_frame_end(clock: Res<RenderFrameClock>) {
    crate::frame_log::render_end();
    if let Some(t0) = clock.0 {
        RENDER_US.store(
            t0.elapsed().as_micros() as u32,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

#[allow(clippy::type_complexity)] // bevy system params
fn extract_instance_data(
    main_entities: Extract<
        Query<(
            &RenderEntity,
            &InstanceMaterialData,
            Option<&UnitAtlas>,
            Option<&UnitRig>,
            Option<&InstanceBucket>,
            Option<&FallenAtlas>,
        )>,
    >,
    mut extracted: Query<&mut ExtractedInstances>,
    mut commands: Commands,
) {
    let t0 = std::time::Instant::now();
    for (render_entity, data, atlas, rig, bucket, fallen_atlas) in &main_entities {
        let e = render_entity.id();
        if let Ok(mut ex) = extracted.get_mut(e) {
            ex.0.clear();
            ex.0.extend_from_slice(&data.0);
        } else {
            let mut entity = commands.entity(e);
            entity.insert(ExtractedInstances(data.0.clone()));
            if let Some(atlas) = atlas {
                entity.insert(ExtractedAtlas(atlas.0.id()));
            }
            if let Some(atlas) = fallen_atlas {
                entity.insert(ExtractedFallenAtlas(atlas.0.id()));
            }
            if let Some(rig) = rig {
                entity.insert(rig.clone());
            }
            if let Some(bucket) = bucket {
                entity.insert(ExtractedBucket(bucket.0));
            }
        }
    }
    EXTRACT_US.store(
        t0.elapsed().as_micros() as u32,
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub struct UnitRenderPlugin;

impl Plugin for UnitRenderPlugin {
    fn build(&self, app: &mut App) {
        bevy::shader::load_shader_library!(app, "shaders/unit_pose.wgsl");
        embedded_asset!(app, "shaders/unit_instancing.wgsl");
        // Registers the SyncToRenderWorld requirement so instance entities
        // get a render-world twin (ExtractComponentPlugin used to do this).
        app.add_plugins(SyncComponentPlugin::<InstanceMaterialData>::default())
            .init_resource::<RenderCounts>()
            .init_resource::<LodConfig>()
            .init_resource::<Corpses>()
            .add_plugins(crate::render_units_gpu::GpuUnitRenderPlugin)
            .add_plugins(crate::render_units_occlusion::UnitOcclusionPlugin)
            .add_plugins(crate::render_units_phase::UnitPhasePlugin)
            .add_plugins(crate::render_units_shadow::UnitShadowPlugin)
            .add_systems(Startup, setup_unit_mesh)
            // Must run after the camera moves: culling builds a FRESH
            // frustum from this frame's camera transform (the Frustum
            // component is one frame stale — visible pop while panning).
            .add_systems(
                Update,
                sync_instance_data
                    .after(crate::camera::apply_camera_transform)
                    .run_if(cpu_sweep),
            );
        app.sub_app_mut(RenderApp)
            .init_resource::<RenderFrameClock>()
            .add_systems(ExtractSchedule, extract_instance_data)
            .add_systems(
                Render,
                (
                    render_frame_begin.in_set(RenderSystems::ExtractCommands),
                    render_frame_end.in_set(RenderSystems::PostCleanup),
                ),
            )
            .add_render_command::<Transparent3d, DrawCustom>()
            .add_render_command::<Units3d, DrawCustom>()
            .init_resource::<SpecializedMeshPipelines<CustomPipeline>>()
            .init_resource::<SpecializedRenderPipelines<CustomPipeline>>()
            .init_resource::<SpriteFallenPipelines>()
            .init_resource::<UnitDrawReady>()
            .add_systems(
                RenderStartup,
                init_custom_pipeline.after(MeshPipelineSystems),
            )
            .add_systems(
                Render,
                (
                    queue_custom.in_set(RenderSystems::QueueMeshes),
                    prepare_instance_buffers.in_set(RenderSystems::PrepareResources),
                    prepare_rig_buffers.in_set(RenderSystems::PrepareResources),
                    prepare_bucket_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    note_draw_ready
                        .in_set(RenderSystems::PrepareBindGroups)
                        .after(prepare_bucket_bind_groups)
                        .after(crate::render_units_gpu::prepare_pull_bind_groups),
                ),
            );
    }
}

/// Render world: this frame's draw has everything the soldiers' meshes
/// need besides their pipelines, which the pipeline cache tracks. On the
/// GPU path that is the compute passes and every bucket's bind group; on
/// the CPU path, the instance buffer and bind group of every bucket with
/// soldiers in view. Each bind group is bound to its bucket's atlas, if it
/// has one. A run that takes pictures holds its first tick until a frame
/// is drawn with it (start_hold.rs).
#[derive(Resource, Default)]
pub(crate) struct UnitDrawReady(pub bool);

#[allow(clippy::type_complexity)] // bevy system params
fn note_draw_ready(
    mut ready: ResMut<UnitDrawReady>,
    input: Res<GpuUnitInput>,
    buffers: Res<GpuUnitBuffers>,
    pipelines: Option<Res<crate::render_units_gpu::GpuUnitPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    pulled: Query<(&PullMeshGpu, Option<&PulledBucketGpu>)>,
    instanced: Query<
        (&ExtractedInstances, Option<&InstanceBuffer>, Option<&BucketBindGroup>),
        (With<ExtractedBucket>, Without<PullMeshGpu>),
    >,
) {
    ready.0 = if input.enabled {
        pipelines.is_some_and(|p| crate::render_units_gpu::gpu_units_ready(&buffers, &p, &pipeline_cache, &pulled))
    } else {
        instanced
            .iter()
            .all(|(data, buffer, group)| data.0.is_empty() || (buffer.is_some() && group.is_some_and(|g| g.settled)))
    };
}

fn setup_unit_mesh(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    gpu: Res<GpuSyncConfig>,
) {
    // One instance entity per unit kind AND detail level, each with its
    // own code-built mesh. Instance positions are not the entity's transform;
    // built-in frustum culling would cull all instances at once, so it
    // stays disabled and we cull per-instance in sync_instance_data.
    //
    // NoAutomaticBatching is REQUIRED, not an optimization toggle: these
    // entities compare batch-equal (same pipeline, draw function, material
    // slot), so bevy's sorted-phase batcher merges their phase items and
    // `SortedRenderPhase::render_range` skips every item after the first —
    // its draw function never runs and that bucket's units silently vanish
    // (the "LOD far bucket invisible" bug).
    //
    // NotShadowCaster: Bevy's own shadow queue would find no material on
    // these entities. They cast through render_units_shadow.rs instead.
    for kind in 0..crate::unit_types::NUM_KINDS {
        let model = crate::unit_glb::kind_lods(kind, gpu.enabled);
        let lods = model.lods;
        let mut rig = model.rig;
        // The gait pose is built on the leg this mesh has, or about half
        // the figure's height when it has no legs.
        rig.leg = crate::gait::measure(&lods[0])
            .unwrap_or(crate::unit_types::half_height(kind));
        rig.half = crate::unit_types::half_height(kind);
        // A skeleton is posed in the pose pass only.
        if rig.skel.params[0] > 0 && !(gpu.enabled && gpu.pose_pass) {
            warn!("kind {kind}: its skeleton needs the GPU path with its pose pass, so it draws by its parts");
            rig.skel = Default::default();
        }
        let rig = UnitRig { rig, clips: std::sync::Arc::new(model.clips) };
        let atlas = model.atlas.map(|image| images.add(image));
        let sprite = model.sprite.map(|image| images.add(image));
        let tris: Vec<usize> =
            lods.iter().map(|m| m.indices().map_or(0, |i| i.len() / 3)).collect();
        info!("unit meshes: kind {kind} tris per level {tris:?}, leg {:.2} m", rig.rig.leg);
        // One bucket per detail level, shared by the living and the fallen.
        for (lod, mesh) in lods.into_iter().enumerate() {
            let bucket = InstanceBucket(bucket_of(kind, lod));
            // GPU mode: the bucket also carries its expanded mesh for the
            // pulled draw. Its instance data stays, and stays empty.
            let last = lod == NUM_LODS - 1;
            let cast_source = model.cast_last.as_ref().filter(|_| last);
            let card = model.fallen_last.as_ref().zip(model.sprite_table.as_deref()).filter(|_| last);
            let pulled = pull_mesh_for(&mesh, &bucket, &gpu, cast_source, last && model.light_last, card);
            let mut entity = commands.spawn((
                Mesh3d(meshes.add(mesh)),
                InstanceMaterialData::default(),
                bucket,
                rig.clone(),
                NoFrustumCulling,
                NoAutomaticBatching,
                bevy::light::NotShadowCaster,
            ));
            if let Some(pulled) = pulled {
                entity.insert(pulled);
            }
            // FL_SPRITE: the card samples the sprite sheet, and the dying
            // and the fallen at its level the kind's atlas.
            match sprite.as_ref().filter(|_| last) {
                Some(sheet) => {
                    entity.insert(UnitAtlas(sheet.clone()));
                    if let Some(atlas) = atlas.as_ref().filter(|_| model.textured[lod]) {
                        entity.insert(FallenAtlas(atlas.clone()));
                    }
                }
                None => {
                    if let Some(atlas) = atlas.as_ref().filter(|_| model.textured[lod]) {
                        entity.insert(UnitAtlas(atlas.clone()));
                    }
                }
            }
        }
    }
}

/// The texture atlas a bucket's mesh samples (unit_glb.rs). A bucket
/// without one draws its vertex colours.
#[derive(Component, Clone)]
pub(crate) struct UnitAtlas(pub Handle<Image>);

/// Render world: the atlas of a bucket.
#[derive(Component, Clone, Copy)]
pub(crate) struct ExtractedAtlas(pub AssetId<Image>);

/// `FL_SPRITE`: the kind's atlas, which the dying and the fallen at a card
/// bucket's level sample (unit_glb.rs `KindMeshes::fallen_last`).
#[derive(Component, Clone)]
pub(crate) struct FallenAtlas(pub Handle<Image>);

/// Render world: a card bucket's `FallenAtlas`.
#[derive(Component, Clone, Copy)]
pub(crate) struct ExtractedFallenAtlas(pub AssetId<Image>);

/// The rig of a bucket's kind (unit_meshes.rs `Rig`) and an archer's
/// shot tables (`unit_glb.rs` `Shots`), shared by the kind's buckets. The
/// arrow buckets have none.
#[derive(Component, Clone)]
pub(crate) struct UnitRig {
    pub rig: crate::unit_meshes::Rig,
    pub clips: std::sync::Arc<Vec<[f32; 4]>>,
}

/// Render world: a bucket's rig as the uniform its draws bind, and its
/// shot tables as a storage buffer.
#[derive(Component)]
pub(crate) struct RigBuffer {
    pub rig: Buffer,
    pub clips: Buffer,
}

/// Copy the SoA sim state into the instance buffer (main world side):
/// interpolate between fixed ticks, frustum-cull per instance, tint the
/// selection. Culling is strictly visibility: a unit is skipped only when
/// its bounding sphere is outside the camera frustum.
/// Units per parallel sync chunk.
pub(crate) const SYNC_CHUNK: usize = 16_384;

/// Anim z-channel encoding, decoded by unit_instancing.wgsl and written
/// the same way by unit_build.wgsl:
///   z <= 0: no attack, no cheer;
///   z > 0, < CELEBRATE_BASE: attack = digit * 2 + progress, where the
///     digit is the swing style (0 stab, 1 classic swing, 2 slash,
///     which the sim does not pick; a kind with a cut draws 1 as the cut
///     and 2 as the classic swing), plus 3 on a charging blow. Progress is the wind-up,
///     0..1 linear in time, or from FOLLOW_BASE the follow-through;
///   z >= CELEBRATE_BASE: victory cheer, fraction = progress 0..1;
///   z >= RANGED_BASE: a bow shot, RANGED_BASE + clip * 2 + progress,
///     clip 0 the draw from the bow down, 1 its release, 2 its reload,
///     3 the raise from the held aim, 4 its release, 5 its reload. The
///     held aim between shots is clip 3 at 0. The tables of a bow rig
///     play 3 to 5 as 0 to 2; a skeleton plays its own clips for each
///     (unit_pose.wgsl `put_skeleton`).
/// The stance band rides anim2.x.
pub(crate) const CELEBRATE_BASE: f32 = 12.0;
pub(crate) const RANGED_BASE: f32 = 16.0;

/// Seconds a shot's release plays after the loose, then its reload
/// (tools/blender/archer/motion.py). The loose is the sim's and the rest
/// of the cycle runs on the renderer's clock. Together they take the
/// shortest reload the sim draws, 0.8 x RELOAD_TICKS (6.4 s).
pub(crate) const RELEASE_S: f32 = 0.6;
pub(crate) const RELOAD_S: f32 = 5.8;
/// After the reload the archer holds his drawn bow for the next shot this
/// long, which covers the longest reload the sim draws, then lowers it.
pub(crate) const HOLD_S: f32 = 2.5;
/// The whole cycle after a loose.
const SHOT_S: f32 = RELEASE_S + RELOAD_S + HOLD_S;
/// Seconds before his reload's end that a skeleton's draw reaches its
/// held aim (the draw clip holds it over its last 0.2 s). A draw the sim
/// starts that late still raises the aim.
const DRAWN_EARLY_S: f32 = 0.2;
/// Seconds to bring the bow up from the carry to the drawn ready pose,
/// and to lower it again.
pub(crate) const BOW_RISE_S: f32 = 0.4;
pub(crate) const BOW_FALL_S: f32 = 0.5;
/// Above this ground speed, m/s, an archer carries his bow.
pub(crate) const BOW_WALK_MS: f32 = 0.6;

/// A blow lands, then the arm comes back over this many seconds; a cut
/// over its own return (`UnitTypeParams::cut_return_s`).
pub(crate) const FOLLOW_S: f32 = 0.6;

/// Seconds a blow of this swing byte takes to come back once it lands.
fn follow_s(kind: usize, swing: u8) -> f32 {
    let t = &crate::unit_types::TYPES[kind];
    if t.is_cut(swing) { t.cut_return_s() } else { FOLLOW_S }
}

/// The follow-through on anim z: digit * 2 + FOLLOW_BASE + FOLLOW_SPAN *
/// progress, above any wind-up.
pub(crate) const FOLLOW_BASE: f32 = 1.4;
pub(crate) const FOLLOW_SPAN: f32 = 0.59;

/// Seconds a wind-up cut short takes to go back the way it came, from a
/// full wind-up.
pub(crate) const REWIND_S: f32 = 0.25;

/// Seconds a skinned soldier takes to go into his step clips, and to
/// settle back into his stance once his last step has landed
/// (unit_build.wgsl, the GPU path's pose pass only).
pub(crate) const STEP_SETTLE_S: f32 = 0.25;

/// The stance band of a regiment fighting with confidence. A soldier who
/// swings is fighting whatever his regiment does, so his band rises at
/// least this far while he attacks.
pub(crate) const BAND_FIGHTING: f32 = 0.65;

/// Battle stance tier of a regiment, the anim2.x band: 0.25 =
/// enemy in watch range (standing units brace), 0.5 = fighting but
/// wavering (morale low, braces, no taunts), 0.65 = fighting confident,
/// 1.0 = charging (sprint lean and stride). Plain moves carry lowered.
/// Both render paths read these helpers, so they can never disagree.
pub(crate) fn stance_tier(g: &crate::orders::GroupData) -> f32 {
    if g.charge.active {
        1.0
    } else if g.engaged || matches!(g.order, Some(crate::orders::Order::Attack(_))) {
        if crate::morale::band(g) == crate::morale::Band::Steady { BAND_FIGHTING } else { 0.5 }
    } else if g.enemy_near {
        0.25
    } else {
        0.0
    }
}

/// Victory cheer progress 0..1, negative when the regiment is not
/// celebrating. Rides anim z as CELEBRATE_BASE + progress so
/// the shader can ease in and out.
pub(crate) fn celebrate_progress(g: &crate::orders::GroupData) -> f32 {
    if g.celebrate > 0 {
        1.0 - g.celebrate as f32 / crate::frontline::CELEBRATE_TICKS as f32
    } else {
        -1.0
    }
}

/// Wall stance (shieldwall or spearwall by kind, the bucket knows which).
pub(crate) fn wall_signal(g: &crate::orders::GroupData) -> f32 {
    if g.spacing == crate::formation::FormSpacing::Wall && !g.state.is_broken() {
        1.0
    } else {
        0.0
    }
}

/// Per-soldier render state carried between frames, index-aligned with
/// `Units`. The death sweep swap-removes soldiers, and the one it moves
/// into a freed slot takes over that slot's state. Same fields in the
/// same order as `Smooth` in unit_build.wgsl, the GPU path's copy, which
/// adds the steps of a skinned kind (posed in its pose pass only).
#[derive(Clone, Copy, Default)]
struct Smooth {
    /// Smoothed ground speed, m/s.
    walk: f32,
    band: f32,
    wall: f32,
    /// Gait phase in cycles (gait.rs).
    gait: f32,
    /// Detail level last frame (hysteresis).
    lod: u8,
    /// Seconds of follow-through left after a blow.
    follow: f32,
    /// Wind-up progress shown last frame, running back to 0 once the
    /// wind-up is cut short.
    atk: f32,
    /// The swing byte of the current or last attack.
    swing: u8,
    /// Whether he was winding up last frame.
    winding: bool,
    /// Seconds left of the release, reload and hold after his last shot.
    shot: f32,
    /// How far his bow is up toward the drawn ready pose, 0 to 1.
    bow: f32,
    /// Whether his current or last draw started from the held aim, so
    /// it raises the aim rather than drawing from the bow down.
    up: bool,
    /// Whether he holds the drawn aim: from the end of his reload until
    /// his bow is down.
    drawn: bool,
    /// Smoothed ground velocity, m/s (x, z): `walk` is its length.
    drift: Vec2,
}

/// One soldier's attack on anim z (CELEBRATE_BASE), 0 when he is not
/// attacking, and his attack state carried on. The sim goes from wind-up
/// to recovery on the tick the blow lands or the arrow leaves, so what
/// follows is the renderer's: a blow's follow-through for `follow_s`, a
/// shot's release, reload and hold (SHOT_S). A melee wind-up that ends any
/// other way, by a stagger or death, goes back the way it came, and so
/// does a draw whose target went away. Same steps as `build_soldier` in
/// unit_build.wgsl.
fn attack_signal(sm: &mut Smooth, sw: u8, swing_t: u8, kind: usize, dying: bool, alpha: f32, dt: f32) -> f32 {
    use crate::units::{SWING_RANGED, SWING_RECOVER, SWING_STAGGERED, SWING_STATE_MASK, SWING_WINDUP};
    let winding = sw & SWING_STATE_MASK == SWING_WINDUP && !dying;
    sm.shot = (sm.shot - dt).max(0.0);
    if winding {
        if !sm.winding && sw & SWING_RANGED != 0 {
            sm.up = sm.drawn;
        }
        // A bow draw runs on the missile draw time, not the melee wind-up.
        let w = if sw & SWING_RANGED != 0 {
            crate::unit_types::missile::DRAW_TICKS as f32
        } else {
            crate::unit_types::TYPES[kind].windup_for(sw) as f32
        };
        // Between ticks the wind-up runs on with the fixed clock, and it
        // reaches 1 on the tick the blow lands. Clamped: the draw-start
        // jitter can put swing_t above the draw time.
        sm.atk = ((w - swing_t as f32 + alpha) / (w + 1.0)).clamp(0.0, 1.0);
        sm.swing = sw;
        sm.shot = 0.0;
    } else if sm.winding
        && sw & SWING_STATE_MASK == SWING_RECOVER
        && sw & SWING_STAGGERED == 0
        && (sm.swing & SWING_RANGED == 0 || swing_t > crate::unit_types::missile::CANCEL_TICKS)
    {
        if sm.swing & SWING_RANGED != 0 {
            sm.shot = SHOT_S;
            sm.drawn = false;
        } else {
            sm.follow = follow_s(kind, sm.swing);
        }
        sm.atk = 0.0;
    } else {
        sm.follow = (sm.follow - dt).max(0.0);
        sm.atk = (sm.atk - dt / REWIND_S).max(0.0);
    }
    sm.winding = winding;
    // The bow comes up while he shoots standing, and goes down otherwise.
    let ranged = sm.swing & SWING_RANGED != 0;
    let shooting = (winding && ranged) || sm.shot > 0.0;
    let up = if shooting && !dying && sm.walk < BOW_WALK_MS { 1.0 } else { 0.0 };
    sm.bow = (sm.bow + (up - sm.bow).clamp(-dt / BOW_FALL_S, dt / BOW_RISE_S)).clamp(0.0, 1.0);
    // His reload ends at the drawn aim, which a skeleton's draw reaches
    // DRAWN_EARLY_S before the reload's end.
    if sm.shot > 0.0 && sm.shot <= HOLD_S + DRAWN_EARLY_S {
        sm.drawn = true;
    }
    if sm.bow <= 0.0 {
        sm.drawn = false;
    }
    let digit = attack_digit(sm.swing);
    if sm.shot > 0.0 {
        let t = SHOT_S - sm.shot;
        let from = if sm.up { 6.0 } else { 0.0 };
        if t < RELEASE_S {
            RANGED_BASE + from + 2.0 + t / RELEASE_S
        } else if t < RELEASE_S + RELOAD_S {
            RANGED_BASE + from + 4.0 + (t - RELEASE_S) / RELOAD_S
        } else {
            // Holding the drawn aim.
            RANGED_BASE + 6.0
        }
    } else if ranged && (sm.atk > 0.0 || sm.bow > 0.0) {
        // A draw, or one cut short going back, from where it started;
        // else the bow coming down from the aim or from ready.
        let aim = if winding || sm.atk > 0.0 { sm.up } else { sm.drawn };
        let from = if aim { 6.0 } else { 0.0 };
        RANGED_BASE + from + sm.atk
    } else if sm.follow > 0.0 {
        digit * 2.0 + FOLLOW_BASE + FOLLOW_SPAN * (1.0 - sm.follow / follow_s(kind, sm.swing))
    } else if sm.atk > 0.0 {
        digit * 2.0 + sm.atk
    } else {
        0.0
    }
}

/// The attack digit of a swing byte: its style, plus 3 on a charge.
fn attack_digit(sw: u8) -> f32 {
    let style = ((sw & crate::units::SWING_STYLE_MASK) >> crate::units::SWING_STYLE_SHIFT) as f32;
    if sw & crate::units::SWING_CHARGE != 0 { style + 3.0 } else { style }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)] // bevy system params
fn sync_instance_data(
    units: Res<Units>,
    selection: Res<crate::orders::Selection>,
    hover: Res<crate::orders::Hover>,
    groups: Res<crate::orders::Groups>,
    time: Res<Time>,
    (fixed_time, shots, video): (
        Res<Time<Fixed>>,
        Option<Res<crate::shots::Shots>>,
        Option<Res<crate::video::Video>>,
    ),
    lod_cfg: Res<LodConfig>,
    corpses: Res<Corpses>,
    camera: Query<(&Camera, &Projection, &Transform), With<Camera3d>>,
    mut query: Query<(&InstanceBucket, &mut InstanceMaterialData)>,
    mut counts: ResMut<RenderCounts>,
    mut no_cull: Local<Option<bool>>,
    mut scratch: Local<Vec<[Vec<InstanceData>; NUM_BUCKETS]>>,
    mut corpse_scratch: Local<Vec<[Vec<InstanceData>; NUM_LODS]>>,
    mut smooth: Local<Vec<Smooth>>,
    (gpu, frame, settings, mut rings, mut ring_scratch): (
        Res<GpuSyncConfig>,
        Res<bevy::diagnostic::FrameCount>,
        Res<crate::settings::Settings>,
        ResMut<crate::selection_rings::CpuRings>,
        Local<Vec<Vec<(InstanceData, u32)>>>,
    ),
) {
    let _span = info_span!("sync_instances").entered();
    let hit_flash = settings.interface.hit_flash;
    let t0 = std::time::Instant::now();
    let Ok((cam, projection, cam_tf)) = camera.single() else {
        return;
    };
    // Bucket id -> instance vec, indexable during the unit sweep.
    let mut buckets: Vec<(usize, Mut<InstanceMaterialData>)> = query
        .iter_mut()
        .map(|(bucket, data)| (bucket.0, data))
        .collect();
    if buckets.len() != NUM_BUCKETS {
        return; // instance entities not spawned yet
    }
    buckets.sort_unstable_by_key(|(id, _)| *id);
    debug_assert!(buckets.iter().enumerate().all(|(i, (id, _))| i == *id));
    // Fresh frustum from THIS frame's camera state (camera has no parent,
    // so Transform is authoritative).
    let clip_from_world = projection.get_clip_from_view() * cam_tf.to_matrix().inverse();
    let frustum = Frustum(ViewFrustum::from_clip_from_world(&clip_from_world));
    let cull = !*no_cull.get_or_insert_with(|| std::env::var("FL_NO_CULL").is_ok());
    let alpha = crate::shots::render_alpha(shots.as_deref(), video.as_deref(), &fixed_time);
    // Detail levels: a soldier of height H at distance d covers
    // H * px_per_unit / d pixels, from the live field of view and
    // viewport height. Euclidean distance to the camera, not view depth:
    // turning the camera in place then never changes a level.
    let px_per_unit = match (projection, cam.physical_viewport_size()) {
        (Projection::Perspective(p), Some(size)) => {
            size.y as f32 / (2.0 * (p.fov * 0.5).tan())
        }
        _ => 0.0,
    };
    let bands = LodBands::new(&lod_cfg, px_per_unit);
    let bands = &bands;
    let lod_debug = lod_cfg.debug;
    let cam_pos = cam_tf.translation;

    // Broken regiments render desaturated (no extra instance data needed).
    let broken: Vec<bool> = groups.list.iter().map(|g| g.state.is_broken()).collect();
    let broken = &broken[..];
    let hover_rings = settings.interface.hover_rings;
    // Each regiment's ring style, as the GPU build picks it. The GPU path
    // owns the display in check mode, so only the CPU path collects.
    let ring_style: Vec<Option<u32>> = (0..groups.list.len())
        .map(|g| {
            let selected = selection.regiments.get(g).copied().unwrap_or(false) && !broken[g];
            crate::selection_rings::ring_style(
                selected,
                hover_rings && hover.enemy == Some(g as u32),
                hover_rings && hover.own == Some(g as u32),
            )
        })
        .collect();
    let ring_style = if gpu.enabled { &[][..] } else { &ring_style[..] };
    // One value per regiment: stance tier, cheer progress, wall signal.
    // Shared with the GPU path.
    let stance: Vec<f32> = groups.list.iter().map(stance_tier).collect();
    let stance = &stance[..];
    let celebrating: Vec<f32> = groups.list.iter().map(celebrate_progress).collect();
    let celebrating = &celebrating[..];
    let walled: Vec<f32> = groups.list.iter().map(wall_signal).collect();
    let walled = &walled[..];

    // Parallel cull + bucket build into per-chunk scratch, then one memcpy
    // concat per bucket. The scratch vecs keep their allocations across
    // frames (Local).
    let n_chunks = units.len().div_ceil(SYNC_CHUNK);
    if scratch.len() < n_chunks {
        scratch.resize_with(n_chunks, Default::default);
    }
    if ring_scratch.len() < n_chunks {
        ring_scratch.resize_with(n_chunks, Default::default);
    }
    let units = &*units;
    let frustum = &frustum;
    let inv_dt = 1.0 / fixed_time.timestep().as_secs_f32().max(1e-6);
    // Per-unit walk-signal smoothing (~0.25 s): positional-correction
    // shoves arrive in single-tick bursts; unsmoothed they strobe the
    // walk cycle on/off, which reads as sliding with a twitch. Indices
    // shuffle on death-sweep swap-removes — a one-frame inherited value
    // is invisible.
    let smooth = &mut *smooth;
    smooth.resize(units.len(), Smooth::default());
    // The fallen: one job per SYNC_CHUNK of each kind's list, run next to
    // the unit chunks. Their instance data is frozen, so a job is only a
    // cull, a level pick and a copy. No hysteresis: bodies do not move.
    let corpse_jobs: Vec<(usize, &[InstanceData])> = corpses
        .data
        .iter()
        .enumerate()
        .flat_map(|(kind, bodies)| bodies.chunks(SYNC_CHUNK).map(move |c| (kind, c)))
        .collect();
    if corpse_scratch.len() < corpse_jobs.len() {
        corpse_scratch.resize_with(corpse_jobs.len(), Default::default);
    }
    let dt = time.delta_secs();
    let ema_k = (dt / 0.25).min(1.0);
    // Stance tiers are per-regiment and snap; the POSE blends (~0.35 s).
    let band_k = (dt / 0.35).min(1.0);
    // The wall signal blends a touch slower: forming a wall is a
    // deliberate act, not a snap.
    let wall_k = (dt / 0.5).min(1.0);
    bevy::tasks::ComputeTaskPool::get().scope(|scope| {
        for (ci, ((chunk_scratch, smooth_chunk), chunk_rings)) in scratch
            .iter_mut()
            .zip(smooth.chunks_mut(SYNC_CHUNK))
            .zip(ring_scratch.iter_mut())
            .enumerate()
            .take(n_chunks)
        {
            scope.spawn(async move {
                for vec in chunk_scratch.iter_mut() {
                    vec.clear();
                }
                chunk_rings.clear();
                let start = ci * SYNC_CHUNK;
                let end = (start + SYNC_CHUNK).min(units.len());
                for i in start..end {
                    // Walk signal: the ACTUAL per-tick displacement
                    // smoothed as a vector, then its length. Velocity misses
                    // positional-correction shoves (which also kill vel), raw
                    // displacement strobes on bursty corr chains, and the
                    // smoothed size of the displacement reads a man jostled
                    // back and forth in a press as walking. Updated before
                    // the cull so units re-entering the frustum have a live
                    // value.
                    let step = units.pos[i] - units.pos_prev[i];
                    let disp = Vec2::new(step.x, step.z) * inv_dt;
                    let gi = units.group[i] as usize;
                    let kind = units.kind[i] as usize;
                    let sm = &mut smooth_chunk[i - start];
                    sm.drift += (disp - sm.drift) * ema_k;
                    sm.walk = sm.drift.length();
                    let sw = units.swing[i];
                    let dying = units.death_t[i] > 0;
                    let attack =
                        attack_signal(sm, sw, units.swing_t[i], kind, dying, alpha, dt);
                    let mut tier = stance.get(gi).copied().unwrap_or(0.0);
                    if attack > 0.0
                        && attack < RANGED_BASE
                        && sm.swing & crate::units::SWING_RANGED == 0
                    {
                        tier = tier.max(BAND_FIGHTING);
                    }
                    sm.band += (tier - sm.band) * band_k;
                    sm.wall += (walled.get(gi).copied().unwrap_or(0.0) - sm.wall) * wall_k;
                    sm.gait = crate::gait::advance(sm.gait, crate::gait::rate(sm.walk), dt);

                    let position = units.pos_prev[i].lerp(units.pos[i], alpha);
                    let sphere = Sphere {
                        center: position.into(),
                        radius: CULL_RADIUS,
                    };
                    // intersect_far = false: skip the far-plane test so
                    // distant vistas keep their units.
                    if cull && !frustum.intersects_sphere(&sphere, false) {
                        continue;
                    }
                    // Detail level: jittered distance against this
                    // frame's thresholds, held inside the hysteresis
                    // bounds. Indices shuffle on death-sweep swap-removes
                    // and culled soldiers skip this. A stale previous
                    // level is pulled back inside the bounds at once.
                    let jitter = lod_jitter(units.color[i][3]);
                    let d2 = position.distance_squared(cam_pos) * jitter * jitter;
                    sm.lod = sm.lod.clamp(
                        LodBands::level(&bands.fine[kind], d2),
                        LodBands::level(&bands.coarse[kind], d2),
                    );
                    let lod = sm.lod as usize;
                    let mut color = units.color[i];
                    if broken.get(gi).copied().unwrap_or(false) {
                        let gray =
                            0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
                        for c in color.iter_mut().take(3) {
                            *c = *c * 0.55 + gray * 0.45;
                        }
                    }
                    if lod_debug {
                        lod_debug_tint(&mut color, lod);
                    }
                    // Facing interpolates like position (wrap-aware), so
                    // per-tick yaw updates don't snap at render rates.
                    let dy = (units.yaw[i] - units.yaw_prev[i] + std::f32::consts::PI)
                        .rem_euclid(std::f32::consts::TAU)
                        - std::f32::consts::PI;
                    let yaw = units.yaw_prev[i] + dy * alpha;
                    // The attack, else the victory cheer, else nothing.
                    let lunge = if attack > 0.0 {
                        attack
                    } else if !dying && celebrating.get(gi).copied().unwrap_or(-1.0) >= 0.0 {
                        CELEBRATE_BASE + celebrating[gi]
                    } else {
                        0.0
                    };
                    // fx: [0,1] hit flash, (1,2] death progress. A death's
                    // first tick has progress 0, the living pose, and at 1.0
                    // it would read as a full flash, so it takes the hit
                    // flash branch like a living man.
                    let dying = units.death_t[i] > 0
                        && units.death_t[i] < crate::sim::damage::DEATH_TICKS;
                    let fx = if dying {
                        2.0 - units.death_t[i] as f32 / crate::sim::damage::DEATH_TICKS as f32
                    } else if hit_flash && units.flash[i] < 16 {
                        units.flash[i] as f32 * 0.25
                    } else {
                        0.0
                    };
                    // Stagger progress (1 at the blow, 0 recovered): the
                    // rocked-back pose. Death pose owns dying men.
                    let stagger = if units.death_t[i] == 0
                        && sw & crate::units::SWING_STAGGERED != 0
                    {
                        // Normalized by the STUMBLE length: an ordinary
                        // stumble plays the full rock for its 0.5 s; a
                        // charge impact or impalement holds it ~1 s.
                        (units.swing_t[i] as f32
                            / crate::sim::damage::HIT_STAGGER_TICKS as f32)
                            .min(1.0)
                    } else {
                        // The parts have no block or parry clip, so an
                        // answer shows nothing here and a blow the dice
                        // stopped shows the twitch (unit_build.wgsl
                        // plays a kind's clip when he has it).
                        // A twitch away from a blow the dice stopped: 3 +
                        // the side it came from + how much is left.
                        let (side, left) = crate::sim::damage::twitch_of(units.flash[i]);
                        if side == 0 { 0.0 } else { 2.0 + side as f32 + left.min(0.999) }
                    };
                    // The fourth position float: his bow, or below zero
                    // an archer's knife out (unit_pose.wgsl `pose_begin`).
                    let knife = units.sight[i] & crate::sim::soldier::SIGHT_KNIFE != 0;
                    let instance = InstanceData {
                        position,
                        w: if knife { -1.0 } else { sm.bow },
                        color,
                        anim: [yaw, sm.walk, lunge, fx],
                        anim2: [sm.band, sm.wall, sm.gait, stagger],
                    };
                    chunk_scratch[bucket_of(kind, lod)].push(instance);
                    if !dying && let Some(Some(style)) = ring_style.get(gi) {
                        chunk_rings.push((instance, crate::selection_rings::ring_entry(*style, kind as u32)));
                    }
                }
            });
        }
        for ((kind, bodies), out) in corpse_jobs.iter().copied().zip(corpse_scratch.iter_mut()) {
            scope.spawn(async move {
                for vec in out.iter_mut() {
                    vec.clear();
                }
                for body in bodies {
                    let sphere = Sphere {
                        center: body.position.into(),
                        radius: CULL_RADIUS,
                    };
                    if cull && !frustum.intersects_sphere(&sphere, false) {
                        continue;
                    }
                    let jitter = lod_jitter(body.color[3]);
                    let d2 = body.position.distance_squared(cam_pos) * jitter * jitter;
                    let lod = LodBands::level(&bands.plain[kind], d2) as usize;
                    let mut body = *body;
                    if lod_debug {
                        lod_debug_tint(&mut body.color, lod);
                    }
                    out[lod].push(body);
                }
            });
        }
    });
    for (b, (_, data)) in buckets.iter_mut().enumerate() {
        data.clear();
        for chunk_scratch in scratch.iter().take(n_chunks) {
            data.extend_from_slice(&chunk_scratch[b]);
        }
    }
    // The rings' records, and one entry per ring pointing at its record
    // as the GPU build's ring list does.
    let rings = &mut *rings;
    rings.records.clear();
    rings.entries.clear();
    for (instance, bits) in ring_scratch.iter().take(n_chunks).flatten() {
        rings.entries.push(rings.records.len() as u32 | bits);
        rings.records.push(*instance);
    }
    // Per-bucket counts: the living, read before the fallen join the
    // buckets, and the fallen as they join.
    let living: [u32; NUM_BUCKETS] = std::array::from_fn(|b| buckets[b].1.len() as u32);
    let mut fallen = [0u32; NUM_BUCKETS];
    for ((kind, _), out) in corpse_jobs.iter().zip(corpse_scratch.iter()) {
        for (lod, bodies) in out.iter().enumerate() {
            buckets[bucket_of(*kind, lod)].1.extend_from_slice(bodies);
            fallen[bucket_of(*kind, lod)] += bodies.len() as u32;
        }
    }
    counts.total = units.len();
    if gpu.enabled && gpu.check {
        // FL_GPU_CHECK: the GPU path owns the display. This sweep only
        // records what it would have drawn, for the readback to compare.
        counts.check.push_back((frame.0, living, fallen));
        while counts.check.len() > 8 {
            counts.check.pop_front();
        }
    } else {
        counts.set_from_buckets(&living, &fallen);
    }
    counts.sync_ms = t0.elapsed().as_secs_f32() * 1000.0;
}

/// Queue every unit bucket's draw: into the soldiers' own phase, drawn
/// before the terrain (render_units_phase.rs), or with `FL_UNITS_FIRST=0`
/// into Bevy's transparent phase.
#[allow(clippy::too_many_arguments, clippy::type_complexity)] // bevy system params
fn queue_custom(
    transparent_3d_draw_functions: Res<DrawFunctions<Transparent3d>>,
    unit_draw_functions: Res<DrawFunctions<Units3d>>,
    custom_pipeline: Res<CustomPipeline>,
    mut pipelines: ResMut<SpecializedMeshPipelines<CustomPipeline>>,
    mut pull_pipelines: ResMut<SpecializedRenderPipelines<CustomPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    render_mesh_instances: Res<RenderMeshInstances>,
    maybe_batched_instance_buffers: Option<
        Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>,
    >,
    material_meshes: Query<
        (
            Entity,
            &MainEntity,
            Option<&PullMeshGpu>,
            Has<ExtractedAtlas>,
            Option<&ExtractedBucket>,
            Has<ExtractedFallenAtlas>,
        ),
        With<ExtractedInstances>,
    >,
    (gpu_input, mut fallen_pipelines): (Option<Res<GpuUnitInput>>, ResMut<SpriteFallenPipelines>),
    receive_levels: Res<crate::render_units_shadow::ShadowReceiveLevels>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    mut unit_phases: ResMut<ViewSortedRenderPhases<Units3d>>,
    views: Query<&ExtractedView>,
    view_key_cache: Res<ViewKeyCache>,
) {
    let draw_custom = transparent_3d_draw_functions.read().id::<DrawCustom>();
    let draw_unit = unit_draw_functions.read().id::<DrawCustom>();
    let lod_debug = gpu_input.as_ref().is_some_and(|g| g.lod_debug);
    let pose_pass = gpu_input.as_ref().is_some_and(|g| g.pose_pass);

    for view in &views {
        let Some(transparent_phase) = transparent_render_phases.get_mut(&view.retained_view_entity)
        else {
            continue;
        };
        let Some(unit_phase) = unit_phases.get_mut(&view.retained_view_entity) else {
            continue;
        };

        let Some(&view_key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };

        for (entity, main_entity, pull_mesh, atlas, bucket, fallen_atlas) in &material_meshes {
            let Some(mesh_instance) = render_mesh_instances.render_mesh_queue_data(*main_entity)
            else {
                continue;
            };
            // Arrows have no bucket and fly close: they receive.
            let receive = bucket.is_none_or(|b| receive_levels.0[b.0 % NUM_LODS]);
            let Some(mesh) = meshes.get(mesh_instance.mesh_asset_id()) else {
                continue;
            };
            let key = view_key
                | MeshPipelineKey::from_primitive_topology_and_strip_index(
                    mesh.primitive_topology(),
                    mesh.index_format(),
                );
            // FL_SPRITE: a card bucket's dying and fallen draw with the
            // file's last level, through the pipeline that level had.
            if let Some(pull_mesh) = pull_mesh.filter(|m| m.fallen.is_some()) {
                fallen_pipelines.0[pull_mesh.bucket] = Some(pull_pipelines.specialize(
                    &pipeline_cache,
                    &custom_pipeline,
                    PullPipelineKey {
                        mesh: key,
                        layout: mesh.layout.clone(),
                        verts: pull_mesh.fallen_count,
                        bucket: pull_mesh.bucket as u32,
                        lod_debug,
                        atlas: fallen_atlas,
                        receive,
                        pose_pass,
                        skinned: false,
                        shape: pull_mesh.fallen_shape,
                    },
                ));
            }
            let pipeline = match pull_mesh {
                // GPU mode: the pulled variant, no vertex buffers.
                Some(pull_mesh) => pull_pipelines.specialize(
                    &pipeline_cache,
                    &custom_pipeline,
                    PullPipelineKey {
                        mesh: key,
                        layout: mesh.layout.clone(),
                        verts: pull_mesh.count,
                        bucket: pull_mesh.bucket as u32,
                        lod_debug,
                        atlas,
                        receive,
                        pose_pass,
                        skinned: pull_mesh.skinned
                            && pull_mesh.bucket % NUM_LODS < crate::render_units_gpu::SKEL_LODS,
                        shape: pull_mesh.shape,
                    },
                ),
                None => pipelines
                    .specialize(
                        &pipeline_cache,
                        &custom_pipeline,
                        UnitMeshKey { mesh: key, atlas, receive },
                        &mesh.layout,
                    )
                    .unwrap(),
            };
            if units_first() {
                // Level-major: every kind's nearest soldiers first. Arrows
                // (no bucket) last.
                let order = bucket.map_or(u32::MAX, |b| {
                    ((b.0 % NUM_LODS) * crate::unit_types::NUM_KINDS + b.0 / NUM_LODS) as u32
                });
                unit_phase.add_retained(Units3d {
                    pipeline,
                    entity: (entity, *main_entity),
                    draw_function: draw_unit,
                    batch_range: 0..1,
                    extra_index: PhaseItemExtraIndex::None,
                    indexed: true,
                    order,
                });
                continue;
            }
            transparent_phase.add_retained(Transparent3d {
                sorting_info: TransparentSortingInfo3d::Sorted {
                    mesh_center: pbr::get_mesh_instance_world_from_local(
                        *main_entity,
                        mesh_instance.current_uniform_index,
                        &render_mesh_instances,
                        maybe_batched_instance_buffers.as_deref(),
                    )
                    .transform_point3(
                        meshes
                            .get(mesh_instance.mesh_asset_id())
                            .unwrap()
                            .aabb_center,
                    ),
                    depth_bias: 0.0,
                },
                entity: (entity, *main_entity),
                pipeline,
                draw_function: draw_custom,
                distance: 0.0,
                batch_range: 0..1,
                extra_index: PhaseItemExtraIndex::None,
                indexed: true,
            });
        }
    }
}

#[derive(Component)]
pub(crate) struct InstanceBuffer {
    buffer: Buffer,
    length: usize,
    capacity: usize,
}

/// Persistent GPU buffer per instance entity: written in place each frame,
/// reallocated (with slack) only on growth past capacity.
pub(crate) fn prepare_instance_buffers(
    mut commands: Commands,
    mut query: Query<(Entity, &ExtractedInstances, Option<&mut InstanceBuffer>)>,
    render_device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let t0 = std::time::Instant::now();
    for (entity, instances, existing) in &mut query {
        let n = instances.0.len();
        match existing {
            Some(mut buf) if buf.capacity >= n => {
                if n > 0 {
                    queue.write_buffer(&buf.buffer, 0, bytemuck::cast_slice(&instances.0));
                }
                buf.length = n;
            }
            _ => {
                let capacity = (n + n / 2).max(1024);
                let buffer = render_device.create_buffer(&BufferDescriptor {
                    label: Some("unit instance buffer"),
                    size: (capacity * size_of::<InstanceData>()) as u64,
                    usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                if n > 0 {
                    queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&instances.0));
                }
                commands.entity(entity).insert(InstanceBuffer {
                    buffer,
                    length: n,
                    capacity,
                });
            }
        }
    }
    PREPARE_US.store(
        t0.elapsed().as_micros() as u32,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// `FL_SPRITE`: per bucket, the pipeline of a card bucket's dying and
/// fallen draw (`DrawMeshInstanced`).
#[derive(Resource, Default)]
pub(crate) struct SpriteFallenPipelines(pub [Option<CachedRenderPipelineId>; NUM_BUCKETS]);

#[derive(Resource, Clone)]
pub(crate) struct CustomPipeline {
    shader: Handle<Shader>,
    mesh_pipeline: MeshPipeline,
    /// Group 3 of a pulled bucket: the instance records, the index list,
    /// the bucket's mesh corners, the bucket table, then the atlas, its
    /// sampler, the rig, the sun and the kind's pose buffer.
    pub(crate) pull_layout: BindGroupLayoutDescriptor,
    /// Group 3 of an instanced bucket: the atlas, its sampler, the rig and
    /// the sun, at the same bindings as in `pull_layout`.
    bucket_layout: BindGroupLayoutDescriptor,
    /// One white texel with no team mask. An untextured bucket binds it to
    /// fill the atlas slot, and a textured one until its atlas uploads.
    pub(crate) blank_atlas: (TextureView, Sampler),
}

impl CustomPipeline {
    /// The atlas a bucket binds: its own once uploaded, else the blank
    /// texel. The flag says whether it is the bucket's own.
    pub(crate) fn atlas_for<'a>(
        &'a self,
        atlas: Option<&ExtractedAtlas>,
        images: &'a RenderAssets<GpuImage>,
    ) -> (&'a TextureView, &'a Sampler, bool) {
        match atlas.and_then(|a| images.get(a.0)) {
            Some(image) => (&image.texture_view, &image.sampler, true),
            None => (&self.blank_atlas.0, &self.blank_atlas.1, atlas.is_none()),
        }
    }
}

pub(crate) fn init_custom_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mesh_pipeline: Res<MeshPipeline>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let rig = || {
        binding_types::uniform_buffer_sized(false, None).visibility(ShaderStages::VERTEX)
    };
    let sun = || {
        binding_types::uniform_buffer::<crate::render_units_shadow::SunUniform>(false)
            .visibility(ShaderStages::VERTEX)
    };
    let clips = || {
        binding_types::storage_buffer_read_only_sized(false, None)
            .visibility(ShaderStages::VERTEX)
    };
    let blank = device.create_texture_with_data(
        &queue,
        &TextureDescriptor {
            label: Some("unit blank atlas"),
            size: Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        },
        TextureDataOrder::default(),
        &[255, 255, 255, 0],
    );
    let blank_view = blank.create_view(&TextureViewDescriptor::default());
    let blank_sampler = device.create_sampler(&SamplerDescriptor::default());
    commands.insert_resource(CustomPipeline {
        shader: load_embedded_asset!(asset_server.as_ref(), "shaders/unit_instancing.wgsl"),
        mesh_pipeline: mesh_pipeline.clone(),
        pull_layout: BindGroupLayoutDescriptor::new(
            "unit pull layout",
            &pull_layout_entries(BindGroupLayoutEntries::with_indices(
                ShaderStages::VERTEX,
                (
                    (0, binding_types::storage_buffer_read_only_sized(false, None)),
                    (1, binding_types::storage_buffer_read_only_sized(false, None)),
                    (2, binding_types::storage_buffer_read_only_sized(false, None)),
                    (3, binding_types::storage_buffer_read_only_sized(false, None)),
                    (
                        4,
                        binding_types::texture_2d(TextureSampleType::Float { filterable: true })
                            .visibility(ShaderStages::FRAGMENT),
                    ),
                    (
                        5,
                        binding_types::sampler(SamplerBindingType::Filtering)
                            .visibility(ShaderStages::FRAGMENT),
                    ),
                    (6, rig()),
                    (7, clips()),
                    (8, sun()),
                    (9, binding_types::storage_buffer_read_only_sized(false, None)),
                ),
            )),
        ),
        bucket_layout: BindGroupLayoutDescriptor::new(
            "unit bucket layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::FRAGMENT,
                (
                    (4, binding_types::texture_2d(TextureSampleType::Float { filterable: true })),
                    (5, binding_types::sampler(SamplerBindingType::Filtering)),
                    (6, rig()),
                    (7, clips()),
                    (8, sun()),
                ),
            ),
        ),
        blank_atlas: (blank_view, blank_sampler),
    });
}

/// Group 3 of a pulled bucket, with `FL_OCCLUDE_CHECK` the reach the
/// corners measure at binding 10 (render_units_occlusion.rs).
fn pull_layout_entries(entries: impl std::ops::Deref<Target = [BindGroupLayoutEntry]>) -> Vec<BindGroupLayoutEntry> {
    let mut entries = entries.to_vec();
    if crate::render_units_occlusion::bound_check() {
        entries.push(BindGroupLayoutEntry {
            binding: 10,
            visibility: ShaderStages::VERTEX,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    entries
}

/// Each bucket's rig as a uniform, made once: rigs do not change.
#[allow(clippy::type_complexity)] // bevy system params
fn prepare_rig_buffers(
    mut commands: Commands,
    device: Res<RenderDevice>,
    buckets: Query<(Entity, Option<&UnitRig>), (With<ExtractedInstances>, Without<RigBuffer>)>,
) {
    for (entity, unit_rig) in &buckets {
        let rig = unit_rig.map(|r| r.rig).unwrap_or_default();
        // A storage binding cannot be empty.
        let clips: &[[f32; 4]] = match unit_rig {
            Some(r) if !r.clips.is_empty() => &r.clips,
            _ => &[[0.0; 4]],
        };
        commands.entity(entity).insert(RigBuffer {
            rig: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("unit rig"),
                contents: bytemuck::bytes_of(&rig),
                usage: BufferUsages::UNIFORM,
            }),
            clips: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("unit shot tables"),
                contents: bytemuck::cast_slice(clips),
                usage: BufferUsages::STORAGE,
            }),
        });
    }
}

/// Group 3 of an instanced bucket: its atlas and rig. Made once the atlas
/// has uploaded, with the blank texel standing in until then.
#[derive(Component)]
pub(crate) struct BucketBindGroup {
    bind_group: BindGroup,
    /// Bound to its own atlas, or has none. Otherwise it waits on the upload.
    settled: bool,
}

#[allow(clippy::type_complexity)] // bevy system params
fn prepare_bucket_bind_groups(
    mut commands: Commands,
    custom_pipeline: Res<CustomPipeline>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    images: Res<RenderAssets<GpuImage>>,
    sun: Res<crate::render_units_shadow::SunBuffer>,
    buckets: Query<
        (Entity, Option<&ExtractedAtlas>, &RigBuffer, Option<&BucketBindGroup>),
        (With<ExtractedInstances>, Without<PullMeshGpu>),
    >,
) {
    let Some(sun) = sun.binding() else {
        return;
    };
    for (entity, atlas, rig, existing) in &buckets {
        if existing.is_some_and(|b| b.settled) {
            continue;
        }
        let (view, sampler, settled) = custom_pipeline.atlas_for(atlas, &images);
        let bind_group = device.create_bind_group(
            "unit bucket bind group",
            &pipeline_cache.get_bind_group_layout(&custom_pipeline.bucket_layout),
            &BindGroupEntries::with_indices((
                (4, view),
                (5, sampler),
                (6, rig.rig.as_entire_binding()),
                (7, rig.clips.as_entire_binding()),
                (8, sun.clone()),
            )),
        );
        commands.entity(entity).insert(BucketBindGroup {
            bind_group,
            settled,
        });
    }
}

/// Pipeline variant of a pulled bucket. It has NO vertex buffers, and
/// `SpecializedMeshPipelines` caches by vertex buffer 0, so it goes
/// through the plain render pipeline specializer with the mesh layout
/// riding in the key.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PullPipelineKey {
    mesh: MeshPipelineKey,
    layout: MeshVertexBufferLayoutRef,
    /// Corners per soldier. A shader constant, so the soldier lookup
    /// divides by a literal.
    verts: u32,
    /// The bucket this pipeline draws, also a shader constant.
    bucket: u32,
    /// FL_LOD_DEBUG: tint by level in the vertex shader.
    lod_debug: bool,
    /// The bucket samples an atlas.
    atlas: bool,
    /// The bucket's soldiers can stand inside a sun shadow cascade, so
    /// the fragment samples the shadow (`ShadowReceiveLevels`).
    receive: bool,
    /// The pose pass posed the soldiers: the index list holds pose slots
    /// (render_units_gpu.rs).
    pose_pass: bool,
    /// The level plays the clips: a skinned level within
    /// render_units_gpu.rs `SKEL_LODS`, whose soldiers the pose pass posed
    /// by their skeleton. The shader compiles the skinning and not the
    /// part chain (`place`).
    skinned: bool,
    /// Expanded or indexed, and how (render_units_gpu.rs `DrawShape`).
    shape: DrawShape,
}

impl PullPipelineKey {
    /// The depth-only variant a bucket casts its shadow with
    /// (render_units_shadow.rs): no atlas, no level tint, no receive.
    pub(crate) fn shadow(
        mesh: MeshPipelineKey,
        layout: MeshVertexBufferLayoutRef,
        pull_mesh: &PullMeshGpu,
        pose_pass: bool,
    ) -> Self {
        Self {
            mesh,
            layout,
            verts: pull_mesh.count,
            bucket: pull_mesh.bucket as u32,
            lod_debug: false,
            atlas: false,
            receive: false,
            pose_pass,
            skinned: pull_mesh.skinned && pull_mesh.bucket % NUM_LODS < crate::render_units_gpu::SKEL_LODS,
            shape: DrawShape {
                flat_atlas: false,
                flat_light: false,
                light_level: false,
                ..pull_mesh.cast_shape
            },
        }
    }
}

/// Pipeline variant of an instanced bucket.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct UnitMeshKey {
    mesh: MeshPipelineKey,
    /// The bucket samples an atlas.
    atlas: bool,
    /// As `PullPipelineKey::receive`.
    receive: bool,
}

impl UnitMeshKey {
    /// The depth-only variant, as `PullPipelineKey::shadow`.
    pub(crate) fn shadow(mesh: MeshPipelineKey) -> Self {
        Self { mesh, atlas: false, receive: false }
    }
}

/// Only a bucket with an atlas compiles the texture path. It carries
/// more from vertex to fragment, and everything else keeps the plain
/// vertex colour path.
fn atlas_defs(descriptor: &mut RenderPipelineDescriptor, atlas: bool) {
    if atlas {
        descriptor.vertex.shader_defs.push("UNIT_ATLAS".into());
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader_defs.push("UNIT_ATLAS".into());
        }
    }
}

/// Only a bucket whose soldiers can stand in a sun shadow cascade
/// compiles the receive path: the shadow position rides from vertex to
/// fragment and the fragment samples the map. The far levels carry three
/// floats less per vertex, and they are most of the vertices in a wide
/// view (devlog 0147).
fn receive_defs(descriptor: &mut RenderPipelineDescriptor, receive: bool) {
    if receive {
        descriptor.vertex.shader_defs.push("UNIT_SHADOW_RECEIVE".into());
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader_defs.push("UNIT_SHADOW_RECEIVE".into());
        }
    }
}

/// `FL_CENTROID=1`: the blended corner light is read at a sample the
/// triangle covers instead of at the pixel centre (unit_instancing.wgsl
/// `UNIT_CENTROID`), for measuring how much of the distant soldiers' bright
/// specks comes from a triangle smaller than a pixel. Off by default.
/// Every stage and pipeline of the process takes the same value, so it
/// is not part of any pipeline key. Read once, and logged when on.
fn centroid() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::util::env_or("FL_CENTROID", 0_u32) != 0;
        if on {
            bevy::log::info!("unit light read at a covered sample (centroid)");
        }
        on
    })
}

/// The vertex and fragment stages must agree on how the light is
/// interpolated, so both get the UNIT_CENTROID shader def.
fn centroid_defs(descriptor: &mut RenderPipelineDescriptor) {
    if centroid() {
        descriptor.vertex.shader_defs.push("UNIT_CENTROID".into());
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader_defs.push("UNIT_CENTROID".into());
        }
    }
}

impl SpecializedRenderPipeline for CustomPipeline {
    type Key = PullPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        // Same targets, depth and view bindings as the instanced variant.
        let mut descriptor = self
            .mesh_pipeline
            .specialize(key.mesh, &key.layout)
            .expect("unit meshes carry every attribute the mesh pipeline asks for");

        descriptor.vertex.shader = self.shader.clone();
        descriptor.fragment.as_mut().unwrap().shader = self.shader.clone();
        // The shader pulls mesh and soldier from group 3 by vertex index.
        descriptor.vertex.buffers.clear();
        descriptor.vertex.entry_point = Some("vertex_pull".into());
        let defs = &mut descriptor.vertex.shader_defs;
        defs.push("VERTEX_PULL".into());
        defs.push(bevy::shader::ShaderDefVal::UInt("PULL_VERTS".into(), key.verts));
        defs.push(bevy::shader::ShaderDefVal::UInt("PULL_BUCKET".into(), key.bucket));
        if key.lod_debug {
            defs.push("LOD_DEBUG".into());
        }
        if crate::render_units_occlusion::bound_check() {
            defs.push("UNIT_BOUND_CHECK".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("UNIT_BOUND_CHECK".into());
            }
        }
        if key.pose_pass {
            defs.push("UNIT_POSE_READ".into());
            if key.skinned {
                defs.push("UNIT_SKINNED".into());
            }
        }
        if key.shape.group > 0 {
            defs.push("PULL_INDEXED".into());
            defs.push(bevy::shader::ShaderDefVal::UInt("PULL_GROUP".into(), key.shape.group));
            defs.push(bevy::shader::ShaderDefVal::UInt("PULL_GROUP_VERTS".into(), key.shape.verts));
        }
        if key.atlas && key.shape.flat_atlas {
            descriptor.vertex.shader_defs.push("UNIT_ATLAS_FLAT".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("UNIT_ATLAS_FLAT".into());
            }
        }
        if key.shape.flat_light {
            descriptor.vertex.shader_defs.push("UNIT_LIGHT_FLAT".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("UNIT_LIGHT_FLAT".into());
            }
        }
        if key.shape.light_level {
            descriptor.vertex.shader_defs.push("UNIT_LIGHT_LEVEL".into());
        }
        if key.shape.sprite {
            descriptor.vertex.shader_defs.push("UNIT_SPRITE".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("UNIT_SPRITE".into());
                // With MSAA the card writes the samples it covers itself
                // (unit_instancing.wgsl `SpriteFragment`).
                if descriptor.multisample.count > 1 {
                    fragment.shader_defs.push("UNIT_SPRITE_A2C".into());
                    fragment.shader_defs.push(bevy::shader::ShaderDefVal::UInt(
                        "UNIT_SPRITE_SAMPLES".into(),
                        descriptor.multisample.count,
                    ));
                }
            }
        }
        atlas_defs(&mut descriptor, key.atlas);
        receive_defs(&mut descriptor, key.receive);
        centroid_defs(&mut descriptor);
        descriptor.set_layout(3, self.pull_layout.clone());
        descriptor
    }
}

impl SpecializedMeshPipeline for CustomPipeline {
    type Key = UnitMeshKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.mesh_pipeline.specialize(key.mesh, layout)?;

        descriptor.vertex.shader = self.shader.clone();
        descriptor.vertex.buffers.push(VertexBufferLayout {
            array_stride: size_of::<InstanceData>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                // Locations 8-10: clear of bevy's mesh attributes
                // (0 position, 1 normal, 2 uv, 5 vertex color, 6-7 joints).
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 8,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VertexFormat::Float32x4.size(),
                    shader_location: 9,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VertexFormat::Float32x4.size() * 2,
                    shader_location: 10,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VertexFormat::Float32x4.size() * 3,
                    shader_location: 11,
                },
            ],
        });
        descriptor.fragment.as_mut().unwrap().shader = self.shader.clone();
        atlas_defs(&mut descriptor, key.atlas);
        receive_defs(&mut descriptor, key.receive);
        centroid_defs(&mut descriptor);
        descriptor.set_layout(3, self.bucket_layout.clone());
        Ok(descriptor)
    }
}

type DrawCustom = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    SetMeshBindGroup<2>,
    DrawMeshInstanced,
);

pub(crate) struct DrawMeshInstanced;

impl<P: PhaseItem> RenderCommand<P> for DrawMeshInstanced {
    type Param = (
        SRes<RenderAssets<RenderMesh>>,
        SRes<RenderMeshInstances>,
        SRes<MeshAllocator>,
        SRes<GpuUnitBuffers>,
        SRes<SpriteFallenPipelines>,
        SRes<PipelineCache>,
    );
    type ViewQuery = ();
    type ItemQuery = (
        Option<Read<InstanceBuffer>>,
        Option<Read<PulledBucketGpu>>,
        Option<Read<BucketBindGroup>>,
    );

    #[inline]
    fn render<'w>(
        item: &P,
        _view: (),
        bucket: Option<(
            Option<&'w InstanceBuffer>,
            Option<&'w PulledBucketGpu>,
            Option<&'w BucketBindGroup>,
        )>,
        (meshes, render_mesh_instances, mesh_allocator, gpu, fallen_pipelines, pipeline_cache): SystemParamItem<
            'w,
            '_,
            Self::Param,
        >,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        // A borrow check workaround.
        let mesh_allocator = mesh_allocator.into_inner();

        let Some((instance_buffer, pulled, atlas)) = bucket else {
            return RenderCommandResult::Skip;
        };
        // GPU mode: one draw for every soldier in the bucket, a plain draw
        // over every corner or an indexed one over groups of soldiers. The
        // counts come from the indirect buffers the compute pass wrote, no
        // vertex buffers.
        if let Some(pulled) = pulled {
            let Some(alloc) = &gpu.into_inner().alloc else {
                return RenderCommandResult::Skip;
            };
            pass.set_bind_group(3, &pulled.bind_group, &[]);
            match &pulled.index {
                Some(index) => {
                    pass.set_index_buffer(index.slice(..), IndexFormat::Uint32);
                    pass.draw_indexed_indirect(&alloc.indexed_args, pulled.bucket as u64 * 20);
                }
                None => pass.draw_indirect(&alloc.args, pulled.bucket as u64 * 16),
            }
            // FL_SPRITE: after a card bucket's cards, its dying and fallen
            // with the file's last level, from where the cards end on the
            // bucket's list (unit_build.wgsl `finish_sprite`).
            if let Some((group, index)) = &pulled.fallen
                && let Some(id) = fallen_pipelines.into_inner().0[pulled.bucket as usize]
                && let Some(pipeline) = pipeline_cache.into_inner().get_render_pipeline(id)
            {
                let kind = pulled.bucket as usize / NUM_LODS;
                pass.set_render_pipeline(pipeline);
                pass.set_bind_group(3, group, &[]);
                pass.set_index_buffer(index.slice(..), IndexFormat::Uint32);
                pass.draw_indexed_indirect(
                    &alloc.indexed_args,
                    ((crate::render_units_gpu::SPRITE_FALLEN_ARGS + kind) * 20) as u64,
                );
            }
            return RenderCommandResult::Success;
        }

        let Some(mesh_instance) = render_mesh_instances.render_mesh_queue_data(item.main_entity())
        else {
            return RenderCommandResult::Skip;
        };
        let Some(gpu_mesh) = meshes.into_inner().get(mesh_instance.mesh_asset_id()) else {
            return RenderCommandResult::Skip;
        };
        let (Some(instance_buffer), Some(group)) = (instance_buffer, atlas) else {
            return RenderCommandResult::Skip;
        };
        // Most kind-by-level buckets are empty in any one view.
        if instance_buffer.length == 0 {
            return RenderCommandResult::Skip;
        }
        let Some(vertex_buffer_slice) =
            mesh_allocator.mesh_vertex_slice(&mesh_instance.mesh_asset_id())
        else {
            return RenderCommandResult::Skip;
        };

        pass.set_bind_group(3, &group.bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buffer_slice.buffer.slice(..));
        pass.set_vertex_buffer(1, instance_buffer.buffer.slice(..));

        match &gpu_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(index_buffer_slice) =
                    mesh_allocator.mesh_index_slice(&mesh_instance.mesh_asset_id())
                else {
                    return RenderCommandResult::Skip;
                };

                pass.set_index_buffer(index_buffer_slice.buffer.slice(..), *index_format);
                pass.draw_indexed(
                    index_buffer_slice.range.start..(index_buffer_slice.range.start + count),
                    vertex_buffer_slice.range.start as i32,
                    0..instance_buffer.length as u32,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vertex_buffer_slice.range, 0..instance_buffer.length as u32);
            }
        }
        RenderCommandResult::Success
    }
}
