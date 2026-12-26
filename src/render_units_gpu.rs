//! Unit render data built on the GPU (docs/plans/gpu-render-data-item2.md).
//!
//! The CPU packs one compact snapshot per soldier once per sim tick and
//! hands it to the render world by swapping buffers. Every frame a compute
//! pass (`shaders/unit_build.wgsl`) does what `sync_instance_data` does on
//! the CPU: interpolate, cull, pick the detail level, run the pose
//! smoothers, write the 64 byte instance record and append the soldier to
//! his kind-by-level index list. The list counts become indirect draw
//! arguments and each bucket draws with one pulled draw: indexed over its
//! level's welded vertices, a group of soldiers per instance (`weld`).
//!
//! A third pass (`shaders/unit_pose_pass.wgsl`) then poses every drawn
//! soldier once, so each corner of his mesh only reads his pose and places
//! itself, instead of working the gait, the joints and the bow out again
//! for every corner. `FL_POSE_PASS=0` poses per corner, for A/B runs.
//!
//! This is the default path. `FL_GPU_SYNC=0` keeps the CPU path in
//! render_units.rs, which stays complete as the A/B and the fallback.

use bevy::asset::{RenderAssetUsages, embedded_asset, load_embedded_asset};
use bevy::core_pipeline::{Core3d, Core3dSystems};
use bevy::diagnostic::FrameCount;
use bevy::math::primitives::ViewFrustum;
use bevy::prelude::*;
use bevy::render::{
    Extract, ExtractSchedule, MainWorld, Render, RenderApp, RenderStartup, RenderSystems,
    diagnostic::RecordDiagnostics,
    gpu_readback::{Readback, ReadbackComplete},
    render_asset::RenderAssets,
    render_resource::*,
    globals::{GlobalsBuffer, GlobalsUniform},
    renderer::{RenderAdapter, RenderContext, RenderDevice, RenderQueue},
    storage::{GpuShaderBuffer, ShaderBuffer},
    sync_world::RenderEntity,
    texture::GpuImage,
};
use bytemuck::{Pod, Zeroable};

use crate::render_units::{
    BAND_FIGHTING, BOW_FALL_S, BOW_RISE_S, BOW_WALK_MS, CELEBRATE_BASE, CORPSE_CAP, CULL_RADIUS,
    Corpses, CustomPipeline, ExtractedAtlas, FOLLOW_BASE, FOLLOW_S, FOLLOW_SPAN, HOLD_S,
    ExtractedBucket, InstanceBucket, InstanceData, LodBands, LodConfig, NUM_BUCKETS, NUM_LODS,
    RANGED_BASE, RELEASE_S, RELOAD_S, REWIND_S, RenderCounts, RigBuffer, STEP_SETTLE_S, SYNC_CHUNK, UnitRig,
    celebrate_progress,
    shadow_level, stance_tier, wall_signal,
};
use crate::render_units_shadow::{CAST_LODS, unit_shadows};
use crate::units::Units;
use crate::unit_types::NUM_KINDS;

/// Whether the GPU path is on. Decided once at startup from `FL_GPU_SYNC`
/// and the device's capabilities (`GpuUnitRenderPlugin::finish`).
#[derive(Resource, Clone, Copy)]
pub struct GpuSyncConfig {
    pub enabled: bool,
    /// FL_GPU_CHECK=1: the CPU sweep runs too and its per-bucket counts
    /// are compared with the GPU's on the same frame.
    pub check: bool,
    /// The pose pass poses each drawn soldier once. `FL_POSE_PASS=0`: each
    /// corner poses itself.
    pub pose_pass: bool,
}

pub fn gpu_sync(cfg: Res<GpuSyncConfig>) -> bool {
    cfg.enabled
}

/// The CPU sweep runs on the CPU path, and next to the GPU path in check mode.
pub fn cpu_sweep(cfg: Res<GpuSyncConfig>) -> bool {
    !cfg.enabled || cfg.check
}

/// Sun shadow cascades the build fills caster lists for, Bevy's maximum.
pub const MAX_CASCADES: usize = bevy::pbr::MAX_CASCADES_PER_LIGHT;

/// Unit kinds the build and pose shaders have room for (unit_build.wgsl,
/// unit_pose_pass.wgsl): their uniforms, counters and draw arguments are
/// laid out for this many, and the kinds in `unit_types::TYPES` use the
/// first of them.
pub const MAX_KINDS: usize = 8;
const _: () = assert!(NUM_KINDS <= MAX_KINDS);

/// Vec4s of a per-kind uniform value: a uniform array's elements are 16
/// bytes apart, so the kinds go four to a vec4 (`set_kind_u32`).
pub const MAX_KIND_VEC4S: usize = MAX_KINDS / 4;
const _: () = assert!(MAX_KINDS.is_multiple_of(4));

/// Camera buckets the shaders have room for, kind * NUM_LODS + level.
pub const MAX_BUCKETS: usize = MAX_KINDS * NUM_LODS;

/// Caster lists the shaders have room for: cascade * MAX_KINDS + kind.
pub const MAX_CASTER_LISTS: usize = MAX_CASCADES * MAX_KINDS;

/// The caster list of a cascade and a kind, as the build counts it and
/// packs its uniform entries (unit_build.wgsl `append_casters`).
pub const fn caster_list(cascade: usize, kind: usize) -> usize {
    cascade * MAX_KINDS + kind
}

/// The draw arguments of a cascade's caster list for a kind, in both the
/// expanded and the indexed argument buffers: after the camera's buckets.
pub const fn caster_arg(cascade: usize, kind: usize) -> usize {
    MAX_BUCKETS + caster_list(cascade, kind)
}

/// The selection rings' draw arguments, after the camera's buckets and
/// the caster lists (selection_rings.rs).
pub const RING_ARG: usize = MAX_BUCKETS + MAX_CASTER_LISTS;

/// Indirect draw arguments: the camera's buckets, the caster lists, the
/// selection rings.
pub const DRAW_ARGS: usize = RING_ARG + 1;

/// The pose pass's dispatch arguments, one per kind, after the draws'.
const POSE_ARG: usize = DRAW_ARGS;

/// Indexed draw arguments: the camera's buckets, then the caster lists.
const INDEXED_ARGS: usize = MAX_BUCKETS + MAX_CASTER_LISTS;

/// `FL_SPRITE`: per kind, the indexed draw of the dying and the fallen at
/// a card bucket's level, after the caster lists' (unit_build.wgsl
/// `finish_sprite`).
pub(crate) const SPRITE_FALLEN_ARGS: usize = INDEXED_ARGS;

/// Depth bins of each camera bucket's list (unit_build.wgsl `queue_draw`).
const DEPTH_BINS: usize = 128;

/// The squared camera distances the bins cover, as a power of two: 1 m to
/// 4096 m, past which every soldier shares the last bin.
const DEPTH_BIN_SPAN: f32 = 24.0;

/// Build counters (`counts` in unit_build.wgsl), each the first word of its
/// run: per bucket the soldiers, per bucket the fallen, the caster lists,
/// the ring count, the near pose slots taken per kind, per bucket its depth
/// bins, the far levels' pose slots per kind, per bucket the soldiers the
/// occlusion test hid, per held level the soldiers drawn a level coarser,
/// then the soldiers the rule sent coarser or back.
const FALLEN_COUNTER: usize = MAX_BUCKETS;
const CASTER_COUNTER: usize = FALLEN_COUNTER + MAX_BUCKETS;
const RING_COUNTER: usize = CASTER_COUNTER + MAX_CASTER_LISTS;
pub(crate) const POSE_COUNTER: usize = RING_COUNTER + 1;
const BIN_COUNTER: usize = POSE_COUNTER + MAX_KINDS;
const POSE_FAR_COUNTER: usize = BIN_COUNTER + MAX_BUCKETS * DEPTH_BINS;
const HIDDEN_COUNTER: usize = POSE_FAR_COUNTER + MAX_KINDS;
const COARSER_COUNTER: usize = HIDDEN_COUNTER + MAX_BUCKETS;
const FLIP_COUNTER: usize = COARSER_COUNTER + MAX_BUCKETS;
pub(crate) const COUNTERS: usize = FLIP_COUNTER + 1;

/// The counts readback (`readback` in unit_build.wgsl), each the first word
/// of its run: per bucket the soldiers, per bucket the fallen, four words
/// (the frame stamp, the soldier count, 1 if the occlusion test ran, one
/// spare), the caster list counts, per bucket the soldiers the occlusion
/// test hid, per bucket of their held level the soldiers drawn a level
/// coarser (`FL_LOD_HIDDEN`), then the soldiers the rule sent coarser or
/// back that frame. A kind's buckets are the first `NUM_BUCKETS` of a run.
const RB_FALLEN: usize = MAX_BUCKETS;
const RB_META: usize = RB_FALLEN + MAX_BUCKETS;
const RB_CASTERS: usize = RB_META + 4;
const RB_HIDDEN: usize = RB_CASTERS + MAX_CASTER_LISTS;
const RB_COARSER: usize = RB_HIDDEN + MAX_BUCKETS;
const RB_FLIPS: usize = RB_COARSER + MAX_BUCKETS;
const READBACK_WORDS: usize = RB_FLIPS + 1;

/// Storage buffers the build pass binds (`init_gpu_unit_pipelines`), more
/// than any other unit pass. A device that allows fewer per stage keeps the
/// CPU path.
const STORAGE_BUFFERS: u32 = 11;

/// Pose slots (four floats each) per soldier of a kind without a bow rig
/// and of one with it (`POSE_SLOTS` and `POSE_SLOTS_BOW` in
/// shaders/unit_pose.wgsl). A skinned kind has one more per joint after
/// its part pose.
const POSE_SLOTS: u32 = 17;
const POSE_SLOTS_BOW: u32 = 46;

/// The levels a skinned kind poses by its skeleton and draws skinned: L0
/// and L1, where a soldier stands 12 px or taller (render_units.rs
/// `LOD_PX_PER_M`). Below that the clips' motion is under a pixel, and
/// the soldier poses and draws by his parts as a kind without a skeleton
/// does, so the nine soldiers in ten that are far cost what they cost
/// without clips. The shadows draw the far levels, so they draw by parts
/// at every distance, and a near soldier's pose holds his part pose too.
pub(crate) const SKEL_LODS: usize = 2;

/// Bytes of one set of per-bucket list entries in the bucket table: the
/// camera's set, then one per cascade. A pulled draw binds one set, at a
/// multiple of the storage offset alignment every device allows.
const BUCKET_SET_BYTES: u64 = (MAX_BUCKETS * 16) as u64;

/// Bytes of one soldier's smoothing state (`Smooth` in unit_build.wgsl).
pub(crate) const SMOOTH_BYTES: usize = 60;

/// Per-tick snapshot of one soldier, 56 bytes, every field exact. All
/// scalars, so the WGSL struct (`Soldier` in unit_build.wgsl) has the same
/// stride. `prev` rides along on purpose: the death sweep swap-removes
/// soldiers, so a previous position kept GPU-side by index would streak
/// swapped soldiers across the field for one tick.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct GpuSoldier {
    pub(crate) pos: [f32; 3],
    prev: [f32; 3],
    yaw: f32,
    yaw_prev: f32,
    /// kind | knife << 7 | swing << 8 | swing_t << 16 | flash << 24: an
    /// archer's knife out (sim/soldier/mod.rs SIGHT_KNIFE) in the kind byte's
    /// top bit.
    pub(crate) a: u32,
    /// group | death_t << 24
    pub(crate) b: u32,
    /// rgb = base color, a = the stable anim seed.
    color: [f32; 4],
}

/// Per-regiment pose signals for one frame (`Regiment` in unit_build.wgsl).
#[derive(Clone, Copy, Pod, Zeroable, Default)]
#[repr(C)]
pub struct RegimentRecord {
    stance: f32,
    celebrate: f32,
    walled: f32,
    flags: u32,
}

const REG_BROKEN: u32 = 1;
/// Selected and able to take orders: rings in the selection colour.
const REG_SELECTED: u32 = 2;
/// The enemy regiment under the cursor: red rings, the attack preview.
const REG_HOVERED: u32 = 4;
/// The player's own regiment under the cursor or its card: faint rings.
const REG_HOVER_OWN: u32 = 8;

/// A value per kind in a uniform, four kinds to a vec4: kind k is lane
/// `k & 3` of element `k >> 2`.
type KindU32 = [UVec4; MAX_KIND_VEC4S];
pub(crate) type KindF32 = [Vec4; MAX_KIND_VEC4S];

/// A value per caster list in a uniform, packed as `KindU32` is: list
/// `caster_list(cascade, kind)` is lane `list & 3` of element `list >> 2`.
type CasterU32 = [UVec4; MAX_CASTER_LISTS / 4];

/// Set kind `k`'s lane of a per-kind uniform value.
fn set_kind_u32(v: &mut KindU32, k: usize, val: u32) {
    v[k >> 2][k & 3] = val;
}

fn set_kind_f32(v: &mut KindF32, k: usize, val: f32) {
    v[k >> 2][k & 3] = val;
}

/// A per-kind uniform value from each kind of `unit_types::TYPES`; the
/// lanes past them are 0.
fn kinds_u32(of: impl Fn(usize) -> u32) -> KindU32 {
    let mut v = KindU32::default();
    for k in 0..NUM_KINDS {
        set_kind_u32(&mut v, k, of(k));
    }
    v
}

pub(crate) fn kinds_f32(of: impl Fn(usize) -> f32) -> KindF32 {
    let mut v = KindF32::default();
    for k in 0..NUM_KINDS {
        set_kind_f32(&mut v, k, of(k));
    }
    v
}

/// A per-caster-list uniform value from each cascade and kind of
/// `unit_types::TYPES`; the lanes past them are 0.
fn casters_u32(of: impl Fn(usize, usize) -> u32) -> CasterU32 {
    let mut v = CasterU32::default();
    for c in 0..MAX_CASCADES {
        for k in 0..NUM_KINDS {
            let list = caster_list(c, k);
            v[list >> 2][list & 3] = of(c, k);
        }
    }
    v
}

/// The compute pass uniform (`Params` in unit_build.wgsl, same field order).
#[derive(ShaderType, Clone, Copy, Zeroable)]
pub struct BuildParams {
    planes: [Vec4; 6],
    cam_pos: Vec3,
    alpha: f32,
    k_walk: f32,
    k_band: f32,
    k_wall: f32,
    inv_dt: f32,
    n: u32,
    n_regs: u32,
    cull: u32,
    corpse_base: u32,
    corpse_len: KindU32,
    corpse_cap: u32,
    /// The frame this pass belongs to, stamped into the readback.
    frame: u32,
    /// Seconds since the last frame, for the gait phase and the attack.
    dt: f32,
    /// render_units.rs BAND_FIGHTING.
    fighting: f32,
    /// [kind * 3 + set]: set 0 fine, 1 coarse, 2 plain.
    bands: [Vec4; MAX_KINDS * 3],
    windup: KindF32,
    /// Per kind: its cut's wind-up ticks (0 without a cut), and the
    /// seconds the cut takes to come back.
    cut_windup: KindF32,
    cut_return: KindF32,
    /// Per kind, the step clips left, right, forward and backward: the
    /// ground one play covers in metres (0 without the clip, and for left
    /// and right with `FL_STEP_SIDE=0`), and its length in seconds.
    step_travel: [Vec4; MAX_KINDS],
    step_len: [Vec4; MAX_KINDS],
    /// Per kind, the half steps to the left and to the right: x and y the
    /// ground one play covers (0 without the clip, with `FL_STEP_HALF=0` or
    /// with `FL_STEP_SIDE=0`), z and w its length in seconds.
    step_half: [Vec4; MAX_KINDS],
    /// soldier/steer.rs STEP_FACE_SPEED, render_units.rs STEP_SETTLE_S.
    steps: Vec4,
    /// draw_ticks, death_ticks, hit_stagger_ticks, celebrate_base
    consts: Vec4,
    /// FOLLOW_S, FOLLOW_BASE, FOLLOW_SPAN, REWIND_S (render_units.rs).
    attack: Vec4,
    /// RELEASE_S, RELOAD_S, HOLD_S, BOW_WALK_MS (render_units.rs).
    shot: Vec4,
    /// BOW_RISE_S, BOW_FALL_S, CANCEL_TICKS, RANGED_BASE.
    bow: Vec4,
    /// The block's raise, hold and whole length in ticks (sim/damage.rs
    /// BLOCK_*) and TWITCH_TICKS; the parry's raise, hold and length, and
    /// in w which kinds have the clips: bit 2k the block of kind k, bit
    /// 2k + 1 his parry. A kind without the clip shows the twitch instead.
    guard: Vec4,
    parry: Vec4,
    /// x = first index slot of the bucket, y = mesh corners per soldier,
    /// w = soldiers per instance of its indexed draw (0: expanded).
    buckets: [UVec4; MAX_BUCKETS],
    /// The camera's forward axis, for view depth.
    cam_fwd: Vec4,
    /// Where a soldier's shadow can fall: xz = the centre of the ground his
    /// cull sphere shades, from his position, w = its radius.
    shadow_reach: Vec4,
    /// The view depths each cascade is sampled at, blend band included.
    cascade_near: Vec4,
    cascade_far: Vec4,
    /// Per caster list: its first slot in the index list.
    shadow_lists: CasterU32,
    /// Per caster list: corners per soldier of the level he casts with.
    shadow_corners: CasterU32,
    /// Cascades the build fills, 0 with shadows off.
    n_cascades: u32,
    /// render_units_shadow.rs CAST_LODS.
    cast_lods: u32,
    /// The first slot of the ring list in the index list.
    ring_base: u32,
    /// Per kind: the first entry of its region of the pose sources.
    pose_src_base: KindU32,
    /// Per kind: the slots in its region of the pose sources and of its
    /// pose buffer.
    pose_cap: KindU32,
    /// 1 with the pose pass on.
    pose_pass: u32,
    /// Per caster list: soldiers per instance of the level he casts with
    /// (0: expanded).
    shadow_groups: CasterU32,
    /// Depth bins per unit of log2 of the squared camera distance, 0 to
    /// keep every soldier in one bin.
    order: f32,
    /// The occlusion test (render_units_occlusion.rs): x the mode (0 off,
    /// 1 cull, 2 count), y the pyramid levels it reads, 0 to skip it this
    /// frame, z 1 on a camera cut, w the `FL_OCCLUDE_CHECK` level (1 marks
    /// the hidden in count mode, 2 every soldier the test reads).
    occlude: UVec4,
    /// The camera's `clip_from_world` the pyramid was drawn with, last
    /// frame's, and its viewport in pixels: x, y, width, height.
    occlude_clip: Mat4,
    occlude_view: Vec4,
    /// Per kind, the box the test projects (render_units_occlusion.rs
    /// `BOUNDS`): forward, back, sideways, up, standing and then dying or
    /// fallen, and how far down each reaches.
    bound_live: [Vec4; MAX_KINDS],
    bound_fall: [Vec4; MAX_KINDS],
    bound_down_live: KindF32,
    bound_down_fall: KindF32,
    /// `FL_LOD_HIDDEN` (render_units_occlusion.rs): x the mode, y the hold,
    /// w the frames since the last frame the test read a pyramid (the step
    /// of each man's count). z bit 0 under `FL_FALLEN_FAR`, bits 1 and 2 the
    /// `FL_FALLEN_COARSE` mode (render_units.rs `fallen_far`,
    /// `fallen_coarse`).
    lod_hidden: UVec4,
    /// The body box: x its half-width, y its top above his feet, z its
    /// bottom above his feet, in metres.
    body_box: Vec4,
    /// Per kind, half the standing height: the feet lie that far below the
    /// record position (unit_glb.rs drops the model so).
    half_height: KindF32,
    /// The box a settled body is tested with (render_units_occlusion.rs
    /// `SETTLED`), two entries per kind and way he fell: forward, back,
    /// right, left, then up and down.
    bound_settled: [Vec4; MAX_KINDS * 4 * 2],
    /// `FL_SPRITE`: x 1 when the last level of any kind is a card, y 1
    /// when the cards cast (`FL_SPRITE_SHADOW`). Then per kind, the dying
    /// and fallen draw at that level (`PullMesh::fallen`): the corners per
    /// soldier of its index list, the soldiers per instance and the
    /// vertices per soldier; and the level a card that casts is posed for,
    /// the finest any cascade casts the kind with, so his pose serves each.
    sprite: UVec4,
    sprite_corners: KindU32,
    sprite_groups: KindU32,
    sprite_verts: KindU32,
    sprite_cast_lod: KindU32,
}

/// Every field 0 but the pyramid's camera, the identity. (An array of 64
/// has no `Default` of its own.)
impl Default for BuildParams {
    fn default() -> Self {
        Self { occlude_clip: Mat4::IDENTITY, ..Zeroable::zeroed() }
    }
}

/// The pose pass uniform (`Params` in unit_pose_pass.wgsl).
#[derive(ShaderType, Clone, Copy, Default)]
struct PoseParams {
    src_base: KindU32,
    stride: KindU32,
    cap: KindU32,
    /// Per kind, how a man drawn at the last level is posed
    /// (`pose_body_mode`): 0 in full, 1 for his body alone, 2 for his body
    /// alone with every slot it leaves out filled with 1e30. Not 0 only
    /// where the kind's last level is all body (`PullMeshGpu::body_only`).
    body: KindU32,
}

/// A man whose pose source level is the last one casts no shadow, so his
/// pose is read only by the last level's mesh (unit_pose.wgsl
/// `pose_write`).
const _: () = assert!(CAST_LODS < NUM_LODS - 1, "a man drawn at the last level casts no shadow");

/// `FL_POSE_BODY`: 1 (the default) poses a man drawn at a body-only last
/// level for his body alone, 0 poses him in full, 2 as 1 with the slots
/// it leaves out filled with 1e30, to show any corner that reads one.
/// Read once.
fn pose_body_mode() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| crate::util::env_or("FL_POSE_BODY", 1_u32).min(2))
}

// The numbers unit_build.wgsl and unit_pose_pass.wgsl are written with.
const _: () = assert!(MAX_KINDS == 8, "the shaders pack per-kind values in two vec4s");
const _: () = assert!(MAX_BUCKETS == 32, "unit_build.wgsl sizes its counters for 32 buckets");
const _: () = assert!(MAX_CASCADES == 4, "unit_build.wgsl sizes its cascades for 4");
const _: () = assert!(MAX_CASTER_LISTS == 32, "unit_build.wgsl has 32 caster lists");
const _: () = assert!(DEPTH_BINS == 128, "unit_build.wgsl has 128 depth bins per bucket");
const _: () = assert!(RING_COUNTER == 96, "unit_build.wgsl RING_COUNTER");
const _: () = assert!(POSE_COUNTER == 97, "unit_build.wgsl and unit_pose_pass.wgsl POSE_COUNTER");
const _: () = assert!(BIN_COUNTER == 105, "unit_build.wgsl BIN_COUNTER");
const _: () = assert!(POSE_FAR_COUNTER == 4201, "unit_build.wgsl and unit_pose_pass.wgsl POSE_FAR_COUNTER");
const _: () = assert!(HIDDEN_COUNTER == 4209, "unit_build.wgsl HIDDEN_COUNTER");
const _: () = assert!(COARSER_COUNTER == 4241, "unit_build.wgsl COARSER_COUNTER");
const _: () = assert!(FLIP_COUNTER == 4273, "unit_build.wgsl FLIP_COUNTER");
const _: () = assert!(COUNTERS == 4274, "unit_build.wgsl sizes `counts` for 4274");
const _: () = assert!(RING_ARG == 64, "unit_build.wgsl RING_ARG");
const _: () = assert!(POSE_ARG == 65, "unit_build.wgsl POSE_ARG");
const _: () = assert!(DRAW_ARGS + MAX_KINDS == 73, "unit_build.wgsl sizes `args` for 73");
const _: () = assert!(SPRITE_FALLEN_ARGS == 64, "unit_build.wgsl `finish_sprite`");
const _: () = assert!((INDEXED_ARGS + MAX_KINDS) * 5 == 360, "unit_build.wgsl sizes `indexed_args` for 360");
const _: () = assert!(RB_META == 64 && RB_CASTERS == 68, "unit_build.wgsl `finalize`");
const _: () = assert!(RB_HIDDEN == 100 && RB_COARSER == 132 && RB_FLIPS == 164, "unit_build.wgsl `finalize`");
const _: () = assert!(READBACK_WORDS == 165, "unit_build.wgsl sizes `readback` for 165");
// A pulled draw binds one set of the bucket table at a dynamic offset.
const _: () = assert!(BUCKET_SET_BYTES.is_multiple_of(256), "a set starts at a multiple of the storage offset alignment");

/// The soldier snapshot on the main world side. `records` is double
/// buffered against the render world: extract swaps the two, so the
/// handoff is a pointer exchange.
#[derive(Resource, Default)]
pub struct SoldierSnapshot {
    pub records: Vec<GpuSoldier>,
    pub n: u32,
    pub kind_counts: [u32; NUM_KINDS],
    /// A new snapshot waits for extract.
    pub fresh: bool,
    pub pack_ms: f32,
}

/// The per-frame inputs of the compute pass, main world side.
#[derive(Resource, Default)]
pub struct GpuFrameInput {
    pub params: BuildParams,
    pub regiments: Vec<RegimentRecord>,
    pub lod_debug: bool,
    /// Per cascade and kind: the detail level soldiers cast with.
    pub shadow_levels: [[u32; NUM_KINDS]; MAX_CASCADES],
    /// The occlusion test's depth pyramid is built after this frame's
    /// opaque pass (`OcclusionProbe`).
    pub build_pyramid: bool,
}

/// Whether the occlusion test pays for its depth pyramid, main world side.
/// While the last test saved fewer vertex runs than the pyramid costs (the
/// soldiers it hid, and those `FL_LOD_HIDDEN` drew a level coarser), the
/// pyramid is built only every `PROBE_EVERY` frames and the test runs on
/// the frame after: a probe. Once a probe saves more, it is built every
/// frame. Seen from above, each rank's heads stand higher on screen than
/// the rank in front, so an army hides almost none of itself, and there the
/// probes cost a sixteenth of the pass. Cull mode only: count mode and the
/// checks build it every frame.
#[derive(Resource, Default)]
pub struct OcclusionProbe {
    /// The last test hid enough: build every frame.
    active: bool,
    /// Frames since the pyramid was last built.
    since: u32,
    /// Frames since the last frame the test could read a pyramid, and
    /// whether this frame's predecessor built one.
    since_test: u32,
    built_last: bool,
}

/// Frames the main world asked for the depth pyramid and frames it built
/// the frame parameters, since the overlay's last log line.
pub static PYRAMID_FRAMES: [std::sync::atomic::AtomicU32; 2] =
    [std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0)];

/// Frames between probes.
const PROBE_EVERY: u32 = 16;

/// The vertex runs a test must hide to keep the pyramid every frame: the
/// pyramid pass costs 0.12 to 0.14 ms at 2560x1360 and the unit draw 44 ps
/// a run, both on an RTX 3090.
const PROBE_RUNS: f32 = 3.0e6;

/// `FL_SPRITE`: what drawing a hidden card costs, in the probe's vertex
/// runs. Measured at the ground view with the cards from 200 m, where the
/// test was off and about 163,000 hidden men drew as cards: the unit pass
/// took 0.22 ms more than with the cards from 250 m, where the test hid
/// them, about 1.35 ns a card, 31 runs at 44 ps. Its six corners alone
/// would count it as 6, under the share of the pass it takes.
const CARD_RUNS: f32 = 31.0;

/// The columns a snapshot record is packed from: the live ones, or the
/// tick job's shared copies of them.
pub(crate) struct PackColumns<'a> {
    pub pos: &'a [Vec3],
    pub pos_prev: &'a [Vec3],
    pub yaw: &'a [f32],
    pub yaw_prev: &'a [f32],
    pub kind: &'a [u8],
    pub swing: &'a [u8],
    pub swing_t: &'a [u8],
    pub flash: &'a [u8],
    pub group: &'a [u32],
    pub death_t: &'a [u8],
    pub sight: &'a [u16],
    pub color: &'a [[f32; 4]],
}

impl<'a> PackColumns<'a> {
    fn of(units: &'a Units) -> Self {
        Self {
            pos: &units.pos,
            pos_prev: &units.pos_prev,
            yaw: &units.yaw,
            yaw_prev: &units.yaw_prev,
            kind: &units.kind,
            swing: &units.swing,
            swing_t: &units.swing_t,
            flash: &units.flash,
            group: &units.group,
            death_t: &units.death_t,
            sight: &units.sight,
            color: &units.color,
        }
    }
}

/// The snapshot the tick job packs, first thing, from the columns it was
/// kicked with (sim/mod.rs `run_tick_job`). Those are the columns the frame
/// would pack after Update: nothing writes a column the record reads
/// between the kick and then, only deployment moves soldiers, and it
/// freezes the sim. So the job packs on the sim's pool while the frame
/// runs its Update, instead of the frame packing 11 MB at 200k after it.
#[derive(Default)]
pub struct SnapshotSlot {
    packed: std::sync::Mutex<PackedSnapshot>,
    ready: std::sync::Condvar,
}

#[derive(Default)]
struct PackedSnapshot {
    /// `Units::generation` and the tick of the job that packed `records`.
    key: Option<(u64, u32)>,
    records: Vec<GpuSoldier>,
    kind_counts: [u32; NUM_KINDS],
}

impl SnapshotSlot {
    /// Pack the records on the sim's pool and hand them over under `key`.
    pub(crate) fn pack(&self, key: (u64, u32), columns: &PackColumns, flash: bool) {
        let mut records = std::mem::take(&mut self.packed.lock().unwrap().records);
        let n = columns.pos.len();
        records.resize(n, GpuSoldier::zeroed());
        let chunk_counts: Vec<[u32; NUM_KINDS]> = crate::util::sim_scope(|scope| {
            for (ci, out) in records.chunks_mut(SYNC_CHUNK).enumerate() {
                scope.spawn(async move { pack_chunk(columns, ci * SYNC_CHUNK, out, flash) });
            }
        });
        let mut packed = self.packed.lock().unwrap();
        packed.records = records;
        packed.kind_counts = sum_kind_counts(chunk_counts);
        packed.key = Some(key);
        self.ready.notify_all();
    }
}

/// The tick job's snapshot, main world side: the slot the job packs into,
/// and the key and `Units` change tick of the kick that asked for it. GPU
/// path only.
#[derive(Resource, Default)]
pub struct SnapshotHandoff {
    slot: std::sync::Arc<SnapshotSlot>,
    due: Option<((u64, u32), bevy::ecs::change_detection::Tick)>,
}

impl SnapshotHandoff {
    /// A job is kicked under `key` with the columns as of change tick
    /// `columns`: it packs into the returned slot.
    pub(crate) fn expect(
        &mut self,
        key: (u64, u32),
        columns: bevy::ecs::change_detection::Tick,
    ) -> std::sync::Arc<SnapshotSlot> {
        self.due = Some((key, columns));
        self.slot.clone()
    }
}

/// The longest the frame waits for the job's snapshot before packing its
/// own. The job packs before anything else, within about 1 ms of the kick,
/// and the frame asks after its Update, so it is normally there already.
/// It can be later while Bevy compiles render pipelines on the same pool,
/// in the first second of a battle.
const SNAPSHOT_WAIT: std::time::Duration = std::time::Duration::from_millis(5);

/// The tick job packs the render snapshot. Read once: `FL_JOB_PACK=0`
/// packs it on the frame, for A/B runs.
pub(crate) fn job_packs_snapshot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_JOB_PACK", 1_u32) != 0)
}

/// The snapshot of the live soldier columns, whenever `Units` changed:
/// taken from the tick job when one was kicked this frame with the columns
/// as they are now, else packed here, in parallel on the compute pool. Runs
/// after every writer of the columns (the fixed loop, the deployment drag),
/// so frames without a tick pack nothing.
fn pack_soldier_snapshot(
    units: Res<Units>,
    settings: Res<crate::settings::Settings>,
    mut snap: ResMut<SoldierSnapshot>,
    handoff: Option<ResMut<SnapshotHandoff>>,
) {
    let due = handoff.and_then(|mut h| Some((h.due.take()?, h.slot.clone())));
    if !units.is_changed() {
        return;
    }
    let _frame_log = crate::frame_log::time_pack();
    let t0 = std::time::Instant::now();
    if let Some(((key, columns), slot)) = due
        && units.last_changed() == columns
    {
        let mut packed = slot.packed.lock().unwrap();
        while packed.key != Some(key) {
            let (guard, wait) = slot.ready.wait_timeout(packed, SNAPSHOT_WAIT).unwrap();
            packed = guard;
            if wait.timed_out() {
                debug!("the tick job's snapshot is late: packed on the frame instead");
                break;
            }
        }
        if packed.key == Some(key) {
            std::mem::swap(&mut packed.records, &mut snap.records);
            snap.n = snap.records.len() as u32;
            snap.kind_counts = packed.kind_counts;
            snap.fresh = true;
            snap.pack_ms = t0.elapsed().as_secs_f32() * 1000.0;
            return;
        }
    }
    // The Hit flash setting: off packs every flash as zero.
    let flash = settings.interface.hit_flash;
    let n = units.len();
    snap.records.resize(n, GpuSoldier::zeroed());
    let columns = PackColumns::of(&units);
    let columns = &columns;
    let records = &mut snap.records;
    let chunk_counts: Vec<[u32; NUM_KINDS]> = bevy::tasks::ComputeTaskPool::get().scope(|scope| {
        for (ci, out) in records.chunks_mut(SYNC_CHUNK).enumerate() {
            scope.spawn(async move { pack_chunk(columns, ci * SYNC_CHUNK, out, flash) });
        }
    });
    snap.n = n as u32;
    snap.kind_counts = sum_kind_counts(chunk_counts);
    snap.fresh = true;
    snap.pack_ms = t0.elapsed().as_secs_f32() * 1000.0;
}

fn sum_kind_counts(chunk_counts: Vec<[u32; NUM_KINDS]>) -> [u32; NUM_KINDS] {
    let mut kind_counts = [0u32; NUM_KINDS];
    for counts in chunk_counts {
        for (total, c) in kind_counts.iter_mut().zip(counts) {
            *total += c;
        }
    }
    kind_counts
}

fn pack_chunk(c: &PackColumns, start: usize, out: &mut [GpuSoldier], flash: bool) -> [u32; NUM_KINDS] {
    let mut kind_counts = [0u32; NUM_KINDS];
    for (j, rec) in out.iter_mut().enumerate() {
        let i = start + j;
        let kind = c.kind[i] as u32;
        kind_counts[kind as usize] += 1;
        let group = c.group[i];
        debug_assert!(group < 1 << 24, "regiment index must fit 24 bits");
        *rec = GpuSoldier {
            pos: c.pos[i].to_array(),
            prev: c.pos_prev[i].to_array(),
            yaw: c.yaw[i],
            yaw_prev: c.yaw_prev[i],
            a: kind
                | ((c.sight[i] & crate::sim::soldier::SIGHT_KNIFE != 0) as u32) << 7
                | (c.swing[i] as u32) << 8
                | (c.swing_t[i] as u32) << 16
                // A twitch code (16 up) is a pose, not a flash: it packs
                // whatever the setting says.
                | if flash || c.flash[i] >= 16 { (c.flash[i] as u32) << 24 } else { 0 },
            b: (group & 0x00ff_ffff) | (c.death_t[i] as u32) << 24,
            color: c.color[i],
        };
    }
    kind_counts
}

/// The per-frame parameters: camera, clock, level bands, one record per
/// regiment. This is the top of `sync_instance_data` without the per
/// soldier sweep.
#[allow(clippy::too_many_arguments, clippy::type_complexity)] // bevy system params
fn build_frame_params(
    units: Res<Units>,
    selection: Res<crate::orders::Selection>,
    (hover, settings, rigs): (
        Res<crate::orders::Hover>,
        Res<crate::settings::Settings>,
        Query<(&InstanceBucket, &UnitRig)>,
    ),
    groups: Res<crate::orders::Groups>,
    time: Res<Time>,
    (fixed_time, shots, video): (
        Res<Time<Fixed>>,
        Option<Res<crate::shots::Shots>>,
        Option<Res<crate::video::Video>>,
    ),
    lod_cfg: Res<LodConfig>,
    camera: Query<(Entity, &Camera, &Projection, &Transform), With<Camera3d>>,
    lights: Query<(
        &DirectionalLight,
        &GlobalTransform,
        &bevy::light::CascadeShadowConfig,
        &bevy::light::Cascades,
    )>,
    snap: Res<SoldierSnapshot>,
    mut frame: ResMut<GpuFrameInput>,
    mut counts: ResMut<RenderCounts>,
    mut no_cull: Local<Option<bool>>,
    frame_count: Res<FrameCount>,
    (mut logged, rts, mut last_rts, terrain, mut probe): (
        Local<[Option<[u32; NUM_KINDS]>; MAX_CASCADES]>,
        Query<&crate::camera::RtsCamera>,
        Local<Option<crate::camera::RtsCamera>>,
        Res<crate::terrain::Terrain>,
        ResMut<OcclusionProbe>,
    ),
) {
    let t0 = std::time::Instant::now();
    let Ok((cam_entity, cam, projection, cam_tf)) = camera.single() else {
        return;
    };
    // Fresh frustum from THIS frame's camera state, as the CPU pass does.
    let clip_from_world = projection.get_clip_from_view() * cam_tf.to_matrix().inverse();
    let frustum = ViewFrustum::from_clip_from_world(&clip_from_world);
    let cull = !*no_cull.get_or_insert_with(|| std::env::var("FL_NO_CULL").is_ok());
    let px_per_unit = match (projection, cam.physical_viewport_size()) {
        (Projection::Perspective(p), Some(size)) => {
            size.y as f32 / (2.0 * (p.fov * 0.5).tan())
        }
        _ => 0.0,
    };
    let bands = LodBands::new(&lod_cfg, px_per_unit);

    let has_sel = selection.regiments.iter().any(|s| *s);
    frame.regiments.clear();
    frame
        .regiments
        .extend(groups.list.iter().enumerate().map(|(g, gd)| {
            let mut flags = 0;
            if gd.state.is_broken() {
                flags |= REG_BROKEN;
            }
            if has_sel
                && selection.regiments.get(g).copied().unwrap_or(false)
                && !gd.state.is_broken()
            {
                flags |= REG_SELECTED;
            }
            if settings.interface.hover_rings {
                if hover.enemy == Some(g as u32) {
                    flags |= REG_HOVERED;
                }
                if hover.own == Some(g as u32) {
                    flags |= REG_HOVER_OWN;
                }
            }
            RegimentRecord {
                stance: stance_tier(gd),
                celebrate: celebrate_progress(gd),
                walled: wall_signal(gd),
                flags,
            }
        }));

    let dt = time.delta_secs();
    let mut p = BuildParams::default();
    for (plane, half_space) in p.planes.iter_mut().zip(&frustum.half_spaces) {
        *plane = half_space.normal_d();
    }
    p.cam_pos = cam_tf.translation;
    p.alpha = crate::shots::render_alpha(shots.as_deref(), video.as_deref(), &fixed_time);
    p.k_walk = (dt / 0.25).min(1.0);
    p.k_band = (dt / 0.35).min(1.0);
    p.k_wall = (dt / 0.5).min(1.0);
    p.inv_dt = 1.0 / fixed_time.timestep().as_secs_f32().max(1e-6);
    p.n = snap.n;
    p.n_regs = groups.list.len() as u32;
    p.cull = cull as u32;
    for kind in 0..NUM_KINDS {
        for (set, src) in [&bands.fine, &bands.coarse, &bands.plain].into_iter().enumerate() {
            let t = src[kind];
            p.bands[kind * 3 + set] = Vec4::new(t[0], t[1], t[2], 0.0);
        }
    }
    p.windup = kinds_f32(|k| crate::unit_types::TYPES[k].windup_ticks as f32);
    p.cut_windup = kinds_f32(|k| crate::unit_types::TYPES[k].cut_windup_ticks as f32);
    p.cut_return = kinds_f32(|k| crate::unit_types::TYPES[k].cut_return_s());
    let mut answers = 0u32;
    let mut bow_kinds = 0u32;
    for (bucket, rig) in &rigs {
        let (kind, skel) = (bucket.0 / NUM_LODS, &rig.rig.skel);
        if kind < NUM_KINDS && rig.rig.bow.params[3] > 0.5 {
            bow_kinds |= 1 << kind;
        }
        if kind >= NUM_KINDS || skel.params[0] == 0 {
            continue;
        }
        for (k, slot) in [crate::unit_glb::SKEL_CLIP_BLOCK, crate::unit_glb::SKEL_CLIP_PARRY]
            .into_iter()
            .enumerate()
        {
            if skel.clips[slot][1] > 1 {
                answers |= 1 << (kind * 2 + k);
            }
        }
        for (k, slot) in (crate::unit_glb::SKEL_CLIP_STEPS..).take(4).enumerate() {
            if skel.clips[slot][1] > 1 && (k >= 2 || side_steps()) {
                p.step_travel[kind][k] = skel.rates[slot][3];
                p.step_len[kind][k] = skel.rates[slot][1];
            }
        }
        for (k, slot) in (crate::unit_glb::SKEL_CLIP_HALF_STEPS..).take(2).enumerate() {
            if skel.clips[slot][1] > 1 && side_steps() && half_steps() {
                p.step_half[kind][k] = skel.rates[slot][3];
                p.step_half[kind][k + 2] = skel.rates[slot][1];
            }
        }
    }
    p.steps = Vec4::new(crate::sim::soldier::STEP_FACE_SPEED, STEP_SETTLE_S, bow_kinds as f32, 0.0);
    p.consts = Vec4::new(
        crate::unit_types::missile::DRAW_TICKS as f32,
        crate::sim::damage::DEATH_TICKS as f32,
        crate::sim::damage::HIT_STAGGER_TICKS as f32,
        CELEBRATE_BASE,
    );
    p.dt = dt;
    p.fighting = BAND_FIGHTING;
    p.attack = Vec4::new(FOLLOW_S, FOLLOW_BASE, FOLLOW_SPAN, REWIND_S);
    p.shot = Vec4::new(RELEASE_S, RELOAD_S, HOLD_S, BOW_WALK_MS);
    {
        use crate::sim::damage::{BLOCK_LEN, BLOCK_RAISE, BLOCK_UP, PARRY_LEN, PARRY_RAISE, PARRY_UP};
        p.guard = Vec4::new(
            BLOCK_RAISE as f32,
            BLOCK_UP as f32,
            BLOCK_LEN as f32,
            crate::sim::damage::TWITCH_TICKS as f32,
        );
        p.parry = Vec4::new(PARRY_RAISE as f32, PARRY_UP as f32, PARRY_LEN as f32, answers as f32);
    }
    p.bow = Vec4::new(
        BOW_RISE_S,
        BOW_FALL_S,
        crate::unit_types::missile::CANCEL_TICKS as f32,
        RANGED_BASE,
    );
    p.frame = frame_count.0;
    if depth_order() {
        p.order = DEPTH_BINS as f32 / DEPTH_BIN_SPAN;
    }
    occlusion_params(&mut p, rts.single().ok(), &mut last_rts, terrain.is_changed());
    p.lod_hidden.z =
        crate::render_units::fallen_far() as u32 | (crate::render_units::fallen_coarse() << 1);
    frame.build_pyramid = false;
    if p.occlude.x != 0 {
        use crate::render_units_occlusion::{OccludeMode, mode};
        probe.since += 1;
        let every_frame = mode() != OccludeMode::Cull || p.occlude.w != 0;
        if every_frame || probe.active || probe.since >= PROBE_EVERY {
            probe.since = 0;
            frame.build_pyramid = true;
            PYRAMID_FRAMES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        PYRAMID_FRAMES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // `FL_LOD_HIDDEN` steps each man's count by the frames since the
        // last frame the test read a pyramid, so under probing the rule
        // moves in time and not in probes. A gap longer than a probe's (a
        // cut, a resize, the start) counts as one probe.
        probe.since_test += 1;
        if probe.built_last {
            p.lod_hidden.w = probe.since_test.min(PROBE_EVERY);
            probe.since_test = 0;
        }
        probe.built_last = frame.build_pyramid;
    }
    crate::frame_log::set_frame_params(p.alpha, p.occlude.z != 0, frame.build_pyramid);
    // The sun's cascades for this camera, as the shadow pass draws them
    // this frame. A soldier casts into a cascade when the ground his shadow
    // can fall on is in view at depths the cascade serves, with the level
    // that shows all the detail the cascade's filtered texels can
    // (render_units.rs `shadow_level`).
    p.cast_lods = CAST_LODS as u32;
    p.cam_fwd = cam_tf.forward().as_vec3().extend(0.0);
    let sun = lights
        .iter()
        .find(|(light, ..)| light.shadow_maps_enabled && unit_shadows())
        .and_then(|(_, sun, config, c)| Some((sun, config, c.cascades.get(&cam_entity)?)));
    if let Some((sun, config, cascades)) = sun {
        // A point at height h above the ground shades the ground h * run
        // away from the sun. A soldier stands half his height above his
        // feet, so the top of his cull sphere is at most CULL_RADIUS plus
        // the tallest kind's half height above the ground, and the sphere's
        // shadow lies in a sphere around the midpoint of that run. A sun
        // under 5 degrees is taken at 5.
        let to_sun = sun.back().as_vec3();
        let run = -Vec2::new(to_sun.x, to_sun.z) / to_sun.y.max(5f32.to_radians().sin());
        let top = CULL_RADIUS
            + (0..NUM_KINDS).map(crate::unit_types::half_height).fold(0.0, f32::max);
        let half = run * (0.5 * top);
        p.shadow_reach = Vec4::new(half.x, 0.0, half.y, CULL_RADIUS + half.length());
        // Bevy samples cascade c up to its far bound, and blends in from
        // the previous one's far bound less the overlap.
        let mut near = 0.0;
        for (c, cascade) in cascades.iter().take(MAX_CASCADES).enumerate() {
            let far = config.bounds[c];
            p.cascade_near[c] = near;
            p.cascade_far[c] = far;
            let levels = std::array::from_fn(|kind| {
                shadow_level(&lod_cfg, kind, cascade.texel_size) as u32
            });
            if logged[c] != Some(levels) {
                logged[c] = Some(levels);
                info!(
                    "sun shadow cascade {c}: {near:.0} to {far:.0} m, texel {:.1} cm, soldiers cast with levels {levels:?}",
                    cascade.texel_size * 100.0
                );
            }
            frame.shadow_levels[c] = levels;
            p.n_cascades = c as u32 + 1;
            near = (1.0 - config.overlap_proportion) * far;
        }
    }
    frame.params = p;
    frame.lod_debug = lod_cfg.debug;

    counts.total = units.len();
    let pack_ms = if snap.fresh { snap.pack_ms } else { 0.0 };
    counts.sync_ms = pack_ms + t0.elapsed().as_secs_f32() * 1000.0;
}

/// The occlusion test's mode, the camera cut and the boxes
/// (render_units_occlusion.rs). Off without frustum culling, which draws
/// everything.
fn occlusion_params(
    p: &mut BuildParams,
    cam: Option<&crate::camera::RtsCamera>,
    last: &mut Option<crate::camera::RtsCamera>,
    new_terrain: bool,
) {
    use crate::render_units_occlusion::{BOUNDS, OccludeMode, SETTLED, mode, settled_box};
    if mode() == OccludeMode::Off || p.cull == 0 {
        return;
    }
    p.occlude.x = mode() as u32;
    p.occlude.w = crate::render_units_occlusion::check_level();
    // A cut: the camera moved further than a frame of its fastest pan or
    // zoom takes it, or turned further than a fast drag turns it, or the
    // map was rebuilt under it. Last frame's depth then shows another
    // scene, and the test skips a frame.
    if let (Some(cam), Some(prev)) = (cam, last.as_ref()) {
        let moved = cam.focus.distance(prev.focus) > CUT_SHARE * cam.distance
            || (cam.distance - prev.distance).abs() > CUT_SHARE * cam.distance
            || (cam.yaw - prev.yaw).abs() > CUT_TURN
            || (cam.pitch - prev.pitch).abs() > CUT_TURN;
        p.occlude.z = moved as u32;
    }
    if new_terrain {
        p.occlude.z = 1;
    }
    *last = cam.cloned();
    let hidden = crate::render_units_occlusion::lod_hidden();
    if hidden.mode != 0 {
        p.lod_hidden = UVec4::new(hidden.mode, hidden.hold, 0, 0);
        p.body_box = Vec4::new(hidden.half, hidden.top, BODY_CLEAR, 0.0);
        p.half_height = kinds_f32(crate::unit_types::half_height);
    }
    for (kind, [live, fall]) in BOUNDS.iter().enumerate() {
        p.bound_live[kind] = Vec4::new(live.fwd, live.back, live.side, live.up);
        p.bound_fall[kind] = Vec4::new(fall.fwd, fall.back, fall.side, fall.up);
        set_kind_f32(&mut p.bound_down_live, kind, live.down);
        set_kind_f32(&mut p.bound_down_fall, kind, fall.down);
        // `FL_SETTLED_BOX=0` tests a settled body with the falling box.
        for (way, s) in SETTLED[kind].iter().enumerate() {
            let k = (kind * 4 + way) * 2;
            if settled_box() {
                p.bound_settled[k] = Vec4::new(s.fwd, s.back, s.right, s.left);
                p.bound_settled[k + 1] = Vec4::new(s.up, s.down, 0.0, 0.0);
            } else {
                p.bound_settled[k] = Vec4::new(fall.fwd, fall.back, fall.side, fall.side);
                p.bound_settled[k + 1] = Vec4::new(fall.up, fall.down, 0.0, 0.0);
            }
        }
    }
}

/// How far above his feet a soldier's body box starts, in metres: clear of
/// the ground and the grass between the feet of the man in front.
const BODY_CLEAR: f32 = 0.1;

/// A camera cut, for the occlusion test: the focus or the distance moved
/// more than this share of the distance in a frame. The fastest pan, with
/// Shift, covers 2.7 distances a second, 0.09 of one in a 30 fps frame.
const CUT_SHARE: f32 = 0.15;

/// A camera cut: yaw or pitch turned more than this in a frame, radians.
const CUT_TURN: f32 = 0.1;

/// The counts readback buffer: a storage buffer asset the compute pass
/// writes and Bevy's readback plugin copies back, one to two frames late.
/// Debug and overlay only, nothing in the game reads it.
#[derive(Resource)]
pub struct CountsReadback {
    handle: Handle<ShaderBuffer>,
}

/// `FL_OCCLUDE_CHECK`: the reach the unit draws measure
/// (unit_instancing.wgsl `measure_reach`), read back every frame.
#[derive(Resource)]
pub struct ReachReadback {
    handle: Handle<ShaderBuffer>,
}

/// Words of the reach buffer: per kind, standing, dying, then settled by
/// the way he fell, six reaches each.
const REACH_WORDS: usize = NUM_KINDS * 6 * 6;

fn setup_reach_readback(mut commands: Commands, mut buffers: ResMut<Assets<ShaderBuffer>>) {
    if !crate::render_units_occlusion::bound_check() {
        return;
    }
    let mut buffer = ShaderBuffer::with_size(REACH_WORDS * 4, RenderAssetUsages::RENDER_WORLD);
    buffer.buffer_description.label = Some("unit corner reach readback");
    buffer.buffer_description.usage =
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
    let handle = buffers.add(buffer);
    commands
        .spawn(Readback::buffer(handle.clone()))
        .observe(on_reach_readback);
    commands.insert_resource(ReachReadback { handle });
    info!("FL_OCCLUDE_CHECK: the unit draws measure each corner's reach");
}

/// The farthest any drawn corner reached so far, per kind, against the
/// boxes the occlusion test projects, about every two seconds.
fn on_reach_readback(event: On<ReadbackComplete>, mut since: Local<u32>) {
    *since += 1;
    if *since < 120 {
        return;
    }
    *since = 0;
    let reach: Vec<f32> = event
        .data
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    if reach.len() < REACH_WORDS {
        return;
    }
    for kind in 0..NUM_KINDS {
        let names = ["standing", "dying", "settled forward", "settled back", "settled side 2", "settled side 3"];
        for (state, name) in names.into_iter().enumerate() {
            let r = &reach[(kind * 6 + state) * 6..][..6];
            let bound = match state {
                0 | 1 => {
                    let b = crate::render_units_occlusion::BOUNDS[kind][state];
                    [b.fwd, b.back, b.side, b.side, b.up, b.down]
                }
                _ => {
                    let s = crate::render_units_occlusion::SETTLED[kind][state - 2];
                    [s.fwd, s.back, s.right, s.left, s.up, s.down]
                }
            };
            let out = r.iter().zip(bound).any(|(r, b)| *r > b);
            info!(
                "  [occlude check] kind {kind} {name}: reach fwd {:.2} back {:.2} right {:.2} left {:.2} up {:.2} down {:.2} | box {:.2} {:.2} {:.2} {:.2} {:.2} {:.2}{}",
                r[0], r[1], r[2], r[3], r[4], r[5], bound[0], bound[1], bound[2], bound[3], bound[4], bound[5],
                if out { " OUTSIDE THE BOX" } else { "" }
            );
        }
    }
}

fn setup_counts_readback(mut commands: Commands, mut buffers: ResMut<Assets<ShaderBuffer>>) {
    let mut buffer = ShaderBuffer::with_size(READBACK_WORDS * 4, RenderAssetUsages::RENDER_WORLD);
    buffer.buffer_description.label = Some("unit bucket counts readback");
    buffer.buffer_description.usage =
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
    let handle = buffers.add(buffer);
    commands
        .spawn(Readback::buffer(handle.clone()))
        .observe(on_counts_readback);
    commands.insert_resource(CountsReadback { handle });
}

#[derive(Default)]
struct CheckStats {
    compared: u32,
    mismatched: u32,
    worst: u32,
    detailed: u32,
    /// Readbacks since the caster counts were last logged.
    since_casters: u32,
}

/// A readback landed: fill the overlay counts, and in check mode compare
/// them with what the CPU sweep recorded for the same frame.
fn on_counts_readback(
    event: On<ReadbackComplete>,
    cfg: Res<GpuSyncConfig>,
    mut counts: ResMut<RenderCounts>,
    mut stats: Local<CheckStats>,
    (mut probe, meshes): (ResMut<OcclusionProbe>, Query<&PullMesh>),
) {
    let words: Vec<u32> = event
        .data
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words.len() < READBACK_WORDS {
        return;
    }
    let fallen: [u32; NUM_BUCKETS] = std::array::from_fn(|b| words[RB_FALLEN + b]);
    let living: [u32; NUM_BUCKETS] = std::array::from_fn(|b| words[b].saturating_sub(fallen[b]));
    let frame = words[RB_META];
    let hidden = &words[RB_HIDDEN..][..NUM_BUCKETS];
    let coarser = &words[RB_COARSER..][..NUM_BUCKETS];
    counts.set_from_buckets(&living, &fallen);
    counts.hidden =
        std::array::from_fn(|lod| hidden.iter().skip(lod).step_by(NUM_LODS).map(|&n| n as usize).sum());
    counts.coarser =
        std::array::from_fn(|lod| coarser.iter().skip(lod).step_by(NUM_LODS).map(|&n| n as usize).sum());
    counts.flips += words[RB_FLIPS] as usize;
    counts.flip_frames += 1;
    // A frame the test ran on: the vertex runs it saved decide the next
    // probe, at least one per vertex of each hidden soldier's level (a
    // card's measured cost, CARD_RUNS), and for each soldier `FL_LOD_HIDDEN`
    // drew a level coarser the vertices his held level has over the one he
    // was drawn at.
    if words[RB_META + 2] != 0 {
        let mut verts = [0.0f32; NUM_BUCKETS];
        for m in &meshes {
            verts[m.bucket] = if m.card {
                CARD_RUNS
            } else {
                m.indexed.as_ref().map_or(m.corners.len(), |i| i.vertices.len()) as f32
            };
        }
        let hidden_runs: f32 = (0..NUM_BUCKETS).map(|b| hidden[b] as f32 * verts[b]).sum();
        let coarser_runs: f32 = (0..NUM_BUCKETS)
            .filter(|b| b % NUM_LODS < NUM_LODS - 1)
            .map(|b| coarser[b] as f32 * (verts[b] - verts[b + 1]).max(0.0))
            .sum();
        probe.active = hidden_runs + coarser_runs >= PROBE_RUNS;
    }
    // The sun shadow casters per cascade, one count per kind, about every
    // two seconds next to the periodic log.
    stats.since_casters += 1;
    let caster_counts = &words[RB_CASTERS..][..MAX_CASTER_LISTS];
    if stats.since_casters >= 120 && caster_counts.iter().any(|&n| n > 0) {
        stats.since_casters = 0;
        let casters: Vec<&[u32]> = caster_counts.chunks(MAX_KINDS).map(|c| &c[..NUM_KINDS]).collect();
        info!("  unit shadow casters per cascade, per kind: {casters:?}");
    }
    if !cfg.check {
        return;
    }
    let Some(&(_, cpu_living, cpu_fallen)) = counts.check.iter().find(|e| e.0 == frame) else {
        return;
    };
    let mut worst = 0u32;
    for b in 0..NUM_BUCKETS {
        worst = worst
            .max(living[b].abs_diff(cpu_living[b]))
            .max(fallen[b].abs_diff(cpu_fallen[b]));
    }
    stats.compared += 1;
    if worst > 0 {
        stats.mismatched += 1;
        stats.worst = stats.worst.max(worst);
        if stats.detailed < 5 {
            stats.detailed += 1;
            warn!(
                "[gpu check] frame {frame}: gpu living {living:?} fallen {fallen:?} | cpu living {cpu_living:?} fallen {cpu_fallen:?}"
            );
        }
    }
    if stats.compared.is_multiple_of(300) {
        info!(
            "[gpu check] {} frames compared, {} differed, worst bucket difference {}",
            stats.compared, stats.mismatched, stats.worst
        );
    }
}

/// One mesh corner as the pulled draw reads it from a storage buffer
/// (unit_instancing.wgsl `PullVertex`, same field order and padding).
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct PullVertex {
    position: [f32; 3],
    part: f32,
    normal: [f32; 3],
    pivot: f32,
    /// Vertex colour, unorm8 rgba.
    color: u32,
    /// Atlas coordinates, unorm16 each.
    atlas_uv: u32,
    /// A skinned level's joint pair, `a + 256 * b`, and the weight of b
    /// (unit_glb.rs `ATTRIBUTE_SKIN`). Zero on a level without a skin.
    skin: u32,
    weight: f32,
}

/// A bucket's level mesh with its index list expanded: the vertex shader
/// finds a corner by `vertex_index % len`, no index buffer. Any `Mesh`
/// with position, normal, the part/pivot UV and vertex color qualifies,
/// so an imported model set plugs in unchanged.
///
/// Every level also keeps an indexed form (`IndexedMesh`), which the
/// camera and the sun's cascades draw. With `FL_UNIT_WELD=0`, for A/B runs,
/// the far levels draw expanded, and only a level whose triangles share
/// most of their corners draws indexed, one soldier per instance.
#[derive(Component)]
pub struct PullMesh {
    corners: Vec<PullVertex>,
    indexed: Option<IndexedMesh>,
    /// The same triangles welded for the sun's cascades alone
    /// (`weld_cast`), which `indexed` stands in for when it is `None`.
    cast: Option<IndexedMesh>,
    bucket: usize,
    /// The level carries joints and weights (unit_glb.rs `ATTRIBUTE_SKIN`),
    /// so its draw shader compiles the skinning instead of the part chain.
    skinned: bool,
    /// The light last level (`from_mesh`).
    light: bool,
    /// `FL_SPRITE`: the level is the card (unit_glb.rs `card_level`), drawn
    /// expanded, and `fallen` is the file's last level welded, which the
    /// dying and the fallen at this level draw with.
    card: bool,
    fallen: Option<IndexedMesh>,
    /// `FL_SPRITE`: the card's sheet layout as vertices, uploaded after its
    /// corners (unit_instancing.wgsl `sprite_row`).
    table: Vec<PullVertex>,
}

/// A level drawn indexed: its vertices, and its index list repeated for
/// `group` soldiers, copy k offset by k times the vertex count. One instance
/// draws a group of soldiers (unit_instancing.wgsl `vertex_pull`), so what
/// the GPU pays per instance is paid once per group, and a corner the
/// soldier's triangles share is shaded once.
struct IndexedMesh {
    vertices: Vec<PullVertex>,
    indices: Vec<u32>,
    group: u32,
    /// The atlas coordinate rides on each triangle's first vertex and is not
    /// interpolated (`weld`).
    flat_atlas: bool,
    /// Each triangle's first vertex carries its three corner normals, and
    /// the triangle takes the mean of their lights at that vertex (`weld`).
    flat_light: bool,
}

impl IndexedMesh {
    /// One soldier's index list over `vertices`, repeated for a group.
    fn grouped(vertices: Vec<PullVertex>, one: &[u32], group: u32, flat_atlas: bool) -> Self {
        let n = vertices.len() as u32;
        let indices = (0..group).flat_map(|k| one.iter().map(move |&i| i + k * n)).collect();
        Self {
            vertices,
            indices,
            group,
            flat_atlas,
            flat_light: false,
        }
    }
}

/// The detail levels named by the digits of the variable `key`, as in
/// `FL_FLAT_LIGHT=23`, or by `FL_PERF`'s set when the variable is unset
/// (util.rs `perf_str`). Empty names none, and so does 0 in effect: level 0
/// never samples one atlas point per triangle.
fn level_set(key: &str) -> [bool; NUM_LODS] {
    let digits = crate::util::perf_str(key).unwrap_or_default();
    std::array::from_fn(|lod| digits.contains(char::from(b'0' + lod as u8)))
}

/// `FL_FLAT_LIGHT=<levels>`: the levels whose triangles are lit once each,
/// at their first vertex (`weld`). Read once, as the meshes are welded at
/// load.
fn flat_light_levels() -> [bool; NUM_LODS] {
    static SET: std::sync::OnceLock<[bool; NUM_LODS]> = std::sync::OnceLock::new();
    *SET.get_or_init(|| level_set("FL_FLAT_LIGHT"))
}

/// `FL_ATLAS_POINT=<levels>`: the levels that sample one atlas point per
/// triangle, its centroid's, where the file gives each corner its own.
/// Read once, at load.
fn atlas_point_levels() -> [bool; NUM_LODS] {
    static SET: std::sync::OnceLock<[bool; NUM_LODS]> = std::sync::OnceLock::new();
    *SET.get_or_init(|| level_set("FL_ATLAS_POINT"))
}

/// A unit direction in 32 bits: its octahedral projection, x and y as
/// unorm16 (unit_instancing.wgsl `oct_decode`). A zero direction packs as
/// up.
fn oct_encode(n: [f32; 3]) -> u32 {
    let n = Vec3::from(n).normalize_or(Vec3::Y);
    let p = Vec2::new(n.x, n.y) / (n.x.abs() + n.y.abs() + n.z.abs());
    let p = if n.z < 0.0 {
        let sign = Vec2::new(if p.x >= 0.0 { 1.0 } else { -1.0 }, if p.y >= 0.0 { 1.0 } else { -1.0 });
        (Vec2::ONE - Vec2::new(p.y.abs(), p.x.abs())) * sign
    } else {
        p
    };
    pack_unorm16((p * 0.5 + 0.5).into())
}

/// The three corner normals a provoking vertex carries under
/// `FL_FLAT_LIGHT`, in its 12-byte normal field as three `oct_encode`
/// words, the provoking corner's own first.
fn pack_normals(n: [[f32; 3]; 3]) -> [f32; 3] {
    n.map(|n| f32::from_bits(oct_encode(n)))
}

/// Corners per vertex from which a level draws indexed under
/// `FL_UNIT_WELD=0`: the textured L0 models have 2.2 to 2.5 in their files,
/// the far levels about 1.1.
const INDEXED_REUSE: f32 = 1.5;

/// Vertices the GPU is assumed to keep shaded between nearby triangles of
/// an indexed draw (`tipsify`).
const VERTEX_CACHE: usize = 16;

/// Indices in a level's group list: a level of n indices draws
/// `GROUP_INDICES / n` soldiers per instance, between 1 and `MAX_GROUP`.
const GROUP_INDICES: usize = 65536;

/// The most soldiers one instance draws. Each list in `index_list` has
/// this many spare slots past its capacity, for the empty marks the last
/// group is padded with (unit_build.wgsl `finalize`).
const MAX_GROUP: u32 = 64;

/// The near levels draw their soldiers near to far, in depth bins
/// (unit_build.wgsl `ORDERED_LODS`). Read once: `FL_UNIT_ORDER=0` keeps
/// them in the order the build found them, for A/B runs.
fn depth_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_UNIT_ORDER", 1_u32) != 0)
}

/// Soldiers play the left and right step clips. Read once: `FL_STEP_SIDE=0`
/// gives every kind no side step, full or half, so a soldier moving slowly
/// to the side keeps his stance.
fn side_steps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_STEP_SIDE", 1_u32) != 0)
}

/// A soldier slower to the side than the half step's own pace plays the
/// half step (unit_build.wgsl `step_choice`). Read once: `FL_STEP_HALF=0`
/// plays the full side step at every speed.
fn half_steps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_STEP_HALF", 1_u32) != 0)
}

/// The welded, grouped draw is on. Read once: `FL_UNIT_WELD=0` turns it off.
fn welded_levels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_UNIT_WELD", 1_u32) != 0)
}

/// The level's corners welded into shared vertices wherever everything the
/// vertex shader reads from them agrees, ordered for vertex reuse.
///
/// The far levels sample one atlas point per triangle, a different one on
/// each neighbouring face, and that alone keeps their exported vertices
/// from repeating: welding with the atlas coordinate would share almost
/// nothing. So a level whose atlas coordinate is the same on all three
/// corners of every triangle leaves it out of the weld. Each triangle then
/// starts at a vertex no other triangle starts at, its provoking vertex,
/// which carries the triangle's atlas point to the fragment unblended
/// (`@interpolate(flat, first)`). Where every corner of a triangle already
/// starts another one, its first corner is duplicated. Every value a
/// fragment sees stays what the expanded corners gave it. The far levels
/// go from three vertex shader runs per triangle to 1.3 to 1.55 (L1 and
/// L2) under a 16-entry cache.
///
/// With `flat_light` (`FL_FLAT_LIGHT`) a flat-atlas level's provoking vertex
/// also carries the triangle's three corner normals (`pack_normals`), the
/// triangle takes the mean of their three lights, computed at that vertex
/// alone (`@interpolate(flat, first)`), so it keeps the mean brightness the
/// blended corner light gives it, and the normal leaves the weld: every
/// vertex then starts one triangle. The other corners that reuse the vertex
/// take its first normal, which only offsets where the sun's shadow is
/// sampled. The vertex colour leaves the weld too and rides on the
/// provoking vertex, the corner of the triangle it stands for, since the
/// lit colour is taken from that vertex alone: a corner of the light last
/// level touches faces of three colours.
fn weld(corners: &[PullVertex], flat_light: bool) -> IndexedMesh {
    let flat_atlas = corners
        .chunks(3)
        .all(|t| t[1].atlas_uv == t[0].atlas_uv && t[2].atlas_uv == t[0].atlas_uv);
    let flat_light = flat_atlas && flat_light;
    let key = |v: &PullVertex| -> [u32; 12] {
        let f = f32::to_bits;
        let n = |x: f32| if flat_light { 0 } else { x.to_bits() };
        [
            f(v.position[0]),
            f(v.position[1]),
            f(v.position[2]),
            f(v.part),
            n(v.normal[0]),
            n(v.normal[1]),
            n(v.normal[2]),
            f(v.pivot),
            if flat_light { 0 } else { v.color },
            if flat_atlas { 0 } else { v.atlas_uv },
            v.skin,
            f(v.weight),
        ]
    };
    let mut slots = bevy::platform::collections::HashMap::<[u32; 12], u32>::default();
    let mut vertices: Vec<PullVertex> = Vec::new();
    let list: Vec<u32> = corners
        .iter()
        .map(|c| {
            *slots.entry(key(c)).or_insert_with(|| {
                vertices.push(*c);
                vertices.len() as u32 - 1
            })
        })
        .collect();
    let order = tipsify_triangles(&list, vertices.len(), VERTEX_CACHE);
    let mut one = Vec::with_capacity(list.len());
    if flat_atlas {
        let mut provokes = vec![false; vertices.len()];
        for t in order {
            let tri = [list[3 * t], list[3 * t + 1], list[3 * t + 2]];
            let atlas = corners[3 * t].atlas_uv;
            let (first, k) = match (0..3).find(|&k| !provokes[tri[k] as usize]) {
                Some(k) => {
                    one.extend([tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]]);
                    (tri[k], k)
                }
                None => {
                    vertices.push(vertices[tri[0] as usize]);
                    provokes.push(false);
                    let dup = vertices.len() as u32 - 1;
                    one.extend([dup, tri[1], tri[2]]);
                    (dup, 0)
                }
            };
            provokes[first as usize] = true;
            vertices[first as usize].atlas_uv = atlas;
            if flat_light {
                let corner = |j: usize| corners[3 * t + (k + j) % 3].normal;
                vertices[first as usize].normal = pack_normals([corner(0), corner(1), corner(2)]);
                vertices[first as usize].color = corners[3 * t + k].color;
            }
        }
        // A vertex that starts no triangle keeps its own normal, packed.
        if flat_light {
            for (v, _) in vertices.iter_mut().zip(&provokes).filter(|(_, p)| !**p) {
                v.normal = pack_normals([v.normal; 3]);
            }
        }
    } else {
        one.extend(order.into_iter().flat_map(|t| [list[3 * t], list[3 * t + 1], list[3 * t + 2]]));
    }
    let group = (GROUP_INDICES / one.len().max(1)).clamp(1, MAX_GROUP as usize) as u32;
    let mut m = IndexedMesh::grouped(vertices, &one, group, flat_atlas);
    m.flat_light = flat_light;
    m
}

/// The shadow casters draw a depth-only mesh of their own (`weld_cast`).
/// Read once: `FL_SHADOW_MESH=0` casts with the camera's mesh.
fn cast_meshes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::util::env_or("FL_SHADOW_MESH", 1_u32) != 0)
}

/// The level's corners welded for the sun's cascades, which keep depth
/// alone: a corner is placed from its position, part, pivot, skin and
/// weight (unit_pose.wgsl `place`), and nothing it carries besides reaches
/// a shadow map, so the normal, the colour and the atlas point leave the
/// weld and no triangle needs a provoking vertex of its own. The same
/// triangles, each with its corners in the same order, ordered for vertex
/// reuse.
fn weld_cast(corners: &[PullVertex]) -> IndexedMesh {
    let key = |v: &PullVertex| -> [u32; 7] {
        let f = f32::to_bits;
        [f(v.position[0]), f(v.position[1]), f(v.position[2]), f(v.part), f(v.pivot), v.skin, f(v.weight)]
    };
    let mut slots = bevy::platform::collections::HashMap::<[u32; 7], u32>::default();
    let mut vertices: Vec<PullVertex> = Vec::new();
    let list: Vec<u32> = corners
        .iter()
        .map(|c| {
            *slots.entry(key(c)).or_insert_with(|| {
                vertices.push(*c);
                vertices.len() as u32 - 1
            })
        })
        .collect();
    let one: Vec<u32> = tipsify(&list, vertices.len(), VERTEX_CACHE);
    let group = (GROUP_INDICES / one.len().max(1)).clamp(1, MAX_GROUP as usize) as u32;
    IndexedMesh::grouped(vertices, &one, group, false)
}

/// The same triangles, reordered so each one mostly reuses vertices the
/// GPU has just shaded (`tipsify_triangles`), as an index list.
fn tipsify(indices: &[u32], vertices: usize, cache: usize) -> Vec<u32> {
    tipsify_triangles(indices, vertices, cache)
        .into_iter()
        .flat_map(|t| [indices[3 * t], indices[3 * t + 1], indices[3 * t + 2]])
        .collect()
}

/// The triangles of an index list in the order that mostly reuses
/// vertices the GPU has just shaded: Tipsify (Sander, Nehab and Barczak,
/// 2007) with a cache of `cache` vertices. It fans around one vertex at a
/// time, then moves to the neighbour that is still in the cache and has
/// triangles left. The unit L0 models go from about 2.0 vertices shaded per
/// triangle in their exported order to 1.23 to 1.37, their count of
/// distinct vertices per triangle.
fn tipsify_triangles(indices: &[u32], vertices: usize, cache: usize) -> Vec<usize> {
    // Triangles around each vertex, as ranges into `around`.
    let mut start = vec![0usize; vertices + 1];
    for &i in indices {
        start[i as usize + 1] += 1;
    }
    for v in 0..vertices {
        start[v + 1] += start[v];
    }
    let mut around = vec![0usize; indices.len()];
    let mut next = start.clone();
    for (k, &i) in indices.iter().enumerate() {
        around[next[i as usize]] = k / 3;
        next[i as usize] += 1;
    }
    // Triangle corners at each vertex not yet emitted, and when each vertex
    // last entered the cache.
    let mut live: Vec<usize> = (0..vertices).map(|v| start[v + 1] - start[v]).collect();
    let mut entered = vec![0usize; vertices];
    let mut emitted = vec![false; indices.len() / 3];
    let mut dead_end: Vec<usize> = Vec::new();
    let mut out = Vec::with_capacity(indices.len() / 3);
    let mut time = cache + 1;
    let mut cursor = 0;
    let mut fan = (vertices > 0).then_some(0);
    while let Some(f) = fan {
        let mut candidates = Vec::new();
        for &t in &around[start[f]..start[f + 1]] {
            if emitted[t] {
                continue;
            }
            emitted[t] = true;
            out.push(t);
            for &i in &indices[3 * t..3 * t + 3] {
                let v = i as usize;
                dead_end.push(v);
                candidates.push(v);
                live[v] -= 1;
                if time - entered[v] > cache {
                    entered[v] = time;
                    time += 1;
                }
            }
        }
        // The neighbour that stays in the cache longest while its
        // remaining triangles are drawn, else the latest vertex with any
        // left, else the next in order.
        let mut best = None;
        let mut best_age = -1;
        for &v in &candidates {
            if live[v] == 0 {
                continue;
            }
            let age = time - entered[v];
            let keep = if age + 2 * live[v] <= cache { age as i64 } else { 0 };
            if keep > best_age {
                best_age = keep;
                best = Some(v);
            }
        }
        fan = best.or_else(|| {
            while let Some(d) = dead_end.pop() {
                if live[d] > 0 {
                    return Some(d);
                }
            }
            while cursor < vertices {
                if live[cursor] > 0 {
                    return Some(cursor);
                }
                cursor += 1;
            }
            None
        });
    }
    out
}

fn pack_unorm8(v: [f32; 4]) -> u32 {
    v.iter()
        .enumerate()
        .map(|(k, c)| ((c.clamp(0.0, 1.0) * 255.0).round() as u32) << (8 * k))
        .sum()
}

fn pack_unorm16(v: [f32; 2]) -> u32 {
    let q = |c: f32| (c.clamp(0.0, 1.0) * 65535.0).round() as u32;
    q(v[0]) | q(v[1]) << 16
}

impl PullMesh {
    /// `cast_source`: the mesh the level's shadow casters draw instead of
    /// `mesh`. `light`: the level is the light last level (unit_glb.rs
    /// `light_last_level`), which takes its colour from the vertex colour
    /// word as that level packs it.
    /// `card`: the level is the card; the mesh its dying and fallen draw
    /// with, and the rows of its sheet's layout (unit_glb.rs
    /// `sprite_table`).
    pub fn from_mesh(
        mesh: &Mesh,
        bucket: usize,
        cast_source: Option<&Mesh>,
        light: bool,
        card: Option<(&Mesh, &[[f32; 4]])>,
    ) -> Option<Self> {
        use bevy::mesh::VertexAttributeValues as V;
        let (records, skinned) = pull_vertices(mesh)?;
        let Some(V::Float32x2(atlas_uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_1) else {
            return None;
        };
        let vertex = |i: usize| records[i];
        let indices = mesh.indices()?;
        let mut corners: Vec<PullVertex> = indices.iter().map(vertex).collect();
        // Under FL_ATLAS_POINT a level that interpolates its atlas then
        // welds as a flat-atlas level.
        let interpolated = corners
            .chunks(3)
            .any(|t| t[1].atlas_uv != t[0].atlas_uv || t[2].atlas_uv != t[0].atlas_uv);
        if interpolated && atlas_point_levels()[bucket % NUM_LODS] {
            let list: Vec<usize> = indices.iter().collect();
            for (t, tri) in corners.chunks_mut(3).enumerate() {
                let centroid: Vec2 = list[3 * t..3 * t + 3].iter().map(|&i| Vec2::from(atlas_uv[i])).sum();
                let point = pack_unorm16((centroid / 3.0).into());
                tri.iter_mut().for_each(|c| c.atlas_uv = point);
            }
        }
        let fallen = card.map(|(m, _)| m);
        // The table rides after the card's corners, two rows a vertex.
        let table: Vec<PullVertex> = card.map_or(Vec::new(), |(_, rows)| {
            rows.chunks(2)
                .map(|r| {
                    let second = r.get(1).copied().unwrap_or([0.0; 4]);
                    PullVertex {
                        position: [r[0][0], r[0][1], r[0][2]],
                        part: r[0][3],
                        normal: [second[0], second[1], second[2]],
                        pivot: second[3],
                        color: 0,
                        atlas_uv: 0,
                        skin: 0,
                        weight: 0.0,
                    }
                })
                .collect()
        });
        let card = card.is_some();
        // The card's six corners draw expanded: no group to pad, so its
        // list can end where the dying and the fallen begin.
        let indexed = if card {
            None
        } else if welded_levels() {
            let m = weld(&corners, flat_light_levels()[bucket % NUM_LODS]);
            info!(
                "unit bucket {bucket}: {} triangles on {} welded vertices, {} soldiers per instance{}{}{}",
                corners.len() / 3,
                m.vertices.len(),
                m.group,
                if m.flat_atlas { ", atlas point per triangle" } else { "" },
                if m.flat_light { ", light per triangle" } else { "" },
                if light { ", the light last level" } else { "" }
            );
            Some(m)
        } else {
            (corners.len() as f32 >= INDEXED_REUSE * records.len() as f32).then(|| {
                let list: Vec<u32> = indices.iter().map(|i| i as u32).collect();
                let one = tipsify(&list, records.len(), VERTEX_CACHE);
                IndexedMesh::grouped(records.clone(), &one, 1, false)
            })
        };
        let cast_corners = cast_source.and_then(|m| {
            let (records, _) = pull_vertices(m)?;
            Some(m.indices()?.iter().map(|i| records[i]).collect::<Vec<_>>())
        });
        let cast = (welded_levels() && cast_meshes()).then(|| {
            let m = weld_cast(cast_corners.as_deref().unwrap_or(&corners));
            info!(
                "unit bucket {bucket}: its shadow casters on {} vertices, {} soldiers per instance",
                m.vertices.len(),
                m.group
            );
            m
        });
        let fallen = fallen.and_then(|m| {
            let level = Self::from_mesh(m, bucket, None, false, None)?;
            let flat_light = flat_light_levels()[bucket % NUM_LODS];
            Some(level.indexed.unwrap_or_else(|| weld(&level.corners, flat_light)))
        });
        if card {
            info!("unit bucket {bucket}: a card of {} corners, drawn expanded", corners.len());
        }
        Some(Self {
            corners,
            indexed,
            cast,
            bucket,
            skinned,
            light,
            card,
            fallen,
            table,
        })
    }
}

/// A mesh's vertices as the pulled draw reads them, and whether it carries
/// a skin. Any `Mesh` with position, normal, the part/pivot UV, vertex
/// colour and the atlas UV qualifies.
fn pull_vertices(mesh: &Mesh) -> Option<(Vec<PullVertex>, bool)> {
    use bevy::mesh::VertexAttributeValues as V;
    let Some(V::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        return None;
    };
    let Some(V::Float32x3(nrm)) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL) else {
        return None;
    };
    let Some(V::Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else {
        return None;
    };
    let Some(V::Float32x4(col)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR) else {
        return None;
    };
    let Some(V::Float32x2(atlas_uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_1) else {
        return None;
    };
    let skin = match mesh.attribute(crate::unit_glb::ATTRIBUTE_SKIN) {
        Some(V::Float32x2(skin)) => Some(skin),
        _ => None,
    };
    let records = (0..pos.len())
        .map(|i| PullVertex {
            position: pos[i],
            part: uv[i][0],
            normal: nrm[i],
            pivot: uv[i][1],
            color: pack_unorm8(col[i]),
            atlas_uv: pack_unorm16(atlas_uv[i]),
            skin: skin.map_or(0, |s| s[i][0] as u32),
            weight: skin.map_or(0.0, |s| s[i][1]),
        })
        .collect();
    Some((records, skin.is_some()))
}

/// Render-world side of `PullMesh`: the corners in a storage buffer.
#[derive(Component)]
pub struct PullMeshGpu {
    pub(crate) vertices: Buffer,
    /// The indexed form: its vertices (storage) and its group list.
    indexed: Option<(Buffer, Buffer)>,
    /// The same for the shadow casters (`PullMesh::cast`), else `indexed`.
    cast: Option<(Buffer, Buffer)>,
    /// Corners per soldier (the level's index count).
    pub count: u32,
    pub bucket: usize,
    pub shape: DrawShape,
    /// How the shadow casters draw: `shape`, or the shape of `cast`.
    pub cast_shape: DrawShape,
    /// As `PullMesh::skinned`.
    pub skinned: bool,
    /// Every corner is on the body, part 0: the vertex shader reads only
    /// the pose slots `pose_begin` writes (unit_pose.wgsl `pose_write`).
    /// On a card bucket, of the mesh its dying and fallen draw with, the
    /// only ones of the bucket that take a pose slot.
    pub body_only: bool,
    /// Corners per soldier of the shadow casters' mesh.
    pub cast_count: u32,
    /// `FL_SPRITE`: the dying and fallen draw of a card bucket
    /// (`PullMesh::fallen`): its vertices and group list, its shape and its
    /// corners per soldier.
    pub fallen: Option<(Buffer, Buffer)>,
    pub fallen_shape: DrawShape,
    pub fallen_count: u32,
}

/// How a bucket's level draws. `group` 0: expanded corners, one plain draw
/// over every soldier's corners. Otherwise indexed, `group` soldiers of
/// `verts` vertices each per instance.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DrawShape {
    pub group: u32,
    pub verts: u32,
    /// The atlas coordinate is flat, from each triangle's first vertex.
    pub flat_atlas: bool,
    /// Each triangle takes the light of its first vertex (`weld`).
    pub flat_light: bool,
    /// The light last level's colour (`PullMesh::light`).
    pub light_level: bool,
    /// `FL_SPRITE`: the level is the card (unit_instancing.wgsl
    /// `UNIT_SPRITE`).
    pub sprite: bool,
}

/// Uploads each pulled bucket's mesh once. The render entity persists,
/// so later frames find the buffer in place and do nothing.
fn extract_pull_meshes(
    main_entities: Extract<Query<(&RenderEntity, &PullMesh)>>,
    uploaded: Query<(), With<PullMeshGpu>>,
    render_device: Res<RenderDevice>,
    mut commands: Commands,
) {
    for (render_entity, mesh) in &main_entities {
        let e = render_entity.id();
        if uploaded.contains(e) {
            continue;
        }
        let upload = |m: &IndexedMesh| {
            (
                render_device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("unit pull mesh vertices"),
                    contents: bytemuck::cast_slice(&m.vertices),
                    usage: BufferUsages::STORAGE,
                }),
                render_device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("unit pull mesh group indices"),
                    contents: bytemuck::cast_slice(&m.indices),
                    usage: BufferUsages::INDEX,
                }),
            )
        };
        let shape_of = |m: Option<&IndexedMesh>| {
            m.map_or(DrawShape::default(), |m| DrawShape {
                group: m.group,
                verts: m.vertices.len() as u32,
                flat_atlas: m.flat_atlas,
                flat_light: m.flat_light,
                light_level: false,
                sprite: false,
            })
        };
        let indexed = mesh.indexed.as_ref().map(upload);
        let cast = mesh.cast.as_ref().map(upload);
        let sprite = mesh.card;
        let shape = DrawShape { light_level: mesh.light, sprite, ..shape_of(mesh.indexed.as_ref()) };
        let cast_shape = shape_of(mesh.cast.as_ref().or(mesh.indexed.as_ref()));
        // The casters draw the cast mesh with its own corners per soldier:
        // the light last level's and a card's cast the file's last level,
        // which has more corners than the level they stand in for.
        let per_soldier = |m: &IndexedMesh| (m.indices.len() / m.group.max(1) as usize) as u32;
        let cast_count = mesh.cast.as_ref().map_or(mesh.corners.len() as u32, per_soldier);
        let fallen = mesh.fallen.as_ref().map(upload);
        let fallen_shape = shape_of(mesh.fallen.as_ref());
        let fallen_count = mesh.fallen.as_ref().map_or(0, per_soldier);
        let body_only = match &mesh.fallen {
            Some(m) => m.vertices.iter().all(|c| c.part < 0.5),
            None => mesh.corners.iter().all(|c| c.part < 0.5),
        };
        // A card's table follows its corners in the same buffer.
        let corners: Vec<PullVertex> = mesh.corners.iter().chain(&mesh.table).copied().collect();
        commands.entity(e).insert(PullMeshGpu {
            vertices: render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("unit pull mesh"),
                contents: bytemuck::cast_slice(&corners),
                usage: BufferUsages::STORAGE,
            }),
            indexed,
            cast,
            count: mesh.corners.len() as u32,
            bucket: mesh.bucket,
            shape,
            cast_shape,
            skinned: mesh.skinned,
            body_only,
            cast_count,
            fallen,
            fallen_shape,
            fallen_count,
        });
    }
}

/// Group 3 of a pulled bucket's draw, rebuilt whenever the shared buffers
/// it binds are reallocated.
#[derive(Component)]
pub struct PulledBucketGpu {
    pub bind_group: BindGroup,
    /// The index list of an indexed camera draw (`PullMeshGpu::indexed`).
    pub index: Option<Buffer>,
    /// The index list of the shadow casters' draw (`PullMeshGpu::cast`).
    pub shadow_index: Option<Buffer>,
    /// The same group for drawing into each sun shadow cascade: it binds
    /// that cascade's set of the bucket table, so the bucket's draw reads
    /// the cascade's caster list for its kind.
    pub shadow: Vec<BindGroup>,
    /// `FL_SPRITE`: the group and index list of a card bucket's dying and
    /// fallen draw (`PullMeshGpu::fallen`).
    pub fallen: Option<(BindGroup, Buffer)>,
    generation: u32,
    /// Bound to its own atlas, or has none. Otherwise it waits on the upload.
    atlas_settled: bool,
    pub bucket: u32,
}

/// The extracted inputs, render world side.
#[derive(Resource, Default)]
pub struct GpuUnitInput {
    /// The GPU path is on (`GpuSyncConfig::enabled`).
    pub enabled: bool,
    /// The pose pass is on (`GpuSyncConfig::pose_pass`).
    pub pose_pass: bool,
    pub(crate) records: Vec<GpuSoldier>,
    fresh: bool,
    pub(crate) n: u32,
    kind_counts: [u32; NUM_KINDS],
    params: BuildParams,
    regiments: Vec<RegimentRecord>,
    pub lod_debug: bool,
    /// Per cascade and kind: the detail level soldiers cast with.
    pub shadow_levels: [[u32; NUM_KINDS]; MAX_CASCADES],
    /// Bodies that fell since the last frame: slot in the corpse region
    /// and the frozen record. Sorted by slot in prepare.
    corpse_pending: Vec<(u32, InstanceData)>,
    corpse_len: [u32; NUM_KINDS],
    /// Scratch for coalesced corpse uploads.
    corpse_run: Vec<InstanceData>,
    readback: Option<Handle<ShaderBuffer>>,
    /// `FL_OCCLUDE_CHECK`: the reach buffer the draws write.
    pub reach: Option<Handle<ShaderBuffer>>,
    /// As `GpuFrameInput::build_pyramid`.
    pub build_pyramid: bool,
}

/// Swap the snapshot into the render world and copy the small per-frame
/// inputs. Mutable main world access is what makes the swap possible.
fn extract_gpu_units(mut main_world: ResMut<MainWorld>, mut input: ResMut<GpuUnitInput>) {
    let cfg = *main_world.resource::<GpuSyncConfig>();
    let enabled = cfg.enabled;
    input.enabled = enabled;
    input.pose_pass = cfg.pose_pass;
    {
        // Drained in every mode, so the list cannot grow on the CPU path.
        let mut corpses = main_world.resource_mut::<Corpses>();
        input.corpse_pending.clear();
        std::mem::swap(&mut corpses.pending, &mut input.corpse_pending);
        input.corpse_len = std::array::from_fn(|k| corpses.len(k) as u32);
    }
    if !enabled {
        return;
    }
    {
        let mut snap = main_world.resource_mut::<SoldierSnapshot>();
        if snap.fresh {
            snap.fresh = false;
            std::mem::swap(&mut snap.records, &mut input.records);
            input.fresh = true;
            input.n = snap.n;
            input.kind_counts = snap.kind_counts;
        }
    }
    let frame = main_world.resource::<GpuFrameInput>();
    input.params = frame.params;
    input.regiments.clear();
    input.regiments.extend_from_slice(&frame.regiments);
    input.lod_debug = frame.lod_debug;
    input.shadow_levels = frame.shadow_levels;
    input.build_pyramid = frame.build_pyramid;
    if input.readback.is_none() {
        input.readback = main_world
            .get_resource::<CountsReadback>()
            .map(|r| r.handle.clone());
    }
    if input.reach.is_none() {
        input.reach = main_world.get_resource::<ReachReadback>().map(|r| r.handle.clone());
    }
}

/// The compute pipelines and their bind group layouts.
#[derive(Resource)]
pub(crate) struct GpuUnitPipelines {
    build: CachedComputePipelineId,
    finalize: CachedComputePipelineId,
    /// Places each camera list entry by its depth bin, after `finalize`.
    scatter: CachedComputePipelineId,
    layout: BindGroupLayoutDescriptor,
    pose: CachedComputePipelineId,
    /// Group 0 of the pose pass: its uniform, the records, the pose
    /// sources, the build counters, Bevy's globals.
    pose_layout: BindGroupLayoutDescriptor,
    /// Groups 1 and 2 of the pose pass: the pose shader binds its kind's
    /// rig at group 3, where the draws have it.
    empty_layout: BindGroupLayoutDescriptor,
    /// Group 3 of the pose pass, per kind: the rig, the shot tables, the
    /// kind's pose buffer, the kind.
    kind_layout: BindGroupLayoutDescriptor,
}

fn init_gpu_unit_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "unit build layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::uniform_buffer::<BuildParams>(false),
                binding_types::storage_buffer_read_only_sized(false, None),
                binding_types::storage_buffer_read_only_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::storage_buffer_sized(false, None),
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
            ),
        ),
    );
    let shader = load_embedded_asset!(asset_server.as_ref(), "shaders/unit_build.wgsl");
    let descriptor = |label: &'static str, entry: &'static str| ComputePipelineDescriptor {
        label: Some(label.into()),
        layout: vec![layout.clone()],
        immediate_size: 0,
        shader: shader.clone(),
        shader_defs: vec![],
        entry_point: Some(entry.into()),
        zero_initialize_workgroup_memory: false,
    };
    let build = pipeline_cache.queue_compute_pipeline(descriptor("unit build", "build"));
    let finalize =
        pipeline_cache.queue_compute_pipeline(descriptor("unit build finalize", "finalize"));
    let scatter =
        pipeline_cache.queue_compute_pipeline(descriptor("unit build scatter", "scatter"));

    let pose_layout = BindGroupLayoutDescriptor::new(
        "unit pose layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                binding_types::uniform_buffer::<PoseParams>(false),
                binding_types::storage_buffer_read_only_sized(false, None),
                binding_types::storage_buffer_read_only_sized(false, None),
                binding_types::storage_buffer_read_only_sized(false, None),
                binding_types::uniform_buffer::<GlobalsUniform>(false),
            ),
        ),
    );
    let empty_layout = BindGroupLayoutDescriptor::new("unit pose empty layout", &[]);
    let kind_layout = BindGroupLayoutDescriptor::new(
        "unit pose kind layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (6, binding_types::uniform_buffer_sized(false, None)),
                (7, binding_types::storage_buffer_read_only_sized(false, None)),
                (9, binding_types::storage_buffer_sized(false, None)),
                (10, binding_types::uniform_buffer::<UVec4>(false)),
            ),
        ),
    );
    let pose = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("unit pose".into()),
        layout: vec![
            pose_layout.clone(),
            empty_layout.clone(),
            empty_layout.clone(),
            kind_layout.clone(),
        ],
        immediate_size: 0,
        shader: load_embedded_asset!(asset_server.as_ref(), "shaders/unit_pose_pass.wgsl"),
        shader_defs: vec!["UNIT_POSE_WRITE".into()],
        entry_point: Some("pose".into()),
        zero_initialize_workgroup_memory: false,
    });
    commands.insert_resource(GpuUnitPipelines {
        build,
        finalize,
        scatter,
        layout,
        pose,
        pose_layout,
        empty_layout,
        kind_layout,
    });
}

/// The GPU buffers of one battle size. Reallocated as a whole when a
/// bigger army arrives (a soldier count only shrinks within a battle).
pub struct UnitAlloc {
    soldiers: Buffer,
    pub(crate) live_cap: usize,
    /// `[0, live_cap)` is rewritten every frame, the region after it
    /// holds the fallen, one frozen record each, per kind.
    pub records: Buffer,
    pub(crate) smooth: Buffer,
    /// Per bucket, `kind_cap[kind] + CORPSE_CAP` slots: a soldier of a
    /// kind can only land in one of that kind's levels. Then as many per
    /// cascade and kind for the casters. Every list has `MAX_GROUP` spare
    /// slots after it for the padding of its last group.
    pub index_list: Buffer,
    kind_cap: [usize; NUM_KINDS],
    bases: [u32; NUM_BUCKETS],
    shadow_bases: [[u32; NUM_KINDS]; MAX_CASCADES],
    /// The ring list: `live_cap` slots after the caster lists, a soldier
    /// of a selected or hovered regiment each (selection_rings.rs).
    pub ring_base: u32,
    pub(crate) counts: Buffer,
    /// Per build thread (the living, then the fallen), where its entry
    /// goes on the camera's lists (unit_build.wgsl `Draw`, 12 bytes).
    pub(crate) draws: Buffer,
    pub args: Buffer,
    /// The arguments of the indexed draws, five words each: per bucket for
    /// the camera, then per caster list (`DRAW_ARGS` order, rings excluded).
    pub indexed_args: Buffer,
    regiments: Buffer,
    regiments_cap: usize,
    pub bucket_info: Buffer,
    /// Per pose slot, the record it poses: a region per kind of
    /// `kind_cap + CORPSE_CAP` entries, since a soldier or a body takes at
    /// most one slot a frame (unit_build.wgsl `list_entry`).
    pub(crate) pose_src: Buffer,
    pub(crate) pose_src_base: [u32; NUM_KINDS],
    /// Per kind: the slots in its region of the pose sources and of its
    /// pose buffer, its live capacity and the bodies.
    pub(crate) pose_cap: [u32; NUM_KINDS],
    /// Per kind, each drawn soldier's pose (shaders/unit_pose.wgsl):
    /// `pose_stride` slots of four floats per pose slot. One buffer per
    /// kind keeps each binding a kind's size.
    pub poses: [Buffer; NUM_KINDS],
    pub(crate) pose_stride: [u32; NUM_KINDS],
}

fn storage_buffer(device: &RenderDevice, label: &str, bytes: usize, extra: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: bytes.max(16) as u64,
        usage: BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

impl UnitAlloc {
    /// `pose_stride` is zero for every kind with the pose pass off.
    fn new(
        device: &RenderDevice,
        live_cap: usize,
        kind_cap: [usize; NUM_KINDS],
        pose_stride: [u32; NUM_KINDS],
    ) -> Self {
        let mut bases = [0u32; NUM_BUCKETS];
        let mut total = 0usize;
        for kind in 0..NUM_KINDS {
            for lod in 0..NUM_LODS {
                bases[kind * NUM_LODS + lod] = total as u32;
                total += kind_cap[kind] + CORPSE_CAP + MAX_GROUP as usize;
            }
        }
        let mut shadow_bases = [[0u32; NUM_KINDS]; MAX_CASCADES];
        for cascade in &mut shadow_bases {
            for (kind, base) in cascade.iter_mut().enumerate() {
                *base = total as u32;
                total += kind_cap[kind] + CORPSE_CAP + MAX_GROUP as usize;
            }
        }
        let ring_base = total as u32;
        total += live_cap;
        let regiments_cap = 256;
        let mut pose_src_base = [0u32; NUM_KINDS];
        let mut pose_cap = [0u32; NUM_KINDS];
        let mut sources = 0usize;
        for (kind, base) in pose_src_base.iter_mut().enumerate() {
            *base = sources as u32;
            pose_cap[kind] = (kind_cap[kind] + CORPSE_CAP) as u32;
            sources += kind_cap[kind] + CORPSE_CAP;
        }
        let limit = device.limits().max_storage_buffer_binding_size as usize;
        let poses = std::array::from_fn(|kind| {
            let bytes = (kind_cap[kind] + CORPSE_CAP) * pose_stride[kind] as usize * 16;
            if bytes > limit {
                error!("unit poses of kind {kind}: {bytes} bytes, past the device's {limit} per binding");
            }
            storage_buffer(device, "unit poses", bytes, crate::pose_log::copy_usage())
        });
        Self {
            soldiers: storage_buffer(
                device,
                "unit snapshot",
                live_cap * size_of::<GpuSoldier>(),
                BufferUsages::COPY_DST,
            ),
            live_cap,
            records: storage_buffer(
                device,
                "unit records",
                (live_cap + NUM_KINDS * CORPSE_CAP) * size_of::<crate::render_units::InstanceData>(),
                BufferUsages::COPY_DST | crate::pose_log::copy_usage(),
            ),
            smooth: storage_buffer(device, "unit smoothing", live_cap * SMOOTH_BYTES, crate::pose_log::copy_usage()),
            index_list: storage_buffer(device, "unit index list", total * 4, BufferUsages::empty()),
            kind_cap,
            bases,
            shadow_bases,
            ring_base,
            counts: storage_buffer(
                device,
                "unit bucket counts",
                COUNTERS * 4,
                BufferUsages::COPY_DST | crate::pose_log::copy_usage(),
            ),
            draws: storage_buffer(
                device,
                "unit draw places",
                (live_cap + NUM_KINDS * CORPSE_CAP) * 12,
                crate::pose_log::copy_usage(),
            ),
            args: storage_buffer(
                device,
                "unit draw args",
                (DRAW_ARGS + MAX_KINDS) * 16,
                BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            ),
            indexed_args: storage_buffer(
                device,
                "unit indexed draw args",
                (INDEXED_ARGS + MAX_KINDS) * 20,
                BufferUsages::INDIRECT,
            ),
            regiments: storage_buffer(
                device,
                "unit regiments",
                regiments_cap * size_of::<RegimentRecord>(),
                BufferUsages::COPY_DST,
            ),
            regiments_cap,
            bucket_info: storage_buffer(
                device,
                "unit bucket info",
                (1 + MAX_CASCADES) * BUCKET_SET_BYTES as usize,
                BufferUsages::COPY_DST,
            ),
            pose_src: storage_buffer(device, "unit pose sources", sources * 4, crate::pose_log::copy_usage()),
            pose_src_base,
            pose_cap,
            poses,
            pose_stride,
        }
    }
}

#[derive(Resource, Default)]
pub struct GpuUnitBuffers {
    pub alloc: Option<UnitAlloc>,
    params: UniformBuffer<BuildParams>,
    bind_group: Option<BindGroup>,
    /// The readback buffer the bind group holds. The asset can be
    /// recreated, and then the bind group follows.
    bound_readback: Option<BufferId>,
    /// The depth pyramid view the bind group holds (render_units_occlusion.rs).
    bound_pyramid: Option<TextureViewId>,
    /// Bumped whenever a buffer bound by a draw bind group is recreated.
    pub generation: u32,
    /// Threads of this frame's build dispatch.
    pub(crate) threads: u32,
    /// The pose pass runs this frame: the build hands out pose slots.
    pose_pass: bool,
    pose_params: UniformBuffer<PoseParams>,
    /// The pose pass's group 0, and the globals buffer it holds.
    pose_group: Option<BindGroup>,
    bound_globals: Option<BufferId>,
    /// Groups 1 and 2 of the pose pass.
    empty_group: Option<BindGroup>,
    /// Per kind, the pose pass's group 3, made for `kind_generation`.
    kind_groups: Vec<BindGroup>,
    kind_generation: u32,
    /// Per kind, `UVec4(kind, 0, 0, 0)` for group 3 binding 10.
    kind_uniforms: Vec<Buffer>,
}

/// Upload the snapshot when a new one arrived, the small per-frame inputs
/// every frame, and grow the buffers when a bigger battle starts.
#[allow(clippy::too_many_arguments)] // bevy system params
pub(crate) fn prepare_gpu_units(
    mut input: ResMut<GpuUnitInput>,
    mut buffers: ResMut<GpuUnitBuffers>,
    meshes: Query<&PullMeshGpu>,
    rigs: Query<(&ExtractedBucket, &UnitRig, &RigBuffer)>,
    pipelines: Res<GpuUnitPipelines>,
    pipeline_cache: Res<PipelineCache>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
    globals: Res<GlobalsBuffer>,
    pyramid: Res<crate::render_units_occlusion::UnitDepthPyramid>,
    mut body_logged: Local<Option<[u32; NUM_KINDS]>>,
) {
    if !input.enabled {
        return;
    }
    let _frame_log = crate::frame_log::time_prepare(input.fresh);
    let t0 = std::time::Instant::now();
    let n = input.n as usize;
    let kind_needed = input.kind_counts.map(|c| c as usize);
    // Pose slots per soldier of each kind: more for a kind with a bow rig.
    let mut pose_stride = [0; NUM_KINDS];
    if input.pose_pass {
        pose_stride = [POSE_SLOTS; NUM_KINDS];
        for (bucket, rig, _) in &rigs {
            let mut stride = if rig.rig.bow.params[3] > 0.5 { POSE_SLOTS_BOW } else { POSE_SLOTS };
            if rig.rig.skel.params[0] > 0 {
                stride += crate::unit_meshes::SKEL_JOINTS as u32;
            }
            pose_stride[bucket.0 / NUM_LODS] = stride;
        }
    }
    let grow = match &buffers.alloc {
        Some(a) => {
            a.live_cap < n
                || a.kind_cap.iter().zip(kind_needed).any(|(cap, need)| *cap < need)
                || a.pose_stride != pose_stride
        }
        None => true,
    };
    if grow {
        let live_cap = (n + n / 4).max(1024);
        let old = buffers.alloc.as_ref().map_or([0; NUM_KINDS], |a| a.kind_cap);
        let kind_cap = std::array::from_fn(|k| old[k].max(kind_needed[k]).max(256));
        info!(
            "unit gpu buffers: {live_cap} soldiers, index slots per kind {:?}, pose slots per soldier {pose_stride:?}",
            kind_cap.map(|c| c + CORPSE_CAP)
        );
        buffers.alloc = Some(UnitAlloc::new(&device, live_cap, kind_cap, pose_stride));
        buffers.generation += 1;
        buffers.bind_group = None;
        buffers.pose_group = None;
    }
    let buffers = &mut *buffers;
    let alloc = buffers.alloc.as_mut().expect("allocated above");

    if input.fresh {
        input.fresh = false;
        if n > 0 {
            queue.write_buffer(&alloc.soldiers, 0, bytemuck::cast_slice(&input.records[..n]));
        }
    }
    let n_regs = input.regiments.len();
    if n_regs > alloc.regiments_cap {
        alloc.regiments_cap = n_regs + n_regs / 2;
        alloc.regiments = storage_buffer(
            &device,
            "unit regiments",
            alloc.regiments_cap * size_of::<RegimentRecord>(),
            BufferUsages::COPY_DST,
        );
        buffers.bind_group = None;
    }
    if n_regs > 0 {
        queue.write_buffer(&alloc.regiments, 0, bytemuck::cast_slice(&input.regiments));
    }

    // The fallen: each new body lands in its ring slot of the corpse
    // region, once. Slots of one tick are mostly consecutive, so runs of
    // them go up in one write.
    if !input.corpse_pending.is_empty() {
        let record = size_of::<InstanceData>();
        let region = alloc.live_cap * record;
        let GpuUnitInput {
            corpse_pending,
            corpse_run,
            ..
        } = &mut *input;
        corpse_pending.sort_unstable_by_key(|(slot, _)| *slot);
        let mut start = 0;
        while start < corpse_pending.len() {
            let mut end = start + 1;
            while end < corpse_pending.len()
                && corpse_pending[end].0 == corpse_pending[end - 1].0 + 1
            {
                end += 1;
            }
            corpse_run.clear();
            corpse_run.extend(corpse_pending[start..end].iter().map(|(_, r)| *r));
            let offset = region + corpse_pending[start].0 as usize * record;
            queue.write_buffer(&alloc.records, offset as u64, bytemuck::cast_slice(corpse_run));
            start = end;
        }
        corpse_pending.clear();
    }

    // The bucket table: the camera's set, then one set per cascade whose
    // every level of a kind points at the cascade's caster list for it. The
    // casters draw the same triangles, grouped as their own mesh is.
    let mut info = [[[0u32; 4]; MAX_BUCKETS]; 1 + MAX_CASCADES];
    for mesh in &meshes {
        let b = mesh.bucket;
        let stride = alloc.pose_stride[b / NUM_LODS];
        info[0][b] = [alloc.bases[b], mesh.count, stride, mesh.shape.group];
        for c in 0..MAX_CASCADES {
            let base = alloc.shadow_bases[c][b / NUM_LODS];
            info[1 + c][b] = [base, mesh.cast_count, stride, mesh.cast_shape.group];
        }
    }
    queue.write_buffer(&alloc.bucket_info, 0, bytemuck::cast_slice(&info));
    let mut params = input.params;
    params.corpse_base = alloc.live_cap as u32;
    params.corpse_cap = CORPSE_CAP as u32;
    params.corpse_len = kinds_u32(|k| input.corpse_len[k]);
    params.buckets = info[0].map(UVec4::from_array);
    params.shadow_lists = casters_u32(|c, kind| alloc.shadow_bases[c][kind]);
    params.ring_base = alloc.ring_base;
    let cast_with = |field: usize| {
        casters_u32(|c, kind| info[1][kind * NUM_LODS + input.shadow_levels[c][kind] as usize][field])
    };
    params.shadow_corners = cast_with(1);
    params.shadow_groups = cast_with(3);
    params.pose_src_base = kinds_u32(|k| alloc.pose_src_base[k]);
    params.pose_cap = kinds_u32(|k| alloc.pose_cap[k]);
    params.pose_pass = input.pose_pass as u32;
    for mesh in &meshes {
        if mesh.fallen.is_some() {
            let kind = mesh.bucket / NUM_LODS;
            params.sprite.x = 1;
            params.sprite.y = crate::unit_glb::sprite_shadow() as u32;
            let cast_lod = input.shadow_levels[..(params.n_cascades as usize).min(MAX_CASCADES)]
                .iter()
                .map(|levels| levels[kind])
                .min()
                .unwrap_or(0);
            set_kind_u32(&mut params.sprite_cast_lod, kind, cast_lod);
            set_kind_u32(&mut params.sprite_corners, kind, mesh.fallen_count);
            set_kind_u32(&mut params.sprite_groups, kind, mesh.fallen_shape.group);
            set_kind_u32(&mut params.sprite_verts, kind, mesh.fallen_shape.verts);
        }
    }
    // The test reads last frame's pyramid with the camera it was drawn
    // with, when there is one and the camera did not cut since.
    params.occlude.y = 0;
    if let Some((clip, view)) = pyramid.last
        && params.occlude.x != 0
        && params.occlude.z == 0
    {
        params.occlude.y = pyramid.levels();
        params.occlude_clip = clip;
        params.occlude_view = view;
    }
    buffers.params.set(params);
    buffers.params.write_buffer(&device, &queue);
    buffers.threads = n as u32 + input.corpse_len.iter().sum::<u32>();
    buffers.pose_pass = input.pose_pass;
    // Per kind, whether a man drawn at the last level is posed for his
    // body alone: only where that level's mesh is uploaded and all body.
    let mut body = [0u32; NUM_KINDS];
    for mesh in &meshes {
        if mesh.bucket % NUM_LODS == NUM_LODS - 1 && mesh.body_only {
            body[mesh.bucket / NUM_LODS] = pose_body_mode();
        }
    }
    if *body_logged != Some(body) {
        *body_logged = Some(body);
        info!("unit pose: the last level posed for the body alone per kind {body:?}");
    }
    buffers.pose_params.set(PoseParams {
        src_base: kinds_u32(|k| alloc.pose_src_base[k]),
        stride: kinds_u32(|k| alloc.pose_stride[k]),
        cap: kinds_u32(|k| alloc.pose_cap[k]),
        body: kinds_u32(|k| body[k]),
    });
    buffers.pose_params.write_buffer(&device, &queue);

    // The readback asset arrives a frame or two after startup. No bind
    // group until then, so the pass waits and nothing draws.
    let Some(readback) = input.readback.as_ref().and_then(|h| gpu_buffers.get(h)) else {
        buffers.bind_group = None;
        return;
    };
    if buffers.bound_readback != Some(readback.buffer.id()) {
        buffers.bound_readback = Some(readback.buffer.id());
        buffers.bind_group = None;
    }
    let Some(pyramid_view) = pyramid.all.as_ref().or(pyramid.dummy.as_ref()) else {
        buffers.bind_group = None;
        return;
    };
    if buffers.bound_pyramid != Some(pyramid_view.id()) {
        buffers.bound_pyramid = Some(pyramid_view.id());
        buffers.bind_group = None;
    }
    if buffers.bind_group.is_none() {
        buffers.bind_group = Some(device.create_bind_group(
            "unit build bind group",
            &pipeline_cache.get_bind_group_layout(&pipelines.layout),
            &BindGroupEntries::sequential((
                buffers.params.binding().expect("written above"),
                alloc.soldiers.as_entire_binding(),
                alloc.regiments.as_entire_binding(),
                alloc.smooth.as_entire_binding(),
                alloc.records.as_entire_binding(),
                alloc.index_list.as_entire_binding(),
                alloc.counts.as_entire_binding(),
                alloc.args.as_entire_binding(),
                readback.buffer.as_entire_binding(),
                alloc.pose_src.as_entire_binding(),
                alloc.indexed_args.as_entire_binding(),
                alloc.draws.as_entire_binding(),
                pyramid_view,
            )),
        ));
    }
    if buffers.pose_pass {
        prepare_pose_groups(buffers, &rigs, &pipelines, &pipeline_cache, &device, &globals);
    }
    crate::render_units::PREPARE_US.fetch_add(
        t0.elapsed().as_micros() as u32,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The pose pass's bind groups: group 0 when the buffers or Bevy's globals
/// moved, group 3 per kind when the pose buffers moved.
fn prepare_pose_groups(
    buffers: &mut GpuUnitBuffers,
    rigs: &Query<(&ExtractedBucket, &UnitRig, &RigBuffer)>,
    pipelines: &GpuUnitPipelines,
    pipeline_cache: &PipelineCache,
    device: &RenderDevice,
    globals: &GlobalsBuffer,
) {
    let Some(alloc) = &buffers.alloc else {
        return;
    };
    let Some(globals_binding) = globals.buffer.binding() else {
        return;
    };
    let globals_id = globals.buffer.buffer().map(|b| b.id());
    if buffers.pose_group.is_none() || buffers.bound_globals != globals_id {
        buffers.bound_globals = globals_id;
        buffers.pose_group = Some(device.create_bind_group(
            "unit pose bind group",
            &pipeline_cache.get_bind_group_layout(&pipelines.pose_layout),
            &BindGroupEntries::sequential((
                buffers.pose_params.binding().expect("written above"),
                alloc.records.as_entire_binding(),
                alloc.pose_src.as_entire_binding(),
                alloc.counts.as_entire_binding(),
                globals_binding,
            )),
        ));
    }
    if buffers.empty_group.is_none() {
        buffers.empty_group = Some(device.create_bind_group(
            "unit pose empty bind group",
            &pipeline_cache.get_bind_group_layout(&pipelines.empty_layout),
            &[],
        ));
    }
    if buffers.kind_uniforms.is_empty() {
        buffers.kind_uniforms = (0..NUM_KINDS as u32)
            .map(|kind| {
                device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("unit pose kind"),
                    contents: bytemuck::bytes_of(&[kind, 0, 0, 0]),
                    usage: BufferUsages::UNIFORM,
                })
            })
            .collect();
    }
    if buffers.kind_groups.len() == NUM_KINDS && buffers.kind_generation == buffers.generation {
        return;
    }
    // Every level of a kind binds the same rig: take the first found.
    let mut kind_rigs: [Option<&RigBuffer>; NUM_KINDS] = [None; NUM_KINDS];
    for (bucket, _, rig) in rigs {
        kind_rigs[bucket.0 / NUM_LODS].get_or_insert(rig);
    }
    let layout = pipeline_cache.get_bind_group_layout(&pipelines.kind_layout);
    let groups: Option<Vec<BindGroup>> = (0..NUM_KINDS)
        .map(|kind| {
            let rig = kind_rigs[kind]?;
            Some(device.create_bind_group(
                "unit pose kind bind group",
                &layout,
                &BindGroupEntries::with_indices((
                    (6, rig.rig.as_entire_binding()),
                    (7, rig.clips.as_entire_binding()),
                    (9, alloc.poses[kind].as_entire_binding()),
                    (10, buffers.kind_uniforms[kind].as_entire_binding()),
                )),
            ))
        })
        .collect();
    if let Some(groups) = groups {
        buffers.kind_groups = groups;
        buffers.kind_generation = buffers.generation;
    }
}

/// Group 3 of every pulled bucket, rebuilt when the shared buffers moved.
#[allow(clippy::too_many_arguments, clippy::type_complexity)] // bevy system params
pub(crate) fn prepare_pull_bind_groups(
    mut commands: Commands,
    buffers: Res<GpuUnitBuffers>,
    custom_pipeline: Res<CustomPipeline>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    images: Res<RenderAssets<GpuImage>>,
    sun: Res<crate::render_units_shadow::SunBuffer>,
    (input, gpu_buffers): (Res<GpuUnitInput>, Res<RenderAssets<GpuShaderBuffer>>),
    meshes: Query<(
        Entity,
        &PullMeshGpu,
        Option<&ExtractedAtlas>,
        &RigBuffer,
        Option<&PulledBucketGpu>,
        Option<&crate::render_units::ExtractedFallenAtlas>,
    )>,
) {
    let (Some(alloc), Some(sun)) = (&buffers.alloc, sun.binding()) else {
        return;
    };
    // FL_OCCLUDE_CHECK: the layout has the reach buffer, so no bind group
    // until it uploads.
    let reach = input.reach.as_ref().and_then(|h| gpu_buffers.get(h));
    if crate::render_units_occlusion::bound_check() && reach.is_none() {
        return;
    }
    for (entity, mesh, atlas, rig, existing, fallen_atlas) in &meshes {
        if existing.is_some_and(|b| b.generation == buffers.generation && b.atlas_settled) {
            continue;
        }
        let (view, sampler, own_settled) = custom_pipeline.atlas_for(atlas, &images);
        let fallen_atlas = fallen_atlas.map(|a| crate::render_units::ExtractedAtlas(a.0));
        let (fallen_view, fallen_sampler, fallen_settled) =
            custom_pipeline.atlas_for(fallen_atlas.as_ref(), &images);
        let atlas_settled = own_settled && fallen_settled;
        let layout = pipeline_cache.get_bind_group_layout(&custom_pipeline.pull_layout);
        // Set 0 of the bucket table is the camera's, set 1 + c cascade c's.
        // An indexed level draws indexed into every one of them, the
        // cascades from the casters' own mesh where it has one.
        // Set 0 again for the dying and fallen of a card bucket (`set` past
        // the cascades), with their own mesh and the kind's atlas.
        let fallen_set = MAX_CASCADES as u64 + 1;
        let group = |set: u64| {
            let indexed = match set {
                0 => mesh.indexed.as_ref(),
                s if s == fallen_set => mesh.fallen.as_ref(),
                _ => mesh.cast.as_ref().or(mesh.indexed.as_ref()),
            };
            let corners = match indexed {
                Some((vertices, _)) => vertices,
                None => &mesh.vertices,
            };
            let (view, sampler) = if set == fallen_set { (fallen_view, fallen_sampler) } else { (view, sampler) };
            let set = if set == fallen_set { 0 } else { set };
            let entries = BindGroupEntries::with_indices((
                    (0, alloc.records.as_entire_binding()),
                    (1, alloc.index_list.as_entire_binding()),
                    (2, corners.as_entire_binding()),
                    (
                        3,
                        BufferBinding {
                            buffer: &alloc.bucket_info,
                            offset: set * BUCKET_SET_BYTES,
                            size: BufferSize::new(BUCKET_SET_BYTES),
                        },
                    ),
                    (4, view),
                    (5, sampler),
                    (6, rig.rig.as_entire_binding()),
                    (7, rig.clips.as_entire_binding()),
                    (8, sun.clone()),
                    (9, alloc.poses[mesh.bucket / NUM_LODS].as_entire_binding()),
                ));
            let mut entries = entries.to_vec();
            if let Some(reach) = reach {
                entries.push(BindGroupEntry { binding: 10, resource: reach.buffer.as_entire_binding() });
            }
            device.create_bind_group("unit pull bind group", &layout, &entries)
        };
        commands.entity(entity).insert(PulledBucketGpu {
            bind_group: group(0),
            index: mesh.indexed.as_ref().map(|(_, indices)| indices.clone()),
            shadow_index: mesh.cast.as_ref().or(mesh.indexed.as_ref()).map(|(_, indices)| indices.clone()),
            shadow: (1..=MAX_CASCADES as u64).map(group).collect(),
            fallen: mesh.fallen.as_ref().map(|(_, indices)| (group(fallen_set), indices.clone())),
            generation: buffers.generation,
            atlas_settled,
            bucket: mesh.bucket as u32,
        });
    }
}

/// What the compute passes run with: the build's three pipelines and its
/// bind group, and with the pose pass on, the pose pipeline and its groups.
struct BuildPass<'a> {
    alloc: &'a UnitAlloc,
    bind_group: &'a BindGroup,
    build: &'a ComputePipeline,
    finalize: &'a ComputePipeline,
    scatter: &'a ComputePipeline,
    pose: Option<(&'a ComputePipeline, &'a BindGroup, &'a BindGroup)>,
}

/// The compute passes' pipelines and bind groups, once every one of them
/// is ready; none before.
fn build_pass<'a>(
    buffers: &'a GpuUnitBuffers,
    pipelines: &GpuUnitPipelines,
    pipeline_cache: &'a PipelineCache,
) -> Option<BuildPass<'a>> {
    let (Some(alloc), Some(bind_group)) = (&buffers.alloc, &buffers.bind_group) else {
        return None;
    };
    let pose = match buffers.pose_pass {
        true => match (
            pipeline_cache.get_compute_pipeline(pipelines.pose),
            &buffers.pose_group,
            &buffers.empty_group,
        ) {
            (Some(pose), Some(group), Some(empty)) if buffers.kind_groups.len() == NUM_KINDS => {
                Some((pose, group, empty))
            }
            _ => return None,
        },
        false => None,
    };
    Some(BuildPass {
        alloc,
        bind_group,
        build: pipeline_cache.get_compute_pipeline(pipelines.build)?,
        finalize: pipeline_cache.get_compute_pipeline(pipelines.finalize)?,
        scatter: pipeline_cache.get_compute_pipeline(pipelines.scatter)?,
        pose,
    })
}

/// The soldiers can be drawn on the GPU path this frame: the compute
/// passes run, and every bucket has its draw's bind group for the current
/// buffers, bound to its own atlas (render_units.rs `UnitDrawReady`).
pub(crate) fn gpu_units_ready(
    buffers: &GpuUnitBuffers,
    pipelines: &GpuUnitPipelines,
    pipeline_cache: &PipelineCache,
    buckets: &Query<(&PullMeshGpu, Option<&PulledBucketGpu>)>,
) -> bool {
    build_pass(buffers, pipelines, pipeline_cache).is_some()
        && buckets
            .iter()
            .all(|(_, b)| b.is_some_and(|b| b.generation == buffers.generation && b.atlas_settled))
}

/// The compute passes, recorded into the frame's encoder before the sun's
/// shadow pass and the main passes of the view: clear the counters, build
/// every soldier, turn the counts into draw arguments, place each drawn
/// soldier on his bucket's list, near to far on the near levels, then pose
/// each drawn soldier once per kind. The shadow cascades draw from the same
/// lists (render_units_shadow.rs), so the passes must come first or they
/// draw last frame's. Until every pipeline and bind group is ready nothing
/// runs, and the draws keep last frame's lists, records and poses together.
pub(crate) fn run_unit_build_pass(
    buffers: Res<GpuUnitBuffers>,
    pipelines: Res<GpuUnitPipelines>,
    pipeline_cache: Res<PipelineCache>,
    mut pose_log: Option<ResMut<crate::pose_log::PoseLogGpu>>,
    mut ctx: RenderContext,
) {
    let Some(BuildPass { alloc, bind_group, build, finalize, scatter, pose }) =
        build_pass(&buffers, &pipelines, &pipeline_cache)
    else {
        return;
    };
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();
    encoder.clear_buffer(&alloc.counts, 0, None);
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("unit build"),
        timestamp_writes: None,
    });
    // Shows up in the overlay's GPU list as `unit_build`.
    let span = diagnostics.pass_span(&mut pass, "unit_build");
    pass.set_bind_group(0, &**bind_group, &[]);
    if buffers.threads > 0 {
        pass.set_pipeline(build);
        pass.dispatch_workgroups(buffers.threads.div_ceil(64), 1, 1);
    }
    pass.set_pipeline(finalize);
    pass.dispatch_workgroups(1, 1, 1);
    if buffers.threads > 0 {
        pass.set_pipeline(scatter);
        pass.dispatch_workgroups(buffers.threads.div_ceil(64), 1, 1);
    }
    span.end(&mut pass);
    drop(pass);

    let Some((pose, group, empty)) = pose else {
        return;
    };
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("unit pose"),
        timestamp_writes: None,
    });
    // Shows up in the overlay's GPU list as `unit_pose`.
    let span = diagnostics.pass_span(&mut pass, "unit_pose");
    pass.set_pipeline(pose);
    pass.set_bind_group(0, &**group, &[]);
    pass.set_bind_group(1, &**empty, &[]);
    pass.set_bind_group(2, &**empty, &[]);
    for (kind, kind_group) in buffers.kind_groups.iter().enumerate() {
        pass.set_bind_group(3, &**kind_group, &[]);
        pass.dispatch_workgroups_indirect(&alloc.args, ((POSE_ARG + kind) * 16) as u64);
    }
    span.end(&mut pass);
    drop(pass);
    // FL_LOG_POSE: this frame's smoothing state and poses, copied for the
    // read after the submit (pose_log.rs).
    if let Some(log) = pose_log.as_deref_mut() {
        log.copy(encoder, alloc);
    }
}

pub struct GpuUnitRenderPlugin;

impl Plugin for GpuUnitRenderPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/unit_build.wgsl");
        embedded_asset!(app, "shaders/unit_pose_pass.wgsl");
        app.init_resource::<SoldierSnapshot>()
            .init_resource::<GpuFrameInput>()
            .init_resource::<OcclusionProbe>()
            .add_systems(Startup, (setup_counts_readback, setup_reach_readback).run_if(gpu_sync))
            .add_systems(
                PostUpdate,
                (pack_soldier_snapshot, build_frame_params)
                    .chain()
                    .after(bevy::light::SimulationLightSystems::UpdateDirectionalLightCascades)
                    .run_if(gpu_sync),
            );
        app.sub_app_mut(RenderApp)
            .init_resource::<GpuUnitInput>()
            .init_resource::<GpuUnitBuffers>()
            .add_systems(RenderStartup, init_gpu_unit_pipelines)
            .add_systems(ExtractSchedule, (extract_gpu_units, extract_pull_meshes))
            .add_systems(
                Render,
                (
                    prepare_gpu_units
                        .in_set(RenderSystems::PrepareResources)
                        .after(crate::render_units::prepare_instance_buffers),
                    prepare_pull_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core3d,
                run_unit_build_pass
                    .before(bevy::pbr::per_view_shadow_pass::<{ bevy::pbr::EARLY_SHADOW_PASS }>)
                    .before(Core3dSystems::MainPass),
            );
    }

    /// The device exists by now: decide the path once. Storage buffers in
    /// the vertex stage, atomics and indirect draws are core WebGPU, but a
    /// downlevel backend can lack the first, and then the CPU path stays.
    fn finish(&self, app: &mut App) {
        let requested = !std::env::var("FL_GPU_SYNC").is_ok_and(|v| v == "0");
        let check = std::env::var("FL_GPU_CHECK").is_ok();
        let pose_pass = !std::env::var("FL_POSE_PASS").is_ok_and(|v| v == "0");
        let supported = match (
            app.world().get_resource::<RenderAdapter>(),
            app.world().get_resource::<RenderDevice>(),
        ) {
            (Some(adapter), Some(device)) => {
                adapter
                    .get_downlevel_capabilities()
                    .flags
                    .contains(DownlevelFlags::VERTEX_STORAGE)
                    && device.limits().max_storage_buffers_per_shader_stage >= STORAGE_BUFFERS
            }
            _ => false,
        };
        if requested && !supported {
            warn!(
                "this device lacks vertex storage buffers or allows fewer than {STORAGE_BUFFERS} per stage: the CPU unit path runs instead"
            );
        }
        if requested && supported {
            info!("unit render data built on the GPU (FL_GPU_SYNC=0 for the CPU path)");
        }
        if check && requested && supported {
            info!("FL_GPU_CHECK: the CPU sweep runs too, counts compared per frame");
        }
        if requested && supported && !pose_pass {
            info!("FL_POSE_PASS=0: each corner poses itself");
        }
        app.insert_resource(GpuSyncConfig {
            enabled: requested && supported,
            check,
            pose_pass,
        });
        if requested && supported {
            app.init_resource::<SnapshotHandoff>();
        }
    }
}

/// Which bucket entity draws pulled: every unit bucket in GPU mode.
pub fn pull_mesh_for(
    mesh: &Mesh,
    bucket: &InstanceBucket,
    cfg: &GpuSyncConfig,
    cast_source: Option<&Mesh>,
    light: bool,
    card: Option<(&Mesh, &[[f32; 4]])>,
) -> Option<PullMesh> {
    cfg.enabled.then(|| PullMesh::from_mesh(mesh, bucket.0, cast_source, light, card)).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vertices shaded per triangle with a first-in first-out cache.
    fn shaded_per_triangle(indices: &[u32], cache: usize) -> f32 {
        let mut fifo = std::collections::VecDeque::new();
        let mut shaded = 0;
        for &i in indices {
            if fifo.contains(&i) {
                continue;
            }
            shaded += 1;
            fifo.push_back(i);
            if fifo.len() > cache {
                fifo.pop_front();
            }
        }
        shaded as f32 / (indices.len() / 3) as f32
    }

    /// A grid of quads, two triangles each, listed column by column so
    /// neighbouring triangles are far apart in the list.
    fn grid(n: u32) -> Vec<u32> {
        let mut out = Vec::new();
        for x in 0..n {
            for y in 0..n {
                let v = |x: u32, y: u32| y * (n + 1) + x;
                out.extend([v(x, y), v(x + 1, y), v(x, y + 1)]);
                out.extend([v(x + 1, y), v(x + 1, y + 1), v(x, y + 1)]);
            }
        }
        out
    }

    fn sorted_triangles(indices: &[u32]) -> Vec<[u32; 3]> {
        let mut tris: Vec<[u32; 3]> = indices
            .chunks(3)
            .map(|t| {
                let mut t = [t[0], t[1], t[2]];
                t.sort();
                t
            })
            .collect();
        tris.sort();
        tris
    }

    #[test]
    fn tipsify_keeps_the_triangles_and_reuses_vertices() {
        let n = 30;
        let indices = grid(n);
        let vertices = ((n + 1) * (n + 1)) as usize;
        let ordered = tipsify(&indices, vertices, VERTEX_CACHE);
        assert_eq!(sorted_triangles(&ordered), sorted_triangles(&indices));
        // Each triangle keeps its winding: its corners in the same cyclic order.
        let windings = |list: &[u32]| {
            let mut w: Vec<[u32; 3]> = list
                .chunks(3)
                .map(|t| {
                    let r = (0..3).min_by_key(|&k| t[k]).unwrap();
                    [t[r], t[(r + 1) % 3], t[(r + 2) % 3]]
                })
                .collect();
            w.sort();
            w
        };
        assert_eq!(windings(&ordered), windings(&indices));
        let before = shaded_per_triangle(&indices, VERTEX_CACHE);
        let after = shaded_per_triangle(&ordered, VERTEX_CACHE);
        assert!(after < 0.8 * before, "{before} to {after}");
    }

    /// Each triangle as its corners' positions from its lowest one on, so
    /// the winding counts, and the atlas point it samples.
    fn faces(tris: impl Iterator<Item = ([[u32; 3]; 3], u32)>) -> Vec<([[u32; 3]; 3], u32)> {
        let mut out: Vec<_> = tris
            .map(|(p, atlas)| {
                let r = (0..3).min_by_key(|&k| p[k]).unwrap();
                ([p[r], p[(r + 1) % 3], p[(r + 2) % 3]], atlas)
            })
            .collect();
        out.sort();
        out
    }

    /// A far level samples one atlas point per triangle. Welded, it keeps
    /// every triangle with its winding, each triangle starts at a vertex no
    /// other triangle starts at and that vertex carries its atlas point, and
    /// the group list repeats the soldier's list at vertex-count offsets.
    #[test]
    fn weld_shares_corners_and_keeps_each_atlas_point() {
        let n = 12;
        let list = grid(n);
        let corners: Vec<PullVertex> = list
            .iter()
            .enumerate()
            .map(|(k, &v)| PullVertex {
                position: [(v % (n + 1)) as f32, 0.0, (v / (n + 1)) as f32],
                part: 2.0,
                normal: [0.0, 1.0, 0.0],
                pivot: 0.5,
                color: u32::MAX,
                atlas_uv: (k / 3) as u32 * 7 + 1,
                skin: 0,
                weight: 0.0,
            })
            .collect();
        let m = weld(&corners, false);
        assert!(m.flat_atlas);
        let per = corners.len();
        assert_eq!(m.indices.len(), per * m.group as usize);
        assert!(m.group > 1);
        let verts = m.vertices.len() as u32;
        assert!(verts < per as u32 / 2, "{verts} vertices for {per} corners");
        assert!(m.indices[per..2 * per].iter().zip(&m.indices[..per]).all(|(b, a)| *b == a + verts));
        let one = &m.indices[..per];
        let pos = |i: u32| m.vertices[i as usize].position.map(f32::to_bits);
        let welded = faces(one.chunks(3).map(|t| ([pos(t[0]), pos(t[1]), pos(t[2])], m.vertices[t[0] as usize].atlas_uv)));
        let original = faces(
            corners
                .chunks(3)
                .map(|t| ([t[0], t[1], t[2]].map(|c| c.position.map(f32::to_bits)), t[0].atlas_uv)),
        );
        assert_eq!(welded, original);
        let mut firsts: Vec<u32> = one.chunks(3).map(|t| t[0]).collect();
        firsts.sort();
        firsts.dedup();
        assert_eq!(firsts.len(), per / 3);
    }

    /// The octahedral normal words decode, as the shader does it, to within
    /// 1e-3 of the directions packed.
    #[test]
    fn oct_normals_round_trip() {
        let decode = |w: u32| -> Vec3 {
            let p = Vec2::new((w & 0xffff) as f32, (w >> 16) as f32) / 65535.0 * 2.0 - Vec2::ONE;
            let mut n = Vec3::new(p.x, p.y, 1.0 - p.x.abs() - p.y.abs());
            let t = (-n.z).max(0.0);
            n.x += if n.x >= 0.0 { -t } else { t };
            n.y += if n.y >= 0.0 { -t } else { t };
            n.normalize()
        };
        let mut worst = 0.0f32;
        for i in 0..40 {
            for j in 0..80 {
                let theta = std::f32::consts::PI * (i as f32 + 0.5) / 40.0;
                let phi = std::f32::consts::TAU * j as f32 / 80.0;
                let n = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
                worst = worst.max((decode(oct_encode(n.into())) - n).length());
            }
        }
        for n in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
            worst = worst.max((decode(oct_encode(n.into())) - n).length());
        }
        assert!(worst < 1e-3, "worst {worst}");
    }

    /// A level whose atlas coordinate varies across a triangle keeps it
    /// interpolated and welds only corners that agree in everything.
    #[test]
    fn weld_keeps_an_interpolated_atlas() {
        let corner = |x: f32, atlas: u32| PullVertex {
            position: [x, 0.0, 0.0],
            part: 0.0,
            normal: [0.0, 1.0, 0.0],
            pivot: 0.0,
            color: 0,
            atlas_uv: atlas,
            skin: 0,
            weight: 0.0,
        };
        let corners = [
            corner(0.0, 1), corner(1.0, 2), corner(2.0, 3),
            corner(2.0, 3), corner(1.0, 2), corner(3.0, 4),
            corner(3.0, 9), corner(1.0, 2), corner(0.0, 1),
        ];
        let m = weld(&corners, false);
        assert!(!m.flat_atlas);
        // Corner (3, 9) differs from (3, 4) in its atlas coordinate only.
        assert_eq!(m.vertices.len(), 5);
    }

    #[test]
    fn weld_cast_keeps_every_triangle_and_its_winding() {
        let corner = |x: f32, z: f32, normal: f32, atlas: u32| PullVertex {
            position: [x, 0.0, z],
            part: 0.0,
            normal: [normal, 1.0, 0.0],
            pivot: 0.0,
            color: atlas,
            atlas_uv: atlas,
            skin: 0,
            weight: 0.0,
        };
        // Two triangles on four positions, each corner with its own normal,
        // colour and atlas point.
        let corners = [
            corner(0.0, 0.0, 0.0, 1), corner(1.0, 0.0, 0.1, 2), corner(0.0, 1.0, 0.2, 3),
            corner(1.0, 0.0, 0.3, 4), corner(1.0, 1.0, 0.4, 5), corner(0.0, 1.0, 0.5, 6),
        ];
        let m = weld_cast(&corners);
        assert_eq!(m.vertices.len(), 4);
        let at = |i: u32| m.vertices[i as usize].position;
        let mut tris: Vec<[[f32; 3]; 3]> =
            m.indices[..corners.len()].chunks(3).map(|t| [at(t[0]), at(t[1]), at(t[2])]).collect();
        // Each triangle is one of the input's, its corners in the same
        // cyclic order.
        for t in corners.chunks(3) {
            let want = [t[0].position, t[1].position, t[2].position];
            let k = tris
                .iter()
                .position(|got| (0..3).any(|r| (0..3).all(|j| got[(j + r) % 3] == want[j])))
                .expect("a triangle of the input");
            tris.remove(k);
        }
        assert!(tris.is_empty());
    }
}
