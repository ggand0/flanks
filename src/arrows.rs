//! Arrow projectiles: a SoA pool + instanced draws, never entities
//! Arrows are real objects: a solved ballistic launch,
//! 30 Hz flight under gravity, and damage applied to whatever body the
//! shaft actually crosses. No hit rolls at fire time, no accuracy auras:
//! friendly fire, the high-ground range bonus, and shield facing all
//! emerge from the flight itself. The one exception:
//! a shaft passes through the men of its own regiment (`update_arrows`).
//!
//! Ordering contract: `update_arrows` runs after `step_sim` (fresh grid,
//! index-stable columns, spawn buffers filled) and before
//! `process_deaths` (hp/death_t writes join this tick's death sweep and
//! morale pass).

use bevy::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// Nanoseconds spent in `update_arrows` and `sync_arrow_instances` since
/// the overlay last read them (overlay.rs, the fps line).
pub static ARROW_UPDATE_NS: AtomicU64 = AtomicU64::new(0);
pub static ARROW_PACK_NS: AtomicU64 = AtomicU64::new(0);

/// Adds the time since its making to a counter when dropped.
struct Timed(&'static AtomicU64, std::time::Instant);

impl Drop for Timed {
    fn drop(&mut self) {
        self.0.fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

use bevy::camera::visibility::NoFrustumCulling;
use bevy::render::batching::NoAutomaticBatching;

use crate::render_units::{InstanceData, InstanceMaterialData};
use crate::unit_types::{TYPES, missile};
use crate::units::hash01;

/// The missile factor's clamp: +/-12 caps the damage spread of the
/// missile curve at about 20x either way.
const MISSILE_FACTOR_CLAMP: f32 = 12.0;

/// Live-arrow pool cap. Sized ~4x the steady state of a 200k battle with
/// a full archer rear rank; looses past it are dropped and counted.
pub const ARROW_CAP: usize = 65_536;
/// Arrows stuck in the ground persist up to this many (ring buffer,
/// oldest overwritten). FL_ARROW_LITTER overrides; 0 disables.
const LITTER_CAP_DEFAULT: usize = 50_000;
/// Body-hit lateral radius (m): the shaft passes within this of a
/// soldier's axis to strike him. A man is about 0.5 m across the torso
/// and 0.8 m with his arms.
pub(crate) const HIT_RADIUS: f32 = 0.35;
/// How far over a man's head a shaft still strikes him (m): the top of
/// his hit band, below the launch height (LAUNCH_OVER_HEAD) or shooters
/// hit themselves.
pub(crate) const HIT_OVER_HEAD: f32 = 0.05;
/// The last metres before the man aimed at, where the flat shot comes
/// down on him: a friendly block there is not read by the loft test.
const LOFT_NEAR_TARGET: f32 = 2.0;
/// How far from the edge of his own regiment's block a man still shoots
/// flat through it, in rank pitches along the shot, past the `HIT_RADIUS`
/// by which the edge lies outside the outer rank's places. Shooting
/// straight out, a man of the outer rank leaves the block after that
/// radius, a man of the second rank after one pitch more and a man of the
/// third after two, so one and a half lets the first two ranks through and
/// holds the third. It is measured along the shot and not as his depth from
/// the edge: a shot along the line of a wide rank, through every comrade of
/// it, is held, and a second-rank man's is let through to within about 45
/// degrees of straight out. Such a shaft wounds no comrade, for a shaft
/// passes through the men of its own regiment (`update_arrows`).
const OWN_FLAT_RANKS: f32 = 1.5;
/// FL_WOUND=<share> overrides `missile::WOUND_SHARE` for calibration.
fn wound_share() -> f32 {
    static W: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *W.get_or_init(|| crate::util::env_or("FL_WOUND", missile::WOUND_SHARE).clamp(0.0, 1.0))
}
/// Collision tests only run below the tallest body plus this.
pub(crate) const STRIKE_MARGIN: f32 = 0.3;
/// How far over his own head an archer's arrow leaves the bow
/// (sim/soldier/fight.rs). Above the body-hit band's top margin below, or a
/// shaft is inside its own shooter at flight-time zero and kills him.
pub const LAUNCH_OVER_HEAD: f32 = 0.25;
/// The point an archer aims at on a man, as a share of the man's height.
pub const AIM_HEIGHT: f32 = 0.7;

/// One loosed arrow, queued by step_sim's integrate chunks (per-chunk
/// buffers, no write races) and drained here the same tick.
pub struct ArrowSpawn {
    pub pos: Vec3,
    pub vel: Vec3,
    pub team: u8,
    /// Shooter regiment (kill attribution feeds morale).
    pub group: u32,
    /// The man who loosed it and whether his arc was the lob, for the
    /// arrow log (`arrow_log`).
    pub shooter: u32,
    pub lob: bool,
    /// Loosed at a man or a point the shooter does not see (sim/soldier
    /// fight.rs `loose`), for the tally (`ArrowStats::unseen_total`).
    pub unseen: bool,
}

#[derive(Resource, Default)]
pub struct ArrowSpawns(pub Vec<Vec<ArrowSpawn>>);

/// All live arrows, structure-of-arrays.
#[derive(Resource, Default)]
pub struct Arrows {
    pub pos: Vec<Vec3>,
    /// Position at the previous fixed tick; rendering lerps prev -> pos.
    pub pos_prev: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    /// The shaft's heading and climb from its velocity, set at the tick
    /// (the frame's instance packing reads them instead of taking two
    /// arctangents per arrow per frame).
    pub yaw: Vec<f32>,
    pub pitch: Vec<f32>,
    pub team: Vec<u8>,
    pub group: Vec<u32>,
    /// Stable per-arrow id (monotonic): swap-removes reindex the pool
    /// every tick, so anything that follows ONE arrow across frames —
    /// the attached fly-loop sounds (audio.rs) — tracks this instead.
    pub id: Vec<u32>,
    next_id: u32,
    /// Where and how fast it left the bow, and the ticks it has flown:
    /// its path so far for the arrow view (`FL_ARROW_VIZ`), exact from
    /// these three since the flight is a fixed sum of steps.
    pub launch: Vec<Vec3>,
    pub launch_vel: Vec<Vec3>,
    pub age: Vec<u16>,
}

impl Arrows {
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    fn swap_remove(&mut self, i: usize) {
        self.pos.swap_remove(i);
        self.pos_prev.swap_remove(i);
        self.vel.swap_remove(i);
        self.yaw.swap_remove(i);
        self.pitch.swap_remove(i);
        self.team.swap_remove(i);
        self.group.swap_remove(i);
        self.id.swap_remove(i);
        self.launch.swap_remove(i);
        self.launch_vel.swap_remove(i);
        self.age.swap_remove(i);
    }

    fn clear(&mut self) {
        self.pos.clear();
        self.pos_prev.clear();
        self.vel.clear();
        self.yaw.clear();
        self.pitch.clear();
        self.team.clear();
        self.group.clear();
        self.id.clear();
        self.launch.clear();
        self.launch_vel.clear();
        self.age.clear();
    }
}

/// Per-regiment velocity (m/s, EMA-smoothed): the volley lead, and the
/// range tests' closing speed. Updated here each tick from the men's
/// mean velocity (`GroupData::vel`), read by step_sim's loose the next
/// tick.
#[derive(Resource, Default)]
pub struct RegTracks {
    pub vel: Vec<Vec2>,
}

/// Per-tick counters, which the audio budgets and the overlay read, and the
/// battle's totals (`reset`).
#[derive(Resource, Default)]
pub struct ArrowStats {
    /// Arrows loosed this tick.
    pub loosed: usize,
    /// Arrows that ended their flight this tick (body or ground).
    pub landed: usize,
    /// Bodies struck this tick.
    pub hits: usize,
    /// Looses dropped at the pool cap (cumulative; should stay 0).
    pub dropped: u64,
    /// Since the battle's start, for the archery tally: arrows loosed, and by the
    /// victim's team and kind the men struck, wounded and killed.
    pub loosed_total: u64,
    /// Arrows loosed since the battle's start, by the shooters' team.
    pub loosed_team: [u64; 2],
    /// Of `loosed_total`, those loosed at a man or a point the shooter does
    /// not see (`ArrowSpawn::unseen`).
    pub unseen_total: u64,
    pub struck: [[u32; crate::unit_types::NUM_KINDS]; 2],
    pub wounded: [[u32; crate::unit_types::NUM_KINDS]; 2],
    pub killed: [[u32; crate::unit_types::NUM_KINDS]; 2],
}

/// Arrows standing in the ground where they landed (ring buffer like
/// `Corpses`): the battlefield keeps the story of every volley.
#[derive(Resource)]
pub struct StuckArrows {
    data: Vec<InstanceData>,
    cursor: usize,
    cap: usize,
    dirty: bool,
}

impl Default for StuckArrows {
    fn default() -> Self {
        Self {
            data: Vec::new(),
            cursor: 0,
            cap: crate::util::env_or("FL_ARROW_LITTER", LITTER_CAP_DEFAULT),
            dirty: false,
        }
    }
}

impl StuckArrows {
    fn push(&mut self, inst: InstanceData) {
        if self.cap == 0 {
            return;
        }
        if self.data.len() < self.cap {
            self.data.push(inst);
        } else {
            self.data[self.cursor] = inst;
            self.cursor = (self.cursor + 1) % self.cap;
        }
        self.dirty = true;
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.cursor = 0;
        self.dirty = true;
    }
}

/// Live-arrow instanced draw bucket (refilled every frame).
#[derive(Component)]
struct ArrowBucket;
/// Stuck-arrow instanced draw bucket (refreshed when the ring changes).
#[derive(Component)]
struct StuckBucket;

pub struct ArrowsPlugin;

impl Plugin for ArrowsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Arrows>()
            .init_resource::<ArrowSpawns>()
            .init_resource::<RegTracks>()
            .init_resource::<ArrowStats>()
            .init_resource::<StuckArrows>()
            .init_resource::<ArrowMarks>()
            .add_systems(
                FixedUpdate,
                (
                    ammo_tally
                        .after(crate::sim::take_tick)
                        .before(crate::sim::step_sim),
                    update_arrows
                        .after(crate::sim::step_sim)
                        .before(crate::combat::process_deaths),
                )
                    .in_set(crate::game_state::SimSet),
            );
    }
}

/// The arrows on screen: the flying shafts, the ground litter and the
/// arrow view (`FL_ARROW_VIZ`).
pub struct ArrowsViewPlugin;

impl Plugin for ArrowsViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_arrow_buckets)
            .add_systems(Update, (sync_arrow_instances, sync_stuck_instances, draw_arrow_viz));
    }
}

/// The arrow mesh rides the SAME instanced pipeline as units (any entity
/// with InstanceMaterialData is queued): one bucket for flying arrows,
/// one for the ground litter. Same NoAutomaticBatching requirement as
/// the unit buckets.
fn setup_arrow_buckets(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>) {
    let mesh = meshes.add(crate::unit_glb::arrow_mesh());
    commands.spawn((
        Mesh3d(mesh.clone()),
        InstanceMaterialData::default(),
        ArrowBucket,
        NoFrustumCulling,
        NoAutomaticBatching,
    ));
    commands.spawn((
        Mesh3d(mesh),
        InstanceMaterialData::default(),
        StuckBucket,
        NoFrustumCulling,
        NoAutomaticBatching,
    ));
}

/// A friendly regiment as the loft test reads it (sim/job.rs
/// `loft_blocks`): its block as its men's bodies take it up (`rect`: its
/// outer places and a body's hit radius past them), the ground under its
/// men's centroid (`floor`), its men's height (`head`), its rank pitch
/// (`rank`) and which regiment it is (`group`). A tower's garrison is the
/// disc of its drum at the roof's floor: its men at the loops below stand
/// inside the stone.
#[derive(Clone, Copy)]
pub struct LoftBlock {
    pub rect: crate::formation::BlockRect,
    pub floor: f32,
    pub head: f32,
    pub rank: f32,
    pub group: u32,
}

/// Solve a launch velocity from `from` to `to` for the shooter's bow `bow`:
/// a speed in its band (`MissileSpec::speed_min`, `speed_max`) and an arc
/// that fits, launched in its elevation band (`MissileSpec::elevation_ok`).
/// The flat low-root solution at full draw when the shot is not `blind`, it
/// lies in that band and the path clears every friendly block and the
/// ground en route; otherwise the
/// slowest lofted arc that reaches, a high lob just over the crowd (the
/// loft over friendlies), when it lies in the band, clears the ground and
/// neither it nor its typical miss comes down through or into the men of
/// another friendly regiment (`lob_clears`); otherwise None: no arc in the
/// band reaches the man without striking the ground, a wall, its parapet,
/// its merlons or friends first, and the archer does not loose at him.
/// A `blind` shot, at a man or a point the archer sees nothing of, is the
/// lob or none: a flat shaft at something behind a wall or a tower passes
/// just over what hides it, where his friends on the wall stand, and the
/// blind miss is six times the aimed one (`missile::SIGHT_ERR`).
/// `blocks` are the shooter's side's
/// regiments (`LoftBlock`): the flat arc lofts over a block it passes over
/// low enough to strike a man of it, the block of another regiment read
/// with the arc's typical miss (`flat_clears`), but not over his own
/// regiment's, `own`, where he stands in one of the two ranks nearest the
/// edge the shot leaves it by (`OWN_FLAT_RANKS`). `from_floor` is the
/// floor the shooter stands on and `to_floor` the floor under the point
/// aimed at; the stone is read from `start` m along the line on
/// (`along_line`). `spread` is the bow's typical miss for a level shot
/// before its growth with the launch's elevation (`missile::scatter`), one
/// standard deviation of the turn off the solved launch in heading and
/// elevation (`missile::MISS_SD`): an arc whose typical miss would end in
/// the stone the shooter stands on, or in a piece that stands in the way
/// farther out, is none (`miss_clears`), nor is a lob whose typical miss
/// would end among friends (`lob_clears`). With the launch, whether it is
/// the lob.
#[allow(clippy::too_many_arguments)]
pub fn solve_shot(
    from: Vec3,
    from_floor: f32,
    to: Vec3,
    to_floor: f32,
    start: f32,
    spread: f32,
    blind: bool,
    bow: &crate::unit_types::MissileSpec,
    own: u32,
    blocks: &[LoftBlock],
    terrain: &crate::terrain::Terrain,
) -> Option<(Vec3, bool)> {
    let flat = to.xz() - from.xz();
    let d = flat.length().max(0.5);
    let dir = flat / d;
    let dy = to.y - from.y;
    let g = missile::GRAVITY;
    let arc_y = |s: f32, tan: f32, vv: f32| from.y + s * tan - g * s * s * (1.0 + tan * tan) / (2.0 * vv);
    // Where the arc is highest along the line.
    let apex = |tan: f32, vv: f32| tan * vv / (g * (1.0 + tan * tan));
    let line = Line { from, from_floor, dir, d, to_floor, start };

    let mut vv = bow.speed_max * bow.speed_max;
    let disc = vv * vv - g * (g * d * d + 2.0 * dy * vv);
    let mut lofted = blind || disc <= 0.0;
    let mut tan = f32::MAX;
    if !lofted {
        tan = (vv - disc.sqrt()) / (g * d);
        // The flat arc turned down by its typical miss in elevation, and
        // its miss in heading (radians), grown with its elevation as
        // `miss_clears` grows them.
        let elevation = tan.atan();
        let miss = spread * missile::scatter(elevation);
        let down = if miss > 0.0 { missile::short_of_vertical(elevation - miss * missile::ELEVATION_ERR).tan() } else { tan };
        lofted = !bow.elevation_ok(tan) || !flat_clears(from, dir, d, own, blocks, |s| arc_y(s, tan, vv), |s| arc_y(s, down, vv), miss, terrain);
    }
    // Ground RISING above the shooter's feet blocks the flat shot where
    // the arc passes under a head standing on it: firing up a slope, the
    // flat arc threads exactly where the uphill front rank's heads are
    // (rear archers shot their own front rows), or into the hillside.
    // Only ground a man stands on counts; flat fields keep their flat
    // volleys and downhill stays a sniping shot.
    if !lofted && !arc_clears(&line, |s| arc_y(s, tan, vv), apex(tan, vv), terrain, true) {
        lofted = true;
    }
    // A flat shot whose typical miss would end in the stone he stands on,
    // his own battlement among it, or in a tower or a wall it passes on
    // the way, is no flat shot for him.
    if !lofted && !miss_clears(&line, tan, vv, spread, false, terrain) {
        lofted = true;
    }
    if lofted {
        // Slowest speed that still reaches -> the high root sits near
        // the minimum-energy 45 degrees, +15% keeps it a clean lob
        // instead of a grazing edge case.
        let vmin2 = g * (dy + (dy * dy + d * d).sqrt());
        vv = (vmin2 * 1.15).clamp(bow.speed_min * bow.speed_min, bow.speed_max * bow.speed_max);
        let disc = vv * vv - g * (g * d * d + 2.0 * dy * vv);
        tan = (vv + disc.max(0.0).sqrt()) / (g * d);
        if !bow.elevation_ok(tan)
            || !lob_clears(from, dir, tan, vv, spread, own, blocks, terrain)
            || !arc_clears(&line, |s| arc_y(s, tan, vv), apex(tan, vv), terrain, false)
            || !miss_clears(&line, tan, vv, spread, true, terrain)
        {
            return None;
        }
    }
    let cos = 1.0 / (1.0 + tan * tan).sqrt();
    let speed = vv.sqrt();
    Some((Vec3::new(dir.x * speed * cos, speed * tan * cos, dir.y * speed * cos), lofted))
}

/// The arc of `tan` (its launch's slope) and `vv` (its speed squared)
/// along `line`, turned off its launch by the bow's typical miss, `spread`
/// radians (one standard deviation of `missile::AIM_ERR` times `SIGHT_ERR`,
/// `missile::MISS_SD`) times its growth with the arc's elevation
/// (`missile::scatter`), to either side in heading and up and down in
/// elevation (by `missile::ELEVATION_ERR` of it), and for the lob (`lob`)
/// slow in speed as well (by `missile::SPEED_ERR` of it): near 45 degrees
/// the speed moves the fall more than the elevation does, and the slow
/// shaft is the one that falls short. Each of those shafts stays clear of
/// stone in the way, in two reads.
///
/// The stone the shooter stands on, read as the arc test reads it
/// (`along_line`), from where the line's reads start out to where the line
/// first leaves the models' stone (a cell with no stone in its column): a
/// shot whose typical miss would end in his own parapet, merlons, sill or
/// face is not one he takes.
///
/// From there to the line's end, the stone of the pieces farther out
/// (`far_stone`): a tower the shot passes beside or over, a wall or a
/// house. A shaft that comes down on the ground first has missed as any
/// shot does. So has one that meets stone which runs on unbroken under its
/// line to the line's end (`stone_to`): that is the stone the man aimed at
/// stands on or against, his own wall's face or parapet. A shaft that
/// meets stone with open ground past it stops short of the man in a piece
/// that only stands in the way, and such a shot is not taken.
///
/// Nothing to read with no spread, or off the town's pieces. Per shaft a
/// walk over the cells of his own stone, a walk over the blocks of the
/// line to the next piece, and in a piece's blocks the cells whose top
/// reaches the shaft.
fn miss_clears(line: &Line, tan: f32, vv: f32, spread: f32, lob: bool, terrain: &crate::terrain::Terrain) -> bool {
    let Some(fine) = terrain.fine() else { return true };
    if spread <= 0.0 {
        return true;
    }
    let g = missile::GRAVITY;
    let elevation = tan.atan();
    let spread = spread * missile::scatter(elevation);
    let (rise, slow) = (spread * missile::ELEVATION_ERR, spread * missile::SPEED_ERR);
    let shafts = [(spread, 0.0, 0.0), (-spread, 0.0, 0.0), (0.0, rise, 0.0), (0.0, -rise, 0.0), (0.0, 0.0, slow)];
    shafts[..if lob { 5 } else { 4 }].iter().all(|&(turn, up, slow)| {
        let (s, c) = turn.sin_cos();
        let dir = Vec2::new(line.dir.x * c - line.dir.y * s, line.dir.x * s + line.dir.y * c);
        // A shaft past the vertical falls behind the archer; it is held
        // just short of it.
        let tan = missile::short_of_vertical(elevation + up).tan();
        let vv = vv * (1.0 - slow) * (1.0 - slow);
        let arc_y = |s: f32| line.from.y + s * tan - g * s * s * (1.0 + tan * tan) / (2.0 * vv);
        let apex = tan * vv / (g * (1.0 + tan * tan));
        // The shaft's lowest and highest over a stretch of the line.
        let span = |s0: f32, s1: f32| {
            let (ya, yb) = (arc_y(s0), arc_y(s1));
            (ya.min(yb), if s0 < apex && apex < s1 { arc_y(apex) } else { ya.max(yb) })
        };
        let mut clear = true;
        // His own stone, every cell: the first with no stone ends it, at
        // `own` m along the line.
        let mut own = line.d;
        let every = |_: f32, _: f32| f32::NEG_INFINITY;
        along_line(line.from.xz(), dir, line.d, line.start, terrain, every, |s0, s1, _, ground, col| {
            if col == 0 {
                own = s0;
                return false;
            }
            let (lo, hi) = span(s0, s1);
            let excused = if s1 >= line.d - NEAR_TARGET { line.to_floor + 0.35 } else { f32::NEG_INFINITY };
            clear = !stone_in(ground, col, lo, hi, excused);
            clear
        });
        if !clear {
            return false;
        }
        let low = |s0: f32, s1: f32| arc_y(s0).min(arc_y(s1));
        far_stone(line.from.xz(), dir, own, line.d, terrain, low, |s0, s1, ground, col| {
            let (lo, hi) = span(s0, s1);
            // The stone over the ground, then the ground itself.
            if col != 0 && stone_in(ground, col, lo.max(ground), hi, f32::NEG_INFINITY) {
                clear = stone_to(fine, line.from.xz(), dir, s1, line.d);
                return false;
            }
            lo >= ground
        });
        clear
    })
}

/// Read the stone along the line from `from` along `dir` from `start` to
/// `d` metres for a shaft that only stone stops: the open ground between
/// the pieces is passed over block by block (`FineGround::to_piece`) with
/// no read of its height, and in a block a piece reaches into `visit` gets
/// every fine cell, or sub-sample's square, whose ground or stone reaches
/// up to `low` over its stretch of the line (`FineGround::walk_stone`):
/// the stretch (from, to), the drawn ground there and the stone column
/// over it. `visit` stops the walk by returning false. The ground is read
/// only in those blocks, so a shaft that comes down on open ground and
/// would rise out of a slope farther on is read as still in flight there.
#[inline]
fn far_stone(
    from: Vec2,
    dir: Vec2,
    start: f32,
    d: f32,
    terrain: &crate::terrain::Terrain,
    low: impl Fn(f32, f32) -> f32,
    mut visit: impl FnMut(f32, f32, f32, u64) -> bool,
) {
    let Some(fine) = terrain.fine() else { return };
    let half = 0.5 * crate::town_layout::FINE;
    // A crater's rim stands over the tops read as the map was built.
    let low = |a: f32, b: f32| low(a, b) - terrain.ground_risen();
    let mut s = start;
    while s < d {
        let Some(gap) = fine.to_piece(from + dir * s, dir, d - s) else { return };
        // To the end of this block, the stone cell by cell.
        let a = s + gap;
        let inside = from + dir * (a + half);
        let e = (a + half + fine.block_exit(inside, dir).max(1e-3)).min(d);
        if !passes_block(fine, from, dir, a + half, e, low(a, e)) && !fine.walk_stone(from, dir, a, e, low, |a, b, c, col| visit(a, b, terrain.ground_at(c.x, c.y), col)) {
            return;
        }
        s = e;
    }
}

/// Whether the models' stone runs on unbroken under the line from `from`
/// along `dir` from `start` to `d` metres: every cell there, and every
/// sub-sample's square where a face crosses a cell, has stone in its
/// column. The piece the line ends in, from where a shaft meets it.
fn stone_to(fine: &crate::town_layout::FineGround, from: Vec2, dir: Vec2, start: f32, d: f32) -> bool {
    fine.walk_stone(from, dir, start, d, |_, _| f32::NEG_INFINITY, |_, _, _, col| col != 0)
}

/// How far along a line from a man's bow the stone is first read: past
/// his own body. On a map with the wall's pieces that is a fine cell, for
/// the parapet or the merlon he stands behind is less than a metre before
/// him; the vertex grid has nothing that near, and its reads start 2 m out.
pub fn body_start(terrain: &crate::terrain::Terrain) -> f32 {
    if terrain.fine().is_some() { crate::town_layout::FINE } else { 2.0 }
}

/// A flat line an arrow's path is read along: from `from` along `dir` for
/// `d` metres, the shooter's floor, the floor under the man aimed at and
/// where the reads start (`along_line`).
struct Line {
    from: Vec3,
    from_floor: f32,
    dir: Vec2,
    d: f32,
    to_floor: f32,
    start: f32,
}

/// The flat arc `arc_y` (height at distance s along the line) from `from`
/// along `dir` for `d` metres passes over every friendly block in `blocks`
/// too high to strike a man of it. An arc is a curve with its top between
/// its ends, so over the stretch of the line inside a block it is lowest
/// at the stretch's ends: there it must be over the heads of the men
/// standing on the ground below by more than a shaft's hit band
/// (`HIT_OVER_HEAD`, the test `update_arrows` strikes a man by). A block
/// of another regiment than the shooter's is read with the arc's typical
/// miss, as the lob and the stone are: the arc is `low_y`, the arc turned
/// down by the miss in elevation, and the block is taken wider on every
/// side by the miss in heading, `miss` radians, times the distance to
/// where the line leaves it (`wide_span`). The flat root is the lower of
/// the two arcs to the man aimed at, so the arc turned down is under it
/// all the way from the bow to him and only it needs reading. In a block
/// the shooter stands in the stretch begins at the near edge of the body of
/// the man a rank ahead of him; it ends LOFT_NEAR_TARGET short of the man
/// aimed at, where the shaft comes down on him. The block of his own
/// regiment, `own`, is read with `arc_y` and passed at any height when he
/// stands in it and the line leaves it within `OWN_FLAT_RANKS` rank
/// pitches and `HIT_RADIUS` of him: the two ranks nearest that edge shoot
/// flat through their comrades, and the deeper ranks are held to the test
/// above. On a map with
/// blocked ground an end over ground on another level than the block's
/// own (past the wall's face, over its parapet) reads the block's ground,
/// where its men stand. Per block a slab test; for a block of another
/// regiment the line meets at the widest it is taken, the distance its
/// widening is held to and one slab test more (`wide_span`); and for a
/// block the line crosses two heights read.
#[allow(clippy::too_many_arguments)]
fn flat_clears(
    from: Vec3,
    dir: Vec2,
    d: f32,
    own: u32,
    blocks: &[LoftBlock],
    arc_y: impl Fn(f32) -> f32,
    low_y: impl Fn(f32) -> f32,
    miss: f32,
    terrain: &crate::terrain::Terrain,
) -> bool {
    let end = d - LOFT_NEAR_TARGET;
    blocks.iter().all(|b| {
        let mine = b.group == own;
        let span = if mine || miss <= 0.0 {
            b.rect.line_span(from.xz(), dir)
        } else {
            // Most blocks lie off the line even at the widest the block is
            // taken, `miss * end`: one slab test passes them.
            let most = miss * end.max(0.0);
            let widest = crate::formation::BlockRect { half_w: b.rect.half_w + most, half_d: b.rect.half_d + most, ..b.rect };
            widest.line_span(from.xz(), dir).and_then(|_| wide_span(&b.rect, from.xz(), dir, miss, end))
        };
        let Some((s0, s1)) = span else { return true };
        if mine && s0 <= 0.0 && s1 <= OWN_FLAT_RANKS * b.rank + HIT_RADIUS {
            return true;
        }
        let s0 = if s0 <= 0.0 { b.rank - HIT_RADIUS } else { s0 };
        let s1 = s1.min(end);
        if s0 > s1 {
            return true;
        }
        [s0, s1].into_iter().all(|s| {
            let y = if mine { arc_y(s) } else { low_y(s) };
            y > block_floor_at(b, from.xz() + dir * s, terrain) + b.head + HIT_OVER_HEAD
        })
    })
}

/// The stretch of the line `from + dir * s` (`dir` a unit vector) inside
/// `rect` taken wider on every side by `miss` times the distance where the
/// line leaves the wider block, that distance held to `end`: the reach of a
/// shaft turned off the line by `miss` radians at the far end of its way
/// through the block. Where the line leaves a box widened in step with
/// the distance is where it leaves each pair of faces, the nearest of
/// those; where it leaves a disc, the far root of a quadratic. Then one
/// slab test of the block widened by that much (`BlockRect::line_span`).
fn wide_span(rect: &crate::formation::BlockRect, from: Vec2, dir: Vec2, miss: f32, end: f32) -> Option<(f32, f32)> {
    let d = from - rect.centre;
    let out = if rect.fwd == Vec2::ZERO {
        // |d + dir s| = half_w + miss s, the far root.
        let b = d.dot(dir) - rect.half_w * miss;
        let a = 1.0 - miss * miss;
        let disc = b * b - a * (d.length_squared() - rect.half_w * rect.half_w);
        if disc < 0.0 {
            return None;
        }
        (disc.sqrt() - b) / a
    } else {
        let right = Vec2::new(rect.fwd.y, -rect.fwd.x);
        [(right, rect.half_w), (rect.fwd, rect.half_d)].into_iter().fold(f32::INFINITY, |out, (axis, half)| {
            let (at, along) = (d.dot(axis), dir.dot(axis));
            // A line no steeper to the faces than the widening never
            // leaves between them.
            if along.abs() <= miss { out } else { out.min((half - at * along.signum()) / (along.abs() - miss)) }
        })
    };
    // A man aimed at closer than the near-target stretch leaves `end`
    // under zero.
    let w = miss * out.min(end).max(0.0);
    crate::formation::BlockRect { half_w: rect.half_w + w, half_d: rect.half_d + w, ..*rect }.line_span(from, dir)
}

/// The floor the men of block `b` stand on at `q`: the ground there, or on
/// a map with blocked ground the block's own floor where the ground there
/// is on another level (`levels_apart`), past a wall's face or on its
/// parapet. One height read.
#[inline]
fn block_floor_at(b: &LoftBlock, q: Vec2, terrain: &crate::terrain::Terrain) -> f32 {
    let ground = terrain.height_at(q.x, q.y);
    let half = 0.5 * b.head;
    if terrain.kind.has_blocked_ground() && crate::sim::soldier::levels_apart(ground - b.floor, half, half) { b.floor } else { ground }
}

/// The lob of `tan` (its launch's slope) and `vv` (its speed squared) from
/// `from` along `dir`, and its typical miss, stay clear of the men of every
/// friendly regiment in `blocks` but the shooter's own, `own`, whose men a
/// shaft passes through (`update_arrows`). The miss is `spread` radians for
/// a level shot, grown with the lob's elevation as `miss_clears` grows it.
/// In the shot's own plane it is five shafts: the lob, and the lob off by
/// the miss up and down in elevation (`missile::ELEVATION_ERR`) and fast
/// and slow in speed (`missile::SPEED_ERR`), as `loose` turns a shaft off
/// its launch. The speed moves the fall the most: near 45 degrees the
/// range hardly changes with the elevation.
///
/// A block's men fill the heights from the lower of its floors at the two
/// ends of the line's stretch through it (`block_floor_at`) to their heads
/// over the higher one. Each shaft is among those heights over a stretch of
/// the line on its way up, where it leaves the bow below them, and one on
/// its way down, or one from rise to fall where its top is among them. The
/// shafts between two of the five fall between them, so the stretch of all
/// on either way runs from the first shaft's start to the last one's end.
/// To the sides the shaft is off the line by up to the miss times the
/// distance, so the block is taken wider by that much at the stretch's far
/// end, on every side. The lob is refused where the line is in that wider
/// block on the stretch. No shaft ends at the man aimed at: one that misses
/// him flies on, and one that reaches him among friends is a shot at them.
///
/// Per lob one root for each of the five shafts, for the farthest any falls
/// (`far`). Per block a slab test of the block widened for that distance,
/// and for a block the line then crosses two heights read, up to three
/// slab tests more and at most ten roots.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn lob_clears(
    from: Vec3,
    dir: Vec2,
    tan: f32,
    vv: f32,
    spread: f32,
    own: u32,
    blocks: &[LoftBlock],
    terrain: &crate::terrain::Terrain,
) -> bool {
    // Under every floor a block's men stand on: the ground falls away from
    // a block's middle by no more than half its width or depth, and a floor
    // on its level is within a man's height of it.
    let low = |b: &LoftBlock| b.floor - b.rect.half_w.max(b.rect.half_d).max(b.head);
    let low = blocks.iter().filter(|b| b.group != own).map(low).fold(f32::INFINITY, f32::min);
    if low == f32::INFINITY {
        return true;
    }
    let g = missile::GRAVITY;
    let elevation = tan.atan();
    let miss = spread * missile::scatter(elevation);
    // Each shaft as (slope, half the pull of gravity along the line): its
    // height at s is from.y + slope * s - pull * s * s. A shaft past the
    // vertical falls behind the archer; it is held just short of it.
    let shaft = |up: f32, fast: f32| {
        let tan = if up == 0.0 { tan } else { missile::short_of_vertical(elevation + up).tan() };
        (tan, g * (1.0 + tan * tan) / (2.0 * vv * (1.0 + fast) * (1.0 + fast)))
    };
    let (up, fast) = (miss * missile::ELEVATION_ERR, miss * missile::SPEED_ERR);
    let family = [shaft(0.0, 0.0), shaft(up, 0.0), shaft(-up, 0.0), shaft(0.0, fast), shaft(0.0, -fast)];
    let family = if miss > 0.0 { &family[..] } else { &family[..1] };
    // Where a shaft is at the height `y`: rising, and falling.
    let at = |(tan, pull): (f32, f32), y: f32| {
        let disc = tan * tan - 4.0 * pull * (y - from.y);
        (disc >= 0.0).then(|| ((tan - disc.sqrt()) / (2.0 * pull), (tan + disc.sqrt()) / (2.0 * pull)))
    };
    let far = family.iter().filter_map(|&k| at(k, low)).fold(0.0, |far: f32, (_, fall)| far.max(fall));
    let wider = |b: &LoftBlock, by: f32| crate::formation::BlockRect { half_w: b.rect.half_w + by, half_d: b.rect.half_d + by, ..b.rect };
    blocks.iter().filter(|b| b.group != own).all(|b| {
        let near = wider(b, miss * far).line_span(from.xz(), dir).filter(|&(s0, s1)| s1 >= 0.0 && s0 <= far);
        let Some(near) = near else { return true };
        // The floors at the ends of the line's stretch through the block,
        // or, where it passes beside it, at the block's points nearest them.
        let (s0, s1) = b.rect.line_span(from.xz(), dir).filter(|&(_, s1)| s1 >= 0.0).unwrap_or(near);
        let floor = |s: f32| block_floor_at(b, b.rect.closest(from.xz() + dir * s.max(0.0)), terrain);
        let (f0, f1) = (floor(s0), floor(s1));
        let (bottom, top) = (f0.min(f1), f0.max(f1) + b.head + HIT_OVER_HEAD);
        let mut ways = [(f32::INFINITY, f32::NEG_INFINITY); 2];
        let mut join = |way: usize, s0: f32, s1: f32| {
            if s1 >= 0.0 {
                ways[way] = (ways[way].0.min(s0.max(0.0)), ways[way].1.max(s1));
            }
        };
        for &k in family {
            let Some((rise, fall)) = at(k, bottom) else { continue };
            match at(k, top) {
                Some((over, under)) => {
                    if from.y < bottom {
                        join(0, rise, over);
                    }
                    join(1, under, fall);
                }
                None => (0..2).for_each(|way| join(way, rise, fall)),
            }
        }
        ways.iter().all(|&(a, z)| a > z || wider(b, miss * z).line_span(from.xz(), dir).is_none_or(|(s0, s1)| s1 < a || s0 > z))
    })
}

/// The arc `arc_y` (height at distance s along the line, highest at
/// `apex`) along `line` to a man standing on the floor `line.to_floor`
/// stays clear of the ground and of the stone of the town's models, and
/// with `heads` above a head standing on ground or stone that rises above
/// the shooter's floor where a man may stand. Over the last `NEAR_TARGET`
/// metres the shaft comes down on the man, so ground and stone there no
/// higher than his own floor do not count; a wall or its battlements
/// before him do. Read as `along_line` reads, so a parapet, a merlon, a
/// wall's face, a vault, a lintel, a slit's sides or a house in the way
/// is met.
fn arc_clears(line: &Line, arc_y: impl Fn(f32) -> f32, apex: f32, terrain: &crate::terrain::Terrain, heads: bool) -> bool {
    let head = crate::unit_types::tallest() + 0.2;
    let d = line.d;
    let low = |s0: f32, s1: f32| arc_y(s0).min(arc_y(s1)) - if heads { head } else { 0.0 };
    along_line(line.from.xz(), line.dir, d, line.start, terrain, low, |s0, s1, p, g, col| {
        let (ya, yb) = (arc_y(s0), arc_y(s1));
        let lo = ya.min(yb);
        let hi = if s0 < apex && apex < s1 { arc_y(apex) } else { ya.max(yb) };
        let near = s1 >= d - NEAR_TARGET;
        // His own floor: the shaft lands on him there.
        let excused = if near { line.to_floor + 0.35 } else { f32::NEG_INFINITY };
        if stone_in(g, col, lo, hi, excused) {
            return false;
        }
        let top = top_below(g, col, lo);
        !(!near && heads && s0 >= 2.0 && top > line.from_floor + 0.35 && lo < top + head && !terrain.blocked_at(p.x, p.y))
    })
}

/// Whether there is stone, or the drawn ground, at some height from `lo`
/// to `hi` where the drawn ground is at `g` and the stone column over it
/// is `col` (a quarter-metre slice in each bit, town_fill.rs). Stone no
/// higher than `excused` is left out, and the ground with it where it is
/// no higher: a run of stone slices whose top is at or under it, the
/// floor a man stands on; a run that reaches over it counts whole, as a
/// parapet before him does.
#[inline]
pub fn stone_in(g: f32, col: u64, lo: f32, hi: f32, excused: f32) -> bool {
    use crate::town_fill::{SLICE, SLICES};
    if lo < g && g > excused {
        return true;
    }
    if col == 0 {
        return false;
    }
    let k1 = ((hi - g) / SLICE).floor();
    if k1 < 0.0 {
        return false;
    }
    let k0 = ((lo - g) / SLICE).floor().max(0.0);
    if k0 >= SLICES as f32 || k0 > k1 {
        return false;
    }
    let (k0, k1) = (k0 as u32, (k1 as u32).min(SLICES as u32 - 1));
    let mut col = col;
    let ke = ((excused - g) / SLICE).floor();
    if ke >= 1.0 {
        // The slices under it, but the run that goes on up through it.
        let ke = (ke as u32).min(SLICES as u32);
        let below = if ke >= SLICES as u32 { !0u64 } else { (1u64 << ke) - 1 };
        let reaches = ke < SLICES as u32 && col >> ke & 1 == 1;
        let gaps = !col & below;
        let run = if !reaches { 0 } else if gaps == 0 { below } else { below & (!0u64 << (SLICES as u32 - gaps.leading_zeros())) };
        col &= !(below & !run);
    }
    col & ((!0u64 >> (SLICES as u32 - 1 - k1)) & (!0u64 << k0)) != 0
}

/// The top of the stone under the height `y` in the column `col` over the
/// drawn ground at `g`, or the ground where none is: the floor under a
/// point.
#[inline]
pub fn top_below(g: f32, col: u64, y: f32) -> f32 {
    use crate::town_fill::{SLICE, SLICES};
    let k = ((y - g) / SLICE).floor();
    if col == 0 || k <= 0.0 {
        return g;
    }
    let under = if k >= SLICES as f32 { col } else { col & ((1u64 << k as u32) - 1) };
    if under == 0 { g } else { g + (SLICES as u32 - under.leading_zeros()) as f32 * SLICE }
}

/// The floor under the point `p` as an arrow there meets it: near the
/// town's pieces the top of the models' stone under it, or the drawn
/// ground; elsewhere the ground (`Terrain::height_at`).
#[inline]
pub fn floor_under(terrain: &crate::terrain::Terrain, p: Vec3) -> f32 {
    match terrain.fine() {
        Some(f) if f.by_a_piece(p.x, p.z) => top_below(terrain.ground_at(p.x, p.z), f.column(p.x, p.z), p.y),
        _ => terrain.height_at(p.x, p.z),
    }
}

/// The stretch before the man aimed at, or looked at, where the ground
/// no higher than his own is the ground he stands on and hides nothing.
const NEAR_TARGET: f32 = 4.0;

/// Read the ground and the stone along the line from `from` along `dir`
/// from `start` to `d` metres as the arc test and the sight test read
/// them. Over open ground a point every `d / 24` metres, never closer than
/// 4: `visit` gets its distance along the line twice, the point, the
/// ground's height there and no stone. In a block of cells a piece reaches
/// into (town_layout.rs `FineGround::by_a_piece`), every fine cell the line
/// crosses, and every sub-sample's square in a cell the stone's face
/// crosses (`FineGround::walk_stone`): `visit` gets the stretch of the line
/// in it (from, to), the cell's centre, the drawn ground there and the
/// models' stone column over it. A stride over open ground ends where such
/// a block begins, so no read steps over a piece. `visit` stops the walk by
/// returning false, which this returns. `low` is the lowest height `visit`
/// asks about over a stretch (from, to): a fine cell whose ground and stone
/// all lie under it is passed over without a visit, and so is a whole
/// block of cells whose every top lies under it (`passes_block`). Minus
/// infinity visits every cell.
#[inline]
fn along_line(
    from: Vec2,
    dir: Vec2,
    d: f32,
    start: f32,
    terrain: &crate::terrain::Terrain,
    low: impl Fn(f32, f32) -> f32,
    mut visit: impl FnMut(f32, f32, Vec2, f32, u64) -> bool,
) -> bool {
    let coarse = (d / 24.0).max(4.0);
    let fine = terrain.fine();
    // A crater's rim stands over the tops read as the map was built.
    let low = |a: f32, b: f32| low(a, b) - terrain.ground_risen();
    let mut s = start;
    while s < d {
        let p = from + dir * s;
        if let Some(f) = fine.filter(|f| f.by_a_piece(p.x, p.y)) {
            // To the end of this block, the stone cell by cell.
            let e = (s + f.block_exit(p, dir).max(1e-3)).min(d);
            if !passes_block(f, from, dir, s, e, low(s, e)) && !f.walk_stone(from, dir, s, e, low, |a, b, c, col| visit(a, b, c, terrain.ground_at(c.x, c.y), col)) {
                return false;
            }
            s = e;
            continue;
        }
        if !visit(s, s, p, terrain.height_at(p.x, p.y), 0) {
            return false;
        }
        // A stride over open ground ends where a piece's block begins:
        // a whole one could land past the parapet and the merlons on a
        // wall's near face, or through a house.
        let to_piece = fine.and_then(|f| f.to_piece(p, dir, coarse)).map_or(f32::INFINITY, |e| e + 0.5 * crate::town_layout::FINE);
        s += coarse.min(to_piece);
    }
    true
}

/// Whether the line from `from` along `dir` has no cell to visit from `s`
/// to `e` metres, where `e` is where it leaves the block of cells holding
/// its point at `s`: every top in that block lies under `low`, the lowest
/// height its reader asks about there (`FineGround::passes_over`). The
/// walk over the stretch reads the first cell past the block's edge as
/// well, in the block the line enters next or, at a corner, one beside
/// it, so those blocks' tops count too.
#[inline]
fn passes_block(fine: &crate::town_layout::FineGround, from: Vec2, dir: Vec2, s: f32, e: f32, low: f32) -> bool {
    let (next, side) = (from + dir * (e + 1e-3), dir.perp() * 2e-3);
    fine.passes_over(from + dir * s, low) && [next, next + side, next - side].into_iter().all(|q| fine.passes_over(q, low))
}

/// The men of a list read together when an archer on the battlement
/// picks a man (sim/soldier/fight.rs `pick_quarry`, `men_out`).
pub const OUT_CHUNK: usize = 8;

/// Whether no man of `chunk` can be kept by an archer on the battlement
/// at `p` who faces `out`: each stands out of his reach (`reach2`,
/// squared, with a thousandth to spare), or, once three are kept, farther
/// off the way he faces than `last`, the cosine of the third (behind him,
/// or with a smaller cosine by more than a thousandth of its square):
/// every one of them fails the per-man test in `men_out`. False for a
/// short chunk. The same sums for all eight, with no branch among them.
#[inline(never)]
pub fn none_to_keep(pos: &[Vec3], p: Vec2, out: Vec2, reach2: f32, last: f32, chunk: &[u32]) -> bool {
    if chunk.len() != OUT_CHUNK {
        return false;
    }
    let (mut x, mut z) = ([0.0f32; OUT_CHUNK], [0.0f32; OUT_CHUNK]);
    for (j, &m) in chunk.iter().enumerate() {
        let q = pos[m as usize];
        (x[j], z[j]) = (q.x - p.x, q.z - p.y);
    }
    // With fewer than three kept a man on any bearing is kept.
    let bar = if last > 1e-3 { last * last * (1.0 - 1e-5) * 0.999 } else { f32::NEG_INFINITY };
    let far = reach2 * 1.001;
    let mut keep = false;
    for j in 0..OUT_CHUNK {
        let (along, d2) = (x[j] * out.x + z[j] * out.y, x[j] * x[j] + z[j] * z[j]);
        let off = (bar > 0.0) & ((along <= 0.0) | (along * along < bar * d2));
        keep |= !((d2 > far) | off);
    }
    !keep
}

/// The points up a man's body an archer looks for, as shares of the
/// man's height over his feet: near the feet, the waist, the chest and
/// the head.
pub const SIGHT_SHARES: [f32; 4] = [0.1, 0.5, 0.72, 0.93];
/// An archer's eye over his feet, as a share of his height.
pub const EYE_SHARE: f32 = 0.93;

/// How much of a man an archer sees: of the straight lines from the eye
/// at `eye` to the four points up the body of the man whose feet are at
/// `feet` and who stands `height` tall (`SIGHT_SHARES`), the count that
/// no ground and no stone cuts, 0 to 4. The ground and the stone are
/// read as the arc test reads them (`along_line`), from `start` m along
/// the line on; other men hide nothing. Over the last metres before the
/// man the ground and stone no higher than the floor he stands on hide
/// nothing either. One walk along the line for the four.
pub fn seen(eye: Vec3, feet: Vec3, height: f32, start: f32, terrain: &crate::terrain::Terrain) -> u8 {
    let flat = feet.xz() - eye.xz();
    let d = flat.length();
    if d < 0.5 {
        return 4;
    }
    let dir = flat / d;
    let y = |k: usize, s: f32| eye.y + (feet.y + SIGHT_SHARES[k] * height - eye.y) * s / d;
    // The lines still open, a bit each: the lowest of them is the first.
    let open = std::cell::Cell::new(0b1111u8);
    let low = |s0: f32, s1: f32| {
        let k = open.get().trailing_zeros() as usize;
        y(k, s0).min(y(k, s1))
    };
    along_line(eye.xz(), dir, d, start, terrain, low, |s0, s1, _, g, col| {
        let excused = if s1 >= d - NEAR_TARGET { feet.y + 0.35 } else { f32::NEG_INFINITY };
        for k in (0..4).filter(|k| open.get() >> k & 1 == 1) {
            let (ya, yb) = (y(k, s0), y(k, s1));
            if stone_in(g, col, ya.min(yb), ya.max(yb), excused) {
                open.set(open.get() & !(1 << k));
            }
        }
        open.get() != 0
    });
    open.get().count_ones() as u8
}

#[allow(clippy::too_many_arguments)] // bevy system params
fn update_arrows(
    mut arrows: ResMut<Arrows>,
    mut spawns: ResMut<ArrowSpawns>,
    mut units: ResMut<crate::units::Units>,
    mut groups: ResMut<crate::orders::Groups>,
    grid: Res<crate::spatial::SpatialGrid>,
    terrain: Res<crate::terrain::Terrain>,
    scale: Res<crate::sim::CombatScale>,
    mut cstats: ResMut<crate::combat::CombatStats>,
    mut stats: ResMut<ArrowStats>,
    mut stuck: ResMut<StuckArrows>,
    mut tracks: ResMut<RegTracks>,
    time: Res<Time>,
    mut sounds: Option<ResMut<crate::audio::SoundEvents>>,
    mut marks: ResMut<ArrowMarks>,
    config: Option<Res<crate::game_state::BattleConfig>>,
    mut tick: Local<u32>,
) {
    let _timed = Timed(&ARROW_UPDATE_NS, std::time::Instant::now());
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Arrows);
    let _span = info_span!("update_arrows").entered();
    let dt = time.delta_secs();
    *tick = tick.wrapping_add(1);

    // Regiment velocities (the volley lead, one tick stale by
    // construction: step_sim consumed last tick's values already): the
    // men's mean velocity, not the centroid's motion, which jumps when
    // men fall and read as a speed of tens of m/s for a dying block.
    if tracks.vel.len() != groups.list.len() {
        tracks.vel = vec![Vec2::ZERO; groups.list.len()];
    }
    for (g, gd) in groups.list.iter().enumerate() {
        // EMA over ~0.5 s: per-tick noise must not steer aim.
        tracks.vel[g] = tracks.vel[g] * 0.9 + gd.vel * 0.1;
    }

    // Drain this tick's looses into the pool.
    stats.loosed = 0;
    for buf in &mut spawns.0 {
        for s in buf.drain(..) {
            if arrows.len() >= ARROW_CAP {
                stats.dropped += 1;
                continue;
            }
            stats.loosed += 1;
            stats.loosed_total += 1;
            stats.loosed_team[(s.team as usize).min(1)] += 1;
            stats.unseen_total += u64::from(s.unseen);
            if let Some(se) = sounds.as_deref_mut() {
                se.push_loose(s.group, s.pos);
            }
            arrows.pos.push(s.pos);
            arrows.pos_prev.push(s.pos);
            arrows.vel.push(s.vel);
            let (yaw, pitch) = flight_angles(s.vel);
            arrows.yaw.push(yaw);
            arrows.pitch.push(pitch);
            arrows.team.push(s.team);
            arrows.group.push(s.group);
            let id = arrows.next_id;
            arrows.id.push(id);
            arrows.launch.push(s.pos);
            arrows.launch_vel.push(s.vel);
            arrows.age.push(0);
            arrows.next_id = arrows.next_id.wrapping_add(1);
            if arrow_log() {
                info!(
                    "[arrow] tick {} loose {id} team {} group {} man {} lob {} from {:.2},{:.2},{:.2} vel {:.2},{:.2},{:.2}",
                    *tick, s.team, s.group, s.shooter, s.lob as u8, s.pos.x, s.pos.y, s.pos.z, s.vel.x, s.vel.y, s.vel.z
                );
            }
        }
    }

    // Integrate + collide. Hits are collected and applied serially after
    // the sweep (one arrow can kill; the next must see the corpse).
    stats.landed = 0;
    stats.hits = 0;
    struct Hit {
        victim: usize,
        team: u8,
        group: u32,
        /// Direction victim -> arrow origin side (the melee `dir`
        /// convention: where the blow comes FROM).
        from_dir: Vec2,
        jit: f32,
        /// False for a shaft that glanced off: heard, nothing else.
        wound: bool,
        /// For the strike log (`strike_log`): where and how fast the shaft
        /// left the bow, and its velocity at the strike.
        shot: Option<(Vec3, Vec3, Vec3)>,
        id: u32,
    }
    let mut hits: Vec<Hit> = Vec::new();
    let strike_band = crate::unit_types::tallest() + STRIKE_MARGIN;
    let viz = arrow_viz();
    let now = time.elapsed_secs();
    if viz {
        marks.0.retain(|&(_, _, t)| now - t < MARK_S);
    }
    let mut i = 0;
    while i < arrows.len() {
        let prev = arrows.pos[i];
        let mut p = prev;
        let mut v = arrows.vel[i];
        v.y -= missile::GRAVITY * dt;
        p += v * dt;
        arrows.pos_prev[i] = prev;
        arrows.pos[i] = p;
        arrows.vel[i] = v;
        (arrows.yaw[i], arrows.pitch[i]) = flight_angles(v);
        arrows.age[i] = arrows.age[i].saturating_add(1);

        // Near a piece the whole step is read, not its end: a merlon or a
        // rail is thinner than an arrow's step.
        let wall_t = flight_hit(&terrain, prev, p);
        if arrow_log() {
            audit_step(&terrain, arrows.id[i], *tick, prev, p, wall_t);
        }
        // The floor under the shaft: men stand on it, and the shaft that
        // falls through it is planted there.
        let ground = floor_under(&terrain, p);
        if wall_t.is_none() && p.y.min(prev.y) > ground + strike_band {
            i += 1;
            continue;
        }

        // Body sweep: does the segment prev -> p pass through a soldier?
        // Grid holds tick-start candidates; hp/death are re-checked live.
        let a = prev.xz();
        let b = p.xz();
        let ab = b - a;
        let len2 = ab.length_squared().max(1e-6);
        let mid = (a + b) * 0.5;
        let r_query = ab.length() * 0.5 + HIT_RADIUS + 0.4;
        let mut best: Option<(f32, usize)> = None;
        // The men of the shooter's own regiment are not struck: they stand
        // where their own volley leaves and falls. Men of every other
        // regiment, friend or foe, are struck as the shaft crosses them.
        let own = arrows.group[i];
        grid.for_each_candidate(mid, r_query, |o| {
            if (o.meta & crate::spatial::META_DYING) != 0 {
                return;
            }
            let u = o.idx as usize;
            if units.group[u] == own {
                return;
            }
            let t = ((o.xz() - a).dot(ab) / len2).clamp(0.0, 1.0);
            // A man behind the stone the shaft strikes first is not hit.
            if wall_t.is_some_and(|w| t > w) {
                return;
            }
            if o.xz().distance_squared(a + ab * t) > HIT_RADIUS * HIT_RADIUS {
                return;
            }
            let arrow_y = prev.y + (p.y - prev.y) * t;
            let hh = crate::unit_types::half_height(units.kind[u] as usize);
            let uy = units.pos[u].y;
            // The top margin (HIT_OVER_HEAD) stays below the launch height
            // (LAUNCH_OVER_HEAD) or shooters hit themselves.
            if arrow_y < uy - hh || arrow_y > uy + hh + HIT_OVER_HEAD {
                return;
            }
            if best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, u));
            }
        });
        if let Some((_, u)) = best {
            // Live re-check: the grid snapshot can lag a melee death by
            // one tick.
            if units.death_t[u] == 0 && units.hp[u] > 0.0 {
                let seed = (*tick).wrapping_mul(0x9E37_79B1) ^ (i as u32).wrapping_mul(0x85EB);
                // The shaft that crosses a man strikes him; whether it
                // wounds him is the one roll here. The rest glance off
                // armour, helmet or the shield's rim.
                hits.push(Hit {
                    victim: u,
                    team: arrows.team[i],
                    group: arrows.group[i],
                    from_dir: -v.xz().normalize_or_zero(),
                    jit: 0.85 + 0.3 * hash01(seed),
                    wound: hash01(seed ^ 0x6A09_E667) < wound_share(),
                    shot: strike_log().then(|| (arrows.launch[i], arrows.launch_vel[i], v)),
                    id: arrows.id[i],
                });
                stats.hits += 1;
                stats.landed += 1;
                if viz {
                    marks.push(units.pos[u], Mark::Man, now);
                }
                if arrow_log() {
                    let at = units.pos[u];
                    info!("[arrow] tick {} end {} man {u} at {:.2},{:.2},{:.2}", *tick, arrows.id[i], at.x, at.y, at.z);
                }
                arrows.swap_remove(i);
                continue;
            }
        }

        // Stone or ground near a piece, struck inside the step:
        // planted where it struck.
        if let Some(t) = wall_t {
            let q = prev.lerp(p, t);
            let dir = v.normalize_or_zero();
            let yaw = dir.x.atan2(dir.z);
            let pitch = dir.y.atan2(dir.xz().length());
            stuck.push(InstanceData {
                position: q - dir * 0.16,
                w: 1.0,
                color: [1.0, 1.0, 1.0, 0.0],
                anim: [yaw, 0.0, 0.0, 0.0],
                anim2: [0.0, 0.0, pitch, 0.0],
            });
            stats.landed += 1;
            if let Some(se) = sounds.as_deref_mut() {
                se.push_arrow_ground(q);
            }
            if viz {
                let stone = terrain.fine().is_some_and(|f| f.column(q.x, q.z) != 0);
                marks.push(q, if stone { Mark::Stone } else { Mark::Ground }, now);
            }
            if arrow_log() {
                info!("[arrow] tick {} end {} stone at {:.2},{:.2},{:.2}", *tick, arrows.id[i], q.x, q.y, q.z);
            }
            arrows.swap_remove(i);
            continue;
        }

        // Ground: plant the shaft where it struck, angled as it flew.
        if p.y <= ground {
            let dir = v.normalize_or_zero();
            let yaw = dir.x.atan2(dir.z);
            let pitch = dir.y.atan2(dir.xz().length());
            // Center pulled back along the flight so the head sits
            // buried and the fletching stands proud.
            let center = Vec3::new(p.x, ground, p.z) - dir * 0.16;
            stuck.push(InstanceData {
                position: center,
                w: 1.0,
                color: [1.0, 1.0, 1.0, 0.0],
                anim: [yaw, 0.0, 0.0, 0.0],
                anim2: [0.0, 0.0, pitch, 0.0],
            });
            stats.landed += 1;
            if let Some(se) = sounds.as_deref_mut() {
                se.push_arrow_ground(Vec3::new(p.x, ground, p.z));
            }
            if viz {
                marks.push(Vec3::new(p.x, ground, p.z), Mark::Ground, now);
            }
            if arrow_log() {
                info!("[arrow] tick {} end {} ground at {:.2},{:.2},{:.2}", *tick, arrows.id[i], p.x, ground, p.z);
            }
            arrows.swap_remove(i);
            continue;
        }
        i += 1;
    }

    // Serial damage apply, mirroring the melee pass (sim/damage.rs): the
    // missile resolution is armour everywhere (no AP on plain arrows),
    // shield front and left only, and no defence skill: a falling shaft
    // cannot be parried. Friendly fire is real: no team check anywhere
    // (only the shooter's own regiment is passed over in the sweep
    // above), though a friendly kill is not a "winning exchange" for the
    // shooter's morale.
    let combat_scale = scale.0;
    for h in hits {
        let v = h.victim;
        if units.hp[v] <= 0.0 || units.death_t[v] > 0 {
            continue;
        }
        let pv = &TYPES[units.kind[v] as usize];
        let (vt, vk) = (units.team[v] as usize, units.kind[v] as usize);
        stats.struck[vt][vk] += 1;
        let fwd = Vec2::new(units.yaw[v].sin(), units.yaw[v].cos());
        let along = fwd.dot(h.from_dir);
        let front = along >= crate::sim::damage::SECTOR_COS_60;
        let rear = along < -crate::sim::damage::SECTOR_COS_60;
        let left_side = !front && !rear && h.from_dir.dot(Vec2::new(fwd.y, -fwd.x)) > 0.0;
        let shield = if front || left_side { pv.shield } else { 0.0 };
        let factor =
            (missile::ATTACK - (pv.armour + shield)).clamp(-MISSILE_FACTOR_CLAMP, MISSILE_FACTOR_CLAMP);
        // The missile curve is steeper than melee's (missile::FACTOR_MULT):
        // armour classes must separate hard under arrows.
        let dmg = missile::BASE_DMG * missile::FACTOR_MULT.powf(factor) * h.jit * combat_scale;
        if h.wound {
            units.hp[v] -= dmg;
            units.flash[v] = 4;
        }
        if let Some(shot) = h.shot {
            log_strike(*tick, h.id, &units, &terrain, v, h.team, shot, h.wound && units.hp[v] <= 0.0);
        }
        if let Some(se) = sounds.as_deref_mut() {
            // A shaft cannot be parried: shield or armour takes it.
            se.push_arrow_hit(crate::audio::ArrowHit {
                pos: units.pos[v],
                group: units.group[v],
                material: crate::audio::struck_material(
                    0.0,
                    shield,
                    pv.armour,
                    units.kind[v],
                    hash01((*tick).wrapping_mul(0x27D4_EB2F) ^ (v as u32).wrapping_mul(0x1656_67B1)),
                ),
                killed: units.hp[v] <= 0.0,
            });
        }
        if !h.wound {
            continue;
        }
        stats.wounded[vt][vk] += 1;
        if units.hp[v] <= 0.0 {
            stats.killed[vt][vk] += 1;
            units.death_t[v] = crate::sim::damage::DEATH_TICKS;
            cstats.kills[units.team[v] as usize] += 1;
            groups.list[units.group[v] as usize].recent_deaths += 1;
            if units.team[v] != h.team {
                groups.list[h.group as usize].recent_kills += 1;
            }
        } else {
            // A nonfatal shaft rocks its man: the SAME stumble roll as a
            // melee blow, on the same factor — no separate mechanism.
            // M2TW has no missile-stagger parameter anywhere; what it does
            // have is the generic
            // hit reaction played on every nonfatal impact, arrows
            // included — which is exactly what the melee stumble models.
            // Braced walls hit frontally stay planted and the
            // anti-stunlock immunity pass applies, like melee.
            let braced = front
                && crate::formation::wall_kind(&groups.list[units.group[v] as usize]) != 0;
            let p = (crate::sim::damage::STAGGER_P0
                + crate::sim::damage::STAGGER_P_PER_FACTOR * factor)
                .clamp(crate::sim::damage::STAGGER_P_MIN, 1.0);
            let roll = hash01(
                (*tick)
                    .wrapping_mul(0x85EB_CA6B)
                    ^ (v as u32).wrapping_mul(0x9E37),
            );
            if !braced && roll < p {
                if units.swing[v] & crate::units::SWING_STAGGER_IMMUNE != 0 {
                    units.swing[v] &= !crate::units::SWING_STAGGER_IMMUNE;
                } else {
                    units.swing[v] =
                        crate::units::SWING_RECOVER | crate::units::SWING_STAGGERED;
                    // Clamp the stun window: inheriting a reloading
                    // archer's 8 s bow cycle as stagger time would
                    // freeze him into a statue.
                    units.swing_t[v] = units.swing_t[v]
                        .clamp(crate::sim::damage::HIT_STAGGER_TICKS, 45);
                }
            }
        }
    }
    if strike_log() && tick.is_multiple_of(300) {
        log_alive(*tick, &units, &stats);
    }
    // The archery range logs its calibration tally every 4 s of sim time.
    if tick.is_multiple_of(120) && config.is_some_and(|c| c.scenario == crate::game_state::Scenario::Archery) {
        log_tally(*tick, &stats, arrows.len());
    }
}

/// FL_LOG_ARROWS=1 logs every arrow loosed (where from, how fast) and
/// where each ended (on a man, the stone or the ground), and checks every
/// step of every flight against the stone (`audit_step`).
fn arrow_log() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("FL_LOG_ARROWS").is_ok_and(|v| v == "1"))
}

/// The arrow log's check of one step of a flight, `a` to `b`, that struck
/// stone at the share `hit` of it or nothing: every centimetre of it up
/// to there is clear of the stone as the sim holds it (`column_at`), else
/// the step is logged as one through stone.
fn audit_step(terrain: &crate::terrain::Terrain, id: u32, tick: u32, a: Vec3, b: Vec3, hit: Option<f32>) {
    let Some(f) = terrain.fine() else { return };
    let end = hit.unwrap_or(1.0);
    let n = ((b - a).length() * end / 0.01).ceil() as usize;
    for k in 0..n {
        let q = a.lerp(b, end * k as f32 / n.max(1) as f32);
        if !f.by_a_piece(q.x, q.z) {
            continue;
        }
        // The stone stands on the drawn ground at its cell's middle.
        let c = f.origin() + (((q.xz() - f.origin()) / crate::town_layout::FINE).floor() + 0.5) * crate::town_layout::FINE;
        let col = f.column_at(q.x, q.z);
        if col != 0 && stone_in(terrain.ground_at(c.x, c.y), col, q.y, q.y, terrain.ground_at(c.x, c.y)) {
            info!("[arrow-audit] tick {tick} arrow {id} in stone at {:.2},{:.2},{:.2}", q.x, q.y, q.z);
            return;
        }
    }
}

/// FL_LOG_STRIKES=1 logs every arrow that strikes a man (`log_strike`)
/// and the men alive on each side every 30 s.
fn strike_log() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("FL_LOG_STRIKES").is_ok_and(|v| v == "1"))
}

/// One strike for `strike_log`: the tick, the shooter's team and where
/// his bow was, the victim's team, where he stands and his height over
/// the drawn ground, the flat distance between them, the shaft's descent
/// at the strike (degrees under the flat), whether the launch was the
/// lob (the high root of its arc: steeper than the arc of least speed),
/// how many of the four points up the victim's body the shooter's eye
/// sees from where he loosed (`seen`), and whether the strike killed.
#[allow(clippy::too_many_arguments)]
fn log_strike(
    tick: u32,
    id: u32,
    units: &crate::units::Units,
    terrain: &crate::terrain::Terrain,
    v: usize,
    team: u8,
    (from, launch_vel, vel): (Vec3, Vec3, Vec3),
    killed: bool,
) {
    let archer = crate::unit_types::half_height(crate::unit_types::KIND_ARCHER as usize);
    let shooter_feet = from.y - 2.0 * archer - LAUNCH_OVER_HEAD;
    let eye = Vec3::new(from.x, shooter_feet + EYE_SHARE * 2.0 * archer, from.z);
    let hh = crate::unit_types::half_height(units.kind[v] as usize);
    let at = units.pos[v];
    let feet = Vec3::new(at.x, at.y - hh, at.z);
    let flat = (at.xz() - from.xz()).length();
    let descent = (-vel.y).atan2(vel.xz().length()).to_degrees();
    // The arc of least speed leaves at half the angle between the line
    // to the man and the vertical.
    let least = 0.5 * (std::f32::consts::FRAC_PI_2 + (feet.y + hh - from.y).atan2(flat));
    let lob = launch_vel.y.atan2(launch_vel.xz().length()) > least;
    info!(
        "[strike] tick {tick} arrow {id} from {team} at {:.1},{:.1},{:.1} to {} at {:.1},{:.1},{:.1} over {:.1} dist {flat:.1} descent {descent:.1} lob {} seen {} killed {}",
        from.x,
        from.y,
        from.z,
        units.team[v],
        feet.x,
        feet.y,
        feet.z,
        feet.y - terrain.ground_at(feet.x, feet.z),
        lob as u8,
        seen(eye, feet, 2.0 * hh, body_start(terrain), terrain),
        killed as u8,
    );
}

/// The men alive on each side and the arrows each has loosed, for
/// `strike_log`.
fn log_alive(tick: u32, units: &crate::units::Units, stats: &ArrowStats) {
    let mut alive = [0usize; 2];
    for i in 0..units.len() {
        if units.death_t[i] == 0 && units.hp[i] > 0.0 {
            alive[(units.team[i] as usize).min(1)] += 1;
        }
    }
    info!(
        "[strike-alive] tick {tick} team0 {} team1 {} loosed {} {}",
        alive[0], alive[1], stats.loosed_team[0], stats.loosed_team[1]
    );
}

/// The calibration tally: arrows loosed and ended, and by kind
/// (knights/men-at-arms/spearmen/bowmen) the men struck, wounded and
/// killed on each side.
fn log_tally(tick: u32, stats: &ArrowStats, in_flight: usize) {
    let kinds = |c: &[u32; crate::unit_types::NUM_KINDS]| {
        c.iter().map(|n| n.to_string()).collect::<Vec<_>>().join("/")
    };
    let side = |team: usize| {
        format!(
            "struck {} wounded {} killed {}",
            kinds(&stats.struck[team]),
            kinds(&stats.wounded[team]),
            kinds(&stats.killed[team])
        )
    };
    info!(
        "[archery-tally] tick {tick} loosed {} ended {} | orange {} | blue {}",
        stats.loosed_total,
        stats.loosed_total - in_flight as u64,
        side(1),
        side(0),
    );
}

/// Archer regiment upkeep, before the tick: the regiment ammo pools for
/// the HUD, summed over the archer regiments' own men. The skirmish run
/// is a reaction of the tick's prep (sim/job.rs `skirmish_reactions`).
pub(crate) fn ammo_tally(
    mut groups: ResMut<crate::orders::Groups>,
    units: Res<crate::units::Units>,
    runs: Res<crate::sim::RegimentRuns>,
) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Ammo);
    for (g, gd) in groups.list.iter_mut().enumerate() {
        if gd.kind != crate::unit_types::KIND_ARCHER {
            continue;
        }
        gd.ammo_left = 0;
        for &(s, e) in runs.of(g) {
            for i in s as usize..e as usize {
                if units.kind[i] == crate::unit_types::KIND_ARCHER && units.death_t[i] == 0 {
                    gd.ammo_left += units.ammo[i] as u32;
                }
            }
        }
    }
}

/// Clear every arrow resource for a fresh battle (setup_battle calls), the
/// tally with them.
pub fn reset(arrows: &mut Arrows, spawns: &mut ArrowSpawns, stuck: &mut StuckArrows, stats: &mut ArrowStats) {
    arrows.clear();
    for buf in &mut spawns.0 {
        buf.clear();
    }
    stuck.clear();
    *stats = ArrowStats::default();
}

/// Refill the live-arrow bucket every frame, interpolated between fixed
/// ticks like units; orientation comes from the velocity.
fn sync_arrow_instances(
    arrows: Res<Arrows>,
    fixed: Res<Time<Fixed>>,
    shots: Option<Res<crate::shots::Shots>>,
    video: Option<Res<crate::video::Video>>,
    mut query: Query<&mut InstanceMaterialData, With<ArrowBucket>>,
) {
    let _timed = Timed(&ARROW_PACK_NS, std::time::Instant::now());
    let Ok(mut data) = query.single_mut() else {
        return;
    };
    let alpha = crate::shots::render_alpha(shots.as_deref(), video.as_deref(), &fixed);
    data.0.clear();
    data.0.reserve(arrows.len());
    for i in 0..arrows.len() {
        let p = arrows.pos_prev[i].lerp(arrows.pos[i], alpha);
        data.0.push(InstanceData {
            position: p,
            // Flying arrows draw a third oversized: a volley must READ
            // at battle zoom (the ground litter stays true-scale).
            w: 1.35,
            color: [1.0, 1.0, 1.0, 0.0],
            anim: [arrows.yaw[i], 0.0, 0.0, 0.0],
            anim2: [0.0, 0.0, arrows.pitch[i], 0.0],
        });
    }
}

/// Where in its step `a` to `b` an arrow by a piece strikes the drawn
/// ground or the models' stone, as the share of the step (0 to 1) where
/// it enters the cell, or the sub-sample's square, it strikes in; None
/// where it strikes nothing there or the step passes no block a piece
/// reaches into (town_layout.rs `FineGround::to_piece`). The step is read
/// cell by cell (`FineGround::walk_stone`), its height across each, so a
/// merlon, a rail, a lintel or a slit's side in the step is met and the
/// slit's opening passes it; skipped for an arrow above the tallest piece.
fn flight_hit(terrain: &crate::terrain::Terrain, a: Vec3, b: Vec3) -> Option<f32> {
    let f = terrain.fine()?;
    let (flat, len) = ((b - a).xz(), (b - a).xz().length());
    let by_a_piece = if len > 1e-6 { f.to_piece(a.xz(), flat / len, len).is_some() } else { f.by_a_piece(a.x, a.z) };
    if !by_a_piece {
        return None;
    }
    if a.y.min(b.y) > terrain.ground_at(b.x, b.z) + crate::town_layout::TALLEST {
        return None;
    }
    let dir = if len > 1e-6 { flat / len } else { Vec2::X };
    let y = |s: f32| if len > 1e-6 { a.y + (b.y - a.y) * s / len } else { a.y };
    let mut hit = None;
    f.walk_stone(a.xz(), dir, 0.0, len, |_, _| f32::NEG_INFINITY, |s0, s1, c, col| {
        let (ya, yb) = if len > 1e-6 { (y(s0), y(s1)) } else { (a.y, b.y) };
        // The drawn ground where the shaft is at either end of the
        // stretch; the stone stands on it at the cell's middle.
        let (qa, qb) = (a.xz() + dir * s0, a.xz() + dir * s1);
        let under = ya < terrain.ground_at(qa.x, qa.y) || yb < terrain.ground_at(qb.x, qb.y);
        if under || stone_in(terrain.ground_at(c.x, c.y), col, ya.min(yb), ya.max(yb), f32::NEG_INFINITY) {
            hit = Some(if len > 1e-6 { s0 / len } else { 0.0 });
            return false;
        }
        true
    });
    hit
}

/// FL_ARROW_VIZ=1: the arrow view. Each flying arrow's path from its bow
/// to where it is, green for a flat shot and orange for a lob (launched
/// steeper than 30 degrees), and for four seconds a mark where each one
/// ended: red on the wall's stone, white on the ground, yellow on a man.
/// Drawn only; the flight is the same with it off.
fn arrow_viz() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FL_ARROW_VIZ").is_ok_and(|v| v == "1"))
}

/// Where an arrow ended, for the arrow view.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    Ground,
    Stone,
    Man,
}

/// The arrow view's marks: where each arrow ended and when (s).
#[derive(Resource, Default)]
struct ArrowMarks(Vec<(Vec3, Mark, f32)>);

impl ArrowMarks {
    fn push(&mut self, at: Vec3, mark: Mark, now: f32) {
        self.0.push((at, mark, now));
    }
}

/// How long the arrow view shows where an arrow ended (s).
const MARK_S: f32 = 4.0;

/// The arrow view (`arrow_viz`), drawn every frame. The marks are kept
/// and aged out on the tick (`update_arrows`).
fn draw_arrow_viz(
    arrows: Res<Arrows>,
    marks: Res<ArrowMarks>,
    fixed: Res<Time<Fixed>>,
    mut gizmos: Gizmos,
) {
    if !arrow_viz() {
        return;
    }
    let dt = fixed.timestep().as_secs_f32();
    let g = missile::GRAVITY;
    for i in 0..arrows.len() {
        let (p0, v0, n) = (arrows.launch[i], arrows.launch_vel[i], arrows.age[i] as f32);
        let lob = v0.y > 0.577 * v0.xz().length();
        let color = if lob { Color::srgb(1.0, 0.55, 0.1) } else { Color::srgb(0.2, 1.0, 0.3) };
        // The flight's own sum: after m steps of v.y -= g dt, p += v dt.
        let at = |m: f32| p0 + v0 * (m * dt) - Vec3::Y * (g * dt * dt * m * (m + 1.0) * 0.5);
        const K: usize = 16;
        gizmos.linestrip((0..=K).map(|j| at(n * j as f32 / K as f32)), color);
    }
    for &(at, mark, _) in &marks.0 {
        let color = match mark {
            Mark::Ground => Color::srgb(1.0, 1.0, 1.0),
            Mark::Stone => Color::srgb(1.0, 0.1, 0.1),
            Mark::Man => Color::srgb(1.0, 0.95, 0.1),
        };
        let r = 0.35;
        gizmos.line(at - Vec3::X * r, at + Vec3::X * r, color);
        gizmos.line(at - Vec3::Z * r, at + Vec3::Z * r, color);
        gizmos.line(at, at + Vec3::Y * 0.8, color);
    }
}

/// A shaft's heading and climb (radians) from its velocity.
#[inline]
fn flight_angles(v: Vec3) -> (f32, f32) {
    (v.x.atan2(v.z), v.y.atan2(v.xz().length()))
}

/// Copy the litter ring into its bucket when it changed.
fn sync_stuck_instances(
    mut stuck: ResMut<StuckArrows>,
    mut query: Query<&mut InstanceMaterialData, With<StuckBucket>>,
) {
    if !stuck.dirty {
        return;
    }
    let Ok(mut data) = query.single_mut() else {
        return;
    };
    stuck.dirty = false;
    data.0.clear();
    data.0.extend_from_slice(&stuck.data);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The foot archer's bow.
    fn archer_bow() -> &'static crate::unit_types::MissileSpec {
        crate::unit_types::missile_of(crate::unit_types::KIND_ARCHER).expect("the archer has a bow")
    }

    /// The launch of an archer of regiment `own` with no miss read
    /// (`solve_shot`).
    #[allow(clippy::too_many_arguments)]
    fn solve_launch(from: Vec3, from_floor: f32, to: Vec3, to_floor: f32, start: f32, own: u32, blocks: &[LoftBlock], terrain: &crate::terrain::Terrain) -> Option<Vec3> {
        solve_shot(from, from_floor, to, to_floor, start, 0.0, false, archer_bow(), own, blocks, terrain).map(|s| s.0)
    }
    use crate::terrain::{build_terrain, MapKind};
    use crate::town_layout::{FINE, WALK, WALL_Z};

    /// A fresh battle has no arrow in the air, queued or in the ground, and
    /// a tally of nothing.
    #[test]
    fn a_reset_leaves_no_arrow_and_an_empty_tally() {
        let (mut arrows, mut stuck) = (Arrows::default(), StuckArrows::default());
        let spawn = ArrowSpawn { pos: Vec3::ZERO, vel: Vec3::Y, team: 0, group: 0, shooter: 0, lob: false, unseen: true };
        let mut spawns = ArrowSpawns(vec![vec![spawn]]);
        let mut stats = ArrowStats { loosed: 1, landed: 2, hits: 3, dropped: 4, loosed_total: 5, loosed_team: [6, 7], unseen_total: 8, ..default() };
        (stats.struck[1][0], stats.wounded[1][0], stats.killed[1][0]) = (3, 2, 1);
        reset(&mut arrows, &mut spawns, &mut stuck, &mut stats);
        assert!(arrows.len() == 0 && spawns.0.iter().all(|b| b.is_empty()) && stuck.data.is_empty());
        assert_eq!((stats.loosed, stats.landed, stats.hits, stats.dropped, stats.loosed_total, stats.loosed_team, stats.unseen_total), (0, 0, 0, 0, 0, [0, 0], 0));
        assert!([stats.struck, stats.wounded, stats.killed].iter().flatten().flatten().all(|&n| n == 0));
    }

    /// The pitch of a launch above the flat: rise over run.
    fn climb(v: Vec3) -> f32 {
        v.y / v.xz().length()
    }

    /// A flat shot over a friendly block that stands up to the man aimed
    /// at clears the block's middle, where its arc is highest, with room
    /// to spare, and comes down into the heads of its far ranks: it is
    /// lofted. With nothing in the way the same shot is flat.
    #[test]
    fn a_flat_arc_over_a_block_is_read_where_it_leaves_the_block() {
        let terrain = build_terrain(MapKind::Grassland);
        let h = |p: Vec2| terrain.height_at(p.x, p.y);
        let tallest = crate::unit_types::tallest();
        let (a, b) = (Vec2::ZERO, Vec2::new(0.0, 100.0));
        let from = Vec3::new(a.x, h(a) + tallest + LAUNCH_OVER_HEAD, a.y);
        let to = Vec3::new(b.x, h(b) + AIM_HEIGHT * tallest, b.y);
        let start = body_start(&terrain);
        let flat = solve_launch(from, h(a), to, h(b), start, 1, &[], &terrain).expect("a shot");
        assert!(climb(flat) < 0.4, "the open shot is flat: {}", climb(flat));
        let centre = Vec2::new(0.0, 50.0);
        let block = LoftBlock {
            rect: crate::formation::BlockRect { centre, fwd: Vec2::Y, half_w: 5.0, half_d: 48.0 },
            floor: h(centre),
            head: tallest,
            rank: 1.5,
            group: 0,
        };
        // The flat arc at the block's middle, 1.3 m over its heads and more.
        let (vh, tan) = (flat.xz().length(), climb(flat));
        let arc = |s: f32| from.y + s * tan - missile::GRAVITY * s * s / (2.0 * vh * vh);
        assert!(arc(50.0) > block.floor + tallest + 1.3);
        let shot = solve_launch(from, h(a), to, h(b), start, 1, &[block], &terrain).expect("a shot");
        assert!(climb(shot) > 0.7, "the shot over the block is lofted: {}", climb(shot));
    }

    /// The bow's miss by the launch's elevation: half at level and below,
    /// whole at 45 degrees, three times at 63.
    #[test]
    fn the_miss_grows_with_the_launch() {
        let at = |deg: f32| missile::scatter(deg.to_radians());
        for (deg, want) in [(-30.0, 0.5), (0.0, 0.5), (22.5, 0.75), (45.0, 1.0), (63.0, 3.0), (80.0, 1.0 + 35.0 / 9.0)] {
            assert!((at(deg) - want).abs() < 1e-4, "{deg} degrees: {} against {want}", at(deg));
        }
    }

    /// A man of the walk's front rank shooting down at the wall's foot: at a
    /// man 3 m out from the face no shot lies between 45 degrees down and 80
    /// up (the straight one is steeper than 45 down, the lob steeper than
    /// 80 up), so he has none; at a man 30 m out he has one, in the band.
    #[test]
    fn no_shot_is_launched_outside_the_elevation_band() {
        let terrain = build_terrain(MapKind::WallDebug);
        let tallest = crate::unit_types::tallest();
        let (x, z) = (-130.0, WALL_Z + 2.55);
        let floor = terrain.height_at(x, z);
        let from = Vec3::new(x, floor + tallest + LAUNCH_OVER_HEAD, z);
        let shot = |out: f32| {
            let at = Vec2::new(x, WALL_Z + 4.0 + out);
            let g = terrain.height_at(at.x, at.y);
            solve_launch(from, floor, Vec3::new(at.x, g + AIM_HEIGHT * tallest, at.y), g, FINE, 0, &[], &terrain)
        };
        assert!(shot(3.0).is_none(), "a shot 3 m out: {:?}", shot(3.0));
        let far = shot(30.0).expect("a shot 30 m out");
        let e = far.y.atan2(far.xz().length()).to_degrees();
        let bow = archer_bow();
        assert!((bow.elevation_min..=bow.elevation_max).contains(&e), "elevation {e}");
    }

    /// Archers four ranks deep on the walk shooting down at a man 30 m out
    /// at the wall's foot: the flat shot of a man of the rear rank comes
    /// down through the heads of the ranks before him, so he lofts; a man
    /// of the front rank has nobody of his before him and shoots flat.
    #[test]
    fn a_rear_rank_on_the_walk_lofts_over_its_front_ranks() {
        let terrain = build_terrain(MapKind::WallDebug);
        let tallest = crate::unit_types::tallest();
        let rank = 1.1;
        let centre = Vec2::new(120.0, WALL_Z);
        let block = LoftBlock {
            rect: crate::formation::BlockRect { centre, fwd: Vec2::Y, half_w: 10.0, half_d: 1.5 * rank + HIT_RADIUS },
            floor: terrain.height_at(centre.x, centre.y),
            head: tallest,
            rank,
            group: 0,
        };
        let man = Vec2::new(120.0, WALL_Z + 30.0);
        let to = Vec3::new(man.x, terrain.height_at(man.x, man.y) + AIM_HEIGHT * tallest, man.y);
        let launch = |z: f32| Vec3::new(centre.x, block.floor + tallest + LAUNCH_OVER_HEAD, z);
        let shot = |z: f32| solve_launch(launch(z), block.floor, to, to.y - AIM_HEIGHT * tallest, FINE, 0, &[block], &terrain);
        let rear = shot(WALL_Z - 1.5 * rank).expect("a shot");
        assert!(climb(rear) > 0.7, "the rear rank's shot is lofted: {}", climb(rear));
        let front = shot(WALL_Z + 1.5 * rank).expect("a shot");
        assert!(climb(front) < 0.4, "the front rank's shot is flat: {}", climb(front));
    }

    /// A regiment of 20 files and 5 ranks at a 1.2 m pitch about `centre`,
    /// facing +z, as the loft test reads it.
    fn five_ranks(centre: Vec2, group: u32, terrain: &crate::terrain::Terrain) -> LoftBlock {
        LoftBlock {
            rect: crate::formation::BlockRect { centre, fwd: Vec2::Y, half_w: 9.5 * 1.2 + HIT_RADIUS, half_d: 2.0 * 1.2 + HIT_RADIUS },
            floor: terrain.height_at(centre.x, centre.y),
            head: crate::unit_types::tallest(),
            rank: 1.2,
            group,
        }
    }

    /// Where a man of rank `rank` (1 the front) of `block` stands, in the
    /// middle of its line.
    fn rank_place(block: &LoftBlock, rank: u32) -> Vec2 {
        block.rect.centre + Vec2::Y * ((3.0 - rank as f32) * block.rank)
    }

    /// Whether the shot of a man of regiment `own` at `a` at a man `d` metres
    /// off along `dir` is the lob, None with no shot.
    fn lobs(a: Vec2, dir: Vec2, d: f32, own: u32, blocks: &[LoftBlock], terrain: &crate::terrain::Terrain) -> Option<bool> {
        let tallest = crate::unit_types::tallest();
        let b = a + dir * d;
        let (fa, fb) = (terrain.height_at(a.x, a.y), terrain.height_at(b.x, b.y));
        let from = Vec3::new(a.x, fa + tallest + LAUNCH_OVER_HEAD, a.y);
        let to = Vec3::new(b.x, fb + AIM_HEIGHT * tallest, b.y);
        solve_shot(from, fa, to, fb, body_start(terrain), 0.0, false, archer_bow(), own, blocks, terrain).map(|s| s.1)
    }

    /// Five ranks on the walk shooting down at a man 30 m off, where a flat
    /// arc comes down through the heads of the ranks ahead: out over the
    /// wall's foot the front rank and the second shoot flat and the ranks
    /// behind them loft; back over the town the rearmost rank and the one
    /// before it shoot flat and the ranks ahead of them loft.
    #[test]
    fn the_two_ranks_nearest_the_leaving_edge_shoot_flat_through_their_own_block() {
        let terrain = build_terrain(MapKind::WallDebug);
        let block = five_ranks(Vec2::new(120.0, WALL_Z), 0, &terrain);
        for rank in 1..=5 {
            let shot = |dir: Vec2| lobs(rank_place(&block, rank), dir, 30.0, 0, &[block], &terrain);
            assert_eq!(shot(Vec2::Y), Some(rank > 2), "rank {rank} shooting forward");
            assert_eq!(shot(Vec2::NEG_Y), Some(rank < 4), "rank {rank} shooting backward");
        }
    }

    /// The stretch through a man's own block is measured along the shot: a
    /// front-rank man shooting 45 degrees off straight out leaves it at once
    /// and shoots flat, and one in the middle of the line shooting along it,
    /// through half of his rank, lofts.
    #[test]
    fn a_front_rank_man_shoots_flat_aslant_and_lofts_along_his_own_rank() {
        let terrain = build_terrain(MapKind::WallDebug);
        let block = five_ranks(Vec2::new(120.0, WALL_Z), 0, &terrain);
        let front = rank_place(&block, 1);
        assert_eq!(lobs(front, Vec2::ONE.normalize(), 30.0, 0, &[block], &terrain), Some(false), "aslant");
        let terrain = build_terrain(MapKind::Grassland);
        let block = five_ranks(Vec2::ZERO, 0, &terrain);
        assert_eq!(lobs(rank_place(&block, 1), Vec2::X, 19.0, 0, &[block], &terrain), Some(true), "along the line");
    }

    /// Another friendly regiment 10 m before the front rank, a few metres
    /// short of the man aimed at, where the flat arc comes down into it: the
    /// two front ranks pass their own block and loft over that one.
    #[test]
    fn the_front_ranks_loft_over_another_regiment_before_them() {
        let terrain = build_terrain(MapKind::Grassland);
        let own = five_ranks(Vec2::ZERO, 0, &terrain);
        let other = five_ranks(Vec2::new(0.0, own.rect.half_d + 10.0 + own.rect.half_d), 1, &terrain);
        let man = Vec2::new(0.0, 21.0);
        for rank in 1..=2 {
            let a = rank_place(&own, rank);
            let shot = |blocks: &[LoftBlock]| lobs(a, Vec2::Y, man.y - a.y, 0, blocks, &terrain);
            assert_eq!(shot(&[own]), Some(false), "rank {rank} with the way clear");
            assert_eq!(shot(&[own, other]), Some(true), "rank {rank} over the other regiment");
        }
    }

    /// A man standing inside the block of a regiment not his own, where its
    /// second rank stands, lofts over its front rank where a man of that
    /// regiment shoots flat; at a man 5 m off on level ground a second-rank
    /// man's shot through his own block is flat.
    #[test]
    fn only_his_own_regiments_block_is_passed_by_a_man_inside_it() {
        let terrain = build_terrain(MapKind::WallDebug);
        let block = five_ranks(Vec2::new(120.0, WALL_Z), 0, &terrain);
        let shot = |own: u32| lobs(rank_place(&block, 2), Vec2::Y, 30.0, own, &[block], &terrain);
        assert_eq!(shot(1), Some(true), "a man of another regiment");
        assert_eq!(shot(0), Some(false), "a man of its own");
        let terrain = build_terrain(MapKind::Grassland);
        let block = five_ranks(Vec2::ZERO, 0, &terrain);
        assert_eq!(lobs(rank_place(&block, 2), Vec2::Y, 5.0, 0, &[block], &terrain), Some(false), "a man 5 m off");
    }

    /// The archer's bow held to the lob: no launch under 45 degrees.
    fn lobbing_bow() -> crate::unit_types::MissileSpec {
        crate::unit_types::MissileSpec { elevation_min: 45.0, ..*archer_bow() }
    }

    /// One standard deviation of the bow's miss at a man who shows `sees` of
    /// his four points, for a level shot (radians).
    fn typical_miss(sees: usize) -> f32 {
        archer_bow().aim_err * missile::SIGHT_ERR[sees] * missile::MISS_SD
    }

    /// The typical miss of a shot at a man who shows `sees` of his four
    /// points, and whether it is the blind shot; none and not blind with
    /// no `sees`.
    fn sight_miss(sees: Option<usize>) -> (f32, bool) {
        sees.map_or((0.0, false), |n| (typical_miss(n), n == 0))
    }

    /// Whether the archer of regiment 0 at the origin of open grass has a lob
    /// at a man 100 m off along +z over `blocks`, with the typical miss at a
    /// man who shows `sees` of his four points (none with no `sees`). The
    /// flat shot would clear most of these blocks, so his bow is
    /// `lobbing_bow`.
    fn lobs_100_m(sees: Option<usize>, blocks: &[LoftBlock], terrain: &crate::terrain::Terrain) -> bool {
        let (spread, blind) = sight_miss(sees);
        let tallest = crate::unit_types::tallest();
        let (a, b) = (Vec2::ZERO, Vec2::new(0.0, 100.0));
        let (fa, fb) = (terrain.height_at(a.x, a.y), terrain.height_at(b.x, b.y));
        let from = Vec3::new(a.x, fa + tallest + LAUNCH_OVER_HEAD, a.y);
        let shot = solve_shot(from, fa, Vec3::new(b.x, fb + AIM_HEIGHT * tallest, b.y), fb, body_start(terrain), spread, blind, &lobbing_bow(), 0, blocks, terrain);
        assert!(shot.is_none_or(|(_, lob)| lob), "the shot is the lob");
        shot.is_some()
    }

    /// A lob at a man 100 m off passes high over a friendly block 30 m
    /// ahead, with the miss at a man seen whole and with the blind shot's.
    #[test]
    fn a_lob_over_a_friendly_block_well_short_of_the_man_is_a_shot() {
        let terrain = build_terrain(MapKind::Grassland);
        let block = five_ranks(Vec2::new(0.0, 30.0), 1, &terrain);
        for sees in [0, 4] {
            assert!(lobs_100_m(Some(sees), &[block], &terrain), "{sees} points seen");
        }
    }

    /// A lob at a man 2 m from the side of a friendly block is a shot with
    /// the miss at a man seen whole, and none with the blind shot's.
    #[test]
    fn a_lob_beside_a_friendly_block_is_a_shot_only_with_a_small_miss() {
        let terrain = build_terrain(MapKind::Grassland);
        let half_w = five_ranks(Vec2::ZERO, 1, &terrain).rect.half_w;
        let block = five_ranks(Vec2::new(half_w + 2.0, 100.0), 1, &terrain);
        assert!(lobs_100_m(Some(4), &[block], &terrain), "at a man seen whole");
        assert!(!lobs_100_m(Some(0), &[block], &terrain), "blind");
    }

    /// A lob at a man who stands inside another friendly block is none, even
    /// with no miss; inside a block of the shooter's own regiment, whose men
    /// a shaft passes through, it is one.
    #[test]
    fn a_lob_into_a_friendly_block_is_none_unless_it_is_his_own_regiments() {
        let terrain = build_terrain(MapKind::Grassland);
        let at = |group: u32| five_ranks(Vec2::new(0.0, 100.0), group, &terrain);
        assert!(!lobs_100_m(None, &[at(1)], &terrain), "another regiment");
        for sees in [0, 4] {
            assert!(lobs_100_m(Some(sees), &[at(0)], &terrain), "his own, {sees} points seen");
        }
    }

    /// A friendly block that begins 6 m behind the man aimed at, where the
    /// blind lob's long shafts fall: no blind lob, and one at a man seen
    /// whole.
    #[test]
    fn a_blind_lob_is_none_with_friends_just_behind_the_man() {
        let terrain = build_terrain(MapKind::Grassland);
        let half_d = five_ranks(Vec2::ZERO, 1, &terrain).rect.half_d;
        let block = five_ranks(Vec2::new(0.0, 106.0 + half_d), 1, &terrain);
        assert!(!lobs_100_m(Some(0), &[block], &terrain), "blind");
        assert!(lobs_100_m(Some(4), &[block], &terrain), "at a man seen whole");
    }

    /// An archer on the walk 20 m east of the drum at x = 80 lobs over its
    /// roof at men on the ground beyond it, with friends on the roof. Where
    /// the lob itself falls through the heights of their heads over the
    /// roof, it is none with no miss at all. Farther out, where the lob
    /// passes them and only its blind miss reaches them, it is a shot with no
    /// miss and none blind. Farther still, where every shaft of the blind
    /// miss falls past the roof, it is a shot. With nobody on the roof and
    /// no miss all are shots.
    #[test]
    fn a_lob_over_a_towers_roof_stays_clear_of_the_men_on_it() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = tower_80(&terrain);
        let tallest = crate::unit_types::tallest();
        let disc = crate::formation::BlockRect { centre: t.centre, fwd: Vec2::ZERO, half_w: t.radius, half_d: t.radius };
        let roof = LoftBlock { rect: disc, floor: t.roof, head: tallest, rank: 1.2, group: 1 };
        let a = Vec2::new(t.centre.x + 20.0, WALL_Z + 2.0);
        let floor = terrain.height_at(a.x, a.y);
        let from = Vec3::new(a.x, floor + tallest + LAUNCH_OVER_HEAD, a.y);
        let blind = typical_miss(0);
        let shot = |dir: Vec2, d: f32, spread: f32, blocks: &[LoftBlock]| {
            let m = a + dir * d;
            let g = terrain.height_at(m.x, m.y);
            let s = solve_shot(from, floor, Vec3::new(m.x, g + AIM_HEIGHT * tallest, m.y), g, FINE, spread, spread == blind, archer_bow(), 0, blocks, &terrain);
            s.map(|(v, lob)| {
                assert!(lob, "the shot over the drum is the lob");
                v
            })
        };
        // How far out the launch `v`, turned up by `up` radians and made
        // faster by the share `fast`, falls through the height `y`.
        let falls = |v: Vec3, up: f32, fast: f32, y: f32| {
            let (e, speed) = (v.y.atan2(v.xz().length()) + up, v.length() * (1.0 + fast));
            let rise = speed * e.sin();
            speed * e.cos() * (rise + (rise * rise - 2.0 * missile::GRAVITY * (y - from.y)).sqrt()) / missile::GRAVITY
        };
        // Over the heads of men standing as high as the roof's battlement.
        let heads = |dir: Vec2, s: f32| {
            let q = a + dir * s;
            terrain.height_at(q.x, q.y).max(t.roof) + tallest + HIT_OVER_HEAD
        };

        let dir = Vec2::new(-1.0, 0.1).normalize();
        let (_, edge) = disc.line_span(a, dir).expect("the line crosses the drum");
        let v = shot(dir, edge + 4.5, 0.0, &[]).expect("a lob with nobody on the roof");
        assert!(falls(v, 0.0, 0.0, t.roof + tallest) < edge, "the lob comes down among the heads on the roof");
        assert!(shot(dir, edge + 4.5, 0.0, &[roof]).is_none(), "a lob through the men on the roof");

        let dir = Vec2::new(-1.0, 0.3).normalize();
        let (_, edge) = disc.line_span(a, dir).expect("the line crosses the drum");
        let (near, far) = (edge + 14.0, edge + 24.0);
        for (d, reaches) in [(near, true), (far, false)] {
            let v = shot(dir, d, 0.0, &[]).expect("a lob with nobody on the roof");
            let miss = blind * missile::scatter(v.y.atan2(v.xz().length()));
            let (up, fast) = (miss * missile::ELEVATION_ERR, miss * missile::SPEED_ERR);
            let top = heads(dir, edge);
            let first = [(0.0, 0.0), (up, 0.0), (-up, 0.0), (0.0, fast), (0.0, -fast)].map(|(u, f)| falls(v, u, f, top)).into_iter().fold(f32::MAX, f32::min);
            let last = falls(v, 0.0, fast, t.roof).max(falls(v, -up, 0.0, t.roof));
            let wide = crate::formation::BlockRect { half_w: t.radius + miss * last, half_d: t.radius + miss * last, ..disc };
            let (_, wide_edge) = wide.line_span(a, dir).expect("the line crosses the drum");
            assert!(falls(v, 0.0, 0.0, top) > edge, "{d} m: the lob itself passes the men on the roof");
            assert_eq!(first < wide_edge, reaches, "{d} m: the miss falls from {first} m on, the roof with its sideways miss ends at {wide_edge} m");
            assert!(shot(dir, d, 0.0, &[roof]).is_some(), "{d} m: the lob with no miss");
            assert_eq!(shot(dir, d, blind, &[roof]).is_none(), reaches, "{d} m: the blind lob");
        }
    }

    /// A flat shot or a lob from `a` at a man on the ground at `m`, with
    /// the typical miss at a man who shows `sees` of his four points (none
    /// with no `sees`) and no friends about.
    fn ground_shot(a: Vec2, m: Vec2, sees: Option<usize>, terrain: &crate::terrain::Terrain) -> Option<(Vec3, bool)> {
        let tallest = crate::unit_types::tallest();
        let (fa, fm) = (terrain.height_at(a.x, a.y), terrain.height_at(m.x, m.y));
        let from = Vec3::new(a.x, fa + tallest + LAUNCH_OVER_HEAD, a.y);
        let (spread, blind) = sight_miss(sees);
        solve_shot(from, fa, Vec3::new(m.x, fm + AIM_HEIGHT * tallest, m.y), fm, body_start(terrain), spread, blind, archer_bow(), 0, &[], terrain)
    }

    /// An archer on the ground behind the wall shoots flat along it, past
    /// the belly of the drum at x = 80, at a man on the ground 80 m off.
    /// Half a metre clear of the drum the shot itself passes, and it is
    /// flat with no miss and with the miss at a man seen whole (0.15 m at
    /// the drum); the miss at a man he sees one point of (0.6 m there) ends
    /// in the drum, so that shot is no flat one. Four metres clear it is
    /// flat. The blind shot is never the flat one.
    #[test]
    fn a_flat_shot_whose_miss_ends_in_a_drum_it_passes_is_not_taken() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = tower_80(&terrain);
        let flat = |clear: f32, sees: Option<usize>| {
            let z = t.centre.y - t.radius - clear;
            ground_shot(Vec2::new(t.centre.x + 40.0, z), Vec2::new(t.centre.x - 40.0, z), sees, &terrain).is_some_and(|(_, lob)| !lob)
        };
        assert!(flat(0.5, None), "the shot half a metre clear of the drum, with no miss");
        assert!(flat(0.5, Some(4)), "the same at a man seen whole");
        assert!(!flat(0.5, Some(1)), "the same at a man he sees one point of");
        assert!(flat(4.0, Some(1)), "that shot four metres clear of the drum");
        assert!(!flat(4.0, Some(0)), "the blind shot four metres clear of the drum");
    }

    /// An archer on the walk 20 m east of the drum at x = 80 lobs blind
    /// over its roof at men on the ground beyond it, with nobody on the
    /// roof. Where the lob turned up or loosed slow by its typical miss
    /// falls through the roof's floor a metre or more inside the drum, it
    /// is none; where both fall past the drum over a battlement's height
    /// above the roof, on the lob's line and on the lines of its miss to
    /// either side, it is a shot.
    #[test]
    fn a_lob_whose_miss_falls_on_a_towers_roof_is_none() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = tower_80(&terrain);
        let tallest = crate::unit_types::tallest();
        let disc = crate::formation::BlockRect { centre: t.centre, fwd: Vec2::ZERO, half_w: t.radius, half_d: t.radius };
        let a = Vec2::new(t.centre.x + 20.0, WALL_Z + 2.0);
        let floor = terrain.height_at(a.x, a.y);
        let from = Vec3::new(a.x, floor + tallest + LAUNCH_OVER_HEAD, a.y);
        let dir = Vec2::new(-1.0, 0.3).normalize();
        let blind = typical_miss(0);
        let shot = |d: f32, spread: f32| {
            let m = a + dir * d;
            let g = terrain.height_at(m.x, m.y);
            solve_shot(from, floor, Vec3::new(m.x, g + AIM_HEIGHT * tallest, m.y), g, FINE, spread, spread == blind, archer_bow(), 0, &[], &terrain).map(|(v, _)| v)
        };
        // How far out the launch `v`, turned up by `up` radians and made
        // faster by the share `fast`, falls through the height `y`.
        let falls = |v: Vec3, up: f32, fast: f32, y: f32| {
            let (e, speed) = (v.y.atan2(v.xz().length()) + up, v.length() * (1.0 + fast));
            let rise = speed * e.sin();
            speed * e.cos() * (rise + (rise * rise - 2.0 * missile::GRAVITY * (y - from.y)).sqrt()) / missile::GRAVITY
        };
        let (_, edge) = disc.line_span(a, dir).expect("the line crosses the drum");
        let (mut on_roof, mut past) = (0, 0);
        let mut d = edge + 2.0;
        while d < edge + 45.0 {
            if let Some(v) = shot(d, 0.0) {
                let miss = blind * missile::scatter(v.y.atan2(v.xz().length()));
                let (up, slow) = (miss * missile::ELEVATION_ERR, -miss * missile::SPEED_ERR);
                let short = |y: f32| falls(v, up, 0.0, y).min(falls(v, 0.0, slow, y));
                // Where the drum ends on the lines of the miss to the sides.
                let ends = [-miss, 0.0, miss].map(|turn| disc.line_span(a, Vec2::from_angle(turn).rotate(dir)).map_or(0.0, |(_, e)| e));
                if short(t.roof) < edge - 1.0 {
                    assert!(shot(d, blind).is_none(), "{d} m: a blind lob whose miss falls on the roof {} m out, the drum ends at {edge} m", short(t.roof));
                    on_roof += 1;
                } else if short(t.roof + 2.5) > ends.into_iter().fold(edge, f32::max) + 0.5 {
                    assert!(shot(d, blind).is_some(), "{d} m: no blind lob, though its miss falls {} m out, past the drum's end at {edge} m", short(t.roof + 2.5));
                    past += 1;
                }
            }
            d += 1.0;
        }
        assert!(on_roof >= 3 && past >= 3, "lobs whose miss falls on the roof {on_roof}, past it {past}");
    }

    /// An archer on the slope 90 m out shoots at a man in a gap of the
    /// battlement he sees one point of. His shot turned down by its typical
    /// miss comes in under the walk and meets the wall's face before the
    /// man: that is the stone the man stands on, and the shot is flat as it
    /// is with no miss.
    #[test]
    fn a_miss_into_the_wall_the_man_stands_on_is_a_shot() {
        let terrain = build_terrain(MapKind::WallDebug);
        let tallest = crate::unit_types::tallest();
        let (a, m) = (Vec2::new(44.0, WALL_Z + 4.0 + 90.0), Vec2::new(44.0, WALL_Z + 2.4));
        let (fa, fm) = (terrain.height_at(a.x, a.y), terrain.height_at(m.x, m.y));
        assert!((fm - terrain.ground_at(m.x, m.y) - WALK).abs() < 1e-3, "the man stands on the walk");
        let from = Vec3::new(a.x, fa + tallest + LAUNCH_OVER_HEAD, a.y);
        let shot = |spread: f32| solve_shot(from, fa, Vec3::new(m.x, fm + AIM_HEIGHT * tallest, m.y), fm, body_start(&terrain), spread, false, archer_bow(), 0, &[], &terrain);
        let (v, lob) = shot(0.0).expect("a shot with no miss");
        assert!(!lob, "the shot with no miss is flat");
        let e = v.y.atan2(v.xz().length());
        let down = (e - typical_miss(1) * missile::scatter(e) * missile::ELEVATION_ERR).tan();
        let face = a.distance(m) - 1.6;
        let y = from.y + face * down - missile::GRAVITY * face * face * (1.0 + down * down) / (2.0 * v.length_squared());
        assert!(y < fm && y > terrain.ground_at(m.x, m.y), "the shot turned down meets the wall's face at {y}, the walk is at {fm}");
        assert!(shot(typical_miss(1)).is_some_and(|(_, lob)| !lob), "the shot at one point seen is flat");
    }

    /// The height at `s` m out of the arc of the launch `v` from `from`.
    fn arc_at(from: Vec3, v: Vec3, s: f32) -> f32 {
        let (h, tan) = (v.xz().length(), climb(v));
        from.y + s * tan - missile::GRAVITY * s * s / (2.0 * h * h)
    }

    /// An archer on the ground 40 m behind the curtain shoots blind at the
    /// nearest point out beyond it that the flat root reaches over the
    /// wall (123 m out), over a regiment of his side on the walk: the launch
    /// is the lob, about 38 m over the walk men's heads and over the stone
    /// of the wall on both sides of the walk. The flat root at that point,
    /// aimed with no miss and nobody on the walk, passes 0.3 m over the
    /// heads of men standing on the walk and 1.3 m over the battlement.
    #[test]
    fn a_blind_shot_over_the_wall_is_the_lob_high_over_the_walk() {
        let terrain = build_terrain(MapKind::WallDebug);
        let tallest = crate::unit_types::tallest();
        let a = Vec2::new(60.0, WALL_Z - 40.0);
        let fa = terrain.height_at(a.x, a.y);
        let from = Vec3::new(a.x, fa + tallest + LAUNCH_OVER_HEAD, a.y);
        let at = |out: f32| {
            let m = Vec2::new(a.x, WALL_Z + out);
            let fm = terrain.height_at(m.x, m.y);
            (Vec3::new(m.x, fm + AIM_HEIGHT * tallest, m.y), fm)
        };
        let out = (0..200).map(|k| 10.0 + k as f32).find(|&out| {
            let (to, fm) = at(out);
            solve_shot(from, fa, to, fm, body_start(&terrain), 0.0, false, archer_bow(), 0, &[], &terrain).is_some_and(|(_, lob)| !lob)
        });
        let (to, fm) = at(out.expect("a point out beyond the wall the flat root reaches"));
        let centre = Vec2::new(60.0, WALL_Z);
        let walk = terrain.height_at(centre.x, centre.y);
        assert!((walk - terrain.ground_at(centre.x, centre.y) - WALK).abs() < 1e-3, "the block stands on the walk");
        let rect = crate::formation::BlockRect { centre, fwd: Vec2::Y, half_w: 20.0, half_d: 2.0 };
        let block = LoftBlock { rect, floor: walk, head: tallest, rank: 1.1, group: 1 };
        // The least height of the arc over the men's heads on the walk, and
        // over the wall's stone from 10 m inside its axis to 6 m outside.
        let clear = |v: Vec3| {
            let (s0, s1) = rect.line_span(a, Vec2::Y).expect("the line crosses the walk");
            let heads = arc_at(from, v, s0).min(arc_at(from, v, s1)) - walk - tallest;
            let stone = (0..=160).map(|k| 30.0 + k as f32 * 0.1).map(|s| arc_at(from, v, s) - terrain.height_at(a.x, a.y + s)).fold(f32::MAX, f32::min);
            (heads, stone)
        };
        let (v, lob) = solve_shot(from, fa, to, fm, body_start(&terrain), typical_miss(0), true, archer_bow(), 0, &[block], &terrain).expect("a blind shot");
        assert!(lob, "the blind shot is the lob");
        let (heads, stone) = clear(v);
        assert!(heads > 30.0 && stone > 30.0, "the lob is {heads} m over the heads and {stone} m over the stone");
        let (v, lob) = solve_shot(from, fa, to, fm, body_start(&terrain), 0.0, false, archer_bow(), 0, &[], &terrain).expect("an aimed shot");
        assert!(!lob, "the aimed shot with nobody on the walk is flat");
        let (heads, stone) = clear(v);
        assert!(heads < 0.5 && stone < 2.0, "the flat root is {heads} m over the heads and {stone} m over the stone");
    }

    /// A blind shot at a man 100 m off on open grass, with another
    /// regiment of his side standing where the lob comes down: none, though
    /// the flat shot would pass over it; with the regiment gone, the lob.
    #[test]
    fn a_blind_shot_whose_lob_falls_among_friends_is_none() {
        let terrain = build_terrain(MapKind::Grassland);
        let block = five_ranks(Vec2::new(0.0, 100.0), 1, &terrain);
        let shot = |blind: bool, blocks: &[LoftBlock]| ground_shot_among(Vec2::ZERO, Vec2::new(0.0, 100.0), (typical_miss(if blind { 0 } else { 4 }), blind), blocks, &terrain);
        assert!(shot(true, &[block]).is_none(), "the blind shot among friends");
        assert!(shot(true, &[]).is_some_and(|(_, lob)| lob), "the blind shot with nobody there is the lob");
    }

    /// A shot from `a` at a man on the ground at `m`, with the typical
    /// miss and whether it is blind (`miss`), among `blocks` of his side.
    fn ground_shot_among(a: Vec2, m: Vec2, (spread, blind): (f32, bool), blocks: &[LoftBlock], terrain: &crate::terrain::Terrain) -> Option<(Vec3, bool)> {
        let tallest = crate::unit_types::tallest();
        let (fa, fm) = (terrain.height_at(a.x, a.y), terrain.height_at(m.x, m.y));
        let from = Vec3::new(a.x, fa + tallest + LAUNCH_OVER_HEAD, a.y);
        solve_shot(from, fa, Vec3::new(m.x, fm + AIM_HEIGHT * tallest, m.y), fm, body_start(terrain), spread, blind, archer_bow(), 0, blocks, terrain)
    }

    /// An archer on open grass aimed at a man he sees whole 100 m off
    /// shoots flat over clear ground, and flat over a regiment of his side
    /// 25 m out, whose heads the arc passes metres over.
    #[test]
    fn an_aimed_shot_on_open_ground_is_flat_over_friends_far_below() {
        let terrain = build_terrain(MapKind::Grassland);
        let (a, m) = (Vec2::ZERO, Vec2::new(0.0, 100.0));
        let block = five_ranks(Vec2::new(0.0, 25.0), 1, &terrain);
        let aimed = sight_miss(Some(4));
        for blocks in [&[][..], &[block][..]] {
            let (v, lob) = ground_shot_among(a, m, aimed, blocks, &terrain).expect("a shot");
            assert!(!lob, "{} blocks: the aimed shot is flat", blocks.len());
            let over = arc_at(Vec3::new(0.0, terrain.height_at(0.0, 0.0) + crate::unit_types::tallest() + LAUNCH_OVER_HEAD, 0.0), v, 25.0 + block.rect.half_d);
            assert!(over - block.floor - block.head > 3.0, "the arc is {} m over the heads", over - block.floor - block.head);
        }
    }

    /// The first distance to a man along +z from the origin of open grass
    /// whose flat shot with no miss clears the heads of `block` by less
    /// than the drop there of that arc turned down by the typical miss at
    /// a man who shows one of his four points, and the shot's launch.
    fn skimmed(block: &LoftBlock, terrain: &crate::terrain::Terrain) -> (f32, Vec3) {
        let from = Vec3::new(0.0, terrain.height_at(0.0, 0.0) + crate::unit_types::tallest() + LAUNCH_OVER_HEAD, 0.0);
        let (_, s1) = block.rect.line_span(Vec2::ZERO, Vec2::Y).expect("the line crosses the block");
        (0..400)
            .map(|k| s1 + LOFT_NEAR_TARGET + 1.0 + k as f32 * 0.25)
            .find_map(|d| {
                let (v, lob) = ground_shot_among(Vec2::ZERO, Vec2::new(0.0, d), (0.0, false), &[*block], terrain)?;
                let e = v.y.atan2(v.xz().length());
                let down = Vec3::new(0.0, (e - typical_miss(1) * missile::scatter(e) * missile::ELEVATION_ERR).tan(), 1.0).normalize() * v.length();
                let over = arc_at(from, v, s1) - block.floor - block.head - HIT_OVER_HEAD;
                (!lob && over < 0.8 * (arc_at(from, v, s1) - arc_at(from, down, s1))).then_some((d, v))
            })
            .expect("a man whose flat shot skims the block")
    }

    /// A flat shot whose arc passes over another regiment's heads by less
    /// than its typical miss turned down drops there is no flat one, and
    /// its lob comes down on them, so it is none; with no miss it is flat.
    /// Over the same block of his own regiment, standing apart from him, it
    /// is flat with the miss, and so is the shot of a man of the front rank
    /// of his own regiment shooting out of it.
    #[test]
    fn a_flat_shot_whose_miss_drops_into_another_regiment_is_not_flat() {
        let terrain = build_terrain(MapKind::Grassland);
        let other = five_ranks(Vec2::new(0.0, 30.0), 1, &terrain);
        let (d, _) = skimmed(&other, &terrain);
        let m = Vec2::new(0.0, d);
        let seen_one = sight_miss(Some(1));
        let shot = |blocks: &[LoftBlock], miss: (f32, bool)| ground_shot_among(Vec2::ZERO, m, miss, blocks, &terrain).map(|(_, lob)| lob);
        assert_eq!(shot(&[other], seen_one), None, "{d} m: with the miss over another regiment");
        assert_eq!(shot(&[other], (0.0, false)), Some(false), "{d} m: with no miss");
        let mine = LoftBlock { group: 0, ..other };
        assert_eq!(shot(&[mine], seen_one), Some(false), "{d} m: over his own regiment");
        let own = five_ranks(Vec2::new(0.0, -2.0 * 1.2), 0, &terrain);
        let front = rank_place(&own, 1);
        let out = ground_shot_among(front, front + Vec2::Y * 60.0, seen_one, &[own], &terrain).map(|(_, lob)| lob);
        assert_eq!(out, Some(false), "a front-rank man shooting out of his own block");
    }

    /// A flat shot at a man 100 m off along +z on open grass, with the
    /// typical miss at a man who shows one of his four points, past the
    /// side of another regiment standing from 84 to 96 m out, where the arc
    /// is low: a metre from the line, inside the miss in heading there
    /// (about 1.6 m), it is no flat shot; three metres off, it is flat.
    #[test]
    fn a_flat_shot_whose_miss_turns_into_a_regiment_beside_it_lofts() {
        let terrain = build_terrain(MapKind::Grassland);
        let beside = |gap: f32| {
            let centre = Vec2::new(gap + 5.0, 90.0);
            LoftBlock { rect: crate::formation::BlockRect { centre, fwd: Vec2::Y, half_w: 5.0, half_d: 6.0 }, floor: terrain.height_at(centre.x, centre.y), head: crate::unit_types::tallest(), rank: 1.2, group: 1 }
        };
        let flat = |gap: f32| ground_shot_among(Vec2::ZERO, Vec2::new(0.0, 100.0), sight_miss(Some(1)), &[beside(gap)], &terrain).is_some_and(|(_, lob)| !lob);
        assert!(!flat(1.0), "a metre beside the line");
        assert!(flat(3.0), "three metres beside the line");
    }

    /// A man aimed at closer than the near-target stretch, inside another
    /// regiment's block: no stretch of the block is read, and the shot with
    /// a miss is flat.
    #[test]
    fn a_shot_at_a_man_closer_than_the_near_stretch_reads_no_block() {
        let terrain = build_terrain(MapKind::Grassland);
        let block = five_ranks(Vec2::new(0.0, 1.0), 1, &terrain);
        let shot = ground_shot_among(Vec2::ZERO, Vec2::new(0.0, 1.5), sight_miss(Some(1)), &[block], &terrain);
        assert!(shot.is_some_and(|(_, lob)| !lob), "{shot:?}");
    }

    /// A straight shot from the slope at a man standing on the walk
    /// behind a merlon meets the merlon, from every distance: the read
    /// over open ground ends where the wall's pieces begin, so no stride
    /// lands past the stone on the wall's outer face.
    #[test]
    fn a_shot_at_a_man_behind_a_merlon_meets_the_merlon_from_any_distance() {
        let terrain = build_terrain(MapKind::WallDebug);
        // The merlons' row on the outer face, and a merlon's middle on it,
        // on the curtain east of the gatehouse (x 16 m on either side of
        // 0), past the stair's platform and short of the tower at x 80.
        let row = WALL_Z + 3.5;
        let stone = |x: f32| terrain.height_at(x, row) - terrain.ground_at(x, row);
        let x = (0..80).map(|k| 60.0 + k as f32 * 0.05).find(|&x| stone(x) > WALK + 1.4 && stone(x + 0.3) > WALK + 1.4);
        let x = x.expect("a merlon on the outer face") + 0.15;
        let man = Vec2::new(x, row - 1.5);
        let floor = terrain.height_at(man.x, man.y);
        assert!((floor - terrain.ground_at(man.x, man.y) - WALK).abs() < 1e-3, "the man stands on the walk");
        let to = Vec3::new(man.x, floor + AIM_HEIGHT * crate::unit_types::tallest(), man.y);
        // Out to the bow's flat reach at its top speed (48 m/s, 235 m),
        // where a stride over open ground is near 10 m: it ends where the
        // first block a wall unit reaches into begins, at least 1.25 m
        // before the unit's outer face.
        let mut out = 12.0f32;
        while out < 240.0 {
            let z = row + out;
            let from = Vec3::new(x, terrain.height_at(x, z) + 1.5, z);
            let d = (to.xz() - from.xz()).length();
            let line = |s: f32| from.y + (to.y - from.y) * s / d;
            let l = Line { from, from_floor: from.y - 1.5, dir: Vec2::NEG_Y, d, to_floor: floor, start: FINE };
            assert!(!arc_clears(&l, line, f32::NEG_INFINITY, &terrain, false), "a straight shot from {out} m out passes the merlon");
            out += 0.37;
        }
    }

    /// A straight shot from the open ground east of the walled town at a
    /// man standing behind a house meets the house from 20 to 200 m out,
    /// though the stride over the open ground between the houses is
    /// coarse; and the same shot at a man beside the house reaches him.
    #[test]
    fn a_shot_at_a_man_behind_a_house_meets_the_house_from_any_distance() {
        let terrain = build_terrain(MapKind::WalledTown);
        let houses: Vec<_> = crate::town_layout::pieces(MapKind::WalledTown)
            .into_iter()
            .filter(|p| matches!(p.kind, crate::town_layout::Kind::House(_)))
            .collect();
        // The first house of the easternmost column: nothing stands east
        // of it.
        let east = houses.iter().map(|p| p.pos.x).fold(f32::MIN, f32::max);
        let house = houses.iter().find(|p| p.pos.x == east).expect("a house");
        let (lo, hi) = house.bounds();
        let shot = |man: Vec2, out: f32| {
            let floor = terrain.height_at(man.x, man.y);
            let to = Vec3::new(man.x, floor + AIM_HEIGHT * crate::unit_types::tallest(), man.y);
            let x = man.x + out;
            let from = Vec3::new(x, terrain.height_at(x, man.y) + 1.5, man.y);
            let d = (to.xz() - from.xz()).length();
            let line = |s: f32| from.y + (to.y - from.y) * s / d;
            let l = Line { from, from_floor: from.y - 1.5, dir: Vec2::NEG_X, d, to_floor: floor, start: FINE };
            arc_clears(&l, line, f32::NEG_INFINITY, &terrain, false)
        };
        let (behind, beside) = (Vec2::new(lo.x - 1.0, house.pos.y), Vec2::new(lo.x - 1.0, hi.y + 2.0));
        let mut out = 20.0f32;
        while out <= 200.0 {
            assert!(!shot(behind, out), "a straight shot from {out} m out passes the house at {}", house.pos);
            assert!(shot(beside, out), "a straight shot from {out} m out misses the man beside the house at {}", house.pos);
            out += 0.37;
        }
    }

    /// From the slope 80 m out, an archer sees nothing of a man on the
    /// walk behind a merlon, and of a man in the gap beside it the body
    /// over the parapet but not his feet; on open grass he sees a man
    /// 100 m off whole.
    #[test]
    fn a_merlon_hides_a_man_on_the_walk_and_a_gap_shows_him_over_the_parapet() {
        let terrain = build_terrain(MapKind::WallDebug);
        let tall = crate::unit_types::half_height(crate::unit_types::KIND_ARCHER as usize) * 2.0;
        let stand = |t: &crate::terrain::Terrain, x: f32, z: f32| Vec3::new(x, t.height_at(x, z), z);
        // A gap's middle and a merlon's on the curtain east of the stair.
        let z = WALL_Z + 2.4;
        let out = stand(&terrain, 44.0, WALL_Z + 4.0 + 80.0);
        let eye = out + Vec3::Y * EYE_SHARE * tall;
        let gap = seen(eye, stand(&terrain, 44.0, z), tall, FINE, &terrain);
        assert!((2..4).contains(&gap), "a man in a gap shows his body over the parapet: {gap}");
        assert_eq!(seen(eye, stand(&terrain, 45.0, z), tall, FINE, &terrain), 0, "a man behind a merlon is hidden");
        let grass = build_terrain(MapKind::Grassland);
        let (a, b) = (stand(&grass, 0.0, -50.0), stand(&grass, 0.0, 50.0));
        assert_eq!(seen(a + Vec3::Y * EYE_SHARE * tall, b, tall, 2.0, &grass), 4, "a man on open grass is seen whole");
    }

    /// Whether the town's models have stone at the height `y` over the
    /// point `p`, by rays cast there exactly (town_fill.rs `spans_at`).
    fn model_stone(terrain: &crate::terrain::Terrain, pieces: &[crate::town_layout::Piece], p: Vec2, y: f32) -> bool {
        let ms = crate::town_fill::models();
        let over = y - terrain.ground_at(p.x, p.y);
        pieces.iter().any(|q| ms.of(q.kind).spans_at(q.local_point(p)).iter().any(|s| s[0] <= over && over <= s[1]))
    }

    /// Short level arrow steps round the gatehouse and a tower, at the
    /// heights of the doors, the loops, the vaults, the roof and the
    /// merlons: a step through stone the models have all round it strikes,
    /// and a step with no stone near it passes. The models' own rays are
    /// the judge, a sixteenth of a metre and a slice either way left to the
    /// cells.
    #[test]
    fn an_arrow_meets_the_models_stone_where_they_have_it() {
        let terrain = build_terrain(MapKind::WallDebug);
        let pieces = crate::town_layout::pieces(MapKind::WallDebug);
        let (mut struck, mut passed) = (0, 0);
        for (cx, half) in [(0.0f32, 17.0f32), (80.0, 9.0)] {
            let mut k = 0u32;
            while k < 6000 {
                k += 1;
                let r = |salt: u32| crate::units::hash01(k.wrapping_mul(0x9E37_79B1) ^ salt);
                let at = Vec2::new(cx + (2.0 * r(1) - 1.0) * half, WALL_Z + (2.0 * r(2) - 1.0) * 9.0);
                let y = terrain.ground_at(at.x, at.y) + 0.5 + 13.5 * r(3);
                let dir = Vec2::from_angle(r(4) * std::f32::consts::TAU);
                let (a, b) = (at - dir * 0.2, at + dir * 0.2);
                // Stone, or none, all round the step: a band of a sixteenth
                // of a metre beside it and a slice over and under it.
                let all = |want: bool| {
                    (0..=8).all(|j| {
                        let q = a.lerp(b, j as f32 / 8.0);
                        [Vec2::ZERO, Vec2::X * 0.07, -Vec2::X * 0.07, Vec2::Y * 0.07, -Vec2::Y * 0.07]
                            .iter()
                            .all(|&o| [-0.26, 0.0, 0.26].iter().all(|&dy| model_stone(&terrain, &pieces, q + o, y + dy) == want))
                    })
                };
                let hit = flight_hit(&terrain, Vec3::new(a.x, y, a.y), Vec3::new(b.x, y, b.y)).is_some();
                if all(true) {
                    assert!(hit, "a step through stone at ({at}, {y}) passes");
                    struck += 1;
                } else if all(false) && terrain.ground_at(at.x, at.y) < y - 0.3 {
                    assert!(!hit, "a step through the air at ({at}, {y}) strikes");
                    passed += 1;
                }
            }
        }
        assert!(struck > 500 && passed > 500, "steps through stone {struck}, through the air {passed}");
    }

    /// The drum at x = 80 on Wall Debug and its tower as men climb it.
    fn tower_80(terrain: &crate::terrain::Terrain) -> crate::town_layout::DrumTower {
        let fine = terrain.fine().expect("the wall's fine ground");
        fine.towers().iter().find(|t| (t.centre.x - 80.0).abs() < 0.5).expect("the tower at 80").clone()
    }

    /// A level shaft from each arrow loop's place out along its slit,
    /// between its sill and its head, passes the slit; the same shaft 0.3 m
    /// beside it meets the stone at the slit's throat.
    #[test]
    fn a_shaft_through_a_slit_passes_and_one_beside_it_stops() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = tower_80(&terrain);
        assert_eq!(t.loops.len(), 6);
        for (at, face) in t.loops.iter().zip(&t.loop_face) {
            let y = terrain.ground_at(at.x, at.z) + 9.5;
            let side = Vec2::new(-face.y, face.x);
            let shaft = |off: f32| {
                let a = at.xz() + side * off;
                let b = a + *face * 4.0;
                flight_hit(&terrain, Vec3::new(a.x, y, a.y), Vec3::new(b.x, y, b.y))
            };
            assert!(shaft(0.0).is_none(), "the shaft out of the loop at {at} meets stone");
            assert!(shaft(0.3).is_some() && shaft(-0.3).is_some(), "a shaft 0.3 m beside the loop at {at} passes");
        }
    }

    /// From each loop's slit (`Slit`), at chest height inside its sill and
    /// head, an arc reaches a man on the ground 60 m out straight along
    /// the loop's axis and 30 degrees off it, and none 75 degrees off it:
    /// the slit's throat, 0.3 m wide, decides.
    #[test]
    fn a_shot_from_a_slit_reaches_its_field_and_no_farther() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = tower_80(&terrain);
        let tallest = crate::unit_types::tallest();
        for (k, sl) in t.loop_slit.iter().enumerate() {
            let face = t.loop_face[k];
            let from = Vec3::new(sl.pivot.x, 0.5 * (sl.sill + sl.head), sl.pivot.y);
            let shot = |deg: f32| {
                let dir = Vec2::from_angle(deg.to_radians()).rotate(face);
                let q = sl.pivot + dir * 60.0;
                let floor = terrain.height_at(q.x, q.y);
                let to = Vec3::new(q.x, floor + AIM_HEIGHT * tallest, q.y);
                solve_launch(from, t.walk, to, floor, 0.0, 0, &[], &terrain).is_some()
            };
            for deg in [0.0, 30.0, -30.0] {
                assert!(shot(deg), "loop {k}: no arc {deg} degrees off its axis");
            }
            for deg in [75.0, -75.0] {
                assert!(!shot(deg), "loop {k}: an arc {deg} degrees off its axis");
            }
        }
    }

    /// From the hall of the tower at x = 80, under its vault, no arc
    /// reaches a man on the ground 60 m out whose line from the hall leaves
    /// the drum between a door and a loop: a lob meets the vault, a flat
    /// shot the drum's wall.
    #[test]
    fn a_lob_from_the_hall_meets_its_vault() {
        let terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the wall's fine ground");
        let way = fine.ways().iter().find(|w| (w.centre.x - 80.0).abs() < 0.5).expect("the way through the tower at 80");
        let tallest = crate::unit_types::tallest();
        for p in &way.points[1..way.points.len() - 1] {
            let from = Vec3::new(p.x, p.y + tallest + LAUNCH_OVER_HEAD, p.z);
            for deg in [37.0f32, 143.0, -37.0, -143.0] {
                let a = deg.to_radians();
                let rim = way.centre + Vec2::new(a.cos(), a.sin()) * way.radius;
                let q = p.xz() + (rim - p.xz()).normalize() * 60.0;
                let floor = terrain.height_at(q.x, q.y);
                let to = Vec3::new(q.x, floor + AIM_HEIGHT * tallest, q.y);
                assert!(solve_launch(from, p.y, to, floor, FINE, 0, &[], &terrain).is_none(), "a shot from the hall at {p} reaches {q}");
            }
        }
    }

    /// A level shaft through a door of the tower at x = 80 passes under
    /// its lintel and meets the stone over it.
    #[test]
    fn a_shaft_through_a_door_passes_under_its_lintel_and_stops_over_it() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = tower_80(&terrain);
        for door in t.doors {
            let inward = (t.centre - door.xz()).normalize();
            let (a, b) = (door.xz() - inward * 2.0, door.xz() + inward * 2.0);
            let shaft = |over: f32| {
                let y = door.y + over;
                flight_hit(&terrain, Vec3::new(a.x, y, a.y), Vec3::new(b.x, y, b.y))
            };
            assert!(shaft(1.5).is_none(), "a shaft through the door at {door} under the lintel meets stone");
            assert!(shaft(3.5).is_some(), "a shaft over the door at {door} passes");
        }
    }

    /// From the plain 30 m out from the tower at x = 80, an archer sees
    /// nothing of a man on its roof behind a merlon, and of a man behind a
    /// gap between two his head over the parapet.
    #[test]
    fn a_merlon_hides_a_man_on_a_drums_roof_and_a_gap_shows_him() {
        let terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the wall's fine ground");
        let t = tower_80(&terrain);
        let tall = crate::unit_types::half_height(crate::unit_types::KIND_ARCHER as usize) * 2.0;
        let rim = |a: f32, r: f32| t.centre + Vec2::new(a.cos(), a.sin()) * r;
        let top = |p: Vec2| crate::town_fill::col_top(fine.column(p.x, p.y)) + terrain.ground_at(p.x, p.y);
        // Bearings on the outer half, a merlon's middle and a gap's: stone
        // over the parapet across 0.3 m of the rim, or none.
        let roof = t.roof;
        let tangent = |a: f32| Vec2::new(-a.sin(), a.cos());
        let (mut merlon, mut gap) = (None, None);
        for j in 0..720 {
            let a = 0.2 + j as f32 / 720.0 * (std::f32::consts::PI - 0.4);
            let c = rim(a, t.radius - 0.5);
            let tops: Vec<f32> = [-0.15f32, 0.0, 0.15].iter().map(|&o| top(c + tangent(a) * o)).collect();
            if merlon.is_none() && tops.iter().all(|&h| h > roof + 1.2) {
                merlon = Some(a);
            }
            if gap.is_none() && tops.iter().all(|&h| h < roof + 0.8) {
                gap = Some(a);
            }
        }
        let see = |a: f32| {
            let man = rim(a, t.radius - 1.3);
            let feet = Vec3::new(man.x, terrain.floor_at(man.x, man.y, roof), man.y);
            assert!((feet.y - roof).abs() < 0.1, "the man at {man} stands on the roof: {}", feet.y);
            let out = rim(a, t.radius + 30.0);
            let eye = Vec3::new(out.x, terrain.height_at(out.x, out.y) + EYE_SHARE * tall, out.y);
            seen(eye, feet, tall, 2.0, &terrain)
        };
        let (merlon, gap) = (merlon.expect("a merlon"), gap.expect("a gap"));
        assert_eq!(see(merlon), 0, "a man behind the merlon at {merlon} rad is seen");
        assert!(see(gap) > 0, "a man behind the gap at {gap} rad is hidden");
    }

    /// The gap of the walk's battlement nearest a point on the walk, while
    /// the point lies nearer it than halfway to the next gap: a front
    /// rank's place half a file from a gap has it; a point halfway between
    /// two gaps, a hair to one side, has the nearer; on the walk's floor
    /// only.
    #[test]
    fn a_place_on_the_walk_has_the_gap_nearest_it() {
        let terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the wall's stone");
        let walk = *fine.walk_gaps().iter().find(|g| (g.at.x - 30.0).abs() < 1.1).expect("a gap at x 30");
        let feet = walk.at.y;
        let side = Vec2::new(-walk.face.y, walk.face.x);
        let near = |q: Vec2| fine.gap_near(q, feet).map(|g| g.at.x);
        assert_eq!(near(walk.at.xz() + side * 0.55), Some(walk.at.x));
        let next = fine.walk_gaps().iter().map(|g| g.at.x).filter(|&x| x > walk.at.x).fold(f32::INFINITY, f32::min);
        let mid = 0.5 * (walk.at.x + next);
        assert_eq!(near(Vec2::new(mid - 0.01, walk.at.z)), Some(walk.at.x));
        assert_eq!(near(Vec2::new(mid + 0.01, walk.at.z)), Some(next));
        assert!(fine.gap_near(walk.at.xz(), feet + 2.0).is_none(), "another floor");
    }

    /// A man at a battlement's gap's place looks out over its sill and
    /// sees the whole of a man standing on the ground 40 m out beyond it,
    /// from the drum's roof and from the walk; from where he stood behind
    /// the merlon beside the gap he saw less of him.
    #[test]
    fn a_man_at_a_gap_sees_a_man_40_m_out_whole() {
        let terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the wall's stone");
        let tallest = crate::unit_types::tallest();
        let t = tower_80(&terrain);
        let roof = t.gaps.iter().copied().max_by(|a, b| a.face.y.total_cmp(&b.face.y)).expect("a gap");
        let walk = *fine.walk_gaps().iter().find(|g| (g.at.x - 30.0).abs() < 1.1).expect("a gap at x 30");
        for (name, g) in [("roof", roof), ("walk", walk)] {
            let man = g.mouth + g.face * 40.0;
            let feet = Vec3::new(man.x, terrain.height_at(man.x, man.y), man.y);
            let eye = Vec3::new(g.mouth.x, g.at.y + EYE_SHARE * tallest, g.mouth.y);
            assert_eq!(seen(eye, feet, tallest, 0.0, &terrain), 4, "{name}: from the gap");
            // A metre to the side, behind the merlon, from his own eye.
            let side = Vec2::new(-g.face.y, g.face.x);
            let behind = g.at.xz() + side * 1.0;
            let eye = Vec3::new(behind.x, g.at.y + EYE_SHARE * tallest, behind.y);
            assert!(seen(eye, feet, tallest, body_start(&terrain), &terrain) < 4, "{name}: from behind the merlon");
        }
    }

    /// A man at a battlement's gap leans out over its sill to its outer
    /// edge (town_layout.rs `Gap::outer`), on the walk and on the drums'
    /// roofs: the stone grid holds the sill's stone up to there and nothing
    /// past it from the sill's top to over his bow. From over the outer edge
    /// he sees the whole of a man on the ground 10 m out from the wall's face
    /// and 10 m along it, past the merlon beside him, and has an arc to him;
    /// from over the inner edge he sees none of him.
    #[test]
    fn a_man_leaning_out_at_a_gap_sees_along_the_wall_past_the_merlons() {
        use crate::town_fill::SLICE;
        let terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the wall's stone");
        let tallest = crate::unit_types::tallest();
        let t = tower_80(&terrain);
        let roof = t.gaps.iter().copied().max_by(|a, b| a.face.y.total_cmp(&b.face.y)).expect("a gap");
        let walk = *fine.walk_gaps().iter().find(|g| (g.at.x - 30.0).abs() < 1.1).expect("a gap at x 30");
        let stone = |q: Vec2, lo: f32, hi: f32| stone_in(terrain.ground_at(q.x, q.y), fine.column_at(q.x, q.y), lo, hi, f32::NEG_INFINITY);
        for g in fine.walk_gaps().iter().chain(fine.towers().iter().flat_map(|t| t.gaps.iter())) {
            let depth = (g.outer - g.mouth).dot(g.face);
            assert!(depth > 0.5 && depth < 1.5, "the sill at {:?} is {depth} m deep", g.at);
            let top = g.sill - 0.5 * SLICE;
            assert!(stone(g.outer - g.face / 64.0, top, top), "no sill just inside its outer edge at {:?}", g.outer);
            assert!(!stone(g.outer, top, g.at.y + tallest + LAUNCH_OVER_HEAD), "stone over the sill's outer edge at {:?}", g.outer);
        }
        for (name, g) in [("roof", roof), ("walk", walk)] {
            let side = Vec2::new(-g.face.y, g.face.x);
            let lean = |lip: Vec2, over: f32| Vec3::new(lip.x, (g.at.y + over).max(g.sill + SLICE), lip.y);
            for along in [10.0f32, -10.0] {
                let man = g.outer + g.face * 10.0 + side * along;
                let feet = Vec3::new(man.x, terrain.height_at(man.x, man.y), man.y);
                let to = Vec3::new(man.x, feet.y + AIM_HEIGHT * tallest, man.y);
                assert_eq!(seen(lean(g.outer, EYE_SHARE * tallest), feet, tallest, 0.0, &terrain), 4, "{name}, {along} m along: from the outer edge");
                assert!(solve_launch(lean(g.outer, tallest + LAUNCH_OVER_HEAD), g.at.y, to, feet.y, 0.0, 0, &[], &terrain).is_some(), "{name}, {along} m along: no arc from the outer edge");
                assert_eq!(seen(lean(g.mouth, EYE_SHARE * tallest), feet, tallest, 0.0, &terrain), 0, "{name}, {along} m along: from the inner edge");
            }
        }
    }

    /// The heights over a drum's roof `lines_meet_stone` aims at: from over
    /// the gaps' sills (half a metre) to under the merlons' top (1.15 m at
    /// its lowest, at the drum's face).
    const COVER_AIM: [f32; 5] = [0.6, 0.75, 0.9, 1.0, 1.1];

    /// Whether every straight line from a bow on the ground `dist` m out
    /// from the drum `t` straight out from the point `at` on its roof, to
    /// the points across the front of a man's body standing at `at` at
    /// the heights `COVER_AIM` over the roof, meets stone on the drum's disc
    /// before it reaches him.
    fn lines_meet_stone(terrain: &crate::terrain::Terrain, t: &crate::town_layout::DrumTower, at: Vec2, dist: f32) -> bool {
        let r = 0.5 * crate::sim::soldier::ready_body();
        let out = (at - t.centre).normalize();
        let side = Vec2::new(-out.y, out.x);
        let bow = at + out * dist;
        let bow = Vec3::new(bow.x, terrain.height_at(bow.x, bow.y) + 1.5, bow.y);
        [-1.0f32, -0.5, 0.0, 0.5, 1.0].iter().all(|&u| {
            let q = at + side * (u * r) + out * (r * (1.0 - u * u).sqrt());
            COVER_AIM.iter().all(|&h| {
                let to = Vec3::new(q.x, t.roof + h, q.y);
                let flat = to.xz() - bow.xz();
                let d = flat.length();
                let mut met = false;
                along_line(bow.xz(), flat / d, d, 0.0, terrain, |_, _| f32::NEG_INFINITY, |s0, s1, c, g, col| {
                    let y = |s: f32| bow.y + (to.y - bow.y) * s / d;
                    if c.distance(t.centre) < t.radius + FINE && stone_in(g, col, y(s0).min(y(s1)), y(s0).max(y(s1)), f32::NEG_INFINITY) {
                        met = true;
                    }
                    !met
                });
                met
            })
        })
    }

    /// A straight arrow from the ground at 40, 80 and 120 m straight out
    /// toward a man in cover behind a merlon of a drum's roof
    /// (town_layout.rs `Gap::cover`) meets the merlon's stone before his
    /// body below the merlon's top; toward a man standing at the gap it
    /// does not.
    #[test]
    fn a_straight_arrow_toward_a_man_in_cover_meets_stone() {
        let terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the wall's stone");
        let mut n = 0;
        for t in fine.towers() {
            for g in t.gaps.iter().filter(|g| g.cover.x.is_finite()) {
                for dist in [40.0, 80.0, 120.0] {
                    assert!(lines_meet_stone(&terrain, t, g.cover.xz(), dist), "the man in cover at {:?} from {dist} m", g.cover);
                    assert!(!lines_meet_stone(&terrain, t, g.at.xz(), dist), "the man at the gap {:?} from {dist} m", g.at);
                }
                n += 1;
            }
        }
        assert!(n >= 100, "{n} cover spots");
    }

    /// Whenever a chunk of eight is passed over whole (`none_to_keep`), the
    /// per-man test of sim/soldier/fight.rs `men_out` turns every one of the
    /// eight away: out of the archer's reach, or no nearer the way he faces
    /// than the third man kept. Men out to half again his reach on every
    /// side, a third of them just past the edge of the reach and a third
    /// just past the third man's bearing.
    #[test]
    fn a_chunk_passed_over_has_no_man_to_keep() {
        let reach = 60.0f32;
        let chunk: Vec<u32> = (0..OUT_CHUNK as u32).collect();
        let (mut passed, mut read) = (0, 0);
        for case in 0..5000u32 {
            let r = |k: u32| crate::units::hash01(case.wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B));
            let p = Vec2::new(r(0) * 40.0 - 20.0, r(1) * 40.0 - 20.0);
            let out = Vec2::from_angle(r(2) * std::f32::consts::TAU);
            let last = if r(3) < 0.2 { f32::NEG_INFINITY } else { r(4) * 2.0 - 1.0 };
            let pos: Vec<Vec3> = chunk
                .iter()
                .map(|&m| {
                    let (a, d) = (r(10 + 2 * m), r(11 + 2 * m));
                    let to = match m % 3 {
                        0 => Vec2::from_angle(a * std::f32::consts::TAU) * reach * (1.0 + 0.005 * d),
                        1 if last.is_finite() => {
                            let side = if a < 0.5 { 1.0 } else { -1.0 };
                            out.rotate(Vec2::from_angle(side * (last.acos() + d * 0.004))) * reach * a
                        }
                        _ => Vec2::from_angle(a * std::f32::consts::TAU) * d * 1.5 * reach,
                    };
                    Vec3::new(p.x + to.x, 0.0, p.y + to.y)
                })
                .collect();
            let keeps = |m: &u32| {
                let to = pos[*m as usize].xz() - p;
                to.normalize_or_zero().dot(out) > last && to.length_squared() <= reach * reach
            };
            if none_to_keep(&pos, p, out, reach * reach, last, &chunk) {
                assert!(!chunk.iter().any(keeps), "case {case}: a man of the chunk passed over is kept");
                passed += 1;
            } else {
                read += 1;
            }
        }
        assert!(passed > 200 && read > 200, "{passed} chunks passed over, {read} read");
    }

    /// What one level shaft strikes, by the struck man's team and kind: the
    /// shaft of regiment `by` flies at the height of the men's middles
    /// along a line through an archer of regiment 0 (team 0) 2 m ahead of
    /// it and a man of regiment 1 (team `team`) 2 m behind him.
    fn strikes(team: u8, by: u32) -> [[u32; crate::unit_types::NUM_KINDS]; 2] {
        let world = fly(team, &[(by, false)]);
        assert_eq!(world.resource::<Arrows>().len(), 0, "the shaft ended within 10 m");
        world.resource::<ArrowStats>().struck
    }

    /// Ten ticks of the arrows' step, or until no shaft flies, over the
    /// scene of `strikes`: one level shaft for each of `shafts`, of
    /// regiment `by` and loosed unseen or not.
    fn fly(team: u8, shafts: &[(u32, bool)]) -> World {
        use crate::unit_types::{KIND_ARCHER, KIND_LIGHT};
        use bevy::ecs::system::RunSystemOnce;
        bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let terrain = build_terrain(MapKind::Grassland);
        let mut units = crate::units::Units::default();
        crate::units::push_unit(&mut units, &terrain, 0, 0, KIND_ARCHER, 0, 0.0, 10.0, Vec2::ZERO);
        crate::units::push_unit(&mut units, &terrain, 1, team, KIND_LIGHT, 1, 0.0, 12.0, Vec2::ZERO);
        assert_eq!((units.pos[0].xz(), units.pos[1].xz()), (Vec2::new(0.0, 10.0), Vec2::new(0.0, 12.0)), "both men on the shaft's line");
        let list = vec![
            crate::orders::GroupData::new(0, KIND_ARCHER, Vec2::new(0.0, 10.0), 1),
            crate::orders::GroupData::new(team, KIND_LIGHT, Vec2::new(0.0, 12.0), 1),
        ];
        let mut grid = crate::spatial::SpatialGrid::default();
        grid.rebuild(&units.pos_prev, &units.vel, &units.team, &units.kind, &units.group, &units.death_t, &units.pose, &units.stood, &[false; 2]);
        let y = 0.5 * (units.pos[0].y + units.pos[1].y);
        let spawns = shafts
            .iter()
            .map(|&(by, unseen)| ArrowSpawn { pos: Vec3::new(0.0, y, 8.0), vel: Vec3::Z * 30.0, team: list[by as usize].team, group: by, shooter: 0, lob: false, unseen })
            .collect();
        let mut time = Time::<()>::default();
        time.advance_by(std::time::Duration::from_secs_f64(1.0 / 30.0));
        let mut world = World::new();
        world.insert_resource(Arrows::default());
        world.insert_resource(ArrowSpawns(vec![spawns]));
        world.insert_resource(units);
        world.insert_resource(crate::orders::Groups { list });
        world.insert_resource(grid);
        world.insert_resource(terrain);
        world.insert_resource(crate::sim::CombatScale::default());
        world.insert_resource(crate::combat::CombatStats::default());
        world.insert_resource(ArrowStats::default());
        world.insert_resource(StuckArrows::default());
        world.insert_resource(RegTracks::default());
        world.insert_resource(ArrowMarks::default());
        world.insert_resource(time);
        for _ in 0..10 {
            world.run_system_once(update_arrows).expect("the arrows' step runs");
            if world.resource::<Arrows>().len() == 0 {
                break;
            }
        }
        world
    }

    /// The tally counts a shaft loosed at a man the shooter does not see
    /// among the unseen ones, and one at a man he sees only among those
    /// loosed.
    #[test]
    fn the_tally_counts_a_shaft_loosed_unseen() {
        let world = fly(1, &[(0, true), (0, false)]);
        let stats = world.resource::<ArrowStats>();
        assert_eq!((stats.loosed_total, stats.unseen_total), (2, 1));
    }

    /// A shaft flies through a man of its own regiment standing in its path
    /// and strikes the man behind him, of a friendly regiment or the
    /// enemy's. A shaft of the man's regiment behind strikes the man ahead.
    #[test]
    fn a_shaft_passes_through_its_own_regiment_and_strikes_the_next_man() {
        use crate::unit_types::{KIND_ARCHER, KIND_LIGHT};
        let (archer, behind) = (KIND_ARCHER as usize, KIND_LIGHT as usize);
        for team in [0u8, 1] {
            let s = strikes(team, 0);
            assert_eq!((s[0][archer], s[team as usize][behind]), (0, 1), "the man behind of team {team}");
            let s = strikes(team, 1);
            assert_eq!((s[0][archer], s[team as usize][behind]), (1, 0), "the shaft of the man behind, team {team}");
        }
    }
}
