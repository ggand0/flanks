//! One kinematic tick's job: the shared columns it reads, the
//! per-regiment snapshot, and the buffers it fills. `prepare_tick`
//! builds it on the main thread; the kernel runs it on the worker.

use bevy::prelude::*;
use std::sync::Arc;

use crate::orders::{GroupData, Groups};
use crate::sim::damage::DamageEvent;
use crate::spatial::SpatialGrid;
use crate::terrain::Terrain;
use crate::units::Units;

/// Soldiers per parallel kernel task. Every man's tick is his own and
/// the chunks' lists (landed swings, arrows, the sweep's candidates) are
/// read back in chunk order, which is index order whatever the size, so
/// the size changes only the share of the work: chunks this small leave
/// the threads little to wait for at the kernel's end, when the last
/// chunks of a crush are still running.
pub(crate) const CHUNK: usize = 512;

/// What an archer regiment's bows shoot at this tick (regiment-level
/// fire solution, resolved in `prepare_tick`).
pub(crate) struct ShootAt {
    pub(crate) c: Vec2,
    pub(crate) vel: Vec2,
    pub(crate) r: f32,
    /// Target regiment (index into `Groups::list`): the per-shot
    /// aim picks one of its living soldiers.
    pub(crate) t: usize,
    /// The men shoot the clear men of the regiment's `search_blocks`
    /// (sim/mod.rs `clear_members`, sim/soldier/fight.rs `pick_quarry`): the
    /// target is in melee, or coming for the regiment. A man who looks for
    /// one picks none he does not see; with blind fire on
    /// (sim/soldier/mod.rs `Field::blind_fire`) and none he sees, he lobs
    /// blind at a point of a searched block clear of his friends.
    pub(crate) search: bool,
}

/// Ticks between two looks of an archer regiment at the blocks about
/// it: the skirmish triggers, the fire solutions' scan and the sidearm
/// reasons, each a pass over every block on the field, staggered by
/// regiment so a quarter of the archer regiments look each tick. Seven
/// and a half looks a second; a block moves at most a metre between
/// two. What a look found is kept until the next.
pub(crate) const ARCHER_LOOK: u32 = 8;

/// What an archer regiment's scan of the field found, kept between
/// looks (`archer_fire_solutions`): the block coming for it, the
/// nearest block in range that is not in melee, and the blocks in melee
/// in range, each with its edge gap. `tick` is the look's; u32::MAX
/// marks a regiment that has not looked.
#[derive(Clone)]
pub(crate) struct ArcherScan {
    pub(crate) tick: u32,
    pub(crate) danger: Option<(f32, usize)>,
    pub(crate) best_free: Option<(f32, usize)>,
    /// Every block in range not in melee, nearest first.
    pub(crate) free: Vec<(f32, usize)>,
    pub(crate) busy: Vec<(f32, usize)>,
    /// The search among the blocks in melee: how many of the nearest it
    /// passes over, and the blocks it searched last (`bows_target`).
    pub(crate) skip: usize,
    pub(crate) window: Vec<u32>,
}

impl Default for ArcherScan {
    fn default() -> Self {
        Self { tick: u32::MAX, danger: None, best_free: None, free: Vec::new(), busy: Vec::new(), skip: 0, window: Vec::new() }
    }
}

/// A block of the shooters' side near a block under search
/// (`clear_blocks_near`): its rectangle, a tower's garrison its drum's disc
/// (`garrison_drum`), and on a map with blocked ground its level, its floor
/// (`block_floor`, a garrison's the roof's) and its kind's half height. A
/// man of the searched block is clear of it when he stands
/// farther than a shaft's reach from the rectangle, or on another level
/// (`soldier::levels_apart`): a shaft that comes down on a man at the
/// foot of the wall comes down there, not on the walk above him.
#[derive(Clone, Copy)]
pub(crate) struct ClearBlock {
    pub(crate) rect: crate::formation::BlockRect,
    pub(crate) level: Option<(f32, f32)>,
}

impl ClearBlock {
    /// A man standing at `p` on ground `ground`, `half` his half height,
    /// is clear of this block.
    #[inline]
    pub(crate) fn clears(&self, p: Vec2, ground: f32, half: f32, reach: f32) -> bool {
        self.rect.distance(p) > reach
            || self.level.is_some_and(|(g, h)| crate::sim::soldier::levels_apart(ground - g, half, h))
    }
}

/// Why an archer regiment's men take their knives out this tick
/// (sim/soldier/mod.rs SIGHT_KNIFE). Empty for every other regiment.
#[derive(Clone, Default)]
pub(crate) struct Sidearm {
    /// Its swords-out order: every man's knife is out.
    pub(crate) swords: bool,
    /// An enemy block is within its bow range: a man with an empty
    /// quiver takes his knife out.
    pub(crate) foe_in_range: bool,
    /// The enemy blocks whose edges may come within a man's knife
    /// distance of him (soldier/contact.rs KNIFE_EDGE): each man measures his
    /// own distance to them.
    pub(crate) blocks: Vec<crate::formation::BlockRect>,
}

/// Everything one kinematic tick owns: the shared columns it reads, the
/// per-regiment command snapshot, and the buffers it fills. Fully
/// self-contained, so the tick can run on a worker thread while the main
/// world keeps rendering the last completed tick.
///
/// The soldier columns are not copied. The job holds `Arc` clones of
/// the live columns (`Units::Column`), taken at the kick. The main world
/// writes its columns only between the install and the kick, when the
/// job holds nothing, so the clones are never stale and the writes never
/// copy. The read-modify-write columns are read from the clones and
/// written to the job's own output buffers, which the install swaps in;
/// the buffers the install releases become the next tick's outputs.
#[derive(Default)]
pub struct TickJob {
    // Shared inputs: the live columns at the kick. `pos_in` is the
    // kernel's `pos_prev`.
    pub(crate) pos_in: Arc<Vec<Vec3>>,
    pub(crate) speed: Arc<Vec<f32>>,
    pub(crate) team: Arc<Vec<u8>>,
    pub(crate) kind: Arc<Vec<u8>>,
    pub(crate) group: Arc<Vec<u32>>,
    pub(crate) home: Arc<Vec<Vec2>>,
    pub(crate) place: Arc<Vec<Vec3>>,
    pub(crate) vel_in: Arc<Vec<Vec3>>,
    pub(crate) yaw_in: Arc<Vec<f32>>,
    pub(crate) yaw_prev_in: Arc<Vec<f32>>,
    pub(crate) target_in: Arc<Vec<u32>>,
    pub(crate) swing_in: Arc<Vec<u8>>,
    pub(crate) swing_t_in: Arc<Vec<u8>>,
    pub(crate) flash_in: Arc<Vec<u8>>,
    pub(crate) death_t_in: Arc<Vec<u8>>,
    pub(crate) ammo_in: Arc<Vec<u8>>,
    pub(crate) out_form_in: Arc<Vec<bool>>,
    pub(crate) sight_in: Arc<Vec<u16>>,
    pub(crate) chain_in: Arc<Vec<u8>>,
    pub(crate) way_in: Arc<Vec<Vec2>>,
    pub(crate) pose_in: Arc<Vec<u8>>,
    pub(crate) stuck_in: Arc<Vec<u16>>,
    pub(crate) aim_in: Arc<Vec<Vec2>>,
    pub(crate) imposed_in: Arc<Vec<Vec2>>,
    pub(crate) stood_in: Arc<Vec<bool>>,
    pub(crate) bay_in: Arc<Vec<Vec2>>,
    pub(crate) run_in_in: Arc<Vec<bool>>,
    pub(crate) quarry_in: Arc<Vec<u32>>,
    // Read only to pack the render snapshot.
    pub(crate) pos_prev_in: Arc<Vec<Vec3>>,
    pub(crate) color_in: Arc<Vec<[f32; 4]>>,
    /// Where the job packs the render snapshot of the columns it was
    /// kicked with, first thing (render_units_gpu.rs `SnapshotSlot`). None
    /// on the CPU render path and for an inline tick.
    pub(crate) pack: Option<Arc<crate::render_units_gpu::SnapshotSlot>>,
    /// The Hit flash setting the snapshot packs with.
    pub(crate) hit_flash: bool,
    // Outputs: the columns after the tick. Each kernel task copies its
    // chunk in from the shared column, then runs the stages on it.
    pub(crate) pos_out: Vec<Vec3>,
    pub(crate) vel: Vec<Vec3>,
    pub(crate) yaw: Vec<f32>,
    pub(crate) yaw_prev: Vec<f32>,
    pub(crate) target: Vec<u32>,
    pub(crate) swing: Vec<u8>,
    pub(crate) swing_t: Vec<u8>,
    pub(crate) flash: Vec<u8>,
    pub(crate) death_t: Vec<u8>,
    pub(crate) ammo: Vec<u8>,
    pub(crate) out_form: Vec<bool>,
    pub(crate) sight: Vec<u16>,
    pub(crate) chain: Vec<u8>,
    pub(crate) way: Vec<Vec2>,
    pub(crate) pose: Vec<u8>,
    pub(crate) stuck: Vec<u16>,
    pub(crate) aim: Vec<Vec2>,
    pub(crate) imposed: Vec<Vec2>,
    pub(crate) stood: Vec<bool>,
    pub(crate) bay: Vec<Vec2>,
    pub(crate) run_in: Vec<bool>,
    pub(crate) quarry: Vec<u32>,
    // Per-regiment command snapshot, taken at prep.
    pub(crate) orders: Vec<Option<Vec2>>,
    /// Per regiment: where its charge and its crash take it (`run_goals`),
    /// for its soldiers still running in after the crash has ended.
    pub(crate) run_goal: Vec<Option<Vec2>>,
    /// Per-regiment bounding block of the targeted enemy regiment where
    /// `run_goal` is `Some` (`run_blocks`).
    pub(crate) run_block: Vec<Option<crate::sim::soldier::RunBlock>>,
    pub(crate) anchors: Vec<Vec2>,
    pub(crate) reg_broken: Vec<bool>,
    pub(crate) press: Vec<bool>,
    pub(crate) moving: Vec<bool>,
    /// Per regiment: walking through a friend that opened for it
    /// (`GroupData::passing`), the choice of opening's reason to run.
    pub(crate) passing: Vec<bool>,
    /// Per regiment: the stance its men are drawn in, which sets their
    /// width (sim/soldier/body.rs STANCE_*).
    pub(crate) stance: Vec<u8>,
    pub(crate) focus: Vec<Option<u32>>,
    pub(crate) engaged: Vec<bool>,
    pub(crate) contact: Vec<bool>,
    pub(crate) fight_point: Vec<Option<Vec2>>,
    /// Per regiment, its fighting line along `form_face` (NaN none).
    pub(crate) fight_line: Vec<f32>,
    /// Per-regiment lateral span of the fighting line across `form_face`:
    /// `x` is the center offset and `y` is the half-width.
    pub(crate) fight_span: Vec<Vec2>,
    pub(crate) melee_ticks: Vec<u32>,
    pub(crate) hold: Vec<bool>,
    /// Per regiment: an archer regiment standing on the wall
    /// (`wall_archers`): its men with their bows keep their places.
    pub(crate) wall_archers: Vec<bool>,
    /// Per regiment: the drum the regiment it is ordered to attack holds
    /// (garrison.rs `Garrison`), `u16::MAX` for none: its men go in by
    /// the drum's door and up its stair to the men there.
    pub(crate) assault: Vec<u16>,
    pub(crate) threat: Vec<Vec2>,
    pub(crate) form_face: Vec<Vec2>,
    pub(crate) wall: Vec<u8>,
    /// Per regiment: in a wall stance (the grid's META_WALL bit).
    pub(crate) group_wall: Vec<bool>,
    pub(crate) charging: Vec<bool>,
    pub(crate) fat_speed: Vec<f32>,
    pub(crate) fat_nocharge: Vec<bool>,
    pub(crate) shoot_at: Vec<Option<ShootAt>>,
    /// Per regiment: under fire this tick (some regiment's bows aim at it).
    pub(crate) targeted: Vec<bool>,
    pub(crate) blocks: [Vec<crate::arrows::LoftBlock>; 2],
    pub(crate) faces_spearwall: [bool; 2],
    // Products of the run beyond the columns, all swapped into their
    // resources when the job is taken or installed.
    /// Each regiment's men as index ranges, in index order (see
    /// `regiment_runs`).
    pub(crate) reg_runs: Vec<Vec<(u32, u32)>>,
    /// Living members of every regiment under fire, per regiment, in
    /// index order.
    pub(crate) target_members: Vec<Vec<u32>>,
    /// Per regiment: some archer regiment's men search in it this tick
    /// (`ShootAt::search`), so the job lists its clear men.
    pub(crate) searched: Vec<bool>,
    /// Per regiment under search: the blocks of the shooters' side
    /// within a shaft's reach of it (`clear_reach`), as rectangles with
    /// their level; the clear men stand farther than that from every one
    /// of them on their own level.
    pub(crate) clear_blocks: Vec<Vec<ClearBlock>>,
    /// Per archer regiment: the enemy blocks its men search in, nearest
    /// first; empty when its bows have a plain target or none.
    pub(crate) search_blocks: Vec<Vec<u32>>,
    /// Per archer regiment with fire at will on, unless it shoots the block
    /// it is ordered to attack: the other enemy blocks in range not in
    /// melee, nearest first, each with its drift, which a man who finds no
    /// man of his regiment's target he can hit may shoot.
    pub(crate) other_blocks: Vec<Vec<(u32, Vec2)>>,
    /// Per regiment: why its men take their knives out (archers only).
    pub(crate) sidearm: Vec<Sidearm>,
    /// Per regiment: what its last look at the field found (archers
    /// only; prep's own, between looks).
    pub(crate) archer_scans: Vec<ArcherScan>,
    /// The clear men of every regiment under search, per regiment, in
    /// index order: no enemy in their reach (sim/soldier/mod.rs SIGHT_FOE,
    /// as of the last tick) and farther than a shaft's reach from every
    /// block in `clear_blocks`. Prep reads the last run's lists for the
    /// card.
    pub(crate) clear_members: Vec<Vec<u32>>,
    /// The density field of the tick's start positions (frontline.rs),
    /// built when a taker wants it (not on the inline path, where
    /// `update_field` already rebuilt the resource this tick).
    pub(crate) field: crate::frontline::InfluenceField,
    pub(crate) field_wanted: bool,
    /// Each regiment's sums for `update_groups` (frontline.rs), taken
    /// beside the grid rebuild from the inputs `kick_tick` stored in
    /// `sum_inputs`. `sums_wanted` is false on the inline path, where
    /// `update_groups` already summed.
    pub(crate) group_sums: Vec<crate::frontline::RegimentSums>,
    pub(crate) sum_inputs: crate::frontline::SumInputs,
    pub(crate) sums_wanted: bool,
    /// Men whose death countdown reached its last tick, ascending.
    pub(crate) dead: Vec<u32>,
    /// Living men standing near or beyond their own map edge, ascending:
    /// the sweep's candidates for a router who has left the field.
    pub(crate) at_edge: Vec<u32>,
    pub(crate) grid: SpatialGrid,
    pub(crate) events: Vec<Vec<DamageEvent>>,
    pub(crate) arrow_spawns: Vec<Vec<crate::arrows::ArrowSpawn>>,
    /// Per chunk, its cut-off men's asks for a way (sim/route.rs `WayAsk`),
    /// handed to the routes at the install.
    pub(crate) way_asks: Vec<Vec<crate::sim::route::WayAsk>>,
    pub(crate) terrain: Option<std::sync::Arc<Terrain>>,
    pub(crate) dt: f32,
    pub(crate) combat_scale: f32,
    /// The battle's set-up turns on "Auto-engage nearby units"
    /// (`BattleConfig::engage_near`): a soldier standing at his place goes
    /// for an enemy he sees, and his comrades follow him.
    pub(crate) engage_near: bool,
    /// The battle's set-up option "Blind fire" (`BattleConfig::blind_fire`):
    /// on, archers shoot at enemies they do not see, in a search at a point
    /// clear of the searched block's `clear_blocks`; off, at none
    /// (sim/soldier/mod.rs `Field::blind_fire`).
    pub(crate) blind_fire: bool,
    pub(crate) tick_seed: u32,
    pub(crate) tick: u32,
    pub(crate) bounds_min: Vec2,
    pub(crate) bounds_max: Vec2,
    /// `Units::generation` at prep: a job from a dead world is dropped.
    pub(crate) generation: u64,
    pub(crate) grid_ms: f32,
    pub(crate) step_ms: f32,
    pub(crate) field_ms: f32,
    /// The neighbour audit's sums (sim/diag.rs), on the ticks it runs;
    /// taken at the install.
    pub(crate) audit: Option<crate::sim::diag::NeighbourSums>,
    // Routes (sim/route.rs): the plans asked for at prep, planned after
    // the kernel, and each regiment's route with the grid its men read.
    pub(crate) plan_requests: Vec<crate::sim::route::PlanJob>,
    pub(crate) plans: Vec<crate::nav::Plan>,
    pub(crate) routes: Vec<Option<crate::sim::route::RouteView>>,
    pub(crate) nav: Option<Arc<crate::nav::NavGrid>>,
}

impl TickJob {
    /// Every column the regiment sums read is still the buffer this job
    /// was kicked with: no write copied it while the job held it. Called
    /// at the take, before the job lets go of them.
    pub(crate) fn shares_sum_columns(&self, units: &Units) -> bool {
        fn same<T>(a: &Arc<Vec<T>>, b: &Vec<T>) -> bool {
            std::ptr::eq(Arc::as_ptr(a), b)
        }
        same(&self.pos_in, &units.pos)
            && same(&self.home, &units.home)
            && same(&self.death_t_in, &units.death_t)
            && same(&self.vel_in, &units.vel)
            && same(&self.swing_in, &units.swing)
            && same(&self.target_in, &units.target)
            && same(&self.group, &units.group)
    }

    /// Release the job's handles on the shared columns. Called the moment
    /// a finished job is taken (and again, harmlessly, at the install):
    /// nothing reads them once the run is over, and a column nobody else
    /// holds is written in place by the main thread's fixed tick and
    /// recycled by the install without a copy.
    pub(crate) fn release_inputs(&mut self) {
        self.pos_in = Default::default();
        self.speed = Default::default();
        self.team = Default::default();
        self.kind = Default::default();
        self.group = Default::default();
        self.home = Default::default();
        self.place = Default::default();
        self.vel_in = Default::default();
        self.yaw_in = Default::default();
        self.yaw_prev_in = Default::default();
        self.target_in = Default::default();
        self.swing_in = Default::default();
        self.swing_t_in = Default::default();
        self.flash_in = Default::default();
        self.death_t_in = Default::default();
        self.ammo_in = Default::default();
        self.out_form_in = Default::default();
        self.sight_in = Default::default();
        self.chain_in = Default::default();
        self.way_in = Default::default();
        self.pose_in = Default::default();
        self.stuck_in = Default::default();
        self.aim_in = Default::default();
        self.imposed_in = Default::default();
        self.stood_in = Default::default();
        self.bay_in = Default::default();
        self.run_in_in = Default::default();
        self.quarry_in = Default::default();
        self.pos_prev_in = Default::default();
        self.color_in = Default::default();
    }
}

/// The index ranges of every regiment's men, in index order. Regiments
/// are contiguous at spawn; only the death sweep's swap-removes scatter
/// men, so a regiment is a few runs. Walking a regiment's runs visits
/// its men in ascending index, the order every serial loop over the
/// army used, so sums taken this way are the same bits.
pub(crate) fn regiment_runs(group: &[u32], n_groups: usize, out: &mut Vec<Vec<(u32, u32)>>) {
    out.resize_with(n_groups, Vec::new);
    for runs in out.iter_mut() {
        runs.clear();
    }
    let mut i = 0usize;
    let n = group.len();
    while i < n {
        let g = group[i];
        let start = i;
        i += 1;
        while i < n && group[i] == g {
            i += 1;
        }
        if (g as usize) < n_groups {
            out[g as usize].push((start as u32, i as u32));
        }
    }
}

/// The archers' fire solutions of a tick.
struct FireSolutions {
    shoot_at: Vec<Option<ShootAt>>,
    /// Per regiment: under fire this tick.
    targeted: Vec<bool>,
    /// Per regiment: under search this tick.
    searched: Vec<bool>,
    /// Per archer regiment: the blocks its men search in.
    search_blocks: Vec<Vec<u32>>,
    /// Per archer regiment: the other blocks its men may shoot at.
    other_blocks: Vec<Vec<(u32, Vec2)>>,
    /// Per regiment under search: the shooters' blocks near it.
    clear_blocks: Vec<Vec<ClearBlock>>,
    /// Friendly formed blocks per team with a clearance ceiling,
    /// for the loft-over-friendlies check.
    blocks: [Vec<crate::arrows::LoftBlock>; 2],
}

/// Fill `job` from the live world: the shared columns, the per-regiment
/// command snapshot, the archers' fire solutions and scalars. The
/// serial prep of a tick, on the main thread, per regiment only: nothing
/// here loops over the army. It also makes the regiment write prep
/// makes: the stand-off anchor snap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_tick(
    job: &mut TickJob,
    units: &Units,
    groups: &mut Groups,
    tracks: &crate::arrows::RegTracks,
    routes: &mut crate::sim::route::Routes,
    terrain_arc: &std::sync::Arc<Terrain>,
    dt: f32,
    combat_scale: f32,
    engage_near: bool,
    blind_fire: bool,
    tick: u32,
) {
    // A job kept from another battle remembers that battle's regiments:
    // what each archer regiment saw on its last look, the blocks searched
    // and found clear, and why its men had their knives out.
    if job.generation != units.generation {
        job.archer_scans.clear();
        job.searched.clear();
        job.clear_members.clear();
        job.clear_blocks.clear();
        job.sidearm.clear();
    }
    job.generation = units.generation;
    job.pack = None;
    job.dt = dt;
    job.combat_scale = combat_scale;
    job.engage_near = engage_near;
    job.blind_fire = blind_fire;
    job.terrain = Some(terrain_arc.clone());
    let terrain: &Terrain = terrain_arc;

    let t0 = std::time::Instant::now();
    share_columns(job, units);
    let t1 = std::time::Instant::now();
    let nav = routes.nav().cloned();
    let on_wall = wall_archers(groups, terrain);
    skirmish_reactions(groups, tracks, terrain, nav.as_deref(), &on_wall, tick);
    let t2 = std::time::Instant::now();
    open_for_passers(groups, terrain, tracks, tick);
    let t2b = std::time::Instant::now();
    let kept_clear_blocks = std::mem::take(&mut job.clear_blocks);
    let fire = archer_fire_solutions(
        groups,
        tracks,
        terrain,
        nav.as_deref(),
        &on_wall,
        &job.searched,
        &job.clear_members,
        &mut job.archer_scans,
        kept_clear_blocks,
        tick,
    );
    let t3 = std::time::Instant::now();
    job.orders = resolve_orders(groups, routes);
    job.run_goal = run_goals(groups, routes);
    job.run_block = run_blocks(groups, &job.run_goal);
    routes.fill_job(&mut job.plan_requests, &mut job.routes, &mut job.nav, groups.list.len());
    routes.fill_grounds(&mut job.routes, &job.orders, groups);
    snapshot_regiments(job, groups, terrain);
    let t4 = std::time::Instant::now();

    let n_chunks = units.pos.len().div_ceil(CHUNK);
    if job.events.len() < n_chunks {
        job.events.resize_with(n_chunks, Vec::new);
    }
    if job.arrow_spawns.len() < n_chunks {
        job.arrow_spawns.resize_with(n_chunks, Vec::new);
    }
    if job.way_asks.len() < n_chunks {
        job.way_asks.resize_with(n_chunks, Vec::new);
    }
    // Spawn buffers come back drained from arrows.rs. A job dropped as
    // stale never got that far.
    for buf in &mut job.arrow_spawns {
        buf.clear();
    }
    job.tick_seed = tick.wrapping_mul(0x9E37_79B1);
    job.tick = tick;
    job.shoot_at = fire.shoot_at;
    job.targeted = fire.targeted;
    job.searched = fire.searched;
    job.search_blocks = fire.search_blocks;
    job.other_blocks = fire.other_blocks;
    job.clear_blocks = fire.clear_blocks;
    job.blocks = fire.blocks;
    let last = std::mem::take(&mut job.sidearm);
    job.sidearm = sidearm_reasons(groups, tracks, terrain, &last, tick);
    job.wall_archers = on_wall;
    job.assault = groups
        .list
        .iter()
        .map(|gd| match gd.order {
            Some(crate::orders::Order::Attack(t)) => groups.list.get(t as usize).and_then(|td| td.garrison.as_ref()).map_or(u16::MAX, |h| h.drum),
            _ => u16::MAX,
        })
        .collect();
    job.field.size_to(terrain.min(), terrain.max());
    let t5 = std::time::Instant::now();
    log_prep([t1 - t0, t2 - t1, t2b - t2, t3 - t2b, t4 - t3, t5 - t4, t5 - t0]);
}

/// FL_LOG_STEP=1: the mean time of each part of the prep over 150 ticks
/// (5 s), beside the `[step]` line (sim/diag.rs): the column share, the
/// skirmish reactions, the opening for passers, the fire solutions, the
/// orders and the regiment snapshot, the sidearm reasons, and the whole
/// prep.
fn log_prep(parts: [std::time::Duration; 7]) {
    use std::sync::{Mutex, OnceLock};
    static ON: OnceLock<bool> = OnceLock::new();
    static ACC: Mutex<([f64; 7], u32)> = Mutex::new(([0.0; 7], 0));
    if !*ON.get_or_init(|| std::env::var("FL_LOG_STEP").is_ok()) {
        return;
    }
    let mut acc = ACC.lock().unwrap_or_else(|e| e.into_inner());
    for (a, p) in acc.0.iter_mut().zip(parts) {
        *a += p.as_secs_f64() * 1000.0;
    }
    acc.1 += 1;
    if acc.1 == 150 {
        let m = acc.0.map(|v| v / 150.0);
        info!(
            "[prep] share {:.3}, skirmish {:.3}, make space {:.4}, fire {:.3}, orders and snapshot {:.3}, \
             sidearm {:.3}, whole prep {:.3} ms",
            m[0], m[1], m[2], m[3], m[4], m[5], m[6]
        );
        *acc = ([0.0; 7], 0);
    }
}

/// The soldier columns, shared into the job: `Arc` clones of the live
/// columns, no copy. The output buffers are sized to the army; their
/// contents are overwritten by the kernel (each task copies its chunk in
/// from the shared column first, and the position output is written for
/// every man), so they are never cleared.
fn share_columns(job: &mut TickJob, units: &Units) {
    job.pos_in = units.pos.share();
    job.speed = units.speed.share();
    job.team = units.team.share();
    job.kind = units.kind.share();
    job.group = units.group.share();
    job.home = units.home.share();
    job.place = units.place.share();
    job.vel_in = units.vel.share();
    job.yaw_in = units.yaw.share();
    job.yaw_prev_in = units.yaw_prev.share();
    job.target_in = units.target.share();
    job.swing_in = units.swing.share();
    job.swing_t_in = units.swing_t.share();
    job.flash_in = units.flash.share();
    job.death_t_in = units.death_t.share();
    job.ammo_in = units.ammo.share();
    job.out_form_in = units.out_form.share();
    job.sight_in = units.sight.share();
    job.chain_in = units.chain.share();
    job.way_in = units.way.share();
    job.pose_in = units.pose.share();
    job.stuck_in = units.stuck.share();
    job.aim_in = units.aim.share();
    job.imposed_in = units.imposed.share();
    job.stood_in = units.stood.share();
    job.bay_in = units.bay.share();
    job.run_in_in = units.run_in.share();
    job.quarry_in = units.quarry.share();
    job.pos_prev_in = units.pos_prev.share();
    job.color_in = units.color.share();
    let n = units.pos.len();
    fn fit<T: Clone + Default>(v: &mut Vec<T>, n: usize) {
        if v.len() != n {
            v.resize(n, T::default());
        }
    }
    fit(&mut job.pos_out, n);
    fit(&mut job.vel, n);
    fit(&mut job.yaw, n);
    fit(&mut job.yaw_prev, n);
    fit(&mut job.target, n);
    fit(&mut job.swing, n);
    fit(&mut job.swing_t, n);
    fit(&mut job.flash, n);
    fit(&mut job.death_t, n);
    fit(&mut job.ammo, n);
    fit(&mut job.out_form, n);
    fit(&mut job.sight, n);
    fit(&mut job.chain, n);
    fit(&mut job.way, n);
    fit(&mut job.pose, n);
    fit(&mut job.stuck, n);
    fit(&mut job.aim, n);
    fit(&mut job.imposed, n);
    fit(&mut job.stood, n);
    fit(&mut job.bay, n);
    fit(&mut job.run_in, n);
    fit(&mut job.quarry, n);
}

/// How far an archer regiment marches at a target it cannot reach: its
/// front rank stops this share of its range short of the target's near
/// edge (`firing_place`), then it stands and shoots. It shoots on until
/// the gap passes the range; the band between is the hysteresis that
/// keeps a block from marching and halting by turns. The place and the
/// range are measured with one reach (`firing_place`), so the band is at
/// least the rest of it, a fifth, against a target at any speed.
const CLOSE_IN: f32 = 0.8;
/// The time an enemy block takes to reach a regiment that counts as
/// coming for it (seconds): the skirmish trigger and, with skirmish off,
/// the moment the men turn their bows on it.
pub(crate) const APPROACH_S: f32 = 8.0;
/// Enemy blocks a regiment's search lists at most, nearest first.
const SEARCH_BLOCKS: usize = 4;

/// The gap between two regiments' block edges along the line between
/// their centres (metres, negative when the blocks overlap). The edges
/// are the blocks' rectangles (formation.rs `block_reach_along`), so a
/// wide line is not credited with a reach it has only sideways.
pub(crate) fn edge_gap(a: &GroupData, b: &GroupData) -> f32 {
    rect_gap(&crate::formation::block_rect(a), &crate::formation::block_rect(b))
}

/// `edge_gap` when it can be within `limit`, else None without the
/// rectangles: the centres' distance less both blocks' bounding radii
/// (`formation::block_bound`) is never more than the gap, so a pair that
/// fails it is beyond `limit` for certain. The per-regiment loops over
/// every block pass most pairs through here.
fn gap_within(a: &GroupData, b: &GroupData, limit: f32) -> Option<f32> {
    let d = a.centroid.distance(b.centroid);
    if d - crate::formation::block_bound(a) - crate::formation::block_bound(b) > limit {
        return None;
    }
    Some(edge_gap(a, b))
}

/// Whether men of block `from` can walk straight to block `to`: the
/// planner's straight line between the two blocks' nearest points is
/// clear over its whole length, from `from`'s floor to `to`'s
/// (`NavGrid::walk_line_whole_floors`). Always where no ground blocks (no
/// grid). A block at the foot of a wall cannot walk to one on its walk,
/// though their edges may be a metre or two apart seen from above, and a
/// block with a wall between it and one 100 m off cannot, though the
/// first metres of the line are open.
fn walks_to(nav: Option<&crate::nav::NavGrid>, from: &GroupData, to: &GroupData) -> bool {
    let Some(nav) = nav else { return true };
    if (from.over - to.over).abs() >= 3.0 {
        return false;
    }
    let (a, b) = (crate::formation::block_rect(from), crate::formation::block_rect(to));
    let at = b.closest(a.centre);
    let start = a.closest(at);
    let floor_at = |p: Vec2, gd: &GroupData| nav.drawn_ground(p).map_or(gd.floor, |g| g + gd.over);
    nav.walk_line_whole_floors(start, floor_at(start, from), at, Some(floor_at(at, to)))
}

/// How far the men of block `from` walk to block `to` (m), within `max`
/// (`NavGrid::walk_gap` between points of the two blocks a cell apart),
/// None beyond it. Where no ground blocks
/// (no grid) the edge gap, when within `max`.
fn walk_gap(nav: Option<&crate::nav::NavGrid>, from: &GroupData, to: &GroupData, max: f32) -> Option<f32> {
    let Some(nav) = nav else { return Some(edge_gap(from, to)).filter(|&g| g <= max) };
    let points = |gd: &GroupData| {
        let r = crate::formation::block_rect(gd);
        let (fwd, half_d) = if r.fwd == Vec2::ZERO { (Vec2::Y, r.half_w) } else { (r.fwd, r.half_d) };
        let right = Vec2::new(fwd.y, -fwd.x);
        let (nw, nd) = ((r.half_w / crate::terrain::CELL).ceil() as i32, (half_d / crate::terrain::CELL).ceil() as i32);
        let mut out = Vec::with_capacity(((2 * nw + 1) * (2 * nd + 1)) as usize);
        for a in -nw..=nw {
            for b in -nd..=nd {
                let (u, v) = (a as f32 / nw.max(1) as f32, b as f32 / nd.max(1) as f32);
                out.push(r.centre + right * (u * r.half_w) + fwd * (v * half_d));
            }
        }
        out
    };
    nav.walk_gap(&points(from), &points(to), max)
}

/// `edge_gap` between two blocks given as rectangles.
fn rect_gap(a: &crate::formation::BlockRect, b: &crate::formation::BlockRect) -> f32 {
    let d = b.centre - a.centre;
    let dist = d.length();
    if dist < 1e-3 {
        return -(a.half_w.max(a.half_d) + b.half_w.max(b.half_d));
    }
    let u = d / dist;
    dist - a.reach_along(u) - b.reach_along(-u)
}

/// How far `g`'s bows reach toward `t` from `from` (metres) with `t`
/// standing: the bows' range plus the height `g`'s men stand above `t`'s
/// with `g` at `from` (the high ground's reach). On a map with the wall
/// `g`'s floor at `from` is the one nearest its men's feet
/// (`Terrain::floor_at`) and `t`'s its men's feet (`block_floor`): a
/// centroid in a drum is over its roof, not where its men stand. On the
/// other maps the ground under `from` and under `t`'s centroid.
fn bow_reach_standing(g: &GroupData, from: Vec2, t: &GroupData, terrain: &Terrain) -> f32 {
    let own = if terrain.fine().is_some() { terrain.floor_at(from.x, from.y, g.floor) } else { terrain.height_at(from.x, from.y) };
    crate::unit_types::bow_range(g.kind) + own - block_floor(terrain, t)
}

/// How far `g`'s bows reach toward `t` from `from` (metres): the
/// standing reach plus three seconds of `t`'s speed toward `from` (the
/// shafts land where the target will be). The range test's reach, and
/// the firing place's against a target going away (`firing_place`).
fn bow_reach_toward(
    g: &GroupData,
    from: Vec2,
    t: &GroupData,
    t_vel: Vec2,
    terrain: &Terrain,
) -> f32 {
    let to_g = (from - t.centroid).normalize_or_zero();
    bow_reach_standing(g, from, t, terrain) + 3.0 * t_vel.dot(to_g)
}

/// Whether `g` can shoot at `t` from where it stands: the edge gap
/// within `bow_reach_toward`.
fn in_bow_range(g: &GroupData, t: &GroupData, t_vel: Vec2, terrain: &Terrain) -> bool {
    edge_gap(g, t) <= bow_reach_toward(g, g.centroid, t, t_vel, terrain)
}

/// Whether archer regiment `g` passes over regiment `e` in a target it
/// chooses itself: the AI's order, fire at will and the other blocks its
/// men fall back on (`bows_target`). A tower's garrison (garrison.rs)
/// shoots from its tower's cover, and nobody takes its crew as a target
/// unless it is the only enemy regiment within the bows' range
/// (`in_bow_range`, each regiment at its velocity `vel`). A player's order
/// to shoot one is obeyed, and an arrow that flies at a tower strikes
/// there.
pub(crate) fn spares(gl: &Groups, g: usize, e: usize, terrain: &Terrain, vel: impl Fn(usize) -> Vec2) -> bool {
    let gd = &gl.list[g];
    let in_range = |o: usize| in_bow_range(gd, &gl.list[o], vel(o), terrain);
    gl.list[e].garrison.is_some()
        && (!in_range(e)
            || gl.list.iter().enumerate().any(|(o, og)| {
                og.team != gd.team && og.count > 0 && !og.state.is_broken() && og.garrison.is_none() && in_range(o)
            }))
}

/// Whether `g`'s frame about `centre` is in range of `t`: the block as
/// it dresses there, not the men's average, which a straggler caught in
/// a friendly block drags off it. The test of a fire order's stand-off.
fn frame_in_bow_range(
    g: &GroupData,
    centre: Vec2,
    t: &GroupData,
    t_vel: Vec2,
    terrain: &Terrain,
) -> bool {
    let here = crate::formation::block_rect_at(g, centre);
    let gap = rect_gap(&here, &crate::formation::block_rect(t));
    gap <= bow_reach_toward(g, centre, t, t_vel, terrain)
}

/// Where an archer regiment's attack order marches it: the frame centre
/// on the line to the target from which its front rank stands CLOSE_IN
/// of its reach short of the target's near edge, kept inside the map.
/// Every man walks to his slot about it, so no slot lies in the enemy
/// and a column's head stops at the place like everyone else.
///
/// The reach is the one the range test reads (`bow_reach_toward`) against
/// a target going away, so the regiment closes in farther on it and the
/// place stands the rest of that reach past CLOSE_IN, a fifth, inside the
/// range whatever the target's speed. Against a target that stands or
/// comes it is the standing
/// reach: a target coming on does not move the place back through the
/// regiment's own men.
fn firing_place(g: &GroupData, t: &GroupData, t_vel: Vec2, terrain: &Terrain) -> Vec2 {
    let to_t = t.centroid - g.centroid;
    let dist = to_t.length();
    if dist < 1e-3 {
        return g.centroid;
    }
    let u = to_t / dist;
    let reach = bow_reach_standing(g, g.centroid, t, terrain).min(bow_reach_toward(g, g.centroid, t, t_vel, terrain));
    let short = crate::formation::block_reach_along(t, -u)
        + (CLOSE_IN * reach).max(0.0)
        + crate::formation::block_rect(g).half_d;
    let (mn, mx) = (terrain.min() + 12.0, terrain.max() - 12.0);
    (t.centroid - u * short).clamp(mn, mx)
}

/// Where along the line from `origin` (`dir`, `len` metres) the block
/// `b`'s centre is nearest, when the line passes within `b`'s reach of
/// it there, plus `width`.
fn line_hit(
    groups: &Groups,
    origin: Vec2,
    dir: Vec2,
    len: f32,
    width: f32,
    b: usize,
) -> Option<f32> {
    let bd = &groups.list[b];
    let rel = bd.centroid - origin;
    let s = rel.dot(dir).clamp(0.0, len);
    let off = rel - dir * s;
    if off.length() > crate::formation::block_bound(bd) + width {
        return None;
    }
    let n = off.normalize_or_zero();
    let reach = if n == Vec2::ZERO {
        f32::MAX
    } else {
        crate::formation::block_reach_along(bd, -n) + width
    };
    (off.length() <= reach).then_some(s)
}

/// Where along `mover`'s path ahead (`dir`, `len` metres from its
/// centre) the block `b`'s centre is nearest, when the path, swept by
/// the mover's own width, comes within `b`'s reach of it there.
fn path_hit(groups: &Groups, mover: usize, dir: Vec2, len: f32, b: usize) -> Option<f32> {
    let md = &groups.list[mover];
    let rel = groups.list[b].centroid - md.centroid;
    let s = rel.dot(dir).clamp(0.0, len);
    let n = (rel - dir * s).normalize_or_zero();
    let width = crate::formation::block_reach_along(md, n);
    line_hit(groups, md.centroid, dir, len, width, b)
}

/// The way a regiment is going: toward its order's goal when it has one
/// further than a metre off and is not standing off its target, else
/// along `vel` when that is a walk. A regiment holding before a block in
/// its path still heads for its goal: the hold asks whether walking on
/// would run into the block.
fn heading_of(groups: &Groups, g: usize, vel: Vec2) -> Option<Vec2> {
    let gd = &groups.list[g];
    let c = gd.centroid;
    match groups.goal(g) {
        Some(goal) if !gd.standoff.active && goal.distance_squared(c) > 1.0 => {
            Some((goal - c).normalize())
        }
        _ => (vel.length() >= 0.3).then(|| vel.normalize()),
    }
}

/// A regiment stopping on the march pins its frame where its leading
/// men are: the front rank on them, the rest closing up behind, and the
/// slots dealt in the men's present order (the reform), so nobody walks
/// back. The frame at the centroid would send a column's head walking
/// back; the frame left at the old anchor would send everyone back.
fn pin_frame_at_head(gd: &mut GroupData) {
    let f = crate::formation::facing_dir(gd.facing);
    gd.anchor = gd.centroid + f * (gd.lead - crate::formation::front_offset(gd));
    gd.reform = true;
}

/// Whether a marching regiment's leading men have reached the front
/// rank of its frame at `place`: the foremost man along the facing
/// stands within the Move order's arrival distance of that line, or
/// past it. The first men there are the arrival, as the leading man's
/// is for the reference's formed move; the centroid would wait for
/// every straggler caught in a friendly block. The rest walk on to
/// their slots as a holding regiment dresses.
fn head_arrived(gd: &GroupData, place: Vec2) -> bool {
    let f = crate::formation::facing_dir(gd.facing);
    let head = gd.centroid + f * gd.lead;
    let front = place + f * crate::formation::front_offset(gd);
    (head - front).dot(f) >= -crate::orders::ARRIVE_CLEAR
}

/// Whether the enemy block `e`, going its way, reaches `g` within
/// `horizon` seconds: its path ahead for min(its speed * horizon, `cap`,
/// the distance), swept by its width, comes within `g`'s reach of `g`'s
/// centre, and no friendly block of `g`'s that is not itself running
/// screens `g` on the way: a friend screens when its block covers the
/// path's centre line nearer to `e`, or both of the path's sides (one
/// side only is passed by, as the attacker's men stream around it).
pub(crate) fn approach_hits(
    groups: &Groups,
    g: usize,
    e: usize,
    e_vel: Vec2,
    horizon: f32,
    cap: f32,
) -> bool {
    let gd = &groups.list[g];
    let ed = &groups.list[e];
    let speed = e_vel.length();
    if speed < 0.3 {
        return false;
    }
    let Some(dir) = heading_of(groups, e, e_vel) else {
        return false;
    };
    let len = (speed * horizon).min(cap).min(gd.centroid.distance(ed.centroid));
    let Some(s_g) = path_hit(groups, e, dir, len, g) else {
        return false;
    };
    let perp = Vec2::new(-dir.y, dir.x);
    let side = perp * crate::formation::block_reach_along(ed, perp);
    let before = |origin: Vec2, f: usize| {
        line_hit(groups, origin, dir, len, 0.0, f).is_some_and(|s_f| s_f < s_g)
    };
    !groups.list.iter().enumerate().any(|(f, fd)| {
        f != g
            && fd.team == gd.team
            && fd.count > 0
            && !fd.state.is_broken()
            && !fd.skirmish.active
            && (before(ed.centroid, f)
                || (before(ed.centroid + side, f) && before(ed.centroid - side, f)))
    })
}

/// A holding regiment opens this far ahead of a friend coming through it,
/// beyond the ground its opening grows toward him (metres).
const OPEN_MARGIN: f32 = 5.0;
/// ...and never less than this much of the friend's walk ahead (seconds).
const OPEN_LEAD_S: f32 = 8.0;
/// A friend's block this close to an open regiment's keeps it open
/// (metres).
const OPEN_KEEP: f32 = 3.0;
/// FL_KEEP_INSIDE=0 turns off the keep by men inside: a holder then
/// closes once no friend's block crosses it or stands near it, whoever
/// is still inside, and a passer stops passing when its block has moved
/// on. A switch for reproducing the man a block closes on (the
/// straggler log, scenes/logs.rs).
fn keep_inside() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| crate::util::env_or("FL_KEEP_INSIDE", 1u32) != 0)
}

/// A regiment's men standing still are drawn in their ready stance
/// (render_units.rs `stance_tier` above zero, the guard of the pose
/// pass), or a wall: they stand at their combat width.
pub(crate) fn ready_stance(g: &GroupData) -> bool {
    crate::render_units::stance_tier(g) > 0.0 || crate::render_units::wall_signal(g) > 0.0
}

/// The stance a regiment's men are drawn in (sim/soldier/body.rs STANCE_*):
/// fighting or in a wall, in the ready stance whatever they do; with an
/// enemy near, attacking or charging, in it while they stand; else at
/// ease.
fn stance_of(g: &GroupData) -> u8 {
    if g.engaged || crate::render_units::wall_signal(g) > 0.0 {
        crate::sim::soldier::STANCE_FIGHT
    } else if ready_stance(g) {
        crate::sim::soldier::STANCE_READY
    } else {
        crate::sim::soldier::STANCE_EASE
    }
}

/// The free ground before a holding regiment's front and behind its rear
/// (metres), around its block as it stands dressed at its anchor (only a
/// closed holder is measured, so that is its closed anchor). On each
/// side, the least of: OPEN_ROOM_MAX; of every other regiment with men
/// whose block reaches across the frontage, that block's gap; and on a
/// map with blocked ground, the distance from the face to the first
/// ground a man cannot stand on, or to the map's edge, over lines across
/// the whole frontage (`ground_room`). What `formation::choose_open`
/// grows into.
///
/// The ground costs nothing on a map without blocked ground. Elsewhere it
/// is at most about (frontage in metres) times (room in metres) mask reads
/// per side, once per look for a closed holder a friend comes near: 72
/// lines of up to 61 reads a side for a block 50 files wide.
fn room_around(groups: &Groups, terrain: &Terrain, h: usize) -> (f32, f32) {
    let hd = &groups.list[h];
    let rect = crate::formation::block_rect_at(hd, hd.anchor);
    let (front, back) = units_room(groups, h, &rect);
    if !terrain.kind.has_blocked_ground() {
        return (front, back);
    }
    (ground_room(terrain, &rect, 1.0, front), ground_room(terrain, &rect, -1.0, back))
}

/// The other regiments' part of `room_around`, around `rect`.
fn units_room(groups: &Groups, h: usize, rect: &crate::formation::BlockRect) -> (f32, f32) {
    let right = Vec2::new(rect.fwd.y, -rect.fwd.x);
    let (mut front, mut back) = (crate::formation::OPEN_ROOM_MAX, crate::formation::OPEN_ROOM_MAX);
    for (o, od) in groups.list.iter().enumerate() {
        if o == h || od.count == 0 {
            continue;
        }
        let other = crate::formation::block_rect(od);
        let d = other.centre - rect.centre;
        if d.dot(right).abs() - other.reach_along(right) >= rect.half_w {
            continue;
        }
        let along = d.dot(rect.fwd);
        let gap = (along.abs() - other.reach_along(rect.fwd) - rect.half_d).max(0.0);
        if along >= 0.0 {
            front = front.min(gap);
        } else {
            back = back.min(gap);
        }
    }
    (front, back)
}

/// Mask reads a metre apart: half the 2 m vertex grid, so a line that
/// crosses a blocked vertex's cell for a metre or more reads it.
const ROOM_STEP: f32 = 1.0;

/// The ground beyond `rect`'s front face (`side` 1) or its rear face
/// (`side` -1): the least distance, over lines `ROOM_STEP` apart across
/// its whole width, from the face to the first point a man cannot stand
/// on (`Terrain::blocked_at`) or that is off the map, read every
/// `ROOM_STEP`; no farther than `most`, which it returns when the ground
/// is open that far. A line stops at its first blocked read, and each
/// line reads no farther than the least found so far.
fn ground_room(terrain: &Terrain, rect: &crate::formation::BlockRect, side: f32, most: f32) -> f32 {
    let out = rect.fwd * side;
    let right = Vec2::new(rect.fwd.y, -rect.fwd.x);
    let face = rect.centre + out * rect.half_d;
    let (lo, hi) = (terrain.min(), terrain.max());
    let lines = ((2.0 * rect.half_w / ROOM_STEP).ceil() as usize).max(1);
    let mut room = most;
    for l in 0..=lines {
        let across = -rect.half_w + 2.0 * rect.half_w * l as f32 / lines as f32;
        let start = face + right * across;
        let mut d = 0.0;
        while d <= room {
            let p = start + out * d;
            if p.x < lo.x || p.y < lo.y || p.x > hi.x || p.y > hi.y || terrain.blocked_at(p.x, p.y) {
                room = d;
                break;
            }
            d += ROOM_STEP;
        }
    }
    room
}

/// FL_LOG_OPEN=1: log each look where a holder stays closed because no
/// open layout fits its room (`open_for_passers`). Off by default; it
/// changes no decision.
fn log_open() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FL_LOG_OPEN").is_ok())
}

/// A regiment walking somewhere: a goal further than a metre off, not
/// standing off its target, holding before a block or fighting on a
/// contact frame. The friends a holding regiment opens for.
fn goes_to(groups: &Groups, m: usize) -> Option<Vec2> {
    let md = &groups.list[m];
    if md.count == 0 || md.state.is_broken() || md.stands_with_order() {
        return None;
    }
    groups.goal(m).filter(|goal| goal.distance_squared(md.centroid) > 1.0)
}

/// Allies make space: every ARCHER_LOOK ticks, staggered, a regiment
/// holding its ground (`formation::holds_ground`) looks at the friendly
/// regiments walking somewhere. It opens (FormSpacing::Open, the layout
/// `formation::choose_open` picks for the free ground around it,
/// `room_around`) when one's path to its goal, swept by its width,
/// crosses its block within the walk the opening needs (the ground the
/// block grows toward him plus OPEN_MARGIN at his speed, never less than
/// OPEN_LEAD_S of it), or when one's block already overlaps its own. It
/// closes when no friend's path crosses it, no walking friend's block is
/// within OPEN_KEEP of it and no standing friend stands on its closed
/// ground. An order, a fight or a rout closes it at once (formation.rs
/// `apply_reforms`). A walking regiment whose block is within OPEN_KEEP
/// of an open friend's is passing it (`GroupData::passing`), on its own
/// look. A passing regiment counts its men inside each open friend's
/// block (`GroupData::inside`, frontline.rs): the friend stays open while
/// any of them is inside, and the passer stays passing until none is.
/// A holder with no layout that fits its room stays closed
/// (`formation::choose_open`); FL_LOG_OPEN=1 logs each look where it does.
fn open_for_passers(groups: &mut Groups, terrain: &Terrain, tracks: &crate::arrows::RegTracks, tick: u32) {
    let n = groups.list.len();
    mark_passers(groups, tick);
    for h in 0..n {
        if !tick.wrapping_add(h as u32).is_multiple_of(ARCHER_LOOK) {
            continue;
        }
        let gl: &Groups = &*groups;
        let hd = &gl.list[h];
        if !crate::formation::holds_ground(hd)
            || hd.shape != crate::formation::FormShape::Rect
            || hd.files == 0
        {
            continue;
        }
        let open = hd.spacing == crate::formation::FormSpacing::Open;
        let rect = crate::formation::block_rect(hd);
        let bound = crate::formation::block_bound(hd);
        let fwd = crate::formation::facing_dir(hd.facing);
        // The open order it stands in, or the one it would take now,
        // looked at only once a friend comes near enough, and once a look:
        // the inner None is no layout that fits its room.
        let mut plan: Option<Option<crate::formation::OpenOrder>> = open.then_some(Some(hd.open));
        let mut opener: Option<usize> = None;
        let mut keep = false;
        for m in 0..n {
            let md = &gl.list[m];
            if m == h || md.team != hd.team || md.count == 0 || md.state.is_broken() {
                continue;
            }
            // A friend passing keeps it open while one of its men is
            // inside.
            keep |= keep_inside() && md.inside.iter().any(|&(o, c)| o as usize == h && c > 0);
            let Some(goal) = goes_to(gl, m) else {
                // A standing friend on its closed ground keeps it open:
                // one ordered onto that ground stands there.
                if open && !md.passing && md.order.is_none() {
                    let ground = crate::formation::closed_rect_at(hd, crate::formation::closed_centre(hd));
                    keep |= rect_gap(&ground, &crate::formation::block_rect(md)) < 0.0;
                }
                continue;
            };
            let track = tracks.vel.get(m).copied().unwrap_or(Vec2::ZERO);
            let speed = if track.length() >= 0.3 {
                track.length()
            } else {
                crate::unit_types::TYPES[md.kind as usize].speed
            };
            let to_goal = goal.distance(md.centroid);
            let apart = hd.centroid.distance(md.centroid) - bound - crate::formation::block_bound(md);
            let most = ((crate::formation::OPEN_ROOM_MAX + OPEN_MARGIN) / speed).max(OPEN_LEAD_S) * speed;
            if apart > to_goal.min(most).max(OPEN_KEEP) {
                continue;
            }
            // The ground the block grows toward him. The lanes run his
            // way: along the facing, or across it for a friend coming
            // from the side.
            let dir = (goal - md.centroid) / to_goal;
            let looked = *plan.get_or_insert_with(|| {
                let across = dir.dot(fwd).abs() < dir.dot(Vec2::new(fwd.y, -fwd.x)).abs();
                let (front, back) = room_around(gl, terrain, h);
                let o = crate::formation::choose_open(hd, ready_stance(hd), across, front, back);
                if o.is_none() && log_open() {
                    let needs = match crate::formation::least_open_growth(hd, ready_stance(hd), across) {
                        Some(d) => format!("the least growth needs {d:.1} m"),
                        None => "no layout leaves a lane".into(),
                    };
                    info!(
                        "[open] tick {tick} regiment {h} stays closed for regiment {m}, lanes {}: room {front:.1} m ahead and {back:.1} m behind, {needs}",
                        if across { "across" } else { "along" }
                    );
                }
                o
            });
            // No layout fits: it stays closed, and only an open holder's
            // keep reads the other friends.
            let Some(o) = looked else { break };
            // A friend from the side meets the block's flank, which does
            // not move.
            let growth = if o.across {
                0.0
            } else if (md.centroid - hd.centroid).dot(fwd) > 0.0 {
                o.front
            } else {
                o.back
            };
            let ahead = ((growth.max(0.0) + OPEN_MARGIN) / speed).max(OPEN_LEAD_S) * speed;
            let len = to_goal.min(ahead);
            if apart > len.max(OPEN_KEEP) {
                continue;
            }
            let gap = rect_gap(&rect, &crate::formation::block_rect(md));
            let crosses = path_hit(gl, m, dir, len, h).is_some();
            if crosses || gap < 0.0 {
                opener.get_or_insert(m);
            }
            keep |= crosses || gap <= OPEN_KEEP;
        }
        let gd = &mut groups.list[h];
        if !open && let (Some(m), Some(Some(o))) = (opener, plan) {
            crate::formation::open_order(gd, o);
            if o.across {
                info!(
                    "regiment {h} opens for regiment {m} from the side: {} ranks to a group, {:.1} m ahead and {:.1} m behind",
                    o.files, o.front, o.back
                );
            } else {
                info!(
                    "regiment {h} opens for regiment {m}: {} files to a group, {:.1} m ahead and {:.1} m behind",
                    o.files, o.front, o.back
                );
            }
        } else if open && !keep {
            crate::formation::close_order(gd);
            info!("regiment {h} closes");
        }
    }
}

/// Each walking regiment's passing flag, on its look (`open_for_passers`).
#[inline]
fn mark_passers(groups: &mut Groups, tick: u32) {
    let n = groups.list.len();
    for m in 0..n {
        if !tick.wrapping_add(m as u32).is_multiple_of(ARCHER_LOOK) {
            continue;
        }
        let gl: &Groups = &*groups;
        let md = &gl.list[m];
        // Walking, it passes an open friend within OPEN_KEEP of it. It
        // stays passing while any of its men stands inside one, its order
        // done or not: its tail is still in the friend when its block
        // has walked on or its head arrives.
        let near = goes_to(gl, m).is_some() && {
            let bound = crate::formation::block_bound(md);
            let rect = crate::formation::block_rect(md);
            gl.list.iter().enumerate().any(|(h, hd)| {
                h != m
                    && hd.team == md.team
                    && hd.spacing == crate::formation::FormSpacing::Open
                    && hd.centroid.distance(md.centroid) - bound - crate::formation::block_bound(hd)
                        <= OPEN_KEEP
                    && rect_gap(&rect, &crate::formation::block_rect(hd)) <= OPEN_KEEP
            })
        };
        let passing = near || keep_inside() && md.passing && md.inside.iter().any(|&(_, c)| c > 0);
        groups.list[m].passing = passing;
    }
}

/// An enemy block's edge this close to the regiment's: run (the first
/// skirmish trigger).
const SKIRMISH_NEAR: f32 = 15.0;
/// Added to the approach horizon while the regiment already runs: the
/// run's hysteresis (8 + 12 = 20 s).
const SKIRMISH_RETREAT_S: f32 = 12.0;
/// How far ahead the regiment's own path is tested for an enemy block
/// it would walk into (the third trigger: stand and shoot instead).
const SKIRMISH_WALK_AHEAD: f32 = 50.0;
/// Enemy blocks further than this many ranges off are no trigger.
const SKIRMISH_SCOPE: f32 = 1.5;
/// Headings tried for the retreat point.
const RETREAT_HEADINGS: u32 = 32;
/// Ticks between two recomputations of a running regiment's point, a
/// multiple of ARCHER_LOOK so the look falls on a recomputation.
const RETREAT_REFRESH: u32 = 16;

/// Where a regiment runs to: a bow's range from where it stands, times
/// (1 + the nearest enemy's speed over its own, at most 1), in the one of
/// RETREAT_HEADINGS headings that lies most nearly away from every
/// unbroken enemy block on the field (the least sum of squared angular
/// differences to their bearings), kept inside the map. On a map with
/// blocked ground (`nav`) the point is one the regiment walks to
/// straight on its floor: the full run in the best heading that has it,
/// else three quarters, a half or a quarter of the run in the best
/// heading that has that. A regiment whose centre lies on ground nobody
/// stands on reads no line and runs as on open ground. None when the
/// map's edge or the stone leaves no room: the regiment stands and
/// shoots instead.
fn retreat_point(
    groups: &Groups,
    g: usize,
    tracks: &crate::arrows::RegTracks,
    terrain: &Terrain,
    nav: Option<&crate::nav::NavGrid>,
) -> Option<Vec2> {
    use std::f32::consts::{PI, TAU};
    let gd = &groups.list[g];
    let mut bearings: Vec<f32> = Vec::new();
    let mut nearest: Option<(f32, usize)> = None;
    for (e, ed) in groups.list.iter().enumerate() {
        if ed.team == gd.team || ed.count == 0 || ed.state.is_broken() {
            continue;
        }
        let d = gd.centroid - ed.centroid;
        let d2 = d.length_squared();
        if d2 < 1e-3 {
            continue;
        }
        bearings.push(d.y.atan2(d.x));
        if nearest.is_none_or(|(bd, _)| d2 < bd) {
            nearest = Some((d2, e));
        }
    }
    let (_, nearest) = nearest?;
    let away_nearest = (gd.centroid - groups.list[nearest].centroid).normalize_or_zero();
    // The headings, best first; of two alike the lower one.
    let mut headings: Vec<(f32, f32)> = (0..RETREAT_HEADINGS)
        .map(|k| {
            let h = k as f32 / RETREAT_HEADINGS as f32 * TAU;
            let cost: f32 = bearings
                .iter()
                .map(|&b| {
                    let d = (h - b).rem_euclid(TAU);
                    let d = if d > PI { TAU - d } else { d };
                    d * d
                })
                .sum();
            (cost, h)
        })
        .collect();
    headings.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best_dir = Vec2::new(headings[0].1.cos(), headings[0].1.sin());
    let their = tracks.vel.get(nearest).copied().unwrap_or(Vec2::ZERO).length();
    let ours = crate::unit_types::TYPES[gd.kind as usize].speed;
    let ratio = if their > 0.1 { (their / ours).min(1.0) } else { 0.0 };
    let dist = crate::unit_types::bow_range(gd.kind) * (1.0 + ratio);
    let (mn, mx) = (terrain.min() + 12.0, terrain.max() - 12.0);
    let from = gd.centroid;
    let arrive = crate::orders::ARRIVE_CLEAR;
    let at = |h: f32, share: f32| (from + Vec2::new(h.cos(), h.sin()) * (dist * share)).clamp(mn, mx);
    let walks = |to: Vec2| nav.is_none_or(|nav| nav.walk_line_whole_floors(from, gd.floor, to, None));
    let dest = if walks(from) {
        // Only headings in the away hemisphere from both the best multi-enemy
        // bearing and the nearest threat count as a retreat: a blocked back
        // takes a shorter clear step away or stands and shoots, never a run
        // into the enemy.
        headings
            .iter()
            .filter(|&&(_, h)| {
                let dir = Vec2::new(h.cos(), h.sin());
                dir.dot(best_dir) > 0.2 && dir.dot(away_nearest) > 0.2
            })
            .flat_map(|&(cost, h)| {
                [1.0, 0.75, 0.5, 0.25].into_iter().map(move |share| (cost + (1.0 - share) * 0.6, at(h, share)))
            })
            .filter(|&(_, to)| to.distance_squared(from) > arrive * arrive && walks(to))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, to)| to)?
    } else {
        let to = at(headings[0].1, 1.0);
        (to.distance_squared(from) > arrive * arrive).then_some(to)?
    };
    Some(dest)
}

/// The run ends where the regiment stands: its own order comes back, or
/// it dresses where it stopped. A regiment that only held (no run, so
/// no order parked) keeps the order it has. A broken or wiped regiment
/// gets nothing back: its order, anchor and ranks are the rout's.
pub(crate) fn end_skirmish(gd: &mut GroupData) {
    if gd.state.is_broken() || gd.count == 0 {
        gd.skirmish.clear();
        return;
    }
    gd.skirmish.hold = None;
    if !gd.skirmish.active {
        return;
    }
    gd.skirmish.active = false;
    gd.order = gd.skirmish.saved.take();
    if gd.order.is_none() {
        gd.anchor = gd.centroid;
        gd.reform = true;
    }
}

/// Per regiment: an archer regiment standing on the wall, on a map with
/// the wall (`MapKind::has_wall`); false for every other. On the wall is
/// on the walk's level: the mean height of its men's feet
/// (`GroupData::floor`) stands over the drawn ground under its centroid
/// within a standing man's height of the walk's height (`levels_apart`),
/// so the walk, a tower's passage, the gatehouse's top and the last
/// metres of a stair count, and the ground, a house or a drum's roof do
/// not. The men's feet give where the regiment stands: its centroid may
/// lie in a drum it stands on both sides of, over the drum's roof, or out
/// over the ground beside a curve of the walk. A regiment strung out up a
/// stair counts once the mean of its men's feet is near the top. One
/// height read per archer regiment per tick.
fn wall_archers(groups: &Groups, terrain: &Terrain) -> Vec<bool> {
    let walled = terrain.kind.has_wall();
    groups
        .list
        .iter()
        .map(|gd| {
            walled && crate::unit_types::has_missile(gd.kind) && gd.count > 0 && {
                let c = gd.centroid;
                let over = gd.floor - terrain.ground_at(c.x, c.y);
                let half = crate::unit_types::half_height(gd.kind as usize);
                !crate::sim::soldier::levels_apart(over - crate::town_layout::WALK, half, half)
            }
        })
        .collect()
}

/// The skirmish reaction: an archer regiment in skirmish mode runs from
/// an enemy block whose edge is on it (SKIRMISH_NEAR) or that is coming
/// for it (`approach_hits` within the approach horizon, longer while it
/// already runs), to `retreat_point`, recomputed as it goes. The run is
/// a Move order; the regiment's own order, and any order given during
/// the run, waits in `skirmish.saved` and comes back when the trigger
/// lapses. A regiment walking into an enemy block on its path within
/// SKIRMISH_WALK_AHEAD of its leading men stands and shoots that block
/// instead (`skirmish.hold`); an attack order's close-in march holds so
/// with skirmish off too, since that march is the game's own, not a
/// point the player chose. Enemy men already in reach of the regiment's
/// own men, with no real melee begun (the melee clock), are the block's
/// leading men on it: a run. Hold position, skirmish off, a regiment in a
/// real melee and a regiment on the wall (`on_wall`): no run.
fn skirmish_reactions(
    groups: &mut Groups,
    tracks: &crate::arrows::RegTracks,
    terrain: &Terrain,
    nav: Option<&crate::nav::NavGrid>,
    on_wall: &[bool],
    tick: u32,
) {
    for (g, &up) in on_wall.iter().enumerate() {
        let gd = &groups.list[g];
        let bows = crate::unit_types::has_missile(gd.kind)
            && !gd.melee
            && gd.count > 0
            && !gd.state.is_broken()
            && !gd.hold
            && gd.melee_ticks == 0;
        // Archers on the wall (`wall_archers`) hold it: no run, whatever
        // the skirmish switch says. The switch stays as the player set it,
        // so the run comes back once the regiment is off the wall.
        let able = bows && gd.skirmish.mode && !up;
        let closing = bows
            && !gd.skirmish.active
            && !gd.standoff.active
            && matches!(gd.order, Some(crate::orders::Order::Attack(_)));
        if !able && !closing {
            if gd.skirmish.active || gd.skirmish.hold.is_some() {
                end_skirmish(&mut groups.list[g]);
            }
            continue;
        }
        // An order anyone else wrote during the run (the player, the AI,
        // the run's own move arriving) is the one the run parks; the
        // run's move is the auto Move order below.
        let runs_move = gd.auto_order && matches!(gd.order, Some(crate::orders::Order::Move(_)));
        if gd.skirmish.active && !runs_move {
            let new = gd.order;
            if new.is_some() {
                groups.list[g].skirmish.saved = new;
            }
        }
        // The regiment's look at the field, every ARCHER_LOOK ticks;
        // between looks it keeps on as it is.
        if !tick.wrapping_add(g as u32).is_multiple_of(ARCHER_LOOK) {
            continue;
        }
        let look = skirmish_look(groups, g, tracks, terrain, nav, tick, able);
        skirmish_act(&mut groups.list[g], g, look);
    }
}

/// One archer regiment's look for a skirmish run: whether it runs and
/// from which block, the block in its path it stands for, and where it
/// would run to when its look is due.
#[inline]
fn skirmish_look(
    groups: &Groups,
    g: usize,
    tracks: &crate::arrows::RegTracks,
    terrain: &Terrain,
    nav: Option<&crate::nav::NavGrid>,
    tick: u32,
    able: bool,
) -> SkirmishLook {
    let n = groups.list.len();
    let range = crate::unit_types::bow_range(groups.list[g].kind);
    let gl: &Groups = groups;
    let gd = &gl.list[g];
    let vel = |t: usize| tracks.vel.get(t).copied().unwrap_or(Vec2::ZERO);
    let horizon = if gd.skirmish.active { APPROACH_S + SKIRMISH_RETREAT_S } else { APPROACH_S };
    let standing = gd.order.is_none() || gd.standoff.active || gd.skirmish.hold.is_some();
    let cap = if standing { 0.8 * range } else { 1.1 * range };
    // A running regiment's path is the run's; a standing one, or one
    // without an order, has none: none of them holds.
    let own_dir = if gd.skirmish.active || gd.standoff.active || gd.order.is_none() {
        None
    } else {
        heading_of(gl, g, vel(g))
    };
    // The path ahead starts at the leading men: a column strung out
    // round a friendly block is seen by its head. A regiment already
    // holding looks SKIRMISH_NEAR further, the hysteresis: it walks on
    // once the block has fallen that much further off than where it
    // stopped the regiment.
    let ahead = SKIRMISH_WALK_AHEAD.min(range - 3.0)
        + gd.lead.max(0.0)
        + if gd.skirmish.hold.is_some() { SKIRMISH_NEAR } else { 0.0 };
    let mut run = able && gd.engaged;
    // The block the run is from (the nearest enemy block when the
    // regiment is engaged): what a cornered regiment shoots. `why`
    // names the trigger for the log.
    let mut run_from: Option<(f32, u32)> = None;
    let mut why = "engaged";
    let mut hold: Option<(f32, u32)> = None;
    for e in 0..n {
        let ed = &gl.list[e];
        if ed.team == gd.team || ed.count == 0 || ed.state.is_broken() {
            continue;
        }
        let Some(gap) = gap_within(gd, ed, SKIRMISH_SCOPE * range) else {
            continue;
        };
        if run {
            if run_from.is_none_or(|(rg, _)| gap < rg) {
                run_from = Some((gap, e as u32));
            }
            continue;
        }
        // Units on the wall do not run at all (`able`). For a unit on
        // the ground an enemy counts as near by the way its men walk to
        // the unit (`walk_gap`) and as coming only when it can walk to
        // the unit straight (`walks_to`), so an enemy on the other side
        // of a wall does not start a run.
        if able && gap <= SKIRMISH_NEAR && walk_gap(nav, ed, gd, SKIRMISH_NEAR).is_some() {
            (run, why) = (true, "near");
            run_from = Some((gap, e as u32));
            continue;
        }
        if able && approach_hits(gl, g, e, vel(e), horizon, cap) && walks_to(nav, ed, gd) {
            (run, why) = (true, "coming");
            run_from = Some((gap, e as u32));
            continue;
        }
        // A block in its path is one on its level (`GroupData::over`): a
        // unit marching along the foot of the wall does not stand for
        // one on the walk above its way, while a slope over 50 m on the
        // ground stays one level.
        if let Some(dir) = own_dir
            && let Some(s) = path_hit(gl, g, dir, ahead, e)
            && hold.is_none_or(|(hs, _)| s < hs)
            && !crate::sim::soldier::levels_apart(
                ed.over - gd.over,
                crate::unit_types::half_height(gd.kind as usize),
                crate::unit_types::half_height(ed.kind as usize),
            )
        {
            hold = Some((s, e as u32));
        }
    }
    let hold = hold.map(|(_, e)| e);
    // A running or cornered regiment looks for its point every
    // RETREAT_REFRESH ticks; one about to run looks now.
    let due = if gd.skirmish.active || gd.skirmish.hold.is_some() {
        tick.wrapping_add(g as u32).is_multiple_of(RETREAT_REFRESH)
    } else {
        true
    };
    let point = if run && due { retreat_point(gl, g, tracks, terrain, nav) } else { None };
    SkirmishLook { run, run_from, why, hold, due, point }
}

/// What `skirmish_look` found.
struct SkirmishLook {
    run: bool,
    run_from: Option<(f32, u32)>,
    why: &'static str,
    hold: Option<u32>,
    due: bool,
    point: Option<Vec2>,
}

/// The run, the cornered stand or the hold that the look calls for.
#[inline]
fn skirmish_act(gd: &mut GroupData, g: usize, look: SkirmishLook) {
    let SkirmishLook { run, run_from, why, hold, due, point } = look;
    if run {
        if !due {
            // On its way, or cornered and standing, until the next look.
        } else if let Some(p) = point {
            if !gd.skirmish.active {
                gd.skirmish.saved = gd.order;
                gd.skirmish.active = true;
                match run_from {
                    Some((gap, e)) => {
                        info!("regiment {g} runs (skirmish): block {e} {why}, gap {gap:.1} m")
                    }
                    None => info!("regiment {g} runs (skirmish): {why}"),
                }
            }
            gd.skirmish.hold = None;
            gd.order = Some(crate::orders::Order::Move(p));
            gd.auto_order = true;
        } else {
            // Cornered: no room to run. The regiment stands and shoots
            // until room appears or the trigger lapses.
            if gd.skirmish.active {
                end_skirmish(gd);
            }
            let at = run_from.map(|(_, e)| e);
            if gd.skirmish.hold.is_none() && at.is_some() {
                info!("regiment {g} is cornered, stands and shoots");
                pin_frame_at_head(gd);
            }
            gd.skirmish.hold = at;
        }
    } else {
        if gd.skirmish.active {
            end_skirmish(gd);
            info!("regiment {g} ends its run (skirmish)");
        } else if hold != gd.skirmish.hold {
            match hold {
                Some(e) => info!("regiment {g} stands and shoots at block {e} in its path"),
                None => info!("regiment {g} walks on"),
            }
            if gd.skirmish.hold.is_none() {
                pin_frame_at_head(gd);
            }
        }
        gd.skirmish.hold = hold;
    }
}

/// An attack order for a ranged regiment is a fire order, not a melee
/// charge: in range of its target the regiment stands and shoots where
/// it is, turning nothing; out of range it marches, facing the way it
/// goes, to the firing place (`firing_place`, the march's goal through
/// `Groups::goal`), stands when its leading men arrive there
/// (`head_arrived`) and shoots; it marches again only when the frame it
/// holds is out of range. A regiment on the wall (`on_wall`) makes no
/// march: it keeps its places on the walk, shoots its target while that
/// is in range, and shoots at will (when its fire at will is on) while it
/// is not. Fire at will takes the nearest enemy block in range that is
/// not in melee; when every block in range is in melee, or one is
/// coming for the regiment, its men shoot the clear men of those blocks
/// (`ShootAt::search`; the job lists them from `clear_blocks`, sim/mod.rs
/// `clear_members`). Makes the regiment writes prep
/// makes: the stand-off state with its anchor and march facing, and the
/// firing place.
#[allow(clippy::too_many_arguments)]
fn archer_fire_solutions(
    groups: &mut Groups,
    tracks: &crate::arrows::RegTracks,
    terrain: &Terrain,
    nav: Option<&crate::nav::NavGrid>,
    on_wall: &[bool],
    last_searched: &[bool],
    clear_members: &[Vec<u32>],
    scans: &mut Vec<ArcherScan>,
    kept_clear_blocks: Vec<Vec<ClearBlock>>,
    tick: u32,
) -> FireSolutions {
    let n_groups = groups.list.len();
    scans.resize_with(n_groups, Default::default);

    // The stand-off of every archer regiment under an attack order.
    for (g, &up) in on_wall.iter().enumerate() {
        stand_off(groups, g, tracks, terrain, up);
    }

    // What each archer regiment's bows shoot at this tick, and the blocks
    // its men search in. Regiments in a real melee (the melee clock; a
    // few enemy men in reach leave the rest of the bows up) or on the
    // march don't volley (foot archers halt to shoot; fire at will pauses
    // on the move).
    let gl: &Groups = &*groups;
    let mut search_blocks: Vec<Vec<u32>> = vec![Vec::new(); n_groups];
    let mut other_blocks: Vec<Vec<(u32, Vec2)>> = vec![Vec::new(); n_groups];
    // A block whose clear men the last run listed, and found none.
    let dry = |b: u32| {
        let b = b as usize;
        last_searched.get(b).copied().unwrap_or(false) && clear_members.get(b).is_none_or(|m| m.is_empty())
    };
    let shoot_at: Vec<Option<ShootAt>> = (0..n_groups)
        .zip(other_blocks.iter_mut())
        .map(|(g, others)| bows_target(gl, g, tracks, (terrain, nav), on_wall[g], &dry, &mut scans[g], &mut search_blocks[g], others, tick))
        .collect();
    let (targeted, searched) = under_fire(&shoot_at, &search_blocks, &other_blocks, n_groups);
    let clear_blocks = clear_blocks_near(groups, terrain, &searched, kept_clear_blocks, tick);
    let blocks = loft_blocks(groups, terrain);

    FireSolutions {
        shoot_at,
        targeted,
        searched,
        search_blocks,
        other_blocks,
        clear_blocks,
        blocks,
    }
}

/// The ticks `firing` holds after a regiment's last arrow: one cycle of
/// its bow (the reload and the draw) and a second, so the mark stays up
/// between the volleys of a few men left.
fn firing_hold(kind: u8) -> u16 {
    crate::unit_types::TYPES[kind as usize].missile.map_or(0, |bow| bow.reload_ticks as u16 + bow.draw_ticks as u16 + 30)
}

/// The unit card's firing mark (`GroupData::firing`) of every regiment,
/// from what its men did in the tick just installed: up while a living
/// man of it draws his bow or one loosed an arrow within `firing_hold`
/// ticks, down at once with no fire solution, no arrows, no men or
/// broken. A regiment with a fire solution whose men find nobody to
/// shoot shows no mark. The sim reads neither `firing` nor
/// `firing_hold`. `runs`, `swing` and `death_t` index the installed
/// columns.
pub(crate) fn mark_firing(
    groups: &mut Groups,
    shoot_at: &[Option<ShootAt>],
    spawns: &[Vec<crate::arrows::ArrowSpawn>],
    runs: &[Vec<(u32, u32)>],
    swing: &[u8],
    death_t: &[u8],
) {
    use crate::units::{SWING_RANGED, SWING_STATE_MASK, SWING_WINDUP};
    // Every arrow loosed this tick starts its regiment's hold.
    for s in spawns.iter().flatten() {
        if let Some(gd) = groups.list.get_mut(s.group as usize) {
            gd.firing_hold = firing_hold(gd.kind);
        }
    }
    for (g, gd) in groups.list.iter_mut().enumerate() {
        let can_fire = shoot_at.get(g).is_some_and(Option::is_some) && gd.ammo_left > 0 && gd.count > 0 && !gd.state.is_broken();
        if !can_fire {
            gd.firing_hold = 0;
            gd.firing = false;
            continue;
        }
        // The men are scanned only with no hold running, up to the first
        // one drawing. A man who dies mid-draw keeps his swing bits.
        gd.firing = gd.firing_hold > 0
            || runs.get(g).is_some_and(|r| {
                r.iter().any(|&(a, b)| {
                    (a as usize..b as usize).any(|i| swing[i] & (SWING_STATE_MASK | SWING_RANGED) == SWING_WINDUP | SWING_RANGED && death_t[i] == 0)
                })
            });
        gd.firing_hold = gd.firing_hold.saturating_sub(1);
    }
}

/// One regiment's stand-off: in range of its attack target it stands
/// and shoots, out of range it marches to the firing place. A regiment on
/// the wall (`on_wall`) stands whatever the range: archers holding a wall
/// keep their places on it.
#[inline]
fn stand_off(groups: &mut Groups, g: usize, tracks: &crate::arrows::RegTracks, terrain: &Terrain, on_wall: bool) {
    let vel = |t: usize| tracks.vel.get(t).copied().unwrap_or(Vec2::ZERO);
    let gd = &groups.list[g];
    // With swords out the order is a charge like any infantry's.
    let archer = crate::unit_types::has_missile(gd.kind)
        && !gd.melee
        && gd.count > 0
        && !gd.state.is_broken();
    let target = match gd.order {
        Some(crate::orders::Order::Attack(t)) if archer => t,
        _ => {
            groups.list[g].standoff.clear();
            return;
        }
    };
    let td = &groups.list[target as usize];
    if td.count == 0 {
        return;
    }
    let t_vel = vel(target as usize);
    let fresh = gd.standoff.target != Some(target);
    if on_wall {
        // It stands where it is, as a fresh order in range does: the
        // frame freezes where the men stand, and nothing turns. Out of
        // range its men shoot at will (`bows_target`). A regiment in its
        // spots on the walk keeps its frame at the spots' origin: its
        // centroid may lie metres off it, in a drum it stands on both
        // sides of.
        if fresh || !gd.standoff.active {
            info!(
                "regiment {g} stands on the wall for its target {target} (gap {:.1} m, in range {})",
                edge_gap(gd, td),
                in_bow_range(gd, td, t_vel, terrain)
            );
        }
        let hold_walk = crate::formation::walk_of(gd).is_some();
        let gd = &mut groups.list[g];
        if (fresh || !gd.standoff.active) && !hold_walk && gd.anchor.distance(gd.centroid) > 2.0 {
            gd.anchor = gd.centroid;
        }
        gd.standoff.target = Some(target);
        gd.standoff.active = true;
        gd.standoff.fire_place = None;
        return;
    }
    let place = firing_place(gd, td, t_vel, terrain);
    let was = gd.standoff.active && !fresh;
    // A fresh order shoots where it stands when it can; a standing
    // regiment stands until the frame it holds is out of range; a
    // marching one halts where its leading men arrive at the firing
    // place, which is in range by its construction. A standing regiment
    // whose frame is out of range while its leading men already stand at
    // the place has no march to make: its frame steps on to the place.
    let holds = was && frame_in_bow_range(gd, gd.anchor, td, t_vel, terrain);
    let halts = !fresh && !holds && head_arrived(gd, place) && frame_in_bow_range(gd, place, td, t_vel, terrain);
    let now = if fresh { in_bow_range(gd, td, t_vel, terrain) } else { holds || halts };
    let to_target = td.centroid - gd.centroid;
    if now != gd.standoff.active || fresh {
        let gap = edge_gap(gd, td);
        let reach = bow_reach_toward(gd, gd.centroid, td, t_vel, terrain);
        info!(
            "regiment {g} {} its target {target} (gap {gap:.1} m, reach {reach:.1} m, \
             place {:.1} m off, lead {:.1} m{})",
            if now { "stands off" } else { "marches at" },
            gd.centroid.distance(place),
            gd.lead,
            if fresh { ", fresh order" } else { "" },
        );
    }
    let gd = &mut groups.list[g];
    gd.standoff.target = Some(target);
    gd.standoff.active = now;
    gd.standoff.fire_place = Some(place);
    if now && !was {
        // Entering the stand-off pins the frame: a march pins it to
        // the firing place its men already walk to, with the slots
        // dealt in the men's present order, so nobody walks back; a
        // fresh order in range freezes it where the regiment stands
        // (the anchor snap engagement does), so the men dress where
        // they stopped instead of walking back to a stale anchor.
        if !fresh {
            gd.anchor = place;
            gd.reform = true;
        } else if gd.anchor.distance(gd.centroid) > 2.0 {
            gd.anchor = gd.centroid;
        }
    } else if was && halts {
        gd.anchor = place;
        gd.reform = true;
    }
    if !now
        && (fresh || was)
        && gd.shape == crate::formation::FormShape::Rect
        && to_target.length() > 1.0
    {
        // The march begins: face the way we go and dress for it. In
        // range the order turns nothing.
        gd.facing = crate::formation::facing_of(to_target);
        gd.reform = true;
    }
}

/// What one archer regiment's bows shoot at this tick, and the blocks
/// its men search in (`search_in`). `ground`: the map, and its grid if
/// it has one. `on_wall`: the regiment stands on the
/// wall (`wall_archers`). `dry`: a block the last run searched and found
/// no clear man in.
#[inline]
#[allow(clippy::too_many_arguments)]
fn bows_target(
    gl: &Groups,
    g: usize,
    tracks: &crate::arrows::RegTracks,
    (terrain, nav): (&Terrain, Option<&crate::nav::NavGrid>),
    on_wall: bool,
    dry: &impl Fn(u32) -> bool,
    scan: &mut ArcherScan,
    search_in: &mut Vec<u32>,
    others: &mut Vec<(u32, Vec2)>,
    tick: u32,
) -> Option<ShootAt> {
    let n_groups = gl.list.len();
    let vel = |t: usize| tracks.vel.get(t).copied().unwrap_or(Vec2::ZERO);
    let gd = &gl.list[g];
    if !crate::unit_types::has_missile(gd.kind)
        || gd.melee
        || gd.count == 0
        || gd.state.is_broken()
        || gd.melee_ticks > 0
    {
        return None;
    }
    let live = |e: usize| {
        let eg = &gl.list[e];
        eg.team != gd.team && eg.count > 0 && !eg.state.is_broken()
    };
    // With fire at will on, the enemy blocks about: one coming for
    // the regiment within the approach horizon (`danger`), the
    // nearest in range that is not in melee, and those in melee.
    // The look is made every ARCHER_LOOK ticks and kept between
    // looks; a block that died since is dropped.
    let range = crate::unit_types::bow_range(gd.kind);
    if !gd.fire_at_will {
        *scan = ArcherScan::default();
    } else if scan.tick == u32::MAX || tick.wrapping_add(g as u32).is_multiple_of(ARCHER_LOOK)
    {
        // A search whose blocks all had no clear man passes on to the
        // next blocks in melee, farther out, at this look; one that found
        // men keeps its blocks.
        let window = std::mem::take(&mut scan.window);
        let skip = if !window.is_empty() && window.iter().all(|&b| dry(b)) { scan.skip + window.len() } else { scan.skip };
        let mut danger: Option<(f32, usize)> = None;
        let mut best_free: Option<(f32, usize)> = None;
        let mut free: Vec<(f32, usize)> = Vec::new();
        let mut busy: Vec<(f32, usize)> = Vec::new();
        for e in 0..n_groups {
            if !live(e) || spares(gl, g, e, terrain, vel) {
                continue;
            }
            let eg = &gl.list[e];
            let Some(gap) = gap_within(gd, eg, range * 1.5) else {
                continue;
            };
            // A block coming for the regiment is one whose men walk to
            // it straight (`walks_to`): one marching along the far side
            // of the wall the regiment stands on, or behind, is coming
            // for nobody up there.
            if danger.is_none_or(|(bg, _)| gap < bg)
                && approach_hits(gl, g, e, vel(e), APPROACH_S, range * 0.8)
                && walks_to(nav, eg, gd)
            {
                danger = Some((gap, e));
            }
            if !in_bow_range(gd, eg, vel(e), terrain) {
                continue;
            }
            if eg.engaged {
                busy.push((gap, e));
            } else {
                free.push((gap, e));
                if best_free.is_none_or(|(bg, _)| gap < bg) {
                    best_free = Some((gap, e));
                }
            }
        }
        free.sort_by(|a, b| a.0.total_cmp(&b.0));
        *scan = ArcherScan { tick, danger, best_free, free, busy, skip, window };
    }
    let danger = scan.danger.filter(|&(_, e)| live(e));
    let best_free = scan.best_free.filter(|&(_, e)| live(e));
    let mut busy: Vec<(f32, usize)> =
        scan.busy.iter().copied().filter(|&(_, e)| live(e)).collect();
    // A regiment standing instead of walking into an enemy block
    // shoots that block, whatever its order and fire at will say,
    // unless a block is coming for it.
    let held = gd.skirmish.hold.map(|h| h as usize).filter(|&h| live(h));
    // Fire at will: the block coming for the regiment, every man on it
    // (with skirmish on, the run takes the regiment away before this);
    // else the nearest block in range that is not in melee; else the men
    // search the blocks in melee, nearest first, past those a search found
    // no clear man in (`ArcherScan::skip`), from the nearest again once
    // it has passed them all. Fire at will off (the scan is empty):
    // nothing.
    let mut skip = scan.skip;
    let mut from_busy = false;
    let mut at_will = |search_in: &mut Vec<u32>| -> Option<(usize, bool)> {
        if let Some((_, e)) = danger {
            Some((e, true))
        } else if let Some((_, e)) = best_free {
            Some((e, false))
        } else {
            busy.sort_by(|a, b| a.0.total_cmp(&b.0));
            if skip >= busy.len() {
                skip = 0;
            }
            let (_, e) = *busy.get(skip)?;
            *search_in = busy.iter().skip(skip).take(SEARCH_BLOCKS).map(|&(_, e)| e as u32).collect();
            from_busy = true;
            Some((e, true))
        }
    };
    let (t, search) = match gd.order {
        _ if danger.is_none() && held.is_some() => {
            let h = held.unwrap_or_default();
            (h, gl.list[h].engaged)
        }
        // On the march the bows stay down; a cornered regiment
        // shoots at will.
        Some(crate::orders::Order::Move(_)) if gd.skirmish.hold.is_none() => return None,
        // The ordered target, once standing off, unless a block is
        // coming for the regiment: the men turn their bows on that
        // one first, whatever the order. At a block in melee the
        // men shoot its clear members only. A regiment on the wall
        // stands with its target out of range: its men shoot at will
        // meanwhile.
        Some(crate::orders::Order::Attack(t))
            if gd.skirmish.hold.is_none() && danger.is_none() =>
        {
            let t = t as usize;
            if !gd.standoff.active || !live(t) {
                return None;
            }
            if on_wall && !in_bow_range(gd, &gl.list[t], vel(t), terrain) {
                at_will(search_in)?
            } else {
                (t, gl.list[t].engaged)
            }
        }
        _ => at_will(search_in)?,
    };
    if search && search_in.is_empty() {
        search_in.push(t as u32);
    }
    // The blocks in melee it searches now, for its next look.
    scan.skip = if from_busy { skip } else { 0 };
    scan.window = if from_busy { search_in.clone() } else { Vec::new() };
    // With fire at will on, the other blocks in range not in melee, for a
    // man who finds no man of these he can hit (soldier/fight.rs
    // `pick_quarry`). A regiment that shoots the block it is ordered to
    // attack shoots that block only.
    let ordered = matches!(gd.order, Some(crate::orders::Order::Attack(o)) if o as usize == t);
    if gd.fire_at_will && !ordered {
        others.extend(scan.free.iter().filter(|&&(_, e)| e != t && live(e)).map(|&(_, e)| (e as u32, vel(e))));
    }
    let tg = &gl.list[t];
    Some(ShootAt {
        c: tg.centroid,
        vel: vel(t),
        r: tg.radius.clamp(3.0, 25.0),
        t,
        search,
    })
}

/// The regiments under fire this tick, and those under search.
#[inline]
fn under_fire(
    shoot_at: &[Option<ShootAt>],
    search_blocks: &[Vec<u32>],
    other_blocks: &[Vec<(u32, Vec2)>],
    n_groups: usize,
) -> (Vec<bool>, Vec<bool>) {
    // Regiments under fire this tick, and those under search. The job
    // lists their living members (`target_members`, built on the worker
    // from its shared columns) and the searched ones' clear members
    // (`clear_members`): each shot aims at an actual soldier, not at a
    // spot on the block's footprint.
    let mut targeted = vec![false; n_groups];
    let mut searched = vec![false; n_groups];
    for (g, s) in shoot_at.iter().enumerate() {
        let Some(s) = s else { continue };
        targeted[s.t] = true;
        for &(b, _) in &other_blocks[g] {
            targeted[b as usize] = true;
        }
        if s.search {
            for &b in &search_blocks[g] {
                targeted[b as usize] = true;
                searched[b as usize] = true;
            }
        }
    }
    (targeted, searched)
}

/// The shooters' side's blocks near each searched block (`clear_reach`).
#[inline]
fn clear_blocks_near(
    groups: &Groups,
    terrain: &Terrain,
    searched: &[bool],
    kept_clear_blocks: Vec<Vec<ClearBlock>>,
    tick: u32,
) -> Vec<Vec<ClearBlock>> {
    let n_groups = groups.list.len();
    // The blocks of the shooters' side within a shaft's reach of each
    // searched block, by the gap between the edges, as rectangles: a man
    // of the searched block farther than that reach from every one of
    // them, with no enemy in his own reach, is clear (sim/mod.rs
    // `clear_members`). A block with a wider gap has no point of its
    // footprint within the reach of any man inside the searched block.
    // Broken blocks count too: the rectangle sits on the men's centroid.
    // A tower's garrison, on either side, is its drum's disc at the roof's
    // floor (`garrison_drum`), as the loft test reads it.
    // Listed every ARCHER_LOOK ticks per searched block, staggered, and
    // kept between (the last tick's list, or none for a block newly
    // under search). On a map with blocked ground each with its level: a
    // block on the wall above a man at its foot is not near him. One
    // height read per block listed.
    let clear_r = clear_reach();
    let levels = terrain.kind.has_blocked_ground();
    let mut kept = kept_clear_blocks;
    kept.resize_with(n_groups, Vec::new);
    let clear_blocks: Vec<Vec<ClearBlock>> = kept
        .into_iter()
        .enumerate()
        .map(|(e, old)| {
            if !searched[e] {
                return Vec::new();
            }
            if !old.is_empty() && !tick.wrapping_add(e as u32).is_multiple_of(ARCHER_LOOK) {
                return old;
            }
            let eg = &groups.list[e];
            let e_drum = garrison_drum(terrain, eg).map(|(rect, _)| rect);
            groups
                .list
                .iter()
                .filter(|fg| fg.team != eg.team && fg.count > 0)
                .filter_map(|fg| {
                    let drum = garrison_drum(terrain, fg);
                    let rect = || drum.map_or_else(|| crate::formation::block_rect(fg), |(rect, _)| rect);
                    let gap = match (drum, e_drum) {
                        (None, None) => gap_within(fg, eg, clear_r)?,
                        (_, ed) => rect_gap(&rect(), &ed.unwrap_or_else(|| crate::formation::block_rect(eg))),
                    };
                    (gap <= clear_r).then(|| ClearBlock {
                        rect: rect(),
                        level: levels.then(|| {
                            let floor = drum.map_or_else(|| block_floor(terrain, fg), |(_, roof)| roof);
                            (floor, crate::unit_types::half_height(fg.kind as usize))
                        }),
                    })
                })
                .collect()
        })
        .collect();
    clear_blocks
}

/// Each team's live formed regiments as the loft test reads them.
#[inline]
fn loft_blocks(groups: &Groups, terrain: &Terrain) -> [Vec<crate::arrows::LoftBlock>; 2] {
    // Friendly blocks per team for the loft-over-friendlies check
    // (arrows.rs `flat_clears`) and the lob's (`lob_clears`), and the enemy's
    // for a blind shot's aim (soldier/fight.rs `loose`): every live formed
    // regiment as the ground its men's bodies take up (its outer places and
    // a body's hit radius past them), the ground under its centroid, its
    // men's height and its rank pitch. A shooter's own regiment is in here
    // too: that is what makes its ranks from the third on, counted from the
    // edge the shot leaves it by, loft over the ranks ahead of them where
    // the flat arc comes low enough to strike them (`arrows::OWN_FLAT_RANKS`).
    // A tower's garrison is the disc of its drum at the roof's floor
    // (`garrison_drum`).
    [0u8, 1u8].map(|tm| {
        groups
            .list
            .iter()
            .enumerate()
            .filter(|(_, g)| g.team == tm && g.count > 0 && !g.state.is_broken())
            .map(|(k, g)| {
                let (rect, floor) = garrison_drum(terrain, g)
                    .unwrap_or_else(|| (crate::formation::block_rect_with(g, g.centroid, crate::arrows::HIT_RADIUS), block_floor(terrain, g)));
                crate::arrows::LoftBlock {
                    rect,
                    floor,
                    head: 2.0 * crate::unit_types::half_height(g.kind as usize),
                    rank: crate::formation::grid(g).2.y,
                    group: k as u32,
                }
            })
            .collect()
    })
}

/// How far a shaft aimed at a man he sees whole can come down from him:
/// the widest miss of a bow (`MissileSpec::aim_err`) at the farthest a man
/// shoots with it (`bow_reach`), for the kind where that is most, across
/// and along the line, plus the ground a
/// shaft falling at 45 degrees covers while it crosses the strike band
/// (arrows.rs). A man with no man of the shooters' side within it is one
/// a shaft can be aimed at without landing on a friend of the shooter.
pub(crate) fn clear_reach() -> f32 {
    (0..crate::unit_types::NUM_KINDS as u8)
        .filter_map(|kind| crate::unit_types::missile_of(kind).map(|m| m.aim_err * crate::unit_types::bow_reach(kind)))
        .fold(0.0, f32::max)
        * std::f32::consts::SQRT_2
        + crate::unit_types::tallest()
        + crate::arrows::STRIKE_MARGIN
}

/// The floor a block stands on: on a map with the wall the mean height of
/// its men's feet (`GroupData::floor`), so a block on a drum's roof or in
/// its room is on its own floor; on the other maps, which have one floor
/// everywhere, the ground under its centroid.
fn block_floor(terrain: &Terrain, g: &GroupData) -> f32 {
    if terrain.fine().is_some() { g.floor } else { terrain.height_at(g.centroid.x, g.centroid.y) }
}

/// A tower's garrison as the arrow tests read it (`loft_blocks`,
/// `clear_blocks_near`): the disc of its drum and the roof's floor. Its men
/// stand on the roof and at the loops below, inside the stone, so neither
/// its formation's rectangle about their centroid nor the mean of their
/// feet (`block_floor`) is where any of them stands, and the mean follows
/// whichever of them live. None for every other regiment.
fn garrison_drum(terrain: &Terrain, g: &GroupData) -> Option<(crate::formation::BlockRect, f32)> {
    let t = terrain.fine()?.towers().get(g.garrison.as_ref()?.drum as usize)?;
    Some((crate::formation::BlockRect { centre: t.centre, fwd: Vec2::ZERO, half_w: t.radius, half_d: t.radius }, t.roof))
}

/// Whether enemy block `e` stands on the level of archer block `a`: its
/// floor within a standing man's height of `a`'s (`levels_apart`). On a
/// map with the wall each block's floor is its men's feet
/// (`block_floor`). On the other maps with blocked ground `a`'s is the
/// ground under its men's centroid, and `e`'s the ground at its point
/// nearest `a` where that is a floor a man stands on, else (a cliff's
/// face, which a block pressed against it reaches into) the ground under
/// its centroid. On a map with no blocked ground there is one level, and
/// nothing is read. Up to three height reads per pair within the knife
/// distance.
fn on_level_of(terrain: &Terrain, a: &GroupData, e: &GroupData) -> bool {
    if !terrain.kind.has_blocked_ground() {
        return true;
    }
    let (floor_e, floor_a) = if terrain.fine().is_some() {
        (e.floor, a.floor)
    } else {
        let (ra, re) = (crate::formation::block_rect(a), crate::formation::block_rect(e));
        let q = re.closest(ra.closest(re.centre));
        let floor_e = if terrain.blocked_at(q.x, q.y) {
            terrain.height_at(e.centroid.x, e.centroid.y)
        } else {
            terrain.height_at(q.x, q.y)
        };
        (floor_e, terrain.height_at(a.centroid.x, a.centroid.y))
    };
    let half = |gd: &GroupData| crate::unit_types::half_height(gd.kind as usize);
    !crate::sim::soldier::levels_apart(floor_e - floor_a, half(a), half(e))
}

/// Why each archer regiment's men take their knives out this tick
/// (`Sidearm`): its swords-out order, an enemy block in bow range for the
/// men with empty quivers, and the unbroken enemy blocks within the knife
/// distance of its own block on its level (`on_level_of`). The gap between two blocks along the line
/// between their centres is never more than the distance between any man
/// of one and any point of the other, so no block left out is within the
/// knife distance of a man inside his block. A man outside it is
/// fighting, which his own reach covers, or dressing back into it.
fn sidearm_reasons(
    groups: &Groups,
    tracks: &crate::arrows::RegTracks,
    terrain: &Terrain,
    last: &[Sidearm],
    tick: u32,
) -> Vec<Sidearm> {
    let vel = |t: usize| tracks.vel.get(t).copied().unwrap_or(Vec2::ZERO);
    groups
        .list
        .iter()
        .enumerate()
        .map(|(g, gd)| {
            let mut arm = Sidearm::default();
            if !crate::unit_types::missile_of(gd.kind).is_some_and(|m| m.sidearm) || gd.count == 0 {
                return arm;
            }
            // The look at the blocks about, every ARCHER_LOOK ticks; the
            // swords-out order is read every tick.
            if let Some(kept) = last.get(g)
                && !tick.wrapping_add(g as u32).is_multiple_of(ARCHER_LOOK)
            {
                arm = kept.clone();
                arm.swords = gd.melee;
                return arm;
            }
            arm.swords = gd.melee;
            // Blocks beyond the fire solutions' scope (1.5 ranges) are
            // out of the knife's reach and never shot at.
            let scope = (1.5 * crate::unit_types::bow_range(gd.kind)).max(crate::sim::soldier::KNIFE_EDGE);
            for (e, eg) in groups.list.iter().enumerate() {
                if eg.team == gd.team || eg.count == 0 || eg.state.is_broken() {
                    continue;
                }
                let Some(gap) = gap_within(gd, eg, scope) else {
                    continue;
                };
                // A block on his level (`on_level_of`): an enemy at the
                // foot of the wall he stands on cannot come at him in a bow
                // draw, one that has climbed onto the walk can.
                if gap <= crate::sim::soldier::KNIFE_EDGE && on_level_of(terrain, gd, eg) {
                    arm.blocks.push(crate::formation::block_rect(eg));
                }
                arm.foe_in_range = arm.foe_in_range
                    || gap <= bow_reach_toward(gd, gd.centroid, eg, vel(e), terrain);
            }
            arm
        })
        .collect()
}

/// Each regiment's order resolved to this tick's destination, or none
/// for a regiment that holds where it is. A regiment on a route heads
/// for its current waypoint (sim/route.rs).
fn resolve_orders(groups: &Groups, routes: &crate::sim::route::Routes) -> Vec<Option<Vec2>> {
    // Orders resolved to this tick's destination (attack orders chase
    // their target regiment's current centroid). A regiment holding a
    // contact frame stops chasing: dragging the slot grid onward
    // through a moving enemy centroid is what smeared blocks into
    // blobs. Move orders never freeze — pulling a regiment out of
    // melee is the player's call.
    let orders: Vec<Option<Vec2>> = (0..groups.list.len())
        .map(|g| {
            let gd = &groups.list[g];
            // Archer stand-off: in range of the ordered target — stand
            // and shoot (the order survives; the chase resumes if the
            // target moves out of range). A regiment that would walk into
            // an enemy block stands and shoots as well (`skirmish.hold`).
            // Contact frame (frontline.rs): the regiment holds its slots
            // around the frame instead of chasing the target's center.
            if gd.stands_with_order() {
                return None;
            }
            groups.goal(g).map(|goal| routes.frame(g, goal))
        })
        .collect();
    orders
}

/// Where each regiment's charge and crash take it this tick: an attack
/// order's target's current centroid, on the regiment's route
/// (orders.rs `goal` in the charge), whether or not the regiment holds a
/// contact frame. None for a regiment with no attack order on a living
/// target, one standing off to shoot, or one whose contact frame was laid
/// with no straight walk to the target (`ContactState::reach`: it
/// has dropped its route, sim/route.rs `walks_to`, and its soldiers take
/// their places in the frame). Its soldiers still running in
/// after the crash has ended head there until nothing of the target's
/// block is ahead of them (`run_blocks`, sim/soldier/ `keep_running_in`).
fn run_goals(groups: &Groups, routes: &crate::sim::route::Routes) -> Vec<Option<Vec2>> {
    (0..groups.list.len())
        .map(|g| {
            let gd = &groups.list[g];
            match gd.order {
                Some(crate::orders::Order::Attack(t))
                    if groups.list[t as usize].count > 0
                        && !gd.standoff.active
                        && gd.skirmish.hold.is_none()
                        && (!gd.contact.active || gd.contact.reach) =>
                {
                    Some(routes.frame(g, groups.list[t as usize].centroid))
                }
                _ => None,
            }
        })
        .collect()
}

/// Bounding block of each attacking regiment's target for post-charge
/// run-in (`RunBlock::ahead_of`), present wherever `run_goal` is `Some`.
/// Formed rectangular targets use their center, facing, and slot half-extents
/// padded by one slot pitch; non-rectangular or broken targets use only
/// their center (`face = Vec2::ZERO`).
fn run_blocks(groups: &Groups, run_goal: &[Option<Vec2>]) -> Vec<Option<crate::sim::soldier::RunBlock>> {
    (0..groups.list.len())
        .map(|g| {
            run_goal[g]?;
            let Some(crate::orders::Order::Attack(t)) = groups.list[g].order else { return None };
            let t = &groups.list[t as usize];
            let centre = t.centroid - t.home_bias;
            if t.shape != crate::formation::FormShape::Rect || t.state.is_broken() {
                return Some(crate::sim::soldier::RunBlock { centre, face: Vec2::ZERO, half: Vec2::ZERO });
            }
            let (files, ranks, pitch) = crate::formation::grid(t);
            let half = Vec2::new(
                (files.max(1) - 1) as f32 * 0.5 * pitch.x + pitch.x,
                (ranks.max(1) - 1) as f32 * 0.5 * pitch.y + pitch.y,
            );
            Some(crate::sim::soldier::RunBlock { centre, face: crate::formation::facing_dir(t.facing), half })
        })
        .collect()
}

/// The per-regiment state the kernel reads, snapshotted into the job,
/// plus the per-soldier flags derived from it.
fn snapshot_regiments(job: &mut TickJob, groups: &Groups, terrain: &Terrain) {
    // Per-regiment wall flag for the grid meta (same-team wall pairs pack
    // tighter in the separation); the rebuild reads it through the
    // regiment index it already carries per man.
    let group_wall: Vec<bool> = groups
        .list
        .iter()
        .map(|g| crate::formation::wall_kind(g) != 0)
        .collect();
    let group_broken: Vec<bool> = groups.list.iter().map(|g| g.state.is_broken()).collect();
    let anchors: Vec<Vec2> = groups.list.iter().map(|g| g.anchor).collect();
    // Regiments under a Move order: the order takes them out of any fight
    // (M2TW's WITHDRAW). Their men walk where they were sent,
    // pushing through what blocks them and striking only whoever stands in
    // front of them; they close on no enemy and go after none they see. A
    // regiment breaking off for a new attack target does the same on its
    // way there (orders.rs `retarget`), until its melee with the target
    // starts.
    let moving: Vec<bool> = groups
        .list
        .iter()
        .map(|g| {
            matches!(g.order, Some(crate::orders::Order::Move(_)))
                || (g.retarget && g.melee_ticks == 0)
        })
        .collect();
    // Once that melee starts, its men fight the target alone: they strike,
    // close on and go after only its men, and leave the old enemy be.
    let focus: Vec<Option<u32>> = groups
        .list
        .iter()
        .map(|g| match g.order {
            Some(crate::orders::Order::Attack(t)) if g.retarget && g.melee_ticks > 0 => Some(t),
            _ => None,
        })
        .collect();
    // Regiments in combat-watch range of an enemy (sparse-fight
    // acquisition). HOLD regiments never acquire wide: they stand their
    // ground and take what comes; moving ones go where they were sent.
    let press: Vec<bool> = groups
        .list
        .iter()
        .zip(&moving)
        .map(|(g, &m)| (g.enemy_near || g.engaged) && !g.hold && !m)
        .collect();
    // Regiments in melee: their shoved men wait for room instead of
    // threading back to their marks (a dressing block still threads).
    let engaged: Vec<bool> = groups.list.iter().map(|g| g.engaged).collect();
    // Regiments holding a contact frame (frontline.rs): their fight is
    // ahead of them, and their men never step back to dress.
    let contact: Vec<bool> = groups.list.iter().map(|g| g.contact.active).collect();
    // Where each regiment in melee has its fight, and for how long.
    let fight_point: Vec<Option<Vec2>> = groups.list.iter().map(|g| g.fight_point).collect();
    let fight_line: Vec<f32> = groups.list.iter().map(|g| g.fight_line).collect();
    // The fighting line is as wide as the block: the block's centre
    // across the facing and half its width. Only a formed regiment has
    // a facing (`form_face` below), so only it has a line with ends.
    let fight_span: Vec<Vec2> = groups
        .list
        .iter()
        .map(|g| {
            if g.shape == crate::formation::FormShape::Rect && !g.state.is_broken() {
                let across = crate::formation::facing_dir(g.facing).perp();
                let (files, _, pitch) = crate::formation::grid(g);
                Vec2::new((g.centroid - g.home_bias).dot(across), (files.max(1) - 1) as f32 * 0.5 * pitch.x)
            } else {
                Vec2::ZERO
            }
        })
        .collect();
    let melee_ticks: Vec<u32> = groups.list.iter().map(|g| g.melee_ticks).collect();

    // Hold-position leash: units of a held regiment close only the last
    // step to a swing (no chasing across open ground).
    let hold: Vec<bool> = groups.list.iter().map(|g| g.hold).collect();
    // Direction to the nearest enemy regiment (brace facing).
    let threat: Vec<Vec2> = groups.list.iter().map(|g| g.threat_dir).collect();
    // Formation facing for standing units (ZERO = no claim): a formed
    // regiment DRESSES to its ordered facing when nothing is nearer to
    // worry about — without this, units kept the yaw of their last
    // march step and a drag-ordered line stood looking sideways.
    let form_face: Vec<Vec2> = groups
        .list
        .iter()
        .map(|g| {
            if g.shape == crate::formation::FormShape::Rect && !g.state.is_broken() {
                crate::formation::facing_dir(g.facing)
            } else {
                Vec2::ZERO
            }
        })
        .collect();
    // Wall stance per regiment (0 none / 1 shieldwall / 2 spearwall):
    // slower advance, damage model tweaks in the events + apply pass.
    let wall: Vec<u8> = groups.list.iter().map(crate::formation::wall_kind).collect();
    // Charge phase: the run home (speed boost feeds the per-unit
    // SWING_CHARGE predicate too — momentum the sim can see).
    // The crash of a charge keeps the charge pace (frontline.rs).
    let charging: Vec<bool> = groups.list.iter().map(|g| g.charge.active || g.charge.crashing).collect();
    // Fatigue locomotion: tired legs are slow legs, and exhausted
    // regiments cannot sprint the charge home (MTW1 "cannot run or
    // charge"; fleeing men tire too — pursuit catches them).
    let fat_speed: Vec<f32> = groups
        .list
        .iter()
        .map(|g| crate::fatigue::speed_mult(g.fatigue))
        .collect();
    let fat_nocharge: Vec<bool> = groups
        .list
        .iter()
        .map(|g| crate::fatigue::cannot_charge(g.fatigue))
        .collect();
    let bounds_min = terrain.min() + 4.0;
    let bounds_max = terrain.max() - 4.0;
    // Spear-line hazard global gate: marching speed exceeds the charge
    // threshold, so without this every mover in a 200k battle would pay
    // the wider scan hunting for spearwalls that do not exist. Per team:
    // does the ENEMY side field a braced spearwall at all this tick?
    let faces_spearwall: [bool; 2] = [0u8, 1u8].map(|t| {
        groups
            .list
            .iter()
            .any(|g| g.team != t && g.count > 0 && crate::formation::wall_kind(g) == 2)
    });
    // The spear-line hazard reads the SPEARMAN's facing from the
    // charger's side of the scan: the shared yaw column at the tick's
    // start serves as that read-only snapshot.
    job.bounds_min = bounds_min;
    job.bounds_max = bounds_max;
    job.faces_spearwall = faces_spearwall;
    job.anchors = anchors;
    job.reg_broken = group_broken;
    job.press = press;
    job.moving = moving;
    job.passing = groups.list.iter().map(|g| g.passing).collect();
    job.stance = groups.list.iter().map(stance_of).collect();
    job.focus = focus;
    job.engaged = engaged;
    job.contact = contact;
    job.fight_point = fight_point;
    job.fight_line = fight_line;
    job.fight_span = fight_span;
    job.melee_ticks = melee_ticks;
    job.hold = hold;
    job.threat = threat;
    job.form_face = form_face;
    job.wall = wall;
    job.group_wall = group_wall;
    job.charging = charging;
    job.fat_speed = fat_speed;
    job.fat_nocharge = fat_nocharge;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formation::{choose_open, facing_of, least_open_growth, FormShape, OPEN_ROOM_MAX};
    use crate::terrain::{build_terrain, MapKind, CELL};

    /// 200 archers in 50 files by 4 ranks at the field's pitch, facing
    /// +z, its men about `centroid`.
    fn holder(anchor: Vec2, centroid: Vec2) -> GroupData {
        let mut gd = GroupData::new(0, crate::unit_types::KIND_ARCHER, anchor, 200);
        gd.shape = FormShape::Rect;
        gd.files = 50;
        gd.facing = facing_of(Vec2::Y);
        gd.centroid = centroid;
        gd
    }

    fn one(gd: GroupData) -> Groups {
        Groups { list: vec![gd] }
    }

    /// An archer regiment's firing place stands a fifth of the reach the
    /// range test reads inside that range, against a target that stands
    /// and against one going away at a walk, a run and a rout's pace: the
    /// halt there never stands at the range's edge.
    #[test]
    fn the_firing_place_stands_inside_the_range_at_any_target_speed() {
        let terrain = build_terrain(MapKind::Grassland);
        let g = holder(Vec2::ZERO, Vec2::ZERO);
        let mut t = GroupData::new(1, crate::unit_types::KIND_HEAVY, Vec2::new(0.0, 300.0), 200);
        t.shape = FormShape::Rect;
        t.files = 50;
        t.facing = facing_of(Vec2::Y);
        t.centroid = Vec2::new(0.0, 300.0);
        for away in [0.0f32, 2.0, 4.0, 7.5] {
            let t_vel = Vec2::new(0.0, away);
            let place = firing_place(&g, &t, t_vel, &terrain);
            let gap = rect_gap(&crate::formation::block_rect_at(&g, place), &crate::formation::block_rect(&t));
            let reach = bow_reach_toward(&g, place, &t, t_vel, &terrain);
            assert!(frame_in_bow_range(&g, place, &t, t_vel, &terrain), "in range at {away} m/s");
            assert!(
                (reach - gap - (1.0 - CLOSE_IN) * reach).abs() < 0.05 * reach,
                "target going away at {away} m/s: gap {gap} m of a reach of {reach} m"
            );
        }
        // A target coming on leaves the place where a standing one has it.
        let still = firing_place(&g, &t, Vec2::ZERO, &terrain);
        assert_eq!(firing_place(&g, &t, Vec2::new(0.0, -4.0), &terrain), still);
    }

    /// Two enemy blocks in range, neither in melee: archers shooting at
    /// will shoot the nearer and may shoot the other; archers ordered to
    /// attack the nearer shoot that one only.
    #[test]
    fn an_ordered_target_is_the_only_block_its_archers_shoot() {
        let terrain = build_terrain(MapKind::Grassland);
        let enemy = |at: Vec2| {
            let mut e = GroupData::new(1, crate::unit_types::KIND_HEAVY, at, 200);
            e.shape = FormShape::Rect;
            e.files = 50;
            e.facing = facing_of(-Vec2::Y);
            e.centroid = at;
            e.floor = terrain.height_at(at.x, at.y);
            e
        };
        let tracks = crate::arrows::RegTracks::default();
        let shoot = |ordered: bool| {
            let mut archers = holder(Vec2::ZERO, Vec2::ZERO);
            archers.floor = terrain.height_at(0.0, 0.0);
            if ordered {
                archers.order = Some(crate::orders::Order::Attack(1));
                archers.standoff.active = true;
            }
            // Two wide lines straight ahead, 60 m and 105 m off, both in
            // range.
            let gl = Groups { list: vec![archers, enemy(Vec2::new(0.0, 60.0)), enemy(Vec2::new(0.0, 105.0))] };
            let (mut scan, mut search_in, mut others) = (ArcherScan::default(), Vec::new(), Vec::new());
            let s = bows_target(&gl, 0, &tracks, (&terrain, None), false, &|_: u32| false, &mut scan, &mut search_in, &mut others, 0);
            (s.map(|s| s.t), others.iter().map(|&(b, _)| b).collect::<Vec<u32>>())
        };
        assert_eq!(shoot(false), (Some(1), vec![2]), "at will: the nearer block, the other as well");
        assert_eq!(shoot(true), (Some(1), vec![]), "ordered: the ordered block only");
    }

    /// One archer regiment of four men (indices 0 to 3) with arrows, its
    /// fire solution on its enemy (regiment 1, men 4 to 7), and the
    /// columns `mark_firing` reads, with nobody drawing.
    struct Bowmen {
        groups: Groups,
        shoot_at: Vec<Option<ShootAt>>,
        runs: Vec<Vec<(u32, u32)>>,
        swing: Vec<u8>,
        death_t: Vec<u8>,
    }

    impl Bowmen {
        fn new() -> Self {
            let mut archers = holder(Vec2::ZERO, Vec2::ZERO);
            (archers.count, archers.ammo_left) = (4, 40);
            let enemy = GroupData::new(1, crate::unit_types::KIND_HEAVY, Vec2::new(0.0, 60.0), 4);
            let at = ShootAt { c: Vec2::new(0.0, 60.0), vel: Vec2::ZERO, r: 5.0, t: 1, search: false };
            Self {
                groups: Groups { list: vec![archers, enemy] },
                shoot_at: vec![Some(at), None],
                runs: vec![vec![(0, 4)], vec![(4, 8)]],
                swing: vec![crate::units::SWING_READY | crate::units::SWING_RANGED; 8],
                death_t: vec![0; 8],
            }
        }

        /// One tick's `mark_firing`, with an arrow loosed by a man of
        /// regiment 0 when `loose`; the regiment's mark after it.
        fn mark(&mut self, loose: bool) -> bool {
            let spawn = crate::arrows::ArrowSpawn { pos: Vec3::ZERO, vel: Vec3::Y, team: 0, group: 0, shooter: 0, lob: false, unseen: false };
            let spawns = if loose { vec![vec![spawn]] } else { Vec::new() };
            mark_firing(&mut self.groups, &self.shoot_at, &spawns, &self.runs, &self.swing, &self.death_t);
            self.groups.list[0].firing
        }
    }

    /// A regiment with a fire solution, arrows and men whose men neither
    /// draw nor loose shows no firing mark.
    #[test]
    fn a_unit_with_a_fire_solution_that_shoots_nothing_shows_no_firing_mark() {
        let mut b = Bowmen::new();
        b.groups.list[0].firing = true;
        assert!(!b.mark(false));
        assert_eq!(b.groups.list[0].firing_hold, 0);
    }

    /// A living man drawing his bow puts the mark up on that tick; his
    /// draw ending with no arrow takes it down on the next. A melee
    /// wind-up, a dead man mid-draw and a man of another regiment do not
    /// count.
    #[test]
    fn a_man_drawing_his_bow_shows_the_firing_mark_while_he_draws() {
        use crate::units::{SWING_RANGED, SWING_RECOVER, SWING_WINDUP};
        let mut b = Bowmen::new();
        b.swing[2] = SWING_WINDUP | SWING_RANGED;
        assert!(b.mark(false), "drawing");
        b.swing[2] = SWING_RECOVER | SWING_RANGED;
        assert!(!b.mark(false), "the draw cancelled with no arrow");
        b.swing[2] = SWING_WINDUP;
        assert!(!b.mark(false), "a melee wind-up");
        (b.swing[2], b.death_t[2]) = (SWING_WINDUP | SWING_RANGED, 40);
        assert!(!b.mark(false), "a dead man mid-draw");
        b.swing[5] = SWING_WINDUP | SWING_RANGED;
        assert!(!b.mark(false), "a man of another regiment drawing");
    }

    /// An arrow loosed puts the mark up for `firing_hold` calls, the
    /// loosing tick's included, with nobody drawing after it; a man
    /// drawing when the hold runs out keeps it up.
    #[test]
    fn a_loosed_arrow_holds_the_firing_mark_for_one_bow_cycle() {
        use crate::units::{SWING_RANGED, SWING_WINDUP};
        let hold = firing_hold(crate::unit_types::KIND_ARCHER);
        assert_eq!(hold, crate::unit_types::missile::RELOAD_TICKS as u16 + crate::unit_types::missile::DRAW_TICKS as u16 + 30);
        for drawing_at_end in [false, true] {
            let mut b = Bowmen::new();
            assert!(b.mark(true), "the loosing tick");
            for call in 1..hold {
                assert!(b.mark(false), "call {call} of the hold");
            }
            if drawing_at_end {
                b.swing[1] = SWING_WINDUP | SWING_RANGED;
            }
            assert_eq!(b.mark(false), drawing_at_end, "the call after the hold, drawing {drawing_at_end}");
            assert_eq!(b.groups.list[0].firing_hold, 0);
        }
    }

    /// During a hold, no fire solution, no arrows, a break or no men
    /// each take the mark down on that tick and clear the hold: with the
    /// fire solution back on the next tick and nobody drawing it stays
    /// down.
    #[test]
    fn the_firing_mark_goes_down_at_once_when_the_unit_cannot_shoot() {
        for case in ["no fire solution", "no arrows", "broken", "no men"] {
            let mut b = Bowmen::new();
            b.mark(true);
            assert!(b.mark(false) && b.groups.list[0].firing_hold > 0, "{case}: in the hold");
            let gd = &mut b.groups.list[0];
            let kept = (gd.ammo_left, gd.count, gd.state);
            match case {
                "no fire solution" => b.shoot_at[0] = None,
                "no arrows" => gd.ammo_left = 0,
                "broken" => gd.state = crate::orders::RegState::Routing { since: 3 },
                _ => gd.count = 0,
            }
            assert!(!b.mark(false) && b.groups.list[0].firing_hold == 0, "{case}: down");
            let fresh = Bowmen::new();
            b.shoot_at = fresh.shoot_at;
            let gd = &mut b.groups.list[0];
            (gd.ammo_left, gd.count, gd.state) = kept;
            assert!(!b.mark(false), "{case}: stays down with the fire solution back");
        }
    }

    /// A break and a wipe-out take the firing mark and its hold down.
    #[test]
    fn a_break_and_a_wipeout_clear_the_firing_mark() {
        for wipeout in [false, true] {
            let mut b = Bowmen::new();
            b.mark(true);
            let gd = &mut b.groups.list[0];
            assert!(gd.firing && gd.firing_hold > 0);
            if wipeout { gd.on_wipeout() } else { gd.on_break(9) }
            assert!(!gd.firing && gd.firing_hold == 0, "wipe-out {wipeout}");
        }
    }

    /// An enemy block at the foot of the wall below archers on its walk
    /// is not on their level, pressed against the face or not; one that
    /// has climbed onto the walk is.
    #[test]
    fn the_knife_counts_an_enemy_on_the_walk_not_one_at_its_foot() {
        let terrain = build_terrain(MapKind::WallDebug);
        let z = crate::town_layout::WALL_Z;
        let mut archers = holder(Vec2::new(120.0, z), Vec2::new(120.0, z));
        archers.floor = terrain.height_at(120.0, z);
        let enemy = |at: Vec2, men: usize, files: u32| {
            let mut e = GroupData::new(1, crate::unit_types::KIND_HEAVY, at, men);
            e.shape = FormShape::Rect;
            e.files = files;
            e.facing = facing_of(-Vec2::Y);
            e.centroid = at;
            // Its men stand on the ground at its centre, below the wall's
            // face where a block pressed against it reaches into the wall.
            e.floor = terrain.ground_at(at.x, at.y);
            e
        };
        for foot in [z + 18.0, z + 13.0, z + 11.0] {
            let e = enemy(Vec2::new(120.0, foot), 300, 26);
            assert!(!on_level_of(&terrain, &archers, &e), "an enemy about z = {foot} at the foot counts");
        }
        let mut e = enemy(Vec2::new(100.0, z), 20, 10);
        e.floor = terrain.height_at(100.0, z);
        assert!(on_level_of(&terrain, &archers, &e), "an enemy on the walk does not count");
    }

    /// A man at the foot of the wall below archers on its walk is clear of
    /// their block, however near it on the map; a man on the walk beside
    /// them is not, nor is one near a friendly block on the ground.
    #[test]
    fn a_block_on_the_wall_is_not_near_a_man_at_its_foot() {
        let terrain = build_terrain(MapKind::WallDebug);
        let z = crate::town_layout::WALL_Z;
        let mut archers = holder(Vec2::new(120.0, z), Vec2::new(120.0, z));
        archers.floor = terrain.height_at(120.0, z);
        let mut e = GroupData::new(1, crate::unit_types::KIND_HEAVY, Vec2::new(120.0, z + 15.0), 300);
        e.shape = FormShape::Rect;
        e.files = 26;
        e.facing = facing_of(-Vec2::Y);
        e.centroid = Vec2::new(120.0, z + 15.0);
        let mut friend = GroupData::new(0, crate::unit_types::KIND_HEAVY, Vec2::new(120.0, z + 32.0), 200);
        friend.shape = FormShape::Rect;
        friend.files = 20;
        friend.facing = facing_of(-Vec2::Y);
        friend.centroid = Vec2::new(120.0, z + 32.0);
        e.floor = terrain.height_at(120.0, z + 15.0);
        friend.floor = terrain.height_at(120.0, z + 32.0);
        let groups = Groups { list: vec![archers, e, friend] };
        let near = clear_blocks_near(&groups, &terrain, &[false, true, false], Vec::new(), 0);
        assert_eq!(near[1].len(), 2, "both blocks of the shooters' side are within reach on the map");
        let (r, half) = (clear_reach(), crate::unit_types::half_height(crate::unit_types::KIND_HEAVY as usize));
        let at_foot = Vec2::new(120.0, z + 6.0);
        let ground = terrain.height_at(at_foot.x, at_foot.y);
        assert!(near[1][0].clears(at_foot, ground, half, r), "the archers' block on the walk is near a man at its foot");
        assert!(!near[1][0].clears(at_foot, ground + crate::town_layout::WALK, half, r), "a man on the walk's level is clear");
        let by_friend = Vec2::new(120.0, z + 22.0);
        assert!(!near[1][1].clears(by_friend, terrain.height_at(by_friend.x, by_friend.y), half, r));
    }

    /// The loft test reads a tower's garrison as the disc of its drum at the
    /// roof's floor, which every man of it on the roof stands on and inside,
    /// and its men at the loops stand a storey below.
    #[test]
    fn a_garrisons_loft_block_is_its_drums_roof() {
        let terrain = build_terrain(MapKind::WallDebug);
        let towers = terrain.fine().expect("the wall's fine ground").towers();
        let (mut units, mut groups) = (Units::default(), Groups { list: Vec::new() });
        crate::garrison::spawn(&mut units, &terrain, &mut groups);
        assert_eq!(groups.list.len(), towers.len());
        let blocks = loft_blocks(&groups, &terrain);
        for (g, t) in towers.iter().enumerate() {
            let b = blocks[crate::garrison::DEFENDER as usize][g];
            assert_eq!((b.group, b.rect.centre, b.rect.fwd, b.rect.half_w, b.rect.half_d), (g as u32, t.centre, Vec2::ZERO, t.radius, t.radius));
            let hold = groups.list[g].garrison.as_ref().expect("a garrison");
            let (up, down): (Vec<&Vec3>, Vec<&Vec3>) = hold.posts.iter().chain(&hold.reserve).partition(|p| (p.y - b.floor).abs() < 0.1);
            assert_eq!(down.len(), t.loops.len(), "drum {g}: men off the roof");
            assert!(down.iter().all(|p| p.y < b.floor - b.head), "drum {g}: the men at the loops");
            assert!(up.iter().all(|p| b.rect.distance(p.xz()) == 0.0), "drum {g}: the men on the roof");
        }
    }

    /// The clear test reads a tower's garrison as the loft test does: the
    /// disc of its drum at the roof's floor, also with its roof men dead and
    /// its floor and centroid those of the men at the loops. A man on the
    /// walk beside the drum is clear of it and a man on the roof is not, and
    /// an enemy block near the disc lists it though the garrison's formation
    /// about the loop men's centroid stands farther off than a shaft's reach.
    #[test]
    fn a_garrisons_clear_block_is_its_drums_roof() {
        let terrain = build_terrain(MapKind::WallDebug);
        let t = &terrain.fine().expect("the wall's fine ground").towers()[0];
        let (mut units, mut groups) = (Units::default(), Groups { list: Vec::new() });
        crate::garrison::spawn(&mut units, &terrain, &mut groups);
        groups.list.truncate(1);
        let n = t.loops.len();
        let hold = &mut groups.list[0];
        hold.count = n;
        hold.floor = t.loops.iter().map(|p| p.y).sum::<f32>() / n as f32;
        hold.centroid = t.loops.iter().map(|p| p.xz()).sum::<Vec2>() / n as f32;
        let r = clear_reach();
        let u = Vec2::Y;
        let mut e = GroupData::new(1, crate::unit_types::KIND_HEAVY, t.centre, 100);
        e.shape = FormShape::Rect;
        e.files = 20;
        e.facing = facing_of(-u);
        e.centroid = t.centre + u * (t.radius + crate::formation::block_rect(&e).reach_along(-u) + r - 1.0);
        e.floor = terrain.height_at(e.centroid.x, e.centroid.y);
        let disc = crate::formation::BlockRect { centre: t.centre, fwd: Vec2::ZERO, half_w: t.radius, half_d: t.radius };
        let e_rect = crate::formation::block_rect(&e);
        assert!((rect_gap(&disc, &e_rect) - (r - 1.0)).abs() < 1e-3, "the enemy block a metre inside a shaft's reach of the disc");
        assert!(rect_gap(&crate::formation::block_rect(&groups.list[0]), &e_rect) > r, "and beyond it from the formation");
        groups.list.push(e);
        let near = clear_blocks_near(&groups, &terrain, &[false, true], Vec::new(), 0);
        assert_eq!(near[1].len(), 1, "the garrison is near the enemy block");
        let c = near[1][0];
        assert_eq!((c.rect.centre, c.rect.fwd, c.rect.half_w, c.rect.half_d), (t.centre, Vec2::ZERO, t.radius, t.radius));
        let (half, hold_half) = (crate::unit_types::half_height(crate::unit_types::KIND_HEAVY as usize), crate::unit_types::half_height(crate::unit_types::KIND_ARCHER as usize));
        assert_eq!(c.level, Some((t.roof, hold_half)));
        let door = t.doors[0];
        let on_walk = door.xz() + (door.xz() - t.centre).normalize() * 1.0;
        assert!(c.rect.distance(on_walk) <= r, "the man on the walk stands within a shaft's reach of the drum");
        assert!(!crate::sim::soldier::levels_apart(door.y - groups.list[0].floor, half, hold_half), "on the loop men's level");
        assert!(c.clears(on_walk, door.y, half, r), "a man on the walk beside the drum is clear of it");
        assert!(!c.clears(t.roof_places[0].at.xz(), t.roof, half, r), "a man on the roof is not");
    }

    /// On the wall walk the block stands six ranks deep at the lane's
    /// pitch, its front face on the parapet and its rear face at the
    /// kerb: no layout that grows the block fits, wherever its men are.
    #[test]
    fn a_holder_on_the_walk_has_no_room_to_open() {
        let terrain = build_terrain(MapKind::WallDebug);
        let lane = crate::town_layout::walk_lane(terrain.body_radius());
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let anchor = Vec2::new(20.9, lane.across.1 - 2.0 * pitch.y);
        for centroid in [Vec2::new(30.0, -145.0), anchor] {
            let mut gd = holder(anchor, centroid);
            (gd.files, gd.lane.active) = (40, true);
            let groups = one(gd);
            let (front, back) = room_around(&groups, &terrain, 0);
            assert!(front == 0.0 && back <= 1.0, "the room with the men about {centroid}: {front} m ahead, {back} m behind");
            let gd = &groups.list[0];
            // Lanes along its facing, and across it for a friend from the
            // side, as the crossing scene's is.
            for across in [false, true] {
                assert!(least_open_growth(gd, false, across).is_none(), "lanes across: {across}");
                assert!(choose_open(gd, false, across, front, back).is_none(), "lanes across: {across}");
                // Not even into all the room there could be.
                assert!(choose_open(gd, false, across, OPEN_ROOM_MAX, OPEN_ROOM_MAX).is_none());
            }
        }
    }

    /// Far from the wall the ground is open: the room is all there is and
    /// the plan is the one the full room gives.
    #[test]
    fn a_holder_on_open_ground_has_the_whole_room() {
        let terrain = build_terrain(MapKind::WallDebug);
        let anchor = Vec2::new(0.0, 150.0);
        let mut z = anchor.y - 80.0;
        while z <= anchor.y + 80.0 {
            let mut x = anchor.x - 80.0;
            while x <= anchor.x + 80.0 {
                assert!(!terrain.blocked_at(x, z), "blocked at ({x}, {z})");
                x += CELL;
            }
            z += CELL;
        }
        let groups = one(holder(anchor, anchor));
        let (front, back) = room_around(&groups, &terrain, 0);
        assert_eq!((front, back), (OPEN_ROOM_MAX, OPEN_ROOM_MAX));
        let gd = &groups.list[0];
        let o = choose_open(gd, false, false, front, back).expect("a plan");
        let want = choose_open(gd, false, false, OPEN_ROOM_MAX, OPEN_ROOM_MAX).expect("a plan");
        assert_eq!((o.files, o.sep, o.pitch, o.across), (want.files, want.sep, want.pitch, want.across));
        assert_eq!((o.front, o.back, o.closed_anchor), (want.front, want.back, want.closed_anchor));
        // The fewest files to a group: one, the 5.6 m it adds split evenly
        // front and back.
        assert_eq!(o.files, 1);
        assert!((o.front - 2.8).abs() < 1e-4 && (o.back - 2.8).abs() < 1e-4);
    }

    /// Where no ground blocks, the room is the other regiments' alone: a
    /// block 5 m behind leaves 5 m behind.
    #[test]
    fn on_open_maps_the_room_is_the_other_regiments() {
        let terrain = build_terrain(MapKind::Grassland);
        assert!(!terrain.kind.has_blocked_ground());
        let mut groups = one(holder(Vec2::ZERO, Vec2::ZERO));
        let rect = crate::formation::block_rect_at(&groups.list[0], Vec2::ZERO);
        assert_eq!(room_around(&groups, &terrain, 0), units_room(&groups, 0, &rect));
        assert_eq!(room_around(&groups, &terrain, 0), (OPEN_ROOM_MAX, OPEN_ROOM_MAX));
        let mut other = GroupData::new(0, crate::unit_types::KIND_HEAVY, Vec2::ZERO, 100);
        other.shape = FormShape::Rect;
        other.files = 20;
        other.facing = facing_of(Vec2::Y);
        let reach = crate::formation::block_rect_at(&other, Vec2::ZERO).half_d;
        other.centroid = Vec2::new(0.0, -(rect.half_d + 5.0 + reach));
        groups.list.push(other);
        let (front, back) = room_around(&groups, &terrain, 0);
        assert_eq!((front, back), units_room(&groups, 0, &rect));
        assert_eq!(front, OPEN_ROOM_MAX);
        assert!((back - 5.0).abs() < 1e-4, "the room behind is {back}");
    }
    /// Archers in skirmish mode on a run to `to`, their own Move order to
    /// `own` parked.
    fn on_a_run(to: Vec2, own: Vec2) -> GroupData {
        let mut gd = holder(Vec2::ZERO, Vec2::new(3.0, -8.0));
        gd.skirmish.active = true;
        gd.skirmish.saved = Some(crate::orders::Order::Move(own));
        gd.order = Some(crate::orders::Order::Move(to));
        gd.auto_order = true;
        gd
    }

    /// The skirmish pass on tick 0, when regiment 0's look is due, with
    /// nobody on the wall.
    fn react(groups: &mut Groups, terrain: &Terrain) {
        let on_wall = vec![false; groups.list.len()];
        skirmish_reactions(groups, &crate::arrows::RegTracks::default(), terrain, None, &on_wall, 0);
    }

    /// A steady regiment whose run ends gets its own order back. One that
    /// breaks on its run gets none, routing or rallied, and rallies where
    /// its rout ended.
    #[test]
    fn archers_that_break_on_a_skirmish_run_get_no_order_back() {
        use crate::orders::{Order, RegState};
        let terrain = build_terrain(MapKind::Grassland);
        let (to, own) = (Vec2::new(0.0, -90.0), Vec2::new(0.0, 250.0));
        let mut steady = one(on_a_run(to, own));
        react(&mut steady, &terrain);
        assert!(steady.list[0].order == Some(Order::Move(own)), "with no enemy near the run ends and its own order is back");

        let mut groups = one(on_a_run(to, own));
        groups.list[0].on_break(7);
        react(&mut groups, &terrain);
        let gd = &groups.list[0];
        assert!(gd.state == RegState::Routing { since: 7 });
        assert!(gd.order.is_none() && gd.skirmish.saved.is_none() && !gd.skirmish.active, "routing: no order, nothing parked");
        assert!(gd.skirmish.mode, "skirmish mode stays on");
        // The rout carries it 60 m back before it rallies.
        groups.list[0].centroid = Vec2::new(3.0, -68.0);
        groups.list[0].on_rally();
        react(&mut groups, &terrain);
        let gd = &groups.list[0];
        assert!(gd.order.is_none(), "rallied: no order");
        assert_eq!(gd.anchor, gd.centroid);
        assert!(gd.reform);

        // A broken regiment that kept a run and a parked order: the end of
        // the run hands nothing back and leaves its frame alone.
        let mut gd = on_a_run(to, own);
        (gd.state, gd.order) = (RegState::Shattered, None);
        end_skirmish(&mut gd);
        assert!(gd.order.is_none() && gd.skirmish.saved.is_none() && !gd.skirmish.active);
        assert_eq!(gd.anchor, Vec2::ZERO);
        assert!(!gd.reform);
    }

    /// Archers halted on a skirmish run stand where they are: the order
    /// the run parked does not come back when the run would have ended.
    #[test]
    fn archers_halted_on_a_skirmish_run_keep_no_order() {
        let terrain = build_terrain(MapKind::Grassland);
        let mut groups = one(on_a_run(Vec2::new(0.0, -90.0), Vec2::new(0.0, 250.0)));
        crate::orders::halt_regiment(&mut groups.list[0]);
        let gd = &groups.list[0];
        assert!(gd.order.is_none() && gd.skirmish.saved.is_none() && !gd.skirmish.active && !gd.auto_order);
        assert_eq!(gd.anchor, gd.centroid);
        react(&mut groups, &terrain);
        let gd = &groups.list[0];
        assert!(gd.order.is_none() && gd.skirmish.saved.is_none() && !gd.skirmish.active);
        assert!(gd.skirmish.mode, "skirmish mode stays on");
    }

    /// Archers on the wall told to shoot, their men 5 m along the walk
    /// from their frame: in their spots on the walk they keep the frame at
    /// the spots' origin; with no spots the frame goes to where they stand.
    #[test]
    fn archers_in_their_spots_on_the_walk_keep_their_frame_when_told_to_shoot() {
        let terrain = build_terrain(MapKind::WallDebug);
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let stand = |spots: bool, active_lane: bool| {
            let mut archers = holder(at, at + Vec2::new(5.0, 0.0));
            archers.order = Some(crate::orders::Order::Attack(1));
            archers.lane.active = active_lane;
            archers.facing = crate::formation::walk_facing();
            if spots {
                let kind = crate::unit_types::KIND_ARCHER;
                let spacing = crate::formation::FormSpacing::Normal;
                let pitch = crate::formation::lane_pitch(spacing, kind);
                let offs = crate::formation::slot_offsets(200, 50, pitch, crate::formation::lane_stagger(spacing, kind));
                let u0 = crate::town_layout::lane_u(at.x) - 24.5 * pitch.x;
                archers.lane.walk = Some(crate::formation::WalkSpots::new(at, offs, u0, spacing, kind));
            }
            let out = at + Vec2::new(0.0, 80.0);
            let mut enemy = GroupData::new(1, crate::unit_types::KIND_HEAVY, out, 200);
            (enemy.shape, enemy.files, enemy.facing, enemy.centroid) = (FormShape::Rect, 50, facing_of(-Vec2::Y), out);
            let mut groups = Groups { list: vec![archers, enemy] };
            stand_off(&mut groups, 0, &crate::arrows::RegTracks::default(), &terrain, true);
            groups.list.swap_remove(0)
        };
        let in_spots = stand(true, true);
        assert!(in_spots.standoff.active && in_spots.standoff.target == Some(1));
        assert_eq!(in_spots.anchor, in_spots.lane.walk.as_ref().expect("spots").at);
        let loose = stand(false, true);
        assert!(loose.standoff.active);
        assert_eq!(loose.anchor, loose.centroid);
        let stale_spots = stand(true, false);
        assert_eq!(stale_spots.anchor, stale_spots.centroid, "spots off the lane do not hold the frame");
    }

    /// Archers backed up near the curtain wall with an enemy block closing
    /// on them from the plain never pick a retreat point toward the enemy,
    /// and stand and shoot (`None`) when boxed close against the wall.
    #[test]
    fn cornered_archers_by_the_wall_never_retreat_into_the_enemy() {
        use crate::town_layout::{WALK, WALL_HALF, WALL_Z};
        let terrain = build_terrain(MapKind::WallDebug);
        let nav = crate::nav::NavGrid::build(&terrain).expect("a wall map has a grid");
        // 25 m out from the wall, enemy 45 m further out: a shorter retreat
        // away from the enemy stays in the away hemisphere.
        let archers_at = Vec2::new(-105.0, WALL_Z + WALL_HALF + 25.0);
        let enemy_at = archers_at + Vec2::new(0.0, 45.0);
        let make = |a_pos: Vec2, foes: &[Vec2]| {
            let mut archers = GroupData::new(0, crate::unit_types::KIND_ARCHER, a_pos, 100);
            archers.centroid = a_pos;
            archers.floor = terrain.height_at(a_pos.x, a_pos.y);
            let mut list = vec![archers];
            for &f_pos in foes {
                let mut e = GroupData::new(1, crate::unit_types::KIND_HEAVY, f_pos, 200);
                e.centroid = f_pos;
                e.floor = terrain.height_at(f_pos.x, f_pos.y);
                list.push(e);
            }
            Groups { list }
        };
        let groups = make(archers_at, &[enemy_at]);
        if let Some(dest) = retreat_point(&groups, 0, &crate::arrows::RegTracks::default(), &terrain, Some(&nav)) {
            assert!(
                (dest - archers_at).dot(archers_at - enemy_at) >= 0.0,
                "retreat {dest} went toward enemy {enemy_at} from {archers_at}"
            );
        }
        // Boxed 4 m out from the wall with enemies in front and on both
        // flanks: no clear retreat away exists, so they stand and shoot.
        let boxed = Vec2::new(-105.0, WALL_Z + WALL_HALF + 4.0);
        let groups = make(boxed, &[boxed + Vec2::new(0.0, 20.0), boxed + Vec2::new(-20.0, 8.0), boxed + Vec2::new(20.0, 8.0)]);
        assert_eq!(retreat_point(&groups, 0, &crate::arrows::RegTracks::default(), &terrain, Some(&nav)), None);

        // An overhanging block on the walk above cannot be walked straight
        // to from a block on the ground below (`walks_to`).
        let mut on_walk = GroupData::new(0, crate::unit_types::KIND_ARCHER, Vec2::new(-105.0, WALL_Z), 200);
        (on_walk.shape, on_walk.files, on_walk.facing) = (FormShape::Rect, 20, crate::formation::walk_facing());
        on_walk.centroid = Vec2::new(-105.0, WALL_Z);
        on_walk.floor = terrain.ground_at(-105.0, WALL_Z) + WALK;
        on_walk.over = WALK;
        let mut below = GroupData::new(1, crate::unit_types::KIND_HEAVY, Vec2::new(-105.0, WALL_Z + WALL_HALF + 2.0), 200);
        (below.shape, below.files, below.facing) = (FormShape::Rect, 20, facing_of(-Vec2::Y));
        below.centroid = below.anchor;
        below.floor = terrain.ground_at(below.centroid.x, below.centroid.y);
        below.over = 0.0;
        assert!(!walks_to(Some(&nav), &below, &on_walk));
        assert!(!walks_to(Some(&nav), &on_walk, &below));
    }
}
