//! The battle simulation's fixed tick. Soldiers are rows in the `Units`
//! columns, never entities. Each tick is a self-contained job (job.rs):
//! the main thread shares the world's columns into it and kicks it, a
//! dedicated worker thread rebuilds the collision grid and runs every
//! soldier through his stages (soldier/) in parallel chunks, and the
//! next fixed tick takes the result, installs its columns and applies
//! the landed swings in order (damage.rs). Behavior lives in the soldier
//! stages; this file is the plumbing between the frame and the job.
//!
//! The rule of the fixed tick on the main thread: it does per-regiment
//! work and swaps, never a loop over the army. Whatever the frame needs
//! per soldier (the density field, the regiment runs, this tick's dead)
//! the job computes on the pool and hands over as a product.

use bevy::prelude::*;
use std::time::Instant;

use crate::frontline::InfluenceField;
use crate::orders::Groups;
use crate::spatial::SpatialGrid;
use crate::terrain::Terrain;
use crate::units::Units;

pub mod contact_viz;
pub mod damage;
mod diag;
#[cfg(test)]
pub(crate) use diag::state_hash_value;
pub mod job;
pub mod route;
pub mod soldier;

use damage::{DamageBuffers, DirTestStats};
use job::{prepare_tick, regiment_runs, TickJob, CHUNK};

/// Each regiment's men as index ranges in index order, valid for the
/// column layout the fixed tick starts with (before this tick's death
/// sweep). Built by the job from its shared regiment column, or on the
/// main thread when no job was taken. Consumers walk a regiment's runs
/// instead of scanning the army.
#[derive(Resource, Default)]
pub struct RegimentRuns {
    pub runs: Vec<Vec<(u32, u32)>>,
    /// The taken job's sums per regiment (frontline.rs `update_groups`),
    /// the inputs it took them with, and whether they hold for this tick:
    /// a job was taken and no write copied a column they read.
    pub(crate) job_sums: Vec<crate::frontline::RegimentSums>,
    pub(crate) job_inputs: crate::frontline::SumInputs,
    pub(crate) job_sums_valid: bool,
}

impl RegimentRuns {
    /// The index ranges of regiment `g` (empty for an unknown regiment).
    pub fn of(&self, g: usize) -> &[(u32, u32)] {
        self.runs.get(g).map_or(&[], |r| &r[..])
    }
}

#[derive(Resource)]
pub struct CombatScale(pub f32);

impl Default for CombatScale {
    fn default() -> Self {
        Self(crate::util::env_or("FL_COMBAT_SCALE", 1.0))
    }
}

#[derive(Resource, Default)]
pub struct SimStats {
    pub grid_ms: f32,
    pub step_ms: f32,
    /// Density splat + blur + contour (frontline.rs), per tick.
    pub field_ms: f32,
    /// Last neighbour audit's cost in the tick job (runs every 2 s).
    pub audit_ms: f32,
    /// Landed-swing events this tick (damage apply pass).
    pub events: usize,
    /// Mean per-tick displacement in meters (audit cadence). The twitch
    /// metric: a static line should sit near zero, a marching unit ~0.3.
    pub move_avg: f32,
    /// Smallest nearest-neighbor distance across all units (sampled every
    /// couple of seconds). Cube width is 0.62 — below that means overlap.
    pub nn_min: f32,
    pub nn_avg: f32,
    /// FL_LOG_STEP accumulators over the current 150-tick window.
    log_step_sum: f64,
    log_grid_sum: f64,
    log_step_n: u32,
}

/// Debug gizmo master toggle (G).
#[derive(Resource)]
pub struct DebugViz(pub bool);

pub struct SimPlugin;

impl Plugin for SimPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SimStats>()
            .init_resource::<CombatScale>()
            .init_resource::<DamageBuffers>()
            .init_resource::<DirTestStats>()
            .init_resource::<SpatialGrid>()
            .init_resource::<TickPipeline>()
            .init_resource::<SharedTerrain>()
            .init_resource::<RegimentRuns>()
            .init_resource::<route::Routes>()
            .add_systems(
                FixedUpdate,
                (
                    (refresh_shared_terrain, take_tick, step_sim).chain(),
                    route::update_routes.after(crate::orders::clear_arrived_orders),
                    kick_tick.after(route::update_routes),
                )
                    .in_set(crate::game_state::SimSet),
            );
    }
}

/// The sim's debug drawing: the debug gizmos' toggle, the routes and the
/// contact view.
pub struct SimViewPlugin;

impl Plugin for SimViewPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(DebugViz(crate::settings::env_switch("FL_DEBUG_VIZ", true)))
            .init_resource::<contact_viz::ContactViz>()
            .add_systems(
                Update,
                (
                    toggle_debug_viz,
                    route::draw_routes,
                    contact_viz::toggle_contact_viz
                        .run_if(in_state(crate::game_state::GameState::Battle)),
                    contact_viz::draw_contact_viz,
                ),
            );
    }
}

/// Dedicated OS thread that runs tick jobs. NOT a bevy task: a system
/// that parks waiting for a pooled job can deadlock, because every worker
/// allowed to start that job may itself be parked inside a system task
/// (executor priority inversion, caught live with gdb). A
/// dedicated thread is always runnable, a panic in the job surfaces as a
/// crash instead of a silent hang, and its scopes never tick the shared
/// executor (`util::sim_scope`), so it cannot steal a parked system and
/// close the cycle from the other side.
struct TickWorker {
    to_worker: std::sync::Mutex<std::sync::mpsc::Sender<Box<TickJob>>>,
    from_worker: std::sync::Mutex<std::sync::mpsc::Receiver<Box<TickJob>>>,
}

impl Default for TickWorker {
    fn default() -> Self {
        let (to_worker, jobs) = std::sync::mpsc::channel::<Box<TickJob>>();
        let (results, from_worker) = std::sync::mpsc::channel::<Box<TickJob>>();
        std::thread::Builder::new()
            .name("sim tick worker".into())
            .spawn(move || {
                crate::util::mark_sim_worker();
                while let Ok(mut job) = jobs.recv() {
                    let start = crate::frame_log::job_start();
                    run_tick_job(&mut job);
                    crate::frame_log::job_end(start);
                    if results.send(job).is_err() {
                        return;
                    }
                }
            })
            .expect("spawn sim tick worker");
        Self {
            to_worker: std::sync::Mutex::new(to_worker),
            from_worker: std::sync::Mutex::new(from_worker),
        }
    }
}

/// The in-flight tick job, the taken one, recycled job buffers and the
/// tick counter. The counter lives here, not in a `Local`, because the
/// kick (whose prep seeds the per-tick hashes) and the apply both need
/// it.
#[derive(Resource, Default)]
pub struct TickPipeline {
    worker: Option<TickWorker>,
    in_flight: bool,
    /// The finished job of this tick, taken at the head of the fixed
    /// tick (`take_tick`) so the systems before the install can read
    /// its products; `step_sim` installs it.
    taken: Option<Box<TickJob>>,
    scratch: Option<Box<TickJob>>,
    pub tick: u32,
    /// The density field resource holds the taken job's field for this
    /// tick (else `update_field` rebuilds it inline).
    pub field_from_job: bool,
    /// The death sweep's candidates for this tick, ascending: the men
    /// whose death countdown ran out in the installed tick and the
    /// living men near their own map edge. Every other man is neither
    /// dead nor fled, so the sweep visits only these.
    pub sweep_candidates: Vec<u32>,
}

impl TickPipeline {
    /// Block until the in-flight job is done and take it. Normally it
    /// finished long ago: a straggler waits here, inside the fixed tick,
    /// instead of stretching a render frame mid-computation.
    fn take_in_flight(&mut self) -> Option<Box<TickJob>> {
        if !self.in_flight {
            return None;
        }
        // Waiting here ON the worker thread would wait for a job that
        // thread can never finish. Fail loudly, never hang.
        assert!(
            !crate::util::on_sim_worker(),
            "a bevy system is running on the sim tick worker thread: a sim kernel scope bypassed util::sim_scope"
        );
        self.in_flight = false;
        let worker = self.worker.as_ref().expect("worker exists while a job is in flight");
        let tick_log_wait = crate::frame_log::tick::time(crate::frame_log::tick::Part::TakeWait);
        let start = crate::frame_log::take_start();
        let job = worker.from_worker.lock().unwrap().recv().expect("sim tick worker alive");
        crate::frame_log::take_end(start);
        drop(tick_log_wait);
        Some(job)
    }

    /// Start over for a new battle. The job the worker computes on the
    /// last battle's world is waited for and dropped, so nothing reads the
    /// columns while the battle is set up, and its buffers are kept for
    /// the next job. The tick count goes back to zero: the per-tick
    /// hashes, the staggered looks and the audit's ticks all read it.
    pub fn reset_for_battle(&mut self) {
        if let Some(mut job) = self.take_in_flight().or_else(|| self.taken.take()) {
            job.release_inputs();
            self.scratch = Some(job);
        }
        self.tick = 0;
        self.field_from_job = false;
        self.sweep_candidates.clear();
    }
}

/// The head of the fixed tick: take the finished job and hand its
/// products to the systems that run before the install. The regiment
/// runs and the density field are computed from the columns as they
/// were at the kick, which is exactly what those systems read now,
/// because nothing writes the columns while a job is in flight. With no
/// job to take (the first tick of a battle, FL_PIPELINE=0, a stale job)
/// the runs are built here and the field inline in `update_field`.
pub fn take_tick(
    mut pipeline: ResMut<TickPipeline>,
    units: Res<Units>,
    groups: Res<Groups>,
    mut runs: ResMut<RegimentRuns>,
    field: Option<ResMut<InfluenceField>>,
    mut stats: ResMut<SimStats>,
) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Take);
    // A job computed from an older world (a new battle started while it
    // ran) carries indices that mean nothing here: recycle its buffers
    // and drop the result.
    let taken = match pipeline.take_in_flight() {
        Some(job) if job.generation == units.generation && !units.pos.is_empty() => Some(job),
        Some(stale) => {
            pipeline.scratch = Some(stale);
            None
        }
        None => None,
    };
    pipeline.field_from_job = false;
    match taken {
        Some(mut job) => {
            // The job's regiment sums hold when it took them for every
            // regiment and every column they read is still the buffer it
            // read: a write while the job held a column copied it.
            runs.job_sums_valid = job.sums_wanted
                && job.sum_inputs.len() == groups.list.len()
                && job.group_sums.len() == groups.list.len()
                && job.shares_sum_columns(&units);
            // The run is over: let go of the shared columns now, so the
            // systems between here and the install (a regiment closing
            // ranks writes `home`) write in place instead of copying.
            job.release_inputs();
            std::mem::swap(&mut runs.runs, &mut job.reg_runs);
            std::mem::swap(&mut runs.job_sums, &mut job.group_sums);
            std::mem::swap(&mut runs.job_inputs, &mut job.sum_inputs);
            if let Some(mut field) = field {
                std::mem::swap(&mut *field, &mut job.field);
                pipeline.field_from_job = true;
                stats.field_ms = job.field_ms;
            }
            pipeline.taken = Some(job);
        }
        None => {
            regiment_runs(&units.group, groups.list.len(), &mut runs.runs);
            runs.job_sums_valid = false;
        }
    }
}

/// FL_PIPELINE=0 computes every tick inline inside FixedUpdate, exactly
/// as the sim ran before the tick left the frame path: the fallback and
/// the A/B switch.
fn pipeline_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FL_PIPELINE").is_ok_and(|v| v == "0"))
}

/// `Arc` snapshot of the terrain for the tick job. Refreshed from the ECS
/// resource whenever it changes: terrain is static in battle, so this
/// clones once per map in practice. A job sees a terrain edit one tick
/// late.
#[derive(Resource, Default)]
pub struct SharedTerrain(pub Option<std::sync::Arc<Terrain>>);

pub fn refresh_shared_terrain(terrain: Res<Terrain>, mut shared: ResMut<SharedTerrain>) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Terrain);
    if terrain.is_changed() || shared.0.is_none() {
        shared.0 = Some(std::sync::Arc::new(terrain.clone()));
    }
}

/// Run one kinematic tick on the job's data: the regiment runs and the
/// member lists of the regiments under fire, the grid rebuild, the
/// density field, then the parallel integrate. No ECS access, so it can
/// run on any thread. The kernel is `integrate_chunks`. Every scope in
/// here, the grid rebuild's and the field's included, goes through
/// `util::sim_scope`.
fn run_tick_job(job: &mut TickJob) {
    let terrain_arc = job.terrain.clone().expect("terrain snapshot set at prep");
    let terrain: &Terrain = &terrain_arc;
    let t2 = rebuild_beside_products(job);
    integrate_chunks(job, terrain);
    job.step_ms = t2.elapsed().as_secs_f32() * 1000.0;
    let TickJob { tick, pos_in, grid, plan_requests, plans, nav, audit, .. } = job;
    // The routes asked for at the kick, planned now that the soldiers are
    // done; the install hands them back.
    match nav.as_deref() {
        Some(nav) => {
            let _span = info_span!("plan_routes").entered();
            route::plan_all(nav, plan_requests, plans);
        }
        None => plans.clear(),
    }
    // The neighbour audit's sums on its ticks, from this tick's grid and
    // start positions; the tick count goes up by one at the install.
    *audit = diag::audit_tick(tick.wrapping_add(1)).then(|| diag::neighbour_sums(grid, &pos_in[..]));
}

/// The grid rebuild, and beside it on the same pool the render snapshot,
/// the regiment runs and sums, the members of the regiments under fire
/// and search, and the density field. Returns when the integrate's clock
/// starts.
fn rebuild_beside_products(job: &mut TickJob) -> Instant {
    let (generation, hit_flash) = (job.generation, job.hit_flash);
    let tick = job.tick;
    let TickJob {
        pos_in, team, kind, group, home, vel_in, yaw_in, yaw_prev_in, target_in, swing_in, swing_t_in,
        flash_in, death_t_in, sight_in, pose_in, stood_in, orders, group_wall, targeted, reg_runs,
        target_members, searched, clear_members, clear_blocks, field, field_wanted, grid, grid_ms, field_ms,
        pack, pos_prev_in, color_in, group_sums, sum_inputs, sums_wanted, ..
    } = job;

    let pos_prev = &pos_in[..];
    let team = &team[..];
    let kind = &kind[..];
    let group = &group[..];
    let home = &home[..];
    let yaw_snap = &yaw_in[..];
    let death_t_in = &death_t_in[..];
    let n_groups = orders.len();

    // The grid rebuild, and beside it, as tasks of the same pool that fill
    // the gaps between the rebuild's passes: the render snapshot (first,
    // the frame asks for it soonest), the regiment runs and members, and
    // the density field. None reads what another writes, and the kernel
    // after it needs all four done. The rebuild and the field are timed on
    // their own: each its own work from its start to its end, while the
    // others run beside it.
    let field_wanted = *field_wanted;
    let (targeted, searched, clear_blocks) = (&targeted[..], &searched[..], &clear_blocks[..]);
    let sight_snap = &sight_in[..];
    let slot = pack.as_ref();
    let (runs_out, target_out, clear_out, field_out) = (&mut *reg_runs, &mut *target_members, &mut *clear_members, &mut *field);
    // Each regiment's sums for `update_groups` (frontline.rs), from the
    // columns as kicked: as soon as the runs exist, a task per few
    // regiments joins the pool's other work beside the rebuild.
    let sum_cols = crate::frontline::SumColumns {
        pos: pos_prev,
        home,
        death_t: death_t_in,
        vel: &vel_in[..],
        swing: &swing_in[..],
        target: &target_in[..],
        group,
    };
    let sum_inputs = &*sum_inputs;
    // Prep stored the inputs of every regiment it snapshotted; anything
    // else leaves no sums, and update_groups sums every regiment itself.
    *sums_wanted &= sum_inputs.len() == n_groups;
    if *sums_wanted {
        group_sums.resize_with(n_groups, Default::default);
    }
    let sums_out: Vec<&mut [crate::frontline::RegimentSums]> = if *sums_wanted {
        group_sums.chunks_mut(crate::frontline::REGIMENTS_PER_TASK).collect()
    } else {
        Vec::new()
    };
    let field_took: Vec<f32> = crate::util::sim_scope(|scope| {
        if let Some(slot) = slot {
            let columns = crate::render_units_gpu::PackColumns {
                pos: pos_prev,
                pos_prev: &pos_prev_in[..],
                yaw: yaw_snap,
                yaw_prev: &yaw_prev_in[..],
                kind,
                swing: &swing_in[..],
                swing_t: &swing_t_in[..],
                flash: &flash_in[..],
                group,
                death_t: death_t_in,
                sight: sight_snap,
                color: &color_in[..],
            };
            scope.spawn(async move {
                slot.pack((generation, tick), &columns, hit_flash);
                -1.0
            });
        }
        let (reg_runs, target_members, clear_members) = (runs_out, target_out, clear_out);
        scope.spawn(async move {
            // The regiment runs, and from them the living members of every
            // regiment under fire, in index order.
            regiment_runs(group, n_groups, reg_runs);
            let reg_runs = shared(reg_runs);
            for (k, out) in sums_out.into_iter().enumerate() {
                scope.spawn(async move {
                    let first = k * crate::frontline::REGIMENTS_PER_TASK;
                    for (j, sums) in out.iter_mut().enumerate() {
                        *sums = sum_inputs.sums(&sum_cols, &reg_runs[first + j], first + j);
                    }
                    -1.0
                });
            }
            target_members.resize_with(n_groups, Vec::new);
            for (g, members) in target_members.iter_mut().enumerate() {
                members.clear();
                if targeted[g] {
                    for &(s, e) in &reg_runs[g] {
                        members.extend((s..e).filter(|&i| death_t_in[i as usize] == 0));
                    }
                }
            }
            // And of every regiment under search, its clear men: no enemy in
            // his reach (soldier/mod.rs SIGHT_FOE, as of the last tick) and farther
            // than a shaft's reach from every block of the shooters' side that
            // stands near his on his level (job.rs `clear_blocks`, `ClearBlock`).
            // Ascending, so a kept pick is found by a binary search
            // (soldier/fight.rs `quarry_ok`).
            let clear_r = job::clear_reach();
            clear_members.resize_with(n_groups, Vec::new);
            for (g, members) in clear_members.iter_mut().enumerate() {
                members.clear();
                if searched[g] {
                    let near = &clear_blocks[g];
                    for &(s, e) in &reg_runs[g] {
                        members.extend((s..e).filter(|&i| {
                            let i = i as usize;
                            if death_t_in[i] != 0 || sight_snap[i] & soldier::SIGHT_FOE != 0 {
                                return false;
                            }
                            let p = Vec2::new(pos_prev[i].x, pos_prev[i].z);
                            let half = crate::unit_types::half_height(kind[i] as usize);
                            near.iter().all(|b| b.clears(p, pos_prev[i].y - half, half, clear_r))
                        }));
                    }
                }
            }
            -1.0
        });
        if field_wanted {
            let field = field_out;
            scope.spawn(async move {
                let _span = info_span!("density_field").entered();
                let t = Instant::now();
                field.rebuild(pos_prev, team);
                t.elapsed().as_secs_f32() * 1000.0
            });
        }
        let _span = info_span!("grid_rebuild").entered();
        let t0 = Instant::now();
        grid.rebuild(pos_prev, &vel_in[..], team, kind, group, death_t_in, &pose_in[..], &stood_in[..], group_wall);
        *grid_ms = t0.elapsed().as_secs_f32() * 1000.0;
    });
    let t2 = Instant::now();
    *field_ms = field_took.iter().copied().fold(0.0, f32::max);
    t2
}

/// The parallel integrate: every soldier through his stages, a chunk of
/// CHUNK rows a task, each chunk's rows copied in from the shared columns
/// first; then the death sweep's candidates of every chunk, in chunk
/// order.
fn integrate_chunks(job: &mut TickJob, terrain: &Terrain) {
    let dt = job.dt;
    let tick_seed = job.tick_seed;
    let tick = job.tick;
    let bounds_min = job.bounds_min;
    let bounds_max = job.bounds_max;
    let faces_spearwall = job.faces_spearwall;
    let engage_near = job.engage_near;
    let blind_fire = job.blind_fire;
    let TickJob {
        pos_in, speed, team, kind, group, home, vel_in, yaw_in, yaw_prev_in, target_in, swing_in, swing_t_in,
        flash_in, death_t_in, ammo_in, out_form_in, sight_in, chain_in, way_in, pose_in, stuck_in, aim_in, place,
        imposed_in, stood_in, bay_in, run_in_in, quarry_in, pos_out, vel, yaw, yaw_prev, target, swing, swing_t, flash, death_t,
        ammo, out_form, sight, chain, way, pose, stuck, aim, imposed, stood, bay, run_in, quarry, orders, run_goal, run_block, anchors,
        reg_broken, press, moving, passing, stance, focus, engaged, contact, fight_point, fight_line, fight_span,
        melee_ticks, hold, wall_archers, assault, threat, form_face, wall, charging, fat_speed, fat_nocharge, shoot_at, blocks,
        target_members, search_blocks, other_blocks, sidearm, clear_members, clear_blocks, dead, at_edge, grid, events, arrow_spawns,
        way_asks, routes, nav, ..
    } = job;
    let team = &team[..];
    let death_t_in = &death_t_in[..];
    let drum_men = soldier::drum_men(grid, nav.as_deref(), assault, pos_in, team, kind);
    let field = soldier::Field {
        grid: &*grid,
        terrain,
        walled: terrain.fine().is_some(),
        pos_prev: &pos_in[..],
        speed: &speed[..],
        team,
        kind: &kind[..],
        group: &group[..],
        home: &home[..],
        place: &place[..],
        bay: &bay_in[..],
        yaw_snap: &yaw_in[..],
        orders: &orders[..],
        run_goal: &run_goal[..],
        run_block: &run_block[..],
        anchors: &anchors[..],
        broken: &reg_broken[..],
        press: &press[..],
        moving: &moving[..],
        passing: &passing[..],
        stance: &stance[..],
        focus: &focus[..],
        engaged: &engaged[..],
        contact: &contact[..],
        fight_point: &fight_point[..],
        fight_line: &fight_line[..],
        fight_span: &fight_span[..],
        melee_ticks: &melee_ticks[..],
        hold: &hold[..],
        wall_archers: &wall_archers[..],
        assault: &assault[..],
        drum_men: &drum_men,
        threat: &threat[..],
        form_face: &form_face[..],
        wall: &wall[..],
        charging: &charging[..],
        fat_speed: &fat_speed[..],
        fat_nocharge: &fat_nocharge[..],
        shoot_at: &shoot_at[..],
        target_members: &target_members[..],
        clear_members: &clear_members[..],
        clear_blocks: &clear_blocks[..],
        search_blocks: &search_blocks[..],
        other_blocks: &other_blocks[..],
        sidearm: &sidearm[..],
        death_snap: death_t_in,
        out_form: &out_form_in[..],
        blocks: &*blocks,
        faces_spearwall, engage_near, blind_fire, dt, tick_seed, tick, bounds_min, bounds_max,
        paths: route::KernelRoutes { routes: &routes[..], nav: nav.as_deref() },
    };
    let f = &field;
    // The shared read-modify-write columns, for the copy-in per chunk.
    let ins = RowsIn {
        vel: &vel_in[..],
        yaw: &yaw_in[..],
        yaw_prev: &yaw_prev_in[..],
        target: &target_in[..],
        swing: &swing_in[..],
        swing_t: &swing_t_in[..],
        flash: &flash_in[..],
        death_t: death_t_in,
        ammo: &ammo_in[..],
        out_form: &out_form_in[..],
        sight: &sight_in[..],
        way: &way_in[..],
        chain: &chain_in[..],
        pose: &pose_in[..],
        quarry: &quarry_in[..],
        stuck: &stuck_in[..],
        aim: &aim_in[..],
        imposed: &imposed_in[..],
        stood: &stood_in[..],
        bay: &bay_in[..],
        run_in: &run_in_in[..],
    };
    let ins = &ins;
    // The map edges a router leaves the field at (combat.rs): the sweep's
    // candidate list holds every living man past them.
    let edge_lo = terrain.min().y + 8.0;
    let edge_hi = terrain.max().y - 8.0;
    let integrate_span = info_span!("integrate").entered();
    let lists: Vec<(Vec<u32>, Vec<u32>)> = crate::util::sim_scope(|scope| {
        for (ci, chunk) in pos_out
            .chunks_mut(CHUNK)
            .zip(vel.chunks_mut(CHUNK))
            .zip(yaw.chunks_mut(CHUNK))
            .zip(yaw_prev.chunks_mut(CHUNK))
            .zip(target.chunks_mut(CHUNK))
            .zip(swing.chunks_mut(CHUNK))
            .zip(swing_t.chunks_mut(CHUNK))
            .zip(flash.chunks_mut(CHUNK))
            .zip(death_t.chunks_mut(CHUNK))
            .zip(events.iter_mut())
            .zip(ammo.chunks_mut(CHUNK))
            .zip(arrow_spawns.iter_mut().zip(way_asks.iter_mut()))
            .zip(out_form.chunks_mut(CHUNK))
            .zip(sight.chunks_mut(CHUNK))
            .zip(way.chunks_mut(CHUNK))
            .zip(chain.chunks_mut(CHUNK))
            .zip(pose.chunks_mut(CHUNK))
            .zip(quarry.chunks_mut(CHUNK))
            .zip(stuck.chunks_mut(CHUNK))
            .zip(aim.chunks_mut(CHUNK))
            .zip(imposed.chunks_mut(CHUNK))
            .zip(stood.chunks_mut(CHUNK))
            .zip(bay.chunks_mut(CHUNK))
            .zip(run_in.chunks_mut(CHUNK))
            .enumerate()
        {
            let (((((((((((((((((((((((pos, vel), yaw), yaw_prev), target), swing), swing_t), flash),
                death_t), events), ammo), (arrows, asks)), out_form), sight), way), chain), pose), quarry), stuck), aim),
                imposed), stood), bay), run_in) = chunk;
            let start = ci * CHUNK;
            scope.spawn(async move {
                let mut rows = soldier::Rows {
                    start,
                    pos: &mut *pos,
                    vel,
                    yaw,
                    yaw_prev,
                    target,
                    swing,
                    swing_t,
                    flash,
                    death_t: &mut *death_t,
                    ammo,
                    out_form,
                    sight,
                    way,
                    chain,
                    pose,
                    quarry,
                    stuck,
                    aim,
                    imposed,
                    stood,
                    bay,
                    run_in,
                };
                ins.copy_into(&mut rows);
                events.clear();
                asks.clear();
                let mut out = soldier::ChunkOut { events, arrows, asks };
                soldier::tick_chunk(f, rows, &mut out);
                sweep_candidates(start, pos, death_t, team, edge_lo, edge_hi)
            });
        }
    });
    drop(integrate_span);
    dead.clear();
    at_edge.clear();
    for (d, e) in lists {
        dead.extend(d);
        at_edge.extend(e);
    }
}

/// The shared columns a chunk's rows are copied in from.
struct RowsIn<'a> {
    vel: &'a [Vec3],
    yaw: &'a [f32],
    yaw_prev: &'a [f32],
    target: &'a [u32],
    swing: &'a [u8],
    swing_t: &'a [u8],
    flash: &'a [u8],
    death_t: &'a [u8],
    ammo: &'a [u8],
    out_form: &'a [bool],
    sight: &'a [u16],
    way: &'a [Vec2],
    chain: &'a [u8],
    pose: &'a [u8],
    quarry: &'a [u32],
    stuck: &'a [u16],
    aim: &'a [Vec2],
    imposed: &'a [Vec2],
    stood: &'a [bool],
    bay: &'a [Vec2],
    run_in: &'a [bool],
}

impl RowsIn<'_> {
    /// The chunk's rows, copied in from the shared columns.
    #[inline]
    fn copy_into(&self, rows: &mut soldier::Rows) {
        let start = rows.start;
        let end = start + rows.pos.len();
        rows.vel.copy_from_slice(&self.vel[start..end]);
        rows.yaw.copy_from_slice(&self.yaw[start..end]);
        rows.yaw_prev.copy_from_slice(&self.yaw_prev[start..end]);
        rows.target.copy_from_slice(&self.target[start..end]);
        rows.swing.copy_from_slice(&self.swing[start..end]);
        rows.swing_t.copy_from_slice(&self.swing_t[start..end]);
        rows.flash.copy_from_slice(&self.flash[start..end]);
        rows.death_t.copy_from_slice(&self.death_t[start..end]);
        rows.ammo.copy_from_slice(&self.ammo[start..end]);
        rows.out_form.copy_from_slice(&self.out_form[start..end]);
        rows.sight.copy_from_slice(&self.sight[start..end]);
        rows.way.copy_from_slice(&self.way[start..end]);
        rows.chain.copy_from_slice(&self.chain[start..end]);
        rows.pose.copy_from_slice(&self.pose[start..end]);
        rows.quarry.copy_from_slice(&self.quarry[start..end]);
        rows.stuck.copy_from_slice(&self.stuck[start..end]);
        rows.aim.copy_from_slice(&self.aim[start..end]);
        rows.imposed.copy_from_slice(&self.imposed[start..end]);
        rows.stood.copy_from_slice(&self.stood[start..end]);
        rows.bay.copy_from_slice(&self.bay[start..end]);
        rows.run_in.copy_from_slice(&self.run_in[start..end]);
    }
}

/// The sweep's candidates from a chunk starting at row `start`: countdowns
/// that just ran out, and living men near their own map edge.
#[inline]
fn sweep_candidates(
    start: usize,
    pos: &[Vec3],
    death_t: &[u8],
    team: &[u8],
    edge_lo: f32,
    edge_hi: f32,
) -> (Vec<u32>, Vec<u32>) {
    let mut dead = Vec::new();
    let mut at_edge = Vec::new();
    for j in 0..pos.len() {
        let i = start + j;
        if death_t[j] == 1 {
            dead.push(i as u32);
        } else if death_t[j] == 0 {
            let z = pos[j].z;
            let out = if team[i] == 0 { z < edge_lo } else { z > edge_hi };
            if out {
                at_edge.push(i as u32);
            }
        }
    }
    (dead, at_edge)
}

#[allow(clippy::too_many_arguments)] // bevy system params
pub fn step_sim(
    mut units: ResMut<Units>,
    mut grid: ResMut<SpatialGrid>,
    mut damage: ResMut<DamageBuffers>,
    (mut arrow_spawns, tracks, runs): (
        ResMut<crate::arrows::ArrowSpawns>,
        Res<crate::arrows::RegTracks>,
        Res<RegimentRuns>,
    ),
    mut cstats: ResMut<crate::combat::CombatStats>,
    mut groups: ResMut<Groups>,
    (terrain, shared_terrain): (Res<Terrain>, Res<SharedTerrain>),
    (scale, config): (Res<CombatScale>, Option<Res<crate::game_state::BattleConfig>>),
    time: Res<Time>,
    mut stats: ResMut<SimStats>,
    mut pipeline: ResMut<TickPipeline>,
    mut dir_stats: ResMut<DirTestStats>,
    mut sounds: Option<ResMut<crate::audio::SoundEvents>>,
    mut routes: ResMut<route::Routes>,
    (clock, outcome): (Res<crate::game_state::BattleClock>, Res<crate::ai::BattleOutcome>),
) {
    let _frame_log = crate::frame_log::time_step();
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Step);
    let finished = pipeline.taken.take();
    if units.pos.is_empty() {
        return;
    }
    // No job waiting (the first tick of a battle, FL_PIPELINE=0, or a
    // stale one dropped at the take): compute this tick inline.
    let mut job = match finished {
        Some(job) => job,
        None => {
            let _tick_log_inline = crate::frame_log::tick::time(crate::frame_log::tick::Part::StepInline);
            let Some(terrain_arc) = shared_terrain.0.as_ref() else {
                return;
            };
            let mut job = pipeline.scratch.take().unwrap_or_default();
            prepare_tick(
                &mut job,
                &units,
                &mut groups,
                &tracks,
                &mut routes,
                terrain_arc,
                time.delta_secs(),
                scale.0,
                config.as_ref().is_some_and(|c| c.engage_near),
                config.is_none_or(|c| c.blind_fire),
                pipeline.tick,
            );
            // update_field rebuilt the resource inline this tick.
            job.field_wanted = false;
            // update_groups summed this tick itself.
            job.sums_wanted = false;
            run_tick_job(&mut job);
            job
        }
    };

    // INSTALL: the completed tick becomes the live state. The job's
    // handles on the shared columns are released first (already done at
    // the take on the threaded path), so the columns the install
    // replaces are unique and come back as the next tick's output
    // buffers: no copy, no allocation.
    let tick_log_install = crate::frame_log::tick::time(crate::frame_log::tick::Part::StepInstall);
    install_job(&mut job, &mut units);
    job::mark_firing(&mut groups, &job.shoot_at, &job.arrow_spawns, &runs.runs, &units.swing[..], &units.death_t[..]);
    // The sweep's candidates (combat.rs), ascending.
    pipeline.sweep_candidates.clear();
    pipeline.sweep_candidates.extend_from_slice(&job.dead);
    pipeline.sweep_candidates.extend_from_slice(&job.at_edge);
    pipeline.sweep_candidates.sort_unstable();
    pipeline.sweep_candidates.dedup();
    std::mem::swap(&mut *grid, &mut job.grid);
    routes.hand_back(&mut job.plans, &mut job.plan_requests, &mut job.way_asks);
    std::mem::swap(&mut damage.0, &mut job.events);
    std::mem::swap(&mut arrow_spawns.0, &mut job.arrow_spawns);
    stats.grid_ms = job.grid_ms;
    stats.step_ms = job.step_ms;
    diag::log_step(&mut stats, job.step_ms, job.grid_ms, units.pos.len());
    drop(tick_log_install);
    let tick_log_damage = crate::frame_log::tick::time(crate::frame_log::tick::Part::StepDamage);
    stats.events = damage::apply_damage(
        &mut damage.0,
        &mut units,
        &mut groups,
        &damage::ApplyContext {
            wall: &job.wall,
            fat_nocharge: &job.fat_nocharge,
            combat_scale: job.combat_scale,
            tick_seed: job.tick_seed,
            terrain: &terrain,
            dt: job.dt,
        },
        &mut cstats,
        &mut dir_stats,
        sounds.as_deref_mut(),
    );
    drop(tick_log_damage);

    pipeline.tick = pipeline.tick.wrapping_add(1);
    let tick = pipeline.tick;
    let audit = job.audit.take();
    // A `--ticks` run's last tick prints its hash whether FL_HASH is set or not.
    audit_and_log(audit, tick, crate::cli::last_tick(&clock, &outcome), &units, &grid, &mut stats);

    pipeline.scratch = Some(job);
}

/// The install: the job's output columns become the live ones, and the
/// columns they replace come back as the job's next output buffers.
/// pos_prev <- the state at tick start (the job's shared position
/// column), pos <- the new kinematics.
#[inline]
fn install_job(job: &mut TickJob, u: &mut Units) {
    job.release_inputs();
    macro_rules! install {
        ($($col:ident <- $out:ident),*) => {$(
            let released = u.$col.install(std::mem::take(&mut job.$out));
            job.$out = std::sync::Arc::try_unwrap(released).unwrap_or_default();
        )*};
    }
    let tick_start = u.pos.install(std::mem::take(&mut job.pos_out));
    let released = u.pos_prev.install_shared(tick_start);
    job.pos_out = std::sync::Arc::try_unwrap(released).unwrap_or_default();
    install!(
        vel <- vel, yaw <- yaw, yaw_prev <- yaw_prev, target <- target, swing <- swing,
        swing_t <- swing_t, flash <- flash, death_t <- death_t, ammo <- ammo,
        out_form <- out_form, sight <- sight, way <- way, chain <- chain,
        pose <- pose, quarry <- quarry, stuck <- stuck, aim <- aim,
        imposed <- imposed, stood <- stood, bay <- bay, run_in <- run_in
    );
}

/// The installed tick's numbers: the neighbour audit on its ticks, the
/// FL_HASH fingerprint (on its cadence, or `hash_now`) and the spike line.
#[inline]
fn audit_and_log(
    audit: Option<diag::NeighbourSums>,
    tick: u32,
    hash_now: bool,
    units: &Units,
    grid: &SpatialGrid,
    stats: &mut SimStats,
) {
    if diag::audit_tick(tick) {
        let _frame_log = crate::frame_log::time_audit();
        let _tick_log_audit = crate::frame_log::tick::time(crate::frame_log::tick::Part::StepAudit);
        // The job's sums. When it left none (prepared under another tick
        // count), or a write between the kick and the install made the
        // start positions a copy, they are taken here from the same grid
        // and these positions.
        let sums = audit
            .filter(|sums| sums.of(&units.pos_prev[..]))
            .unwrap_or_else(|| diag::neighbour_sums(grid, &units.pos_prev[..]));
        diag::audit_stats(stats, &sums, &units.pos[..], &units.pos_prev[..]);
    }
    diag::fingerprint(tick, hash_now, units);
    diag::spike_line(stats, tick, units.pos.len());
}

/// Kick the next tick's job once this tick is completely over: after the
/// arrows, the deaths (whose sweep reindexes every column), fatigue,
/// morale and order clearing. The job then owns a consistent copy of the
/// world, and nothing writes the soldier columns again before the next
/// `step_sim` installs the result. It computes while render frames go by,
/// so a slow tick delays its own completion inside the 33 ms budget
/// instead of stretching a frame. Regiment commands are read here, one
/// tick ahead of the install: orders quantize to the tick, as in a
/// lockstep sim.
#[allow(clippy::too_many_arguments)] // bevy system params
pub fn kick_tick(
    units: Res<Units>,
    mut groups: ResMut<Groups>,
    tracks: Res<crate::arrows::RegTracks>,
    shared_terrain: Res<SharedTerrain>,
    (scale, config): (Res<CombatScale>, Option<Res<crate::game_state::BattleConfig>>),
    time: Res<Time>,
    mut pipeline: ResMut<TickPipeline>,
    (handoff, settings): (
        Option<ResMut<crate::render_units_gpu::SnapshotHandoff>>,
        Option<Res<crate::settings::Settings>>,
    ),
    mut routes: ResMut<route::Routes>,
) {
    let _frame_log = crate::frame_log::time_kick();
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Kick);
    if !pipeline_enabled() || units.pos.is_empty() || pipeline.in_flight {
        return;
    }
    let Some(terrain_arc) = shared_terrain.0.as_ref() else {
        return;
    };
    let tick_log_prep = crate::frame_log::tick::time(crate::frame_log::tick::Part::KickPrep);
    let mut job = pipeline.scratch.take().unwrap_or_default();
    prepare_tick(
        &mut job,
        &units,
        &mut groups,
        &tracks,
        &mut routes,
        terrain_arc,
        time.delta_secs(),
        scale.0,
        config.as_ref().is_some_and(|c| c.engage_near),
        config.is_none_or(|c| c.blind_fire),
        pipeline.tick,
    );
    job.field_wanted = true;
    // What the regiment sums read of each regiment, as the job sees it.
    job.sum_inputs = crate::frontline::sum_inputs(&groups, Some(&routes));
    job.sums_wanted = true;
    drop(tick_log_prep);
    let _tick_log_send = crate::frame_log::tick::time(crate::frame_log::tick::Part::KickSend);
    // The render snapshot of the columns as kicked: the job packs it on
    // the sim's pool while the frame runs, instead of the frame packing
    // the same columns after Update (render_units_gpu.rs).
    if let Some(mut handoff) = handoff.filter(|_| crate::render_units_gpu::job_packs_snapshot()) {
        job.pack = Some(handoff.expect((units.generation, pipeline.tick), units.last_changed()));
        job.hit_flash = settings.is_some_and(|s| s.interface.hit_flash);
    }
    let worker = pipeline.worker.get_or_insert_with(TickWorker::default);
    worker.to_worker.lock().unwrap().send(job).expect("sim tick worker alive");
    pipeline.in_flight = true;
}

/// A finished exclusive borrow, read from then on by tasks running at the same time.
fn shared<T>(r: &mut T) -> &T {
    r
}

fn toggle_debug_viz(keys: Res<ButtonInput<KeyCode>>, mut viz: ResMut<DebugViz>) {
    if keys.just_pressed(KeyCode::KeyG) {
        viz.0 = !viz.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::Vec3Swizzles;
    use crate::orders::{GroupData, Order};
    use crate::terrain::{build_terrain, MapKind};
    use crate::unit_types::KIND_LIGHT;

    /// One tick computed by the job and installed as `step_sim` installs it,
    /// with no damage applied: nobody is hurt, staggered or killed.
    fn step(
        job: &mut TickJob,
        units: &mut Units,
        groups: &mut Groups,
        routes: &mut route::Routes,
        terrain: &std::sync::Arc<Terrain>,
        tick: u32,
    ) {
        let tracks = crate::arrows::RegTracks::default();
        prepare_tick(job, units, groups, &tracks, routes, terrain, 1.0 / 30.0, 1.0, false, false, tick);
        job.field_wanted = false;
        job.sums_wanted = false;
        run_tick_job(job);
        install_job(job, units);
    }

    /// A job kept from another battle brings none of that battle's archer
    /// looks or knife reasons into the next one's first ticks, where most
    /// regiments have not looked yet and keep what the last run found.
    #[test]
    fn a_job_of_another_battle_forgets_its_regiments() {
        use crate::unit_types::KIND_ARCHER;
        bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let terrain = std::sync::Arc::new(build_terrain(MapKind::Grassland));
        let (archers_at, foe_at) = (Vec2::new(0.0, 0.0), Vec2::new(0.0, 300.0));
        let mut units = Units { generation: 2, ..default() };
        for k in 0..10u32 {
            crate::units::push_unit(&mut units, &terrain, k, 0, KIND_ARCHER, 0, k as f32 * 1.4, 0.0, archers_at);
            crate::units::push_unit(&mut units, &terrain, 100 + k, 1, KIND_LIGHT, 1, k as f32 * 1.4, 300.0, foe_at);
        }
        let groups = || Groups { list: vec![GroupData::new(0, KIND_ARCHER, archers_at, 10), GroupData::new(1, KIND_LIGHT, foe_at, 10)] };
        let tracks = crate::arrows::RegTracks::default();
        // A tick on which neither regiment looks about.
        let tick = (1..).find(|t: &u32| !t.is_multiple_of(job::ARCHER_LOOK) && !(t + 1).is_multiple_of(job::ARCHER_LOOK)).unwrap();
        let prepared = |mut job: TickJob| {
            prepare_tick(&mut job, &units, &mut groups(), &tracks, &mut route::Routes::default(), &terrain, 1.0 / 30.0, 1.0, false, false, tick);
            job
        };
        let fresh = prepared(TickJob::default());

        // The last battle's job: its archers had a foe in bow range and
        // had looked on tick 3, and both blocks were searched.
        let mut kept = TickJob { generation: 1, ..default() };
        kept.sidearm = vec![job::Sidearm { swords: false, foe_in_range: true, blocks: Vec::new() }; 2];
        kept.archer_scans = vec![job::ArcherScan { tick: 3, best_free: Some((1.0, 1)), ..default() }; 2];
        kept.searched = vec![true; 2];
        kept.clear_members = vec![vec![0]; 2];
        kept.clear_blocks = vec![Vec::new(); 2];
        let kept = prepared(kept);

        assert!(!fresh.sidearm[0].foe_in_range, "the foe stands 300 m off");
        assert!(!kept.sidearm[0].foe_in_range, "the knife reason of the last battle");
        assert_eq!(kept.archer_scans[0].tick, fresh.archer_scans[0].tick, "the archers' last look");
        assert_eq!(kept.archer_scans[0].best_free, fresh.archer_scans[0].best_free);
        assert_eq!(kept.searched, fresh.searched);
    }

    /// The bracing scene under the friction contact: a holding line of 8
    /// files by 4 ranks of light infantry in its ready stance and fighting,
    /// and a column of 2 files by 8 ranks of enemy light infantry under a
    /// Move order to 20 m behind the line, starting 4 m before it. Both
    /// regiments' `engaged` is set by hand (the regiment state
    /// `update_groups` keeps is not run here), and both start fully in the
    /// ready stance, so only the Move order tells the walkers from the line.
    /// It prints how far the line was carried, how many walkers got behind
    /// its rear rank and the closest two men came. Run it once per brace:
    /// FL_BRACE=1 cargo test -- --ignored --nocapture bracing_scene
    #[test]
    #[ignore]
    fn bracing_scene() {
        bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let terrain = std::sync::Arc::new(build_terrain(MapKind::Grassland));
        let mut units = Units::default();
        let pitch = crate::formation::FormSpacing::Normal.pitch(KIND_LIGHT);
        let (files, ranks) = (8, 4);
        let line_anchor = Vec2::new(0.0, 0.0);
        for r in 0..ranks {
            for f in 0..files {
                let x = (f as f32 - 0.5 * (files - 1) as f32) * pitch.x;
                let z = -(r as f32) * pitch.y;
                crate::units::push_unit(&mut units, &terrain, (r * files + f) as u32, 0, KIND_LIGHT, 0, x, z, line_anchor);
            }
        }
        let n_line = units.pos.len();
        let (col_files, col_ranks) = (2, 8);
        let col_anchor = Vec2::new(0.0, 4.0 + 0.5 * (col_ranks - 1) as f32 * pitch.y);
        for r in 0..col_ranks {
            for f in 0..col_files {
                let x = (f as f32 - 0.5 * (col_files - 1) as f32) * pitch.x;
                let z = 4.0 + r as f32 * pitch.y;
                crate::units::push_unit(&mut units, &terrain, 1000 + (r * col_files + f) as u32, 1, KIND_LIGHT, 1, x, z, col_anchor);
            }
        }
        let n = units.pos.len();
        units.pose.install(vec![soldier::POSE_READY; n]);
        let mut line = GroupData::new(0, KIND_LIGHT, line_anchor, n_line);
        line.engaged = true;
        let mut column = GroupData::new(1, KIND_LIGHT, col_anchor, n - n_line);
        column.engaged = true;
        column.order = Some(Order::Move(col_anchor - Vec2::new(0.0, 4.0 + 20.0 + col_anchor.y)));
        let mut groups = Groups { list: vec![line, column] };
        let mut routes = route::Routes::default();
        let mut job = TickJob::default();
        let start: Vec<Vec2> = units.pos.iter().map(|p| p.xz()).collect();
        let rear = -((ranks - 1) as f32) * pitch.y;
        let ticks = 300;
        let mut closest = f32::INFINITY;
        for tick in 0..ticks {
            step(&mut job, &mut units, &mut groups, &mut routes, &terrain, tick);
            for a in 0..n {
                for b in a + 1..n {
                    closest = closest.min(units.pos[a].xz().distance(units.pos[b].xz()));
                }
            }
            if tick == ticks / 2 || tick == ticks - 1 {
                let mut levels = [[0u32; 4]; 2];
                for (i, &p) in units.pose.iter().enumerate() {
                    levels[(i >= n_line) as usize][soldier::pose_level(p)] += 1;
                }
                println!("tick {tick}: pose levels 0..3, line {:?}, walkers {:?}", levels[0], levels[1]);
            }
        }
        let carried: Vec<f32> = (0..n_line).map(|i| units.pos[i].xz().distance(start[i])).collect();
        let mean = carried.iter().sum::<f32>() / n_line as f32;
        let most = carried.iter().fold(0.0f32, |m, &c| m.max(c));
        let behind = (n_line..n).filter(|&i| units.pos[i].z < rear).count();
        let mut closest_end = f32::INFINITY;
        for a in 0..n {
            for b in a + 1..n {
                closest_end = closest_end.min(units.pos[a].xz().distance(units.pos[b].xz()));
            }
        }
        let brace = std::env::var("FL_BRACE").unwrap_or_else(|_| "default".into());
        println!(
            "FL_BRACE={brace}, {ticks} ticks: line carried {mean:.3} m on average, {most:.3} m at most; \
             {behind} of {} walkers behind the rear rank; closest pair {closest:.3} m over the run, {closest_end:.3} m at the end",
            n - n_line
        );
        assert!(units.pos.iter().all(|p| p.is_finite()));
    }
}
