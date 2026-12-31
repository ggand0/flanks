//! Frontline VISUALIZATION. The "front line" is not a mechanic: it is a
//! readout of where the two masses physically collide. Units never steer by
//! it — movement is orders + collision (sim/soldier/).
//!
//! Per fixed tick, on a coarse 8 m grid: splat + blur per-team density,
//! then marching-squares the phi = 0 contour of phi = blue − orange,
//! restricted to cells where both teams are present. Drawn as gizmos.
//! Morale reads the density for its flank and surround terms. The tick
//! job builds the field on the worker from its shared columns (the
//! positions this tick starts with) and hands it over at the take;
//! `update_field` rebuilds it inline only when no job was taken.

use bevy::prelude::*;

use crate::sim::DebugViz;
use crate::formation::BlockRect;
use crate::orders::Groups;
use crate::terrain::Terrain;
use crate::units::Units;

pub const FIELD_CELL: f32 = 8.0;
/// Both teams' blurred density must exceed this for a cell to be "contact":
/// the drawn line only exists where masses genuinely collide.
const CONTACT_T: f32 = 0.5;
/// Attack orders enter the charge phase (war cry, sprint pose) inside
/// this distance to the target regiment's centroid. Pub: the audio war
/// cry keys off the same range.
pub const CHARGE_RANGE: f32 = 60.0;
/// Ticks `engaged` stays on after the last soldier's wind-up — bridges
/// the recover/ready gaps between swing cycles (~1.5 s at 30 Hz).
const ENGAGE_HOLD_TICKS: u8 = 45;
/// Enemy regiment centroid within this range flags `enemy_near`: the
/// regiment's units run the sparse-fight wide acquisition.
const ENEMY_NEAR_R: f32 = 60.0;
/// Victory-cheer length (~5 s at 30 Hz) after the last nearby unbroken
/// enemy regiment routs or dies. Pub: render encodes cheer progress.
pub const CELEBRATE_TICKS: u16 = 150;
/// The fixed tick.
const TICK_DT: f32 = 1.0 / 30.0;
/// A crashing block has been stopped when its smoothed forward speed
/// falls under this (m/s), and a charging one when its smoothed speed
/// toward its target does. A crash lasts at most the time its rear needs
/// to arrive at the charge pace, and never longer than the cap.
const CRASH_STALL: f32 = 0.3;
const CRASH_PACE: f32 = 4.0;
const CRASH_MAX_TICKS: u16 = 240;

#[derive(Resource, Default)]
pub struct InfluenceField {
    origin: Vec2,
    w: usize,
    h: usize,
    /// Blurred per-team density, units per cell.
    d: [Vec<f32>; 2],
    scratch: Vec<f32>,
    /// Per-chunk splat accumulators for the parallel density rebuild.
    splat_scratch: Vec<[Vec<f32>; 2]>,
    /// Front contour segments (world space), for gizmos.
    pub segments: Vec<(Vec2, Vec2)>,
}

impl InfluenceField {
    pub(crate) fn new(min: Vec2, max: Vec2) -> Self {
        let w = ((max.x - min.x) / FIELD_CELL).ceil() as usize + 1;
        let h = ((max.y - min.y) / FIELD_CELL).ceil() as usize + 1;
        Self {
            origin: min,
            w,
            h,
            d: [vec![0.0; w * h], vec![0.0; w * h]],
            scratch: vec![0.0; w * h],
            splat_scratch: Vec::new(),
            segments: Vec::new(),
        }
    }

    #[inline]
    fn cell_index(&self, p: Vec2) -> usize {
        let g = (p - self.origin) / FIELD_CELL;
        let x = (g.x.round().max(0.0) as usize).min(self.w - 1);
        let z = (g.y.round().max(0.0) as usize).min(self.h - 1);
        z * self.w + x
    }

    /// Blurred density of a team at a point (nearest cell).
    pub fn density(&self, team: u8, p: Vec2) -> f32 {
        self.d[team as usize][self.cell_index(p)]
    }

    #[inline]
    fn grid_world(&self, x: usize, z: usize) -> Vec2 {
        self.origin + Vec2::new(x as f32, z as f32) * FIELD_CELL
    }

    #[inline]
    fn phi(&self, i: usize) -> f32 {
        self.d[0][i] - self.d[1][i]
    }

    /// Size the field to the battlefield if it is not already: the job's
    /// own field starts empty and follows the terrain of the battle.
    pub(crate) fn size_to(&mut self, min: Vec2, max: Vec2) {
        let w = ((max.x - min.x) / FIELD_CELL).ceil() as usize + 1;
        let h = ((max.y - min.y) / FIELD_CELL).ceil() as usize + 1;
        if self.origin != min || self.w != w || self.h != h {
            *self = Self::new(min, max);
        }
    }

    /// The field of these positions: the density splat and blur per
    /// team, then the contour. Callable from the tick job (every scope
    /// is `util::sim_scope`) and from the main thread alike; the counts
    /// are integers, so the partition into chunks changes no bit.
    pub(crate) fn rebuild(&mut self, pos: &[Vec3], team: &[u8]) {
        if self.w == 0 || self.h == 0 {
            return;
        }
        self.rebuild_density(pos, team);
        self.extract_contour();
    }

    fn rebuild_density(&mut self, pos: &[Vec3], team: &[u8]) {
        // Parallel splat into per-chunk fields, each task clearing its
        // own, then a merge parallel over strips of cells; the blur
        // passes stay serial (the field is only ~12k cells).
        const CHUNK: usize = 16_384;
        let n = pos.len();
        let n_chunks = n.div_ceil(CHUNK);
        let (w, h, origin) = (self.w, self.h, self.origin);
        let cells = w * h;
        self.splat_scratch
            .resize_with(n_chunks.max(self.splat_scratch.len()), Default::default);
        crate::util::sim_scope(|scope| {
            for (ci, chunk_fields) in self.splat_scratch.iter_mut().enumerate().take(n_chunks) {
                scope.spawn(async move {
                    for f in chunk_fields.iter_mut() {
                        f.clear();
                        f.resize(cells, 0.0);
                    }
                    let start = ci * CHUNK;
                    let end = (start + CHUNK).min(n);
                    for i in start..end {
                        let g = (Vec2::new(pos[i].x, pos[i].z) - origin) / FIELD_CELL;
                        let x = (g.x as usize).min(w - 1);
                        let z = (g.y as usize).min(h - 1);
                        chunk_fields[team[i] as usize][z * w + x] += 1.0;
                    }
                });
            }
        });
        // Merge: every task sums the chunk fields over its own strip of
        // cells, for both teams.
        const STRIP: usize = 1024;
        let scratch = &self.splat_scratch[..n_chunks];
        let [d0, d1] = &mut self.d;
        crate::util::sim_scope(|scope| {
            for (si, (s0, s1)) in d0.chunks_mut(STRIP).zip(d1.chunks_mut(STRIP)).enumerate() {
                let off = si * STRIP;
                scope.spawn(async move {
                    let len = s0.len();
                    s0.fill(0.0);
                    s1.fill(0.0);
                    for chunk_fields in scratch {
                        for (dst, src) in s0.iter_mut().zip(&chunk_fields[0][off..off + len]) {
                            *dst += *src;
                        }
                        for (dst, src) in s1.iter_mut().zip(&chunk_fields[1][off..off + len]) {
                            *dst += *src;
                        }
                    }
                });
            }
        });
        for team in 0..2 {
            for _ in 0..3 {
                self.blur_pass(team);
            }
        }
    }

    /// Separable radius-1 box blur (both axes).
    fn blur_pass(&mut self, team: usize) {
        let (w, h) = (self.w, self.h);
        let d = &mut self.d[team];
        let s = &mut self.scratch;
        for z in 0..h {
            let row = z * w;
            for x in 0..w {
                let l = d[row + x.saturating_sub(1)];
                let r = d[row + (x + 1).min(w - 1)];
                s[row + x] = (l + d[row + x] + r) / 3.0;
            }
        }
        for z in 0..h {
            for x in 0..w {
                let u = s[z.saturating_sub(1) * w + x];
                let b = s[(z + 1).min(h - 1) * w + x];
                d[z * w + x] = (u + s[z * w + x] + b) / 3.0;
            }
        }
    }

    /// Marching squares on phi = 0, masked to contact cells.
    fn extract_contour(&mut self) {
        self.segments.clear();
        for z in 0..self.h - 1 {
            for x in 0..self.w - 1 {
                let i00 = z * self.w + x;
                let i10 = i00 + 1;
                let i01 = i00 + self.w;
                let i11 = i01 + 1;
                // Contact: both teams present at any corner of this square.
                let contact = [i00, i10, i01, i11]
                    .iter()
                    .any(|&i| self.d[0][i].min(self.d[1][i]) > CONTACT_T);
                if !contact {
                    continue;
                }
                let f = [self.phi(i00), self.phi(i10), self.phi(i11), self.phi(i01)];
                let mut case = 0usize;
                for (b, v) in f.iter().enumerate() {
                    if *v >= 0.0 {
                        case |= 1 << b;
                    }
                }
                if case == 0 || case == 15 {
                    continue;
                }
                // Corner positions (00,10,11,01 clockwise-ish).
                let p = [
                    self.grid_world(x, z),
                    self.grid_world(x + 1, z),
                    self.grid_world(x + 1, z + 1),
                    self.grid_world(x, z + 1),
                ];
                // Edge interpolators: edge k joins corner k and (k+1)%4.
                let edge = |k: usize| -> Vec2 {
                    let (a, b) = (k, (k + 1) % 4);
                    let t = f[a] / (f[a] - f[b]);
                    p[a].lerp(p[b], t.clamp(0.0, 1.0))
                };
                // Segment table (pairs of edges), ambiguous cases split arbitrarily.
                const TABLE: [&[(usize, usize)]; 16] = [
                    &[],
                    &[(3, 0)],
                    &[(0, 1)],
                    &[(3, 1)],
                    &[(1, 2)],
                    &[(3, 0), (1, 2)],
                    &[(0, 2)],
                    &[(3, 2)],
                    &[(2, 3)],
                    &[(2, 0)],
                    &[(0, 1), (2, 3)],
                    &[(2, 1)],
                    &[(1, 3)],
                    &[(1, 0)],
                    &[(0, 3)],
                    &[],
                ];
                for &(e0, e1) in TABLE[case] {
                    self.segments.push((edge(e0), edge(e1)));
                }
            }
        }
    }

}

pub struct FrontlinePlugin;

impl Plugin for FrontlinePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, init_field)
            .add_systems(
                FixedUpdate,
                (update_field, update_groups)
                    .chain()
                    .after(crate::sim::take_tick)
                    .before(crate::sim::step_sim)
                    .in_set(crate::game_state::SimSet),
            );
    }
}

/// The front's debug drawing.
pub struct FrontlineViewPlugin;

impl Plugin for FrontlineViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (draw_front_gizmos, draw_fight_points, draw_attack_front));
    }
}

fn init_field(mut commands: Commands, terrain: Res<Terrain>) {
    commands.insert_resource(InfluenceField::new(terrain.min(), terrain.max()));
}

/// The density field of this tick's start positions. The taken job
/// built it on the worker and `take_tick` swapped it in; with no job
/// taken it is rebuilt here, inline, from the same positions, over the
/// map the battle is on: a battle may follow one on a map of another size.
pub(crate) fn update_field(
    field: Option<ResMut<InfluenceField>>,
    units: Res<Units>,
    terrain: Res<Terrain>,
    pipeline: Res<crate::sim::TickPipeline>,
    mut stats: ResMut<crate::sim::SimStats>,
) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Field);
    if pipeline.field_from_job {
        return;
    }
    let Some(mut field) = field else { return };
    let t0 = std::time::Instant::now();
    {
        let _span = info_span!("density_field").entered();
        field.size_to(terrain.min(), terrain.max());
        field.rebuild(&units.pos[..], &units.team[..]);
    }
    stats.field_ms = t0.elapsed().as_secs_f32() * 1000.0;
}

/// Refresh group centroids, contact flags, and charge state (bookkeeping
/// only — nothing here steers units).
/// Fraction of living strength that must be fighting for the melee
/// clock and the contact frame to start. The
/// engine tracks both engagedSoldiers count and engagedRatio per
/// enemy unit; a percentage scales to remnants (10 absolute was a
/// third of a 30-man remnant but 1% of a full regiment). Floor of 4
/// so a 2-man trickle against a 50-man remnant never locks.
const ENGAGE_LOCK_FRAC: f32 = 0.03;
const ENGAGE_LOCK_FLOOR: u32 = 4;

/// FL_RETARGET_FOCUS=0: the A/B switch for a regiment retargeted
/// mid-fight. On (the default) its melee with the new target is a focus
/// melee (sim/job.rs `focus`) for as long as the order stands. Off, the
/// break-off ends the tick that melee starts and its men fight whoever
/// they meet, the behaviour before commit 5efb0e4.
fn retarget_focus() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FL_RETARGET_FOCUS").is_ok_and(|v| v == "0"))
}

/// One regiment's sums over its men, in index order.
#[derive(Clone, Default)]
pub(crate) struct RegimentSums {
    pos: Vec2,
    /// The sum of its men's heights (their bodies' middles).
    y: f32,
    count: usize,
    home: Vec2,
    r2: f32,
    /// The farthest living man's squared distance from the centroid.
    far2: f32,
    slot_err: f32,
    front_off: f32,
    back_off: f32,
    /// The foremost living man's distance ahead of the centroid along
    /// the forward vector (`GroupData::lead`).
    lead: f32,
    /// The living men's velocities summed, and their number
    /// (`GroupData::vel`).
    vel: Vec2,
    alive: u32,
    /// Its living men inside each open friend's block within its reach,
    /// in the order of the friends given (`GroupData::inside`).
    inside: Vec<u32>,
    line_sum: f32,
    line_n: u32,
    fight_n: u32,
    /// Of `fight_n`, the men striking a man of the regiment's attack
    /// target, and of `line_sum`/`line_n` their share.
    target_fight_n: u32,
    target_line_sum: f32,
    target_line_n: u32,
    /// With a route frame waiting at a waypoint: the living men past it
    /// (beyond the line through it across the next leg, with the waypoint
    /// in a straight walk of them), and the living men
    /// (`GroupData::frame_past`).
    past: u32,
    living: u32,
}

/// Regiments per pool task in `update_groups`: a task sums about 16k men
/// rather than a regiment's thousand.
pub(crate) const REGIMENTS_PER_TASK: usize = 16;

/// The soldier columns the sums read: the live ones on the main thread,
/// the tick job's shared copies of the same buffers in the job.
#[derive(Clone, Copy)]
pub(crate) struct SumColumns<'a> {
    pub(crate) pos: &'a [Vec3],
    pub(crate) home: &'a [Vec2],
    pub(crate) death_t: &'a [u8],
    pub(crate) vel: &'a [Vec3],
    pub(crate) swing: &'a [u8],
    pub(crate) target: &'a [u32],
    pub(crate) group: &'a [u32],
}

impl<'a> SumColumns<'a> {
    fn of(units: &'a Units) -> Self {
        Self {
            pos: &units.pos[..],
            home: &units.home[..],
            death_t: &units.death_t[..],
            vel: &units.vel[..],
            swing: &units.swing[..],
            target: &units.target[..],
            group: &units.group[..],
        }
    }
}

/// What the sums read of each regiment besides its men: its centroid and
/// home bias from the last tick, its forward vector, its attack target,
/// whether it is an archer regiment, how many times its slots have been
/// dealt (`GroupData::slots_dealt`, which stands for its men's `home`),
/// the blocks of the open friends within its reach, and the line its
/// waiting route frame is passed at (sim/route.rs `frame_line`: the
/// waypoint's index, the waypoint and the leg's direction after it), if
/// it has one, and the grid the men's walk to that waypoint is read on.
/// Built the same way at the kick, for the job, and in
/// `update_groups`: a regiment whose inputs are the same bits in both
/// takes the job's sums.
#[derive(Default)]
pub(crate) struct SumInputs {
    cents: Vec<Vec2>,
    bias: Vec<Vec2>,
    fwd: Vec<Vec2>,
    target: Vec<Option<u32>>,
    bows: Vec<bool>,
    slots: Vec<u32>,
    open: Vec<Vec<(u32, BlockRect)>>,
    lines: Vec<Option<(u32, Vec2, Vec2)>>,
    nav: Option<std::sync::Arc<crate::nav::NavGrid>>,
}

impl SumInputs {
    pub(crate) fn len(&self) -> usize {
        self.cents.len()
    }

    /// Regiment `g`'s inputs are the same bits here and in `other`.
    fn same(&self, other: &SumInputs, g: usize) -> bool {
        let v = |a: Vec2, b: Vec2| a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits();
        let r = |a: &BlockRect, b: &BlockRect| {
            v(a.centre, b.centre)
                && v(a.fwd, b.fwd)
                && a.half_w.to_bits() == b.half_w.to_bits()
                && a.half_d.to_bits() == b.half_d.to_bits()
        };
        v(self.cents[g], other.cents[g])
            && v(self.bias[g], other.bias[g])
            && v(self.fwd[g], other.fwd[g])
            && self.target[g] == other.target[g]
            && self.bows[g] == other.bows[g]
            && self.slots[g] == other.slots[g]
            && self.open[g].len() == other.open[g].len()
            && self.open[g].iter().zip(&other.open[g]).all(|((h, a), (k, b))| h == k && r(a, b))
            && match (self.lines[g], other.lines[g]) {
                (None, None) => true,
                (Some((k, here, dir)), Some((j, there, way))) => {
                    k == j
                        && v(here, there)
                        && v(dir, way)
                        && match (&self.nav, &other.nav) {
                            (None, None) => true,
                            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                            _ => false,
                        }
                }
                _ => false,
            }
    }

    /// Regiment `g`'s sums over its men.
    pub(crate) fn sums(&self, cols: &SumColumns, runs: &[(u32, u32)], g: usize) -> RegimentSums {
        let regiment = (self.cents[g], self.bias[g], self.fwd[g], self.target[g], self.bows[g]);
        let line = self.lines[g].map(|(_, here, dir)| (here, dir));
        regiment_sums(cols, runs, regiment, &self.open[g], line, self.nav.as_deref())
    }
}

/// Every regiment's inputs to the sums, from the regiments and their
/// routes as they stand.
pub(crate) fn sum_inputs(groups: &Groups, routes: Option<&crate::sim::route::Routes>) -> SumInputs {
    // The disorder in the sums measures the block's shape, not its
    // travel: each man's distance from his slot, measured from the
    // regiment's own centroid. That centroid is last tick's; 33 ms old is
    // nothing next to the 2 s smoothing. A block marching in step scores
    // about 0 m, a block broken up in melee several metres.
    let cents: Vec<Vec2> = groups.list.iter().map(|g| g.centroid).collect();
    let bias: Vec<Vec2> = groups.list.iter().map(|g| g.home_bias).collect();
    // The contact frame's input (the frame in `update_groups`): each
    // regiment's forward vector. The sums take from it the regiment's
    // front-most slot and the depth of its men fighting an enemy ahead of
    // the frame.
    let fwd: Vec<Vec2> = groups
        .list
        .iter()
        .map(|g| crate::formation::facing_dir(g.facing))
        .collect();
    let target: Vec<Option<u32>> = groups
        .list
        .iter()
        .map(|g| match g.order {
            Some(crate::orders::Order::Attack(t)) => Some(t),
            _ => None,
        })
        .collect();
    let bows: Vec<bool> = groups.list.iter().map(|g| crate::unit_types::has_missile(g.kind)).collect();
    let slots: Vec<u32> = groups.list.iter().map(|g| g.slots_dealt).collect();
    // Every regiment counts its men inside each open friend's block that
    // one of them could be in: the friend within the regiment's reach
    // (its farthest man last tick, plus a step). A regiment whose men are
    // all far from every open friend lists none and tests nothing.
    // The open regiments first, usually none: then nothing below runs.
    let open_regs: Vec<(u32, &crate::orders::GroupData, BlockRect, f32)> = groups
        .list
        .iter()
        .enumerate()
        .filter(|(_, hd)| hd.count > 0 && hd.spacing == crate::formation::FormSpacing::Open)
        .map(|(h, hd)| (h as u32, hd, crate::formation::block_rect(hd), crate::formation::block_bound(hd)))
        .collect();
    let open: Vec<Vec<(u32, BlockRect)>> = groups
        .list
        .iter()
        .enumerate()
        .map(|(g, gd)| {
            if gd.count == 0 || open_regs.is_empty() {
                return Vec::new();
            }
            open_regs
                .iter()
                .filter(|(h, hd, _, bound)| {
                    *h as usize != g
                        && hd.team == gd.team
                        && hd.centroid.distance(gd.centroid) <= gd.reach + 1.0 + bound
                })
                .map(|(h, _, rect, _)| (*h, *rect))
                .collect()
        })
        .collect();
    // The line each waiting route frame is passed at: the men beyond it
    // are counted with the sums, for the regiments that have one.
    let lines: Vec<Option<(u32, Vec2, Vec2)>> = (0..groups.list.len())
        .map(|g| routes?.frame_line(g, groups.goal(g)?))
        .collect();
    let nav = routes.and_then(|r| r.nav().cloned());
    SumInputs { cents, bias, fwd, target, bows, slots, open, lines, nav }
}

/// One regiment's sums over its men, walking its runs in index order. `pc`
/// and `pb` are its centroid and home bias from the last tick, `f` its
/// forward vector, `tg` its attack target, `bows` whether it is an archer
/// regiment, the only kind whose lead and velocity anything reads,
/// `open` the blocks of the open friends within its reach, empty when
/// there is none, `line` the waypoint its route frame waits at with
/// the unit direction of the leg after it, if it has one, and `nav` the
/// grid a man's straight walk to that waypoint is read on, if the map has
/// one.
fn regiment_sums(
    units: &SumColumns,
    runs: &[(u32, u32)],
    (pc, pb, f, tg, bows): (Vec2, Vec2, Vec2, Option<u32>, bool),
    open: &[(u32, BlockRect)],
    line: Option<(Vec2, Vec2)>,
    nav: Option<&crate::nav::NavGrid>,
) -> RegimentSums {
    let mut a = RegimentSums {
        pos: Vec2::ZERO,
        y: 0.0,
        count: 0,
        home: Vec2::ZERO,
        r2: 0.0,
        far2: 0.0,
        slot_err: 0.0,
        front_off: f32::MIN,
        back_off: f32::MAX,
        lead: f32::MIN,
        vel: Vec2::ZERO,
        alive: 0,
        inside: vec![0; open.len()],
        line_sum: 0.0,
        line_n: 0,
        fight_n: 0,
        target_fight_n: 0,
        target_line_sum: 0.0,
        target_line_n: 0,
        past: 0,
        living: 0,
    };
    for &(s, e) in runs {
        for i in s as usize..e as usize {
            let p = Vec2::new(units.pos[i].x, units.pos[i].z);
            a.front_off = a.front_off.max(units.home[i].dot(f));
            a.back_off = a.back_off.min(units.home[i].dot(f));
            a.pos += p;
            a.y += units.pos[i].y;
            a.count += 1;
            a.home += units.home[i];
            if bows && units.death_t[i] == 0 {
                a.lead = a.lead.max((p - pc).dot(f));
                a.vel += Vec2::new(units.vel[i].x, units.vel[i].z);
                a.alive += 1;
            }
            if !open.is_empty() && units.death_t[i] == 0 {
                for (k, (_, rect)) in open.iter().enumerate() {
                    a.inside[k] += u32::from(rect.distance(p) == 0.0);
                }
            }
            if let Some((here, dir)) = line
                && units.death_t[i] == 0
            {
                a.living += 1;
                // A man has come past the waypoint when he stands beyond
                // its line and can walk straight back to it: a man beyond
                // the line on the other side of a wall from it has not.
                // The walk is read only for the men beyond the line.
                let beyond = (p - here).dot(dir) > 0.0;
                a.past += u32::from(beyond && nav.is_none_or(|nav| nav.walk_line(p, here)));
            }
            let d2 = (p - pc).length_squared();
            a.r2 += d2;
            if units.death_t[i] == 0 {
                a.far2 = a.far2.max(d2);
            }
            a.slot_err += (p - pc - units.home[i] + pb).length();
            // Ground-truth contact: a unit in WIND-UP has an enemy in reach
            // and is striking. TW rule: one soldier fighting engages the
            // regiment. (`target` is stale outside a swing cycle and `swing`
            // spawns in Recover for strike staggering, so neither is usable.)
            // A bow DRAW is a wind-up too but not melee: counting it made
            // an archer regiment "engaged" the moment it drew, which
            // silenced its own fire solution before the first loose.
            if units.death_t[i] == 0
                && units.swing[i] & crate::units::SWING_STATE_MASK
                    == crate::units::SWING_WINDUP
                && units.swing[i] & crate::units::SWING_RANGED == 0
            {
                a.fight_n += 1;
                let ti = units.target[i] as usize;
                let at_target = ti < units.pos.len() && Some(units.group[ti]) == tg;
                if at_target {
                    a.target_fight_n += 1;
                }
                if ti < units.pos.len() {
                    let d = Vec2::new(units.pos[ti].x - p.x, units.pos[ti].z - p.y);
                    if d.dot(f) > 0.5 * d.length() {
                        a.line_sum += p.dot(f);
                        a.line_n += 1;
                        if at_target {
                            a.target_line_sum += p.dot(f);
                            a.target_line_n += 1;
                        }
                    }
                }
            }
        }
    }
    a
}

pub(crate) fn update_groups(
    units: Res<Units>,
    runs: Res<crate::sim::RegimentRuns>,
    mut groups: ResMut<Groups>,
    routes: Option<Res<crate::sim::route::Routes>>,
) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Groups);
    let n = groups.list.len();
    let inputs = sum_inputs(&groups, routes.as_deref());
    let sums = gather_sums(&units, &runs, &inputs, n);
    let SumInputs { cents: prev_cents, fwd, target: attack_target, open, lines: frame_lines, nav, .. } = inputs;
    let counts: Vec<usize> = sums.iter().map(|a| a.count).collect();
    let fighting: Vec<bool> = sums.iter().map(|a| a.fight_n > 0).collect();
    let cents: Vec<Vec2> = sums
        .iter()
        .map(|a| if a.count > 0 { a.pos / a.count as f32 } else { Vec2::ZERO })
        .collect();
    let teams: Vec<u8> = groups.list.iter().map(|g| g.team).collect();
    let broken: Vec<bool> = groups.list.iter().map(|g| g.state.is_broken()).collect();
    let floors: Vec<f32> = sums
        .iter()
        .zip(&groups.list)
        .map(|(a, g)| if a.count > 0 { a.y / a.count as f32 - crate::unit_types::half_height(g.kind as usize) } else { g.floor })
        .collect();
    let tk = GroupsTick {
        sums: &sums,
        counts: &counts,
        fighting: &fighting,
        cents: &cents,
        teams: &teams,
        broken: &broken,
        prev_cents: &prev_cents,
        fwd: &fwd,
        attack_target: &attack_target,
        open: &open,
        frame_lines: &frame_lines,
        floors: &floors,
        nav: nav.as_deref(),
    };
    // For every attacker, whether a living friend stands between it and
    // its target, by the attack front's own test (orders.rs
    // `front_on_outline`), on the places as they stood last tick. Only the
    // no second charge rule reads it.
    let friend_between: Option<Vec<bool>> = no_second_charge().then(|| {
        (0..n)
            .map(|g| match groups.list[g].order {
                Some(crate::orders::Order::Attack(t)) if (t as usize) < n && groups.list[t as usize].count > 0 => {
                    groups.front_on_outline(g, t as usize).is_some()
                }
                _ => false,
            })
            .collect()
    });

    for (g, group) in groups.list.iter_mut().enumerate() {
        if !take_sums(g, group, &tk) {
            continue;
        }
        let nearest_formed = look_for_enemies(g, group, &tk);
        let e = engagement(g, group, &tk);
        melee_clock(g, group, &tk, &e, nearest_formed);
        contact_frame(g, group, &tk, &e);
        let friend = friend_between.as_ref().is_some_and(|v| v[g]);
        charge_phase(g, group, &tk, e.engaged, friend, nearest_formed.is_some());
    }
}

/// Every regiment's sums over its men: the tick job's where they hold,
/// the rest summed here.
#[inline]
fn gather_sums(
    units: &Units,
    runs: &crate::sim::RegimentRuns,
    inputs: &SumInputs,
    n: usize,
) -> Vec<RegimentSums> {
    // The sums over the men. The tick job took them from the columns it
    // was kicked with, which are the columns here (sim/mod.rs `take_tick`
    // checks that no write copied one of them), walking the same runs in
    // the same order, so the same bits. A regiment whose own inputs
    // changed since the kick (an order, a facing, an opening, its slots
    // dealt again, its route frame's line) is summed here instead, and
    // so is every regiment when the job left no sums: a pool task per few
    // regiments, each regiment's runs walked in index order, the same
    // additions in the same order as one scan of the army, regiment by
    // regiment. Bevy's scope returns the tasks' results in spawn order.
    let from_job: Vec<bool> = (0..n).map(|g| runs.job_sums_valid && inputs.same(&runs.job_inputs, g)).collect();
    let cols = SumColumns::of(units);
    let (inputs_r, cols_r) = (&inputs, &cols);
    let tick_log_sums = crate::frame_log::tick::time(crate::frame_log::tick::Part::GroupsSums);
    let missing: Vec<usize> = (0..n).filter(|&g| !from_job[g]).collect();
    let batches: Vec<Vec<RegimentSums>> = if missing.is_empty() {
        Vec::new()
    } else {
        bevy::tasks::ComputeTaskPool::get().scope(|scope| {
            for batch in missing.chunks(REGIMENTS_PER_TASK) {
                scope.spawn(async move {
                    batch.iter().map(|&g| inputs_r.sums(cols_r, runs.of(g), g)).collect::<Vec<RegimentSums>>()
                });
            }
        })
    };
    let mut computed = batches.into_iter().flatten();
    let sums: Vec<RegimentSums> = (0..n)
        .map(|g| if from_job[g] { runs.job_sums[g].clone() } else { computed.next().expect("a sum per missing regiment") })
        .collect();
    drop(tick_log_sums);
    sums
}

/// What every regiment's update reads of this tick: the sums, the
/// per-regiment numbers taken from them and from the regiments, and the
/// sum inputs.
#[derive(Clone, Copy)]
struct GroupsTick<'a> {
    sums: &'a [RegimentSums],
    counts: &'a [usize],
    fighting: &'a [bool],
    cents: &'a [Vec2],
    teams: &'a [u8],
    broken: &'a [bool],
    prev_cents: &'a [Vec2],
    fwd: &'a [Vec2],
    attack_target: &'a [Option<u32>],
    open: &'a [Vec<(u32, BlockRect)>],
    frame_lines: &'a [Option<(u32, Vec2, Vec2)>],
    /// Each regiment's floor this tick (`GroupData::floor`), taken from
    /// the sums before any regiment is updated, so that a regiment reads
    /// this tick's floor of every other, updated or not yet.
    floors: &'a [f32],
    /// The grid a contact frame's place and the straight walk between
    /// two regiments are read on, if the map has one.
    nav: Option<&'a crate::nav::NavGrid>,
}

/// Whether the men of a regiment centred at `a` with their feet at
/// `floor_a` walk straight to one centred at `b` on `floor_b`: on a wall
/// map both floors must stand within 3 m of the same height over the
/// drawn ground, and the whole line between the centres must be open on
/// the grid and end on that floor (`NavGrid::walk_line_whole_floors`). A
/// regiment on the wall's walk or in a drum and one on the ground below,
/// or two with a wall or a house between them, do not, however near in
/// plan. Always where no ground blocks (no grid), and on the same level
/// where a centre lies on ground nobody stands on (a block wrapped round
/// a corner), since the line from there tells nothing.
pub(crate) fn meets(nav: Option<&crate::nav::NavGrid>, (a, floor_a): (Vec2, f32), (b, floor_b): (Vec2, f32)) -> bool {
    let Some(nav) = nav else { return true };
    if let (Some(ga), Some(gb)) = (nav.drawn_ground(a), nav.drawn_ground(b))
        && ((floor_a - ga) - (floor_b - gb)).abs() >= 3.0
    {
        return false;
    }
    let stood_on = |p: Vec2, floor: f32| nav.walk_line_whole_floors(p, floor, p, Some(floor));
    nav.walk_line_whole_floors(a, floor_a, b, Some(floor_b)) || !stood_on(a, floor_a) || !stood_on(b, floor_b)
}

/// Where a regiment stands against the fight this tick (`engagement`).
struct Engagement {
    engaged: bool,
    lock_threshold: u32,
    fight_n: u32,
    line_sum: f32,
    line_n: u32,
    moving: bool,
}

/// The regiment's numbers from its sums: count, centre, reach, inside,
/// disorder and footprint. False for a regiment with nobody left.
#[inline]
fn take_sums(g: usize, group: &mut crate::orders::GroupData, tk: &GroupsTick) -> bool {
    let GroupsTick { sums, counts, cents, open, frame_lines, floors, nav, .. } = *tk;
    group.count = counts[g];
    group.frame_past = frame_lines[g].map(|(k, _, _)| (k, sums[g].past, sums[g].living));
    if counts[g] == 0 {
        group.on_wipeout();
        return false;
    }
    group.centroid = cents[g];
    group.floor = floors[g];
    group.over = nav.and_then(|nav| nav.drawn_ground(cents[g])).map_or(0.0, |ground| floors[g] - ground);
    group.home_bias = sums[g].home / counts[g] as f32;
    // Measured against last tick's centroid, a step at most off.
    group.lead = if sums[g].lead > f32::MIN { sums[g].lead } else { 0.0 };
    group.vel = if sums[g].alive > 0 { sums[g].vel / sums[g].alive as f32 } else { Vec2::ZERO };
    group.reach = sums[g].far2.sqrt();
    group.inside = open[g].iter().zip(&sums[g].inside).map(|(&(h, _), &c)| (h, c)).collect();
    // Formation disorder: how far the regiment stands from its slots,
    // smoothed ~2 s. Only Rect makes the discipline claim.
    let err = if group.shape == crate::formation::FormShape::Rect {
        sums[g].slot_err / counts[g] as f32
    } else {
        0.0
    };
    group.disorder += (err - group.disorder) / 60.0;
    // Footprint radius: RMS distance x 1.5 reaches the block edge
    // (uniform disc: RMS = R/sqrt(2)); smoothed like disorder.
    let r = (sums[g].r2 / counts[g] as f32).sqrt() * 1.5;
    group.radius += (r - group.radius) / 60.0;
    true
}

/// The enemy regiments about it: the threat, the cheer and whether it is
/// near a hostile. Gives the centre of the nearest formed enemy its men
/// walk straight to (`meets`): one on the wall's walk above it or behind
/// a wall is no fight its men can walk into.
#[inline]
fn look_for_enemies(g: usize, group: &mut crate::orders::GroupData, tk: &GroupsTick) -> Option<Vec2> {
    let n = tk.counts.len();
    let GroupsTick { counts, cents, teams, broken, floors, nav, .. } = *tk;
    let mut nearest_d2 = ENEMY_NEAR_R * ENEMY_NEAR_R;
    let mut threat = Vec2::ZERO;
    let mut hostile = false;
    let mut nearest_formed_d2 = ENEMY_NEAR_R * ENEMY_NEAR_R;
    let mut nearest_formed: Option<Vec2> = None;
    for t in 0..n {
        if t != g && counts[t] > 0 && teams[t] != group.team {
            let d2 = cents[t].distance_squared(group.centroid);
            if d2 < nearest_d2 {
                nearest_d2 = d2;
                threat = cents[t] - group.centroid;
            }
            if !broken[t] && d2 < nearest_formed_d2 && meets(nav, (group.centroid, floors[g]), (cents[t], floors[t])) {
                nearest_formed_d2 = d2;
                nearest_formed = Some(cents[t]);
            }
            if d2 < ENEMY_NEAR_R * ENEMY_NEAR_R && !broken[t] {
                hostile = true;
            }
        }
    }
    group.enemy_near = threat != Vec2::ZERO;
    group.threat_dir = threat.normalize_or_zero();
    // Victory cheer: the last UNBROKEN enemy regiment nearby routed
    // or died — the line roars (render-only, ~5 s).
    if group.hostile_near && !hostile && !group.state.is_broken() {
        group.celebrate = CELEBRATE_TICKS;
        info!("regiment {g} CHEERS");
    }
    if hostile || group.state.is_broken() {
        group.celebrate = 0;
    } else {
        group.celebrate = group.celebrate.saturating_sub(1);
    }
    group.hostile_near = hostile;
    nearest_formed
}

/// The engaged flag, a new target's break-off, and the men who count
/// toward a melee.
#[inline]
fn engagement(g: usize, group: &mut crate::orders::GroupData, tk: &GroupsTick) -> Engagement {
    let GroupsTick { sums, fighting, attack_target, .. } = *tk;
    if fighting[g] {
        group.engage_hold = ENGAGE_HOLD_TICKS;
    } else {
        group.engage_hold = group.engage_hold.saturating_sub(1);
    }
    let engaged = group.engage_hold > 0;
    let lock_threshold = ((group.count as f32 * ENGAGE_LOCK_FRAC) as u32).max(ENGAGE_LOCK_FLOOR);
    // A new attack target while fighting (orders.rs `retarget`): the
    // regiment leaves its fight and marches on the new one, and its
    // melee, when it comes, is with that target alone. It lasts while
    // the order stands and the regiment stays engaged.
    let target = attack_target[g];
    if engaged && target.is_some() && target != group.seen_target {
        group.retarget = true;
        group.melee_ticks = 0;
        if group.contact.active {
            group.contact.clear();
            info!("regiment {g} releases its contact frame");
        }
        info!("regiment {g} breaks off for its new target");
    }
    group.seen_target = target;
    if group.retarget && (!engaged || target.is_none()) {
        group.retarget = false;
        info!("regiment {g} ends its break-off");
    }
    // The men who count toward starting a melee and laying a contact
    // frame: all who strike, or after a retarget only those striking
    // the target.
    let (fight_n, line_sum, line_n) = if group.retarget {
        (sums[g].target_fight_n, sums[g].target_line_sum, sums[g].target_line_n)
    } else {
        (sums[g].fight_n, sums[g].line_sum, sums[g].line_n)
    };
    // Under a Move order, or on the way to a new target, the regiment
    // has no fight: its melee clock stops.
    let breaking_off = group.retarget && group.melee_ticks == 0 && fight_n < lock_threshold;
    let moving = matches!(group.order, Some(crate::orders::Order::Move(_))) || breaking_off;
    if engaged != group.engaged {
        info!(
            "regiment {g} {}",
            if engaged { "ENGAGED" } else { "DISENGAGED" }
        );
    }
    Engagement { engaged, lock_threshold, fight_n, line_sum, line_n, moving }
}

/// The melee clock and the fight point.
#[inline]
fn melee_clock(g: usize, group: &mut crate::orders::GroupData, tk: &GroupsTick, e: &Engagement, nearest_formed: Option<Vec2>) {
    let GroupsTick { counts, cents, .. } = *tk;
    let Engagement { engaged, lock_threshold, fight_n, moving, .. } = *e;
    // Contact frame. An attacking regiment's slots are laid on its
    // target's live center, which is right for the approach but
    // wrong in melee: every slot sits inside the enemy and moves
    // with it, so rear men lean on the backs ahead and whole blocks
    // slide after a moving center. So once a real share of the
    // regiment is fighting, whoever the enemy is, and its block has
    // stopped coming on (a charge's crash has ended, a walk at its
    // target across open ground has stopped), the frame holds
    // (`contact_frame`): sideways on its target's centre or where the
    // block stands, and in depth with its front slot on the fight
    // line, the mean position of the men striking at an enemy ahead,
    // as it stands at contact. Then the frame stays put for the whole
    // fight: a file with no enemy in front of it holds its slots, and
    // men who see an enemy go to him themselves (sim/soldier/).
    // Built from the regiment's own slot geometry, so any width,
    // depth and spacing works.
    // Melee clock and fight point (sim/soldier/fight.rs joins the men out of
    // sight of an enemy to the fight after their own delay). The
    // clock starts at the count gate, so a stray poke does not pull
    // a whole regiment in; M2TW engages a unit when enough enemy
    // soldiers are in its proximity zone.
    // The crash of a charge: the block keeps coming until the enemy
    // has stopped it; only then does the melee begin.
    if engaged
        && !group.state.is_broken()
        && !group.charge.crashing
        && !moving
        && (group.melee_ticks > 0 || fight_n >= lock_threshold)
    {
        if group.retarget && group.melee_ticks == 0 {
            info!("regiment {g} fights its new target");
        }
        group.melee_ticks = group.melee_ticks.saturating_add(1);
    } else {
        // The melee is over: its men come back into formation as each
        // loses sight of the enemy (sim/soldier/fight.rs decide_to_join). A
        // regiment with no attack order re-forms where it stands,
        // M2TW's discrete reforming state; an attacker's order lays its
        // slots again; a tower's garrison keeps its posts.
        if group.melee_ticks > 0
            && group.shape == crate::formation::FormShape::Rect
            && !group.state.is_broken()
            && !matches!(group.order, Some(crate::orders::Order::Attack(_)))
            && group.garrison.is_none()
        {
            group.anchor = group.centroid;
            group.reform = true;
        }
        group.melee_ticks = 0;
    }
    if group.retarget && group.melee_ticks > 0 && !retarget_focus() {
        group.retarget = false;
        info!("regiment {g} ends its break-off (FL_RETARGET_FOCUS=0)");
    }
    // No fight point without a fight: a Move order takes the regiment
    // out (M2TW's WITHDRAW), so its men leave the melee
    // and walk where they were sent.
    // An ordered target stays the fight while it has men, routing
    // too: the regiment pursues it, as its march does (orders.rs
    // `goal`), instead of turning to whatever formed enemy is near.
    // Not from a contact frame laid with stone between the block and
    // that target (`ContactState::reach`): the regiment was met
    // on its way round, its fight is the enemy at hand, and its men
    // out of their ranks walking to the target's centre would walk
    // along the foot of the wall it stands behind.
    group.fight_point = if group.melee_ticks > 0 && !group.hold && !moving {
        match group.order {
            Some(crate::orders::Order::Attack(t))
                if counts[t as usize] > 0 && (!group.contact.active || group.contact.reach) =>
            {
                Some(cents[t as usize])
            }
            _ => nearest_formed,
        }
    } else {
        None
    };
}

/// The contact frame and the fighting line.
#[inline]
fn contact_frame(g: usize, group: &mut crate::orders::GroupData, tk: &GroupsTick, e: &Engagement) {
    let GroupsTick { sums, counts, cents, broken, fwd, floors, nav, .. } = *tk;
    let Engagement { engaged, lock_threshold, fight_n, line_sum, line_n, .. } = *e;
    let attacking = matches!(group.order, Some(crate::orders::Order::Attack(t))
        if counts[t as usize] > 0 && !broken[t as usize]);
    let formed = group.shape == crate::formation::FormShape::Rect
        && !group.state.is_broken();
    if formed
        && attacking
        && engaged
        && !group.charge.crashing
        && (group.contact.active || (fight_n >= lock_threshold && !advancing(group, tk)))
    {
        let f = fwd[g];
        let r = Vec2::new(f.y, -f.x);
        if !group.contact.active {
            group.contact.active = true;
            let mut depth = (group.centroid - group.home_bias).dot(f);
            if line_n > 0 {
                depth = line_sum / line_n as f32 - sums[g].front_off;
            }
            // Sideways the frame stays on its target's center while the
            // regiment fights that target front to front: an attack lays
            // the slots around it, and snapping to the men's average
            // instead sent a wide line's flanks, still converging,
            // walking back out. Front to front: its men strike the
            // target, the target's center lies ahead of the block,
            // within its own half width to either side, and the frame's
            // place is a straight walk for the block on its floor. A
            // regiment met on its way by another enemy, or with its
            // target off to one side of its whole block (on the wall's
            // walk far along it, in a drum, past a friend it fights
            // beside), holds where its block stands: a frame at the
            // target's side position would lie far along the wall's
            // foot or in the friend's ranks, and its men would walk
            // there.
            let own = (group.centroid - group.home_bias).dot(r);
            // The frame's place is on the block's own floor; the target
            // stands on its own.
            let walks = |a: Vec2, b: Vec2, floor_b: Option<f32>| {
                nav.is_none_or(|nav| nav.walk_line_whole_floors(a, group.floor, b, floor_b))
            };
            (group.contact.lateral, group.contact.reach) = match group.order {
                Some(crate::orders::Order::Attack(t)) => {
                    let to = cents[t as usize];
                    let lateral = to.dot(r);
                    let (files, _, pitch) = crate::formation::grid(group);
                    let half_width = (files - 1) as f32 * 0.5 * pitch.x;
                    let front_to_front = sums[g].target_fight_n > 0
                        && (lateral - own).abs() <= half_width
                        && walks(group.centroid, r * lateral + f * depth, None);
                    (if front_to_front { lateral } else { own }, walks(group.centroid, to, Some(floors[t as usize])))
                }
                _ => (own, false),
            };
            group.anchor = r * group.contact.lateral + f * depth;
            info!("regiment {g} holds a contact frame");
        }
    } else if group.contact.active {
        group.contact.clear();
        info!("regiment {g} releases its contact frame");
    }
    // Its fighting line, live, for as long as its melee runs: a tenth
    // of the way to where its men striking at an enemy ahead stand now,
    // set outright the first time; kept while nobody strikes. It does
    // not wait for a contact frame: a regiment met at ease before its
    // automatic attack order came has no order and so no frame, and
    // under the friction contact its men behind the front walk straight
    // ahead to this line all the same (sim/soldier/motion.rs `join_goal`).
    if engaged && group.melee_ticks > 0 {
        if line_n > 0 {
            let now = line_sum / line_n as f32;
            group.fight_line =
                if group.fight_line.is_nan() { now } else { group.fight_line + (now - group.fight_line) * 0.1 };
        }
    } else {
        group.fight_line = f32::NAN;
    }
    group.engaged = engaged;
}

/// Returns true while a walking attacking regiment is still advancing
/// across open ground toward a target it has not charged. Delaying the
/// contact frame until `approach_speed` falls below `CRASH_STALL` keeps
/// early corner contact from freezing the rest of the formation short of
/// the fight. Targets unreachable by a straight walk (walls, drums) lock
/// immediately.
#[inline(never)]
fn advancing(group: &crate::orders::GroupData, tk: &GroupsTick) -> bool {
    let GroupsTick { cents, floors, nav, .. } = *tk;
    match group.order {
        Some(crate::orders::Order::Attack(t)) => {
            !group.charge.active
                && group.charge.spent_on != Some(t)
                && group.charge.approach_speed >= CRASH_STALL
                && nav.is_none_or(|nav| {
                    nav.walk_line_whole_floors(group.centroid, group.floor, cents[t as usize], Some(floors[t as usize]))
                })
        }
        _ => false,
    }
}

/// A regiment whose charge at its attack target has ended starts no new
/// charge at that target while a living friend stands between it and the
/// target (`charge_phase`). A second charge with friends between ends in
/// their backs: its rear ranks run on and flow through the unit ahead. The
/// first charge, from behind a friend or not, is untouched; a new target
/// or a clear way lets it charge again, a new order on the same target
/// does not. FL_CHARGE_AGAIN=1 turns it off.
#[inline]
pub(crate) fn no_second_charge() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::util::env_or("FL_CHARGE_AGAIN", 0u32) == 0)
}

/// The approach speed, the charge and the crash. `hostile_reach`: an
/// unbroken enemy regiment stands within ENEMY_NEAR_R where the
/// regiment's men walk straight to it (`look_for_enemies`).
#[inline]
fn charge_phase(
    g: usize,
    group: &mut crate::orders::GroupData,
    tk: &GroupsTick,
    engaged: bool,
    friend_between: bool,
    hostile_reach: bool,
) {
    let GroupsTick { sums, counts, cents, prev_cents, fwd, floors, nav, .. } = *tk;
    // The spent charge belongs to one target (`no_second_charge`): an
    // order that names another one, or none, clears it.
    if !matches!(group.order, Some(crate::orders::Order::Attack(t)) if Some(t) == group.charge.spent_on) {
        group.charge.spent_on = None;
    }
    // How fast the regiment's centre closes on its attack target: the
    // mean of its men's velocities toward it, smoothed like adv_speed.
    let toward = match group.order {
        Some(crate::orders::Order::Attack(t)) if counts[t as usize] > 0 => {
            (cents[t as usize] - group.centroid).normalize_or_zero()
        }
        _ => Vec2::ZERO,
    };
    let v_toward = (group.centroid - prev_cents[g]).dot(toward) / TICK_DT;
    group.charge.approach_speed += (v_toward - group.charge.approach_speed) * 0.1;
    // A charge is a run at the enemy: a regiment starts one when it
    // closes on its target at a walk or faster, and keeps it until it
    // has all but stopped. A regiment held up behind its own ranks
    // never runs, so it never charges (no sprint, no charge pace, no
    // charge cries) until it is free to run again.
    let running = group.charge.approach_speed
        >= if group.charge.active { CRASH_STALL } else { crate::sim::soldier::GOING_SPEED };

    // Charge phase: explicit attack order, inside charge range of the
    // target, not yet in contact, and running at it. An exhausted
    // regiment has no charge (`fatigue::cannot_charge`): no charge pace,
    // no sprint, no cries and no charge's fatigue.
    let charging = if engaged || group.state.is_broken() || crate::fatigue::cannot_charge(group.fatigue) {
        group.charge.refused = false;
        false
    } else if let Some(crate::orders::Order::Attack(t)) = group.order {
        // An archer regiment with arrows left is VOLLEYING, not
        // charging — its attack order is a fire order (the
        // stand-off), even at point-blank. Gated on ammo rather
        // than the firing flag, which is down under a fresh order
        // until its first man draws. Out of ammo, the same order
        // is a real knife charge and flags like one.
        let t = t as usize;
        // A regiment in range of any unbroken enemy regiment
        // (`hostile_near`, the same 60 m) counts as in range too: one
        // ordered onto an enemy unit behind the enemy's front runs into
        // the front unit first, and that run is a charge too. Either enemy counts only where the
        // regiment's men walk straight to it (`meets`, `hostile_reach`):
        // a run at a target on the wall's walk above, or behind a wall,
        // ends at the stone.
        let near = (cents[t].distance(group.centroid) < CHARGE_RANGE
            && meets(nav, (group.centroid, floors[g]), (cents[t], floors[t])))
            || hostile_reach;
        let start = counts[t] > 0
            && near
            && !(crate::unit_types::has_missile(group.kind)
                && group.ammo_left > 0
                && !group.melee)
            && running;
        // A regiment whose charge at this target has ended does not start
        // another at it while a friend stands between (`no_second_charge`);
        // one already in its charge keeps it.
        let spent = no_second_charge()
            && !group.charge.active
            && friend_between
            && group.charge.spent_on == Some(t as u32);
        // Log only: the first tick of each run of refused starts.
        if start && spent && !group.charge.refused {
            info!("regiment {g} DOES NOT CHARGE AGAIN");
        }
        group.charge.refused = start && spent;
        start && !spent
    } else {
        group.charge.refused = false;
        false
    };
    // The tick a charge at the attack target ends (CHARGE ENDS below,
    // engaged or not), that target is spent.
    if group.charge.active
        && !charging
        && let Some(crate::orders::Order::Attack(t)) = group.order
    {
        group.charge.spent_on = Some(t);
    }
    if charging != group.charge.active {
        info!(
            "regiment {g} {}",
            if charging { "CHARGES" } else { "CHARGE ENDS" }
        );
    }
    // The crash: a charging regiment that engages keeps its block
    // moving (M2TW runs the charge task until most of the unit has
    // charged) until the enemy has stopped it, read off its centroid's
    // smoothed forward speed, or until its rear has had time to arrive.
    let v_fwd = (group.centroid - prev_cents[g]).dot(fwd[g]) / TICK_DT;
    group.charge.adv_speed += (v_fwd - group.charge.adv_speed) * 0.1;
    if group.charge.active && !charging && engaged && group.melee_ticks == 0 && !group.charge.crashing {
        group.charge.crashing = true;
        group.charge.crash_ticks = 0;
        // The rear needs depth / pace to arrive; that long at most.
        let depth = (sums[g].front_off - sums[g].back_off).max(0.0);
        group.charge.crash_cap = ((depth / CRASH_PACE / TICK_DT) as u16).clamp(30, CRASH_MAX_TICKS);
        info!("regiment {g} CRASHES");
    } else if group.charge.crashing {
        group.charge.crash_ticks = group.charge.crash_ticks.saturating_add(1);
        let stalled = group.charge.crash_ticks > 15 && group.charge.adv_speed < CRASH_STALL;
        if stalled || group.charge.crash_ticks > group.charge.crash_cap || !engaged {
            group.charge.crashing = false;
            info!("regiment {g} CRASH ENDS ({} ticks)", group.charge.crash_ticks);
        }
    }
    group.charge.active = charging;
}

/// With the debug overlay on (F3): each selected regiment's fight point,
/// where its men with nobody in reach go to join (sim/soldier/), as a
/// ring on the ground joined to the regiment's centre. A regiment breaking
/// off for a new target (orders.rs `retarget`) shows its line dashed
/// toward that target instead, having no fight point.
fn draw_fight_points(
    settings: Res<crate::settings::Settings>,
    selection: Res<crate::orders::Selection>,
    groups: Res<crate::orders::Groups>,
    terrain: Res<Terrain>,
    mut gizmos: Gizmos,
) {
    if !settings.interface.debug_overlay() {
        return;
    }
    const FIGHT: Color = Color::srgb(0.95, 0.35, 0.85);
    let lift = |p: Vec2, up: f32| Vec3::new(p.x, terrain.height_at(p.x, p.y) + up, p.y);
    for (g, gd) in groups.list.iter().enumerate() {
        if !selection.regiments.get(g).copied().unwrap_or(false) || gd.count == 0 {
            continue;
        }
        let from = lift(gd.centroid, 2.0);
        if let Some(fp) = gd.fight_point {
            let at = lift(fp, 2.0);
            gizmos.line(from, at, FIGHT);
            gizmos.circle(
                Isometry3d::new(lift(fp, 0.4), Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                2.5,
                FIGHT,
            );
            gizmos.line(lift(fp, 0.4), at, FIGHT);
        } else if gd.retarget
            && let Some(crate::orders::Order::Attack(t)) = gd.order
            && let Some(tg) = groups.list.get(t as usize)
        {
            // Dashes toward the new target: 2 m on, 2 m off.
            let to = lift(tg.centroid, 2.0);
            let len = from.distance(to);
            let dir = (to - from) / len.max(1e-3);
            let mut d = 0.0;
            while d < len {
                gizmos.line(from + dir * d, from + dir * (d + 2.0).min(len), FIGHT);
                d += 4.0;
            }
        }
    }
}

/// With the attack front on (orders.rs `attack_front`) and the debug
/// overlay on (F3), for each selected regiment under an attack order with
/// a living target. The contact point is where the regiment's front, on
/// the line from its centre to its target's centre, first meets an enemy
/// outline (orders.rs `outline_contact`), drawn as a ring with a post joined to
/// the regiment's centre, with the enemy outline it was cut against in
/// orange. With a friend between, the regiment is sent there: the ring
/// is bright yellow and the regiment's own outline where it will stand
/// (at its goal, facing along the line) is cyan. With no friend between,
/// the regiment is still sent to its target's centre: the ring is dim
/// yellow, and a red ring with a post marks the real goal (`Groups::goal`)
/// with the regiment's outline there dashed in red. A regiment holding a
/// contact frame also shows the frame (its block about the frame's
/// anchor, where its slots stand instead of any goal) in white. Outlines
/// are the formation code's block without its metre of margin, the
/// outline `outline_entry` cuts. FL_ATTACK_FRONT_VIZ=1 draws it for
/// every attacking regiment, F3 and selection or not. Draws only.
fn draw_attack_front(
    settings: Res<crate::settings::Settings>,
    selection: Res<crate::orders::Selection>,
    groups: Res<crate::orders::Groups>,
    terrain: Res<Terrain>,
    mut gizmos: Gizmos,
) {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var("FL_ATTACK_FRONT_VIZ").is_ok_and(|v| v == "1"));
    if !crate::orders::attack_front() || !(all || settings.interface.debug_overlay()) {
        return;
    }
    const RING: Color = Color::srgb(1.0, 0.95, 0.1);
    const RING_DIM: Color = Color::srgb(0.55, 0.5, 0.08);
    const OWN: Color = Color::srgb(0.2, 0.95, 1.0);
    const ENEMY: Color = Color::srgb(1.0, 0.55, 0.1);
    const GOAL: Color = Color::srgb(1.0, 0.1, 0.1);
    const FRAME: Color = Color::WHITE;
    let lift = |p: Vec2, up: f32| Vec3::new(p.x, terrain.height_at(p.x, p.y) + up, p.y);
    let flat = |p: Vec3| Isometry3d::new(p, Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2));
    // A block outline about `centre` facing `fwd`, half sizes without the margin.
    let outline = |centre: Vec2, fwd: Vec2, half_w: f32, half_d: f32| {
        let right = Vec2::new(fwd.y, -fwd.x);
        let corner = |sw: f32, sd: f32| lift(centre + right * (sw * half_w) + fwd * (sd * half_d), 0.4);
        [corner(-1.0, 1.0), corner(1.0, 1.0), corner(1.0, -1.0), corner(-1.0, -1.0), corner(-1.0, 1.0)]
    };
    // Regiment `gd`'s block about `centre`, facing `fwd` (its own facing
    // when ZERO), in `color`; `dash` draws its edges 2 m on, 2 m off, so
    // an outline drawn on the same place still shows between the dashes.
    let block = |gizmos: &mut Gizmos, gd: &crate::orders::GroupData, centre: Vec2, fwd: Vec2, color: Color, dash: bool| {
        let r = crate::formation::block_rect_at(gd, centre);
        if r.fwd == Vec2::ZERO {
            gizmos.circle(flat(lift(centre, 0.4)), r.half_w, color);
            return;
        }
        let f = if fwd == Vec2::ZERO { r.fwd } else { fwd };
        let corners = outline(centre, f, (r.half_w - 1.0).max(0.0), (r.half_d - 1.0).max(0.0));
        if !dash {
            gizmos.linestrip(corners, color);
            return;
        }
        for edge in corners.windows(2) {
            let (p, q) = (edge[0], edge[1]);
            let len = p.distance(q);
            let dir = (q - p) / len.max(1e-3);
            let mut s = 0.0;
            while s < len {
                gizmos.line(p + dir * s, p + dir * (s + 2.0).min(len), color);
                s += 4.0;
            }
        }
    };
    // A ring with a post at `p`, joined to `from`.
    let marker = |gizmos: &mut Gizmos, from: Vec3, p: Vec2, radius: f32, color: Color| {
        gizmos.line(from, lift(p, 2.0), color);
        gizmos.line(lift(p, 0.4), lift(p, 2.0), color);
        gizmos.circle(flat(lift(p, 0.4)), radius, color);
    };
    for (g, gd) in groups.list.iter().enumerate() {
        if gd.count == 0 || !(all || selection.regiments.get(g).copied().unwrap_or(false)) {
            continue;
        }
        let Some(crate::orders::Order::Attack(t)) = gd.order else { continue };
        let t = t as usize;
        if groups.list.get(t).is_none_or(|td| td.count == 0) {
            continue;
        }
        let a = gd.centroid;
        let from = lift(a, 2.0);
        if gd.contact.active {
            block(&mut gizmos, gd, gd.anchor, Vec2::ZERO, FRAME, false);
        }
        let Some((goal, point, friend)) = groups.outline_contact(g, t) else { continue };
        let d = (groups.list[t].centroid - a).normalize_or_zero();
        if friend {
            // Where the regiment will stand: its block at the goal, facing along the line.
            block(&mut gizmos, gd, goal, d, OWN, false);
        } else if let Some(real) = groups.goal(g) {
            // Where the regiment is really sent: its target's centre.
            block(&mut gizmos, gd, real, d, GOAL, true);
            marker(&mut gizmos, from, real, 2.5, GOAL);
        }
        // The enemy outline the point was cut against: the living enemy
        // the regiment's front meets at the contact point's distance, the
        // target where the line crosses it and any other where its outline
        // comes within the frontage.
        let edge = (point - a).dot(d);
        let half = crate::sim::route::half_width(gd, d);
        let meets = |h: usize, hd: &crate::orders::GroupData| {
            let at = if h == t { crate::orders::outline_entry(hd, a, d) } else { crate::orders::frontage_entry(hd, a, d, half) };
            (at - edge).abs()
        };
        let cut = groups
            .list
            .iter()
            .enumerate()
            .filter(|(_, hd)| hd.team != gd.team && hd.count > 0)
            .min_by(|(x, xd), (y, yd)| meets(*x, xd).total_cmp(&meets(*y, yd)))
            .map(|(_, hd)| hd);
        if let Some(hd) = cut {
            block(&mut gizmos, hd, hd.centroid, Vec2::ZERO, ENEMY, false);
        }
        marker(&mut gizmos, from, point, 1.5, if friend { RING } else { RING_DIM });
    }
}

fn draw_front_gizmos(
    viz: Res<DebugViz>,
    settings: Res<crate::settings::Settings>,
    field: Option<Res<InfluenceField>>,
    terrain: Res<Terrain>,
    mut gizmos: Gizmos,
) {
    let Some(field) = field else { return };
    // The Front line setting, and G over it.
    if !viz.0 || !settings.interface.front_line {
        return;
    }
    // Over the soldiers' heads.
    let over = crate::unit_types::tallest() + 0.4;
    let lift = |p: Vec2| Vec3::new(p.x, terrain.height_at(p.x, p.y) + over, p.y);
    for (a, b) in &field.segments {
        gizmos.line(lift(*a), lift(*b), Color::srgb(1.0, 0.95, 0.35));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A battle on a map of another size than the one the field was made
    /// for: the field built on the battle's first tick, before any job
    /// brings one, covers the new map.
    #[test]
    fn the_field_built_inline_covers_the_battles_map() {
        use crate::terrain::{build_terrain, MapKind};
        bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let (small, big) = (build_terrain(MapKind::Grassland), build_terrain(MapKind::BigGrassland));
        assert!(big.max().x > small.max().x + 100.0, "the maps differ in size");
        // A man of each team near the big map's corner, off the small map.
        let mut units = Units::default();
        let corner = big.max() - Vec2::splat(40.0);
        crate::units::push_unit(&mut units, &big, 0, 0, crate::unit_types::KIND_LIGHT, 0, corner.x, corner.y, corner);
        crate::units::push_unit(&mut units, &big, 1, 1, crate::unit_types::KIND_LIGHT, 1, corner.x + 2.0, corner.y, corner);
        let want = {
            let mut field = InfluenceField::new(big.min(), big.max());
            field.rebuild(&units.pos[..], &units.team[..]);
            field
        };
        assert!(want.d[0].iter().any(|&d| d > 0.0), "the men are on the field");

        let mut world = World::new();
        world.insert_resource(InfluenceField::new(small.min(), small.max()));
        world.insert_resource(big);
        world.insert_resource(units);
        world.insert_resource(crate::sim::TickPipeline::default());
        world.insert_resource(crate::sim::SimStats::default());
        let mut system = IntoSystem::into_system(update_field);
        system.initialize(&mut world);
        system.run((), &mut world).expect("the field system runs");
        let field = world.resource::<InfluenceField>();
        assert_eq!((field.origin, field.w, field.h), (want.origin, want.w, want.h));
        assert!(field.d == want.d, "the densities are the big map's");
    }

    /// With a route frame waiting at a waypoint, the sums count the
    /// living men beyond the line through it across the next leg, and the
    /// living; without one they count nothing.
    #[test]
    fn the_sums_count_the_living_men_past_a_waiting_frames_waypoint() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::Grassland);
        let mut units = Units::default();
        // The waypoint at (10, 0), the next leg toward +z: a man is past
        // it when he stands at z over 0, wherever he stands along x.
        let (here, dir) = (Vec2::new(10.0, 0.0), Vec2::Y);
        let places = [(10.0, 4.0), (40.0, 0.5), (-30.0, 2.0), (10.0, -0.5), (12.0, -6.0), (10.0, 0.0), (9.0, 3.0)];
        for (k, &(x, z)) in places.iter().enumerate() {
            crate::units::push_unit(&mut units, &terrain, k as u32, 0, 0, 0, x, z, Vec2::ZERO);
        }
        // The last man is past the line but dying: not counted.
        units.death_t[6] = 1;
        let runs = [(0u32, places.len() as u32)];
        let regiment = (Vec2::ZERO, Vec2::ZERO, Vec2::Y, None, false);
        let cols = SumColumns::of(&units);
        let with = regiment_sums(&cols, &runs, regiment, &[], Some((here, dir)), None);
        assert_eq!((with.past, with.living), (3, 6));
        let without = regiment_sums(&cols, &runs, regiment, &[], None, None);
        assert_eq!((without.past, without.living), (0, 0));
        // The other sums do not depend on the line.
        assert_eq!((with.count, with.pos), (without.count, without.pos));
    }

    /// A man beyond a waypoint's line with the wall between him and the
    /// waypoint has not come past it; a man beyond it on its own side of
    /// the wall has.
    #[test]
    fn a_man_beyond_the_line_across_the_wall_is_not_past_the_waypoint() {
        use crate::town_layout::{WALL_HALF, WALL_Z};
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let nav = crate::nav::NavGrid::build(&terrain).expect("a wall map has a grid");
        // The waypoint in the town, the next leg toward the wall: a man is
        // beyond its line when he stands nearer the plain than it.
        let (here, dir) = (Vec2::new(20.0, WALL_Z - WALL_HALF - 16.0), Vec2::Y);
        let inside = Vec2::new(20.0, WALL_Z - WALL_HALF - 6.0);
        let outside = Vec2::new(20.0, WALL_Z + WALL_HALF + 1.5);
        assert!(nav.walk_line(inside, here), "the town man walks straight to the waypoint");
        assert!(!nav.walk_line(outside, here), "the wall stands between the outside man and the waypoint");
        let mut units = Units::default();
        for (k, p) in [inside, outside].into_iter().enumerate() {
            crate::units::push_unit(&mut units, &terrain, k as u32, 0, 0, 0, p.x, p.y, Vec2::ZERO);
        }
        let runs = [(0u32, 2u32)];
        let regiment = (Vec2::ZERO, Vec2::ZERO, Vec2::Y, None, false);
        let cols = SumColumns::of(&units);
        let on_grid = regiment_sums(&cols, &runs, regiment, &[], Some((here, dir)), Some(&nav));
        assert_eq!((on_grid.past, on_grid.living), (1, 2));
        // Without a grid both are past by their side of the line.
        let no_grid = regiment_sums(&cols, &runs, regiment, &[], Some((here, dir)), None);
        assert_eq!((no_grid.past, no_grid.living), (2, 2));
    }

    /// The contact frame regiment 0 lays the tick enough of its men
    /// strike: 200 men in 20 files at `at` facing `facing`, ordered to
    /// attack regiment 1 whose centre is `target`, with `at_target` of
    /// its men striking that regiment, on the grid `nav`.
    fn frame_at_contact(
        at: Vec2,
        floor: f32,
        facing: f32,
        target: Vec2,
        at_target: u32,
        nav: Option<&crate::nav::NavGrid>,
    ) -> crate::orders::GroupData {
        let group = contact_tick(at, floor, facing, target, at_target, nav, |_| {});
        assert!(group.contact.active, "the frame is laid");
        group
    }

    /// Regiment 0 as in `frame_at_contact`, set up further by `prep`,
    /// after the tick enough of its men strike, frame laid or not.
    fn contact_tick(
        at: Vec2,
        floor: f32,
        facing: f32,
        target: Vec2,
        at_target: u32,
        nav: Option<&crate::nav::NavGrid>,
        prep: impl FnOnce(&mut crate::orders::GroupData),
    ) -> crate::orders::GroupData {
        let mut group = crate::orders::GroupData::new(0, crate::unit_types::KIND_HEAVY, Vec2::new(500.0, 500.0), 200);
        group.shape = crate::formation::FormShape::Rect;
        group.files = 20;
        group.facing = facing;
        group.centroid = at;
        group.floor = floor;
        group.order = Some(crate::orders::Order::Attack(1));
        prep(&mut group);
        let f = crate::formation::facing_dir(facing);
        let units = Units::default();
        let cols = SumColumns::of(&units);
        let mut own = regiment_sums(&cols, &[], (at, Vec2::ZERO, f, Some(1), false), &[], None, None);
        own.target_fight_n = at_target;
        let other = regiment_sums(&cols, &[], (target, Vec2::ZERO, -f, None, false), &[], None, None);
        let sums = [own, other];
        let cents = [at, target];
        let tk = GroupsTick {
            sums: &sums,
            counts: &[200, 200],
            fighting: &[true, true],
            cents: &cents,
            teams: &[0, 1],
            broken: &[false, false],
            prev_cents: &cents,
            fwd: &[f, -f],
            attack_target: &[Some(1), None],
            open: &[Vec::new(), Vec::new()],
            frame_lines: &[None, None],
            floors: &[floor, nav.and_then(|n| n.drawn_ground(target)).unwrap_or(floor)],
            nav,
        };
        let e = Engagement { engaged: true, lock_threshold: 1, fight_n: 3, line_sum: 0.0, line_n: 0, moving: false };
        contact_frame(0, &mut group, &tk, &e);
        group
    }

    /// Sideways a contact frame lies on the target's centre only for a
    /// regiment striking that target with the centre ahead of its block.
    /// Met by another enemy, or with the target off to one side of its
    /// whole block, it holds where its block stands.
    #[test]
    fn a_contact_frame_goes_to_the_targets_side_only_front_to_front() {
        // Facing +z: the right vector is +x. The block is 20 files wide.
        let at = Vec2::new(10.0, 0.0);
        let ahead = Vec2::new(15.0, 40.0);
        let aside = Vec2::new(150.0, 40.0);
        // Its men strike the target and the target is ahead: on its centre.
        let direct = frame_at_contact(at, 0.0, 0.0, ahead, 3, None);
        assert_eq!((direct.contact.lateral, direct.anchor), (15.0, Vec2::new(15.0, 0.0)));
        // Nobody strikes the target: another enemy met it. Where it stands.
        let met = frame_at_contact(at, 0.0, 0.0, ahead, 0, None);
        assert_eq!((met.contact.lateral, met.anchor), (10.0, at));
        let met_far = frame_at_contact(at, 0.0, 0.0, aside, 0, None);
        assert_eq!((met_far.contact.lateral, met_far.anchor), (10.0, at));
        // It strikes men of a target whose centre is 140 m to its side.
        let beside = frame_at_contact(at, 0.0, 0.0, aside, 3, None);
        assert_eq!((beside.contact.lateral, beside.anchor), (10.0, at));
        // With no grid every target is a straight walk.
        assert!(direct.contact.reach && met.contact.reach && beside.contact.reach);
    }

    /// A regiment walking at its target with enough of its men striking
    /// lays no frame while its block still comes on, and marches on to
    /// its target; it lays one once its advance has stopped. One that
    /// charged into this target lays it at once, as does one whose
    /// target is no straight walk on its floor.
    #[test]
    fn a_walking_regiment_lays_its_frame_once_its_advance_has_stopped() {
        let (at, ahead) = (Vec2::new(10.0, 0.0), Vec2::new(15.0, 40.0));
        let walking = contact_tick(at, 0.0, 0.0, ahead, 3, None, |g| g.charge.approach_speed = 1.0);
        assert!(!walking.contact.active, "still coming on: no frame");
        assert!(!walking.stands_with_order(), "it marches on to its target");
        assert!(matches!(walking.march_order(), Some(crate::orders::Order::Attack(1))));
        let stopped = contact_tick(at, 0.0, 0.0, ahead, 3, None, |g| g.charge.approach_speed = CRASH_STALL * 0.5);
        assert!(stopped.contact.active && stopped.stands_with_order(), "stopped: the frame is laid");
        let charged = contact_tick(at, 0.0, 0.0, ahead, 3, None, |g| {
            g.charge.approach_speed = 1.0;
            g.charge.spent_on = Some(1);
        });
        assert!(charged.contact.active, "its charge ended on this target: the frame is laid");
        // On the wall's walk above a block at the wall's foot.
        use crate::town_layout::{WALL_HALF, WALL_Z};
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let nav = crate::nav::NavGrid::build(&terrain).expect("a wall map has a grid");
        let foot = Vec2::new(-110.0, WALL_Z + WALL_HALF + 15.0);
        let floor = terrain.height_at(foot.x, foot.y);
        let on_walk = Vec2::new(-105.0, WALL_Z);
        let above = contact_tick(foot, floor, std::f32::consts::PI, on_walk, 3, Some(&nav), |g| {
            g.charge.approach_speed = 1.0;
        });
        assert!(above.contact.active, "no straight walk to the target: the frame is laid");
    }

    /// A regiment at the outer foot of the curtain wall whose target stands
    /// on the walk above has no straight walk to it; one whose target
    /// stands on the plain beside it has.
    #[test]
    fn a_target_on_the_walk_is_no_straight_walk_from_the_walls_foot() {
        use crate::town_layout::{WALL_HALF, WALL_Z};
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let nav = crate::nav::NavGrid::build(&terrain).expect("a wall map has a grid");
        // On the plain 15 m out from the outer face, facing the wall.
        let at = Vec2::new(-110.0, WALL_Z + WALL_HALF + 15.0);
        let floor = terrain.height_at(at.x, at.y);
        let facing = std::f32::consts::PI;
        let on_walk = Vec2::new(-105.0, WALL_Z);
        let above = frame_at_contact(at, floor, facing, on_walk, 3, Some(&nav));
        assert!(!above.contact.reach, "the wall stands between the block and the walk");
        // Its frame still lies under the target, at the block's own depth.
        assert_eq!(above.anchor, Vec2::new(-105.0, at.y));
        let on_plain = Vec2::new(-105.0, at.y + 30.0);
        let beside = frame_at_contact(at, floor, facing + std::f32::consts::PI, on_plain, 3, Some(&nav));
        assert!(beside.contact.reach, "open ground lies between the block and its target");
    }

    /// A regiment with no order at the outer foot of the curtain wall and
    /// one enemy regiment centred at `enemy`, `over` metres over the ground,
    /// after its look for enemies: the nearest formed enemy's centre, and
    /// whether it is near a hostile.
    fn looks_at(enemy: Vec2, over: f32) -> (Option<Vec2>, bool) {
        use crate::town_layout::{WALL_HALF, WALL_Z};
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let nav = crate::nav::NavGrid::build(&terrain).expect("a wall map has a grid");
        let at = Vec2::new(-110.0, WALL_Z + WALL_HALF + 15.0);
        let floors = [terrain.height_at(at.x, at.y), terrain.ground_at(enemy.x, enemy.y) + over];
        let mut group = crate::orders::GroupData::new(0, crate::unit_types::KIND_HEAVY, at, 200);
        group.centroid = at;
        let units = Units::default();
        let cols = SumColumns::of(&units);
        let sums = [
            regiment_sums(&cols, &[], (at, Vec2::ZERO, -Vec2::Y, None, false), &[], None, None),
            regiment_sums(&cols, &[], (enemy, Vec2::ZERO, Vec2::Y, None, false), &[], None, None),
        ];
        let cents = [at, enemy];
        let tk = GroupsTick {
            sums: &sums,
            counts: &[200, 200],
            fighting: &[false, false],
            cents: &cents,
            teams: &[0, 1],
            broken: &[false, false],
            prev_cents: &cents,
            fwd: &[-Vec2::Y, Vec2::Y],
            attack_target: &[None, None],
            open: &[Vec::new(), Vec::new()],
            frame_lines: &[None, None],
            floors: &floors,
            nav: Some(&nav),
        };
        let nearest = look_for_enemies(0, &mut group, &tk);
        (nearest, group.hostile_near)
    }

    /// An enemy regiment on the wall's walk above a regiment at the wall's
    /// foot is near it and is no fight its men walk to: it gives no
    /// nearest formed enemy, so no fight point. The same enemy on the
    /// plain beside the regiment gives one.
    #[test]
    fn an_enemy_on_the_walk_above_is_no_fight_to_walk_to() {
        use crate::town_layout::{WALK, WALL_HALF, WALL_Z};
        let on_walk = Vec2::new(-105.0, WALL_Z);
        assert_eq!(looks_at(on_walk, WALK), (None, true));
        // A drum tower's garrison has its centre in the drum's stair core,
        // where nobody stands, and its floor on the roof above: it is on
        // another level and gives no fight point on the ground either.
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let drum = &terrain.fine().expect("wall pieces").towers()[0];
        assert_eq!(looks_at(drum.centre, drum.roof - terrain.ground_at(drum.centre.x, drum.centre.y)), (None, true));
        let on_plain = Vec2::new(-105.0, WALL_Z + WALL_HALF + 45.0);
        assert_eq!(looks_at(on_plain, 0.0), (Some(on_plain), true));
    }

    /// A regiment under an attack order closing on its target at 5 m/s,
    /// 40 m off and not yet engaged, after the charge phase: its charge
    /// flag.
    fn charges_at(fatigue: f32) -> bool {
        let (at, target, f) = (Vec2::ZERO, Vec2::new(0.0, 40.0), Vec2::Y);
        let mut group = crate::orders::GroupData::new(0, crate::unit_types::KIND_HEAVY, at, 200);
        group.shape = crate::formation::FormShape::Rect;
        group.files = 20;
        group.centroid = at;
        group.order = Some(crate::orders::Order::Attack(1));
        group.charge.approach_speed = 5.0;
        group.fatigue = fatigue;
        let units = Units::default();
        let cols = SumColumns::of(&units);
        let own = regiment_sums(&cols, &[], (at, Vec2::ZERO, f, Some(1), false), &[], None, None);
        let other = regiment_sums(&cols, &[], (target, Vec2::ZERO, -f, None, false), &[], None, None);
        let sums = [own, other];
        let cents = [at, target];
        let prev_cents = [at - f * 5.0 * TICK_DT, target];
        let tk = GroupsTick {
            sums: &sums,
            counts: &[200, 200],
            fighting: &[false, false],
            cents: &cents,
            teams: &[0, 1],
            broken: &[false, false],
            prev_cents: &prev_cents,
            fwd: &[f, -f],
            attack_target: &[Some(1), None],
            open: &[Vec::new(), Vec::new()],
            frame_lines: &[None, None],
            floors: &[0.0, 0.0],
            nav: None,
        };
        charge_phase(0, &mut group, &tk, false, false, true);
        group.charge.active
    }

    /// A regiment running at its attack target inside charge range
    /// charges, tired or not, up to the exhausted band; an exhausted one
    /// does not.
    #[test]
    fn an_exhausted_regiment_closing_on_its_target_does_not_charge() {
        assert!(charges_at(0.0));
        assert!(charges_at(84.0), "very tired: it charges");
        assert!(!charges_at(90.0), "exhausted: no charge");
    }
}
