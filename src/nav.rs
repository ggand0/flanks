//! The walkability grid and the regiment planner.
//!
//! The grid is the terrain's own vertex grid: one cell per height vertex,
//! 2 m apart. A soldier collides with the nearest vertex's blocked bit
//! (`Terrain::blocked_at`), so planning on the same grid finds every gap
//! a man can walk through: the narrowest the obstacle map asks for is
//! 6 m, which an 8 m grid erases and a 4 m grid finds only when its cells
//! happen to line up. Each cell keeps
//!
//! - whether it is walkable: not blocked by the terrain and not inside
//!   the field's edge margin, where the sim clamps soldiers;
//! - its cost, the time a man takes per metre there against flat dry
//!   ground, from the same slope and wading factors the soldier's `drive`
//!   stage applies to his pace;
//! - its clearance, the distance to the nearest unwalkable cell (exact up
//!   to `CLEAR_CAP`);
//! - its region: cells joined by walkable steps share one, so a goal in
//!   another region is known to be out of reach before any search.
//!
//! Blocked ground has one source today, the terrain's mask, and the map
//! edge. Another source (tree trunks) would mark more cells unwalkable in
//! `NavGrid::mark_blocked` before the clearance and regions are derived.

use bevy::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

use crate::terrain::{MapKind, Terrain, CELL};

/// Clearance is exact up to this distance (m) and capped there. Wider
/// than the widest regiment's half width the planner ever asks for.
pub const CLEAR_CAP: f32 = 64.0;
/// The sim keeps soldiers this far inside the field (sim/job.rs
/// `bounds_min`): the cells beyond are not walkable.
const EDGE: f32 = 4.0;
/// The cost of giving up all the room a passage offers: walking at a
/// wall that could have been kept a half width away costs like walking
/// three times as far (see `NavGrid::costs`).
const ROOM: f32 = 2.0;
/// A smoothed segment may cost this much more than the grid path it
/// replaces (the sampled cost and the stepped cost differ slightly).
const SMOOTH_SLACK: f32 = 1.02;
/// How far ahead a man looks along his way for blocked ground (m). What
/// lies beyond he meets when he gets there; his regiment's waypoint
/// leads him meanwhile. Bounds every line check a man makes.
pub const SIGHT: f32 = 48.0;
/// How far round an unreachable goal the planner looks for reachable
/// ground to end the route at (m).
const NEAR_GOAL: f32 = 400.0;
/// How far round the goal of one man's way (a point of his regiment's
/// route, which may lie in stone beside a rail) the planner looks for
/// ground he can stand on and walk to the goal from straight, to end the
/// way at (m).
const MAN_GOAL_NEAR: f32 = 6.0;
/// How far outside a drum's rim a man going through it who sees none of
/// its way's points still reads the way on its floors to its door (m):
/// the corners beside a door, under three metres of it.
const DOOR_NEAR: f32 = 3.0;
/// How near a drum's roof height a man's feet stand on the roof's own
/// floor, not on the stair's top treads under its rim (m): the top tread
/// is a quarter of a metre down.
const ROOF_FLOOR: f32 = 0.1;
/// Cells one man's way may close before the search gives up: ten ticks
/// of `PLAN_BUDGET` (sim/route.rs), a way round about a 600 m wall.
pub const MAN_CELLS: u32 = 40_000;

/// The most steps from one cell: its eight neighbours and two ways
/// through drums (`DrumLink`).
const NB: usize = 10;
/// The step class of a way through a drum: it costs its length.
const THROUGH: u8 = 4;

/// A way through a drum as the grid crosses it: the cells at its two
/// doors, its length, and its points from the first door to the other.
#[derive(Clone)]
struct DrumLink {
    ends: [u32; 2],
    len: f32,
    points: std::sync::Arc<[Vec2]>,
}

/// The grid. See the module docs.
/// How much higher than the walk's floor a stair's tread must be for a
/// man on it to know he stands on the stair (m): the first tread's rise is
/// a third of a metre.
const TREAD_SEEN: f32 = 0.1;

pub struct NavGrid {
    /// The map it was built from: another map means a new grid, not a
    /// refresh, even at the same size.
    pub kind: MapKind,
    pub origin: Vec2,
    pub nx: usize,
    pub nz: usize,
    walk: Vec<bool>,
    cost: Vec<f32>,
    wet: Vec<bool>,
    clear: Vec<f32>,
    region: Vec<u32>,
    /// The largest region: the field the armies stand on. Cells of every
    /// other region (the flat tops of blocks, closed rooms) are cut off.
    main_region: u32,
    /// The map has water a man wades through: the straight check then
    /// looks for it too.
    pub has_water: bool,
    /// Heights the grid was built from, to find what a crater changed.
    heights: Vec<f32>,
    /// The drawn ground the wall's pieces stand on, per vertex, where the
    /// fine ground is (`Terrain::ground_at`); empty elsewhere.
    ground: Vec<f32>,
    /// The cost tables built so far, one per regiment width (see
    /// `Costs`). Emptied whenever the grid changes.
    costs: std::sync::Mutex<Vec<std::sync::Arc<Costs>>>,
    /// The terrain's fine ground over the wall's pieces (town_layout.rs
    /// `FineGround`), where a man's straight line is read: he may stand
    /// in a 2 m cell the grid calls unwalkable, beside a rail or a kerb.
    fine: Option<std::sync::Arc<crate::town_layout::FineGround>>,
    /// Each army's walk to its own map edge (`flee_fields`): per cell,
    /// metres on foot to the edge it flees to, team 0's (-z) first;
    /// infinite where no walk reaches it.
    flee: [Vec<f32>; 2],
    /// The drums' discs on the ground (centre, radius): the grid's own
    /// cells inside one are not walked, a drum is crossed by its way.
    drums: Vec<(Vec2, f32)>,
    /// The ways through the drums (town_layout.rs `DrumWay`), and per door
    /// cell the ways it begins.
    links: Vec<DrumLink>,
    link_at: std::collections::HashMap<u32, Vec<u16>>,
}

impl Clone for NavGrid {
    fn clone(&self) -> Self {
        Self {
            kind: self.kind,
            origin: self.origin,
            nx: self.nx,
            nz: self.nz,
            walk: self.walk.clone(),
            cost: self.cost.clone(),
            wet: self.wet.clone(),
            clear: self.clear.clone(),
            region: self.region.clone(),
            main_region: self.main_region,
            has_water: self.has_water,
            heights: self.heights.clone(),
            ground: self.ground.clone(),
            costs: Default::default(),
            fine: self.fine.clone(),
            flee: self.flee.clone(),
            drums: self.drums.clone(),
            links: self.links.clone(),
            link_at: self.link_at.clone(),
        }
    }
}

/// The cost per metre of every cell in each step class for regiments of
/// one width (`NavGrid::costs` gives the rule). Built once per width
/// and shared by every plan for a regiment that wide.
pub struct Costs {
    span: Span,
    w: Vec<[f32; 4]>,
}

/// What a regiment asks the planner for.
#[derive(Clone, Copy, Debug)]
pub struct PlanRequest {
    /// The regiment (index into `Groups::list`).
    pub g: u32,
    /// Serial of the request: a regiment's newer request supersedes it.
    pub serial: u32,
    pub start: Vec2,
    pub goal: Vec2,
    /// Half the regiment's width across its way (m).
    pub half_w: f32,
    /// A way for one man of the regiment (sim/route.rs `man_target`), not
    /// a route for its block: it costs only the ground, has no width, keeps
    /// every leg one he can walk straight (`walk_line`), ends where he can
    /// walk straight to the goal or nowhere, and gives up after `MAN_CELLS`
    /// cells.
    pub man: bool,
    /// The floor the goal's men stand on, where the goal is a point of
    /// an enemy regiment on a map with the wall (orders.rs `goal_floor`):
    /// the goal is reached on that level only, and out of reach it falls
    /// back to the nearest reachable ground on that level. None: the
    /// goal's own cell at any height.
    pub floor: Option<f32>,
}

/// The planner's answer.
#[derive(Clone, Debug)]
pub struct Plan {
    pub req: PlanRequest,
    /// The route from the start (first point) to the end (last point),
    /// empty when the start has no walkable ground near it.
    pub points: Vec<Vec2>,
    /// The goal itself is reachable; else the route ends at the nearest
    /// reachable ground with room for the regiment.
    pub reached: bool,
    /// Cells the search closed, the ticks it ran over, and its total time.
    pub cells: u32,
    pub ticks: u32,
    pub ms: f32,
}

impl Plan {
    /// The route's length (m).
    pub fn length(&self) -> f32 {
        self.points.windows(2).map(|w| w[0].distance(w[1])).sum()
    }
}

impl NavGrid {
    /// The grid of `terrain`, or None for a map with no blocked ground
    /// and no water: there every straight way is clear and nothing plans.
    pub fn build(terrain: &Terrain) -> Option<Self> {
        if !terrain.kind.has_blocked_ground() && terrain.classic {
            return None;
        }
        let (nx, nz) = terrain.grid_verts();
        let n = nx * nz;
        let mut grid = Self {
            kind: terrain.kind,
            origin: terrain.min(),
            nx,
            nz,
            walk: vec![false; n],
            cost: vec![1.0; n],
            wet: vec![false; n],
            clear: vec![0.0; n],
            region: vec![u32::MAX; n],
            main_region: 0,
            has_water: false,
            heights: terrain.heights().to_vec(),
            ground: if terrain.fine().is_some() { terrain.ground_heights().to_vec() } else { Vec::new() },
            costs: Default::default(),
            fine: terrain.fine().cloned(),
            flee: [Vec::new(), Vec::new()],
            drums: Vec::new(),
            links: Vec::new(),
            link_at: Default::default(),
        };
        if terrain.kind.has_wall() {
            grid.drums = crate::town_layout::drum_discs_on(terrain.kind);
        }
        if let Some(fine) = terrain.fine() {
            for w in fine.ways() {
                let points: Vec<Vec2> = w.points.iter().map(|p| p.xz()).collect();
                let (Some(a), Some(b)) = (grid.cell_at(points[0]), grid.cell_at(*points.last().expect("a way has ends"))) else { continue };
                let k = grid.links.len() as u16;
                grid.links.push(DrumLink { ends: [a as u32, b as u32], len: w.length(), points: points.into() });
                grid.link_at.entry(a as u32).or_default().push(k);
                grid.link_at.entry(b as u32).or_default().push(k);
            }
        }
        grid.fill_cells(terrain, 0, 0, nx - 1, nz - 1);
        grid.has_water = grid.wet.iter().any(|&w| w);
        grid.clearance_window(0, 0, nx - 1, nz - 1, 0, 0, nx - 1, nz - 1);
        grid.label_regions();
        grid.flee = grid.flee_fields();
        Some(grid)
    }

    /// Bring the grid up to date with `terrain` after its heights changed
    /// (a crater): the cells whose heights or blocked bit may have moved
    /// are refilled, the clearance is recomputed around them, the regions
    /// relabelled. Returns false when nothing changed.
    pub fn refresh(&mut self, terrain: &Terrain) -> bool {
        let h = terrain.heights();
        if h.len() != self.heights.len() {
            if let Some(g) = Self::build(terrain) {
                *self = g;
            }
            return true;
        }
        let (mut x0, mut z0, mut x1, mut z1) = (usize::MAX, usize::MAX, 0, 0);
        for z in 0..self.nz {
            for x in 0..self.nx {
                let i = z * self.nx + x;
                if h[i] != self.heights[i] {
                    x0 = x0.min(x);
                    z0 = z0.min(z);
                    x1 = x1.max(x);
                    z1 = z1.max(z);
                }
            }
        }
        if x0 == usize::MAX {
            return false;
        }
        self.heights.copy_from_slice(h);
        if !self.ground.is_empty() {
            self.ground.copy_from_slice(terrain.ground_heights());
        }
        // The blocked rule reads 4-neighbours and the slope one metre
        // away: two cells of margin.
        let (x0, z0) = (x0.saturating_sub(2), z0.saturating_sub(2));
        let (x1, z1) = ((x1 + 2).min(self.nx - 1), (z1 + 2).min(self.nz - 1));
        self.fill_cells(terrain, x0, z0, x1, z1);
        self.has_water = self.wet.iter().any(|&w| w);
        // Clearance up to the cap can change that far around the edit,
        // and depends on cells up to the cap beyond that.
        let r = (CLEAR_CAP / CELL).ceil() as usize + 1;
        let (ox0, oz0) = (x0.saturating_sub(r), z0.saturating_sub(r));
        let (ox1, oz1) = ((x1 + r).min(self.nx - 1), (z1 + r).min(self.nz - 1));
        let (wx0, wz0) = (ox0.saturating_sub(r), oz0.saturating_sub(r));
        let (wx1, wz1) = ((ox1 + r).min(self.nx - 1), (oz1 + r).min(self.nz - 1));
        self.clearance_window(wx0, wz0, wx1, wz1, ox0, oz0, ox1, oz1);
        self.label_regions();
        self.flee = self.flee_fields();
        self.costs.lock().unwrap().clear();
        true
    }

    /// Each army's walk to its own map edge: for every cell the metres on
    /// foot, over the planner's moves (`neighbours`: its stairs, round its
    /// walls), to the edge the army flees to (team 0 toward -z, team 1
    /// toward +z, as `flee` in sim/soldier/motion.rs): its seeds are each
    /// column's first walkable cell counted from that edge (the outer
    /// rows are a margin no man walks). One search over the grid per
    /// army.
    fn flee_fields(&self) -> [Vec<f32>; 2] {
        let field = |rows: Vec<usize>| {
            let mut d = vec![f32::INFINITY; self.walk.len()];
            let mut heap = BinaryHeap::new();
            for x in 0..self.nx {
                if let Some(i) = rows.iter().map(|&z| z * self.nx + x).find(|&i| self.walk[i]) {
                    d[i] = 0.0;
                    heap.push(Node { f: 0.0, i: i as u32 });
                }
            }
            let mut nb = [(0u32, 0.0f32, 0u8); NB];
            while let Some(Node { f, i }) = heap.pop() {
                let i = i as usize;
                if f > d[i] {
                    continue;
                }
                let k = self.neighbours(i, &mut nb);
                for &(j, step, _) in &nb[..k] {
                    let nd = f + step;
                    if nd < d[j as usize] {
                        d[j as usize] = nd;
                        heap.push(Node { f: nd, i: j });
                    }
                }
            }
            d
        };
        [field((0..self.nz).collect()), field((0..self.nz).rev().collect())]
    }

    /// The way a man of `team` at `p` runs to reach his army's map edge on
    /// foot (`flee_fields`): straight down the slope of his walking
    /// distance to the edge, read at his own spot from the four cells
    /// round him. On open ground that is straight at the edge; by a wall
    /// it bends along the wall toward its stair or its end. Where one of
    /// those four cells is no ground to walk on, he heads for the cell
    /// nearest the edge on foot among his own and the eight round it, from
    /// the nearest walkable cell within 3 m where he stands in a cell the
    /// grid calls unwalkable (beside a kerb or a rail). A unit vector;
    /// None where no walk reaches the edge.
    pub fn flee_dir(&self, team: u8, p: Vec2) -> Option<Vec2> {
        let d = &self.flee[(team as usize).min(1)];
        let g = (p - self.origin) / CELL;
        let (x0, z0) = (g.x.floor(), g.y.floor());
        if x0 >= 0.0 && z0 >= 0.0 && x0 + 1.0 < self.nx as f32 && z0 + 1.0 < self.nz as f32 {
            let (tx, tz) = (g.x - x0, g.y - z0);
            let i = z0 as usize * self.nx + x0 as usize;
            let (a, b, c, e) = (d[i], d[i + 1], d[i + self.nx], d[i + self.nx + 1]);
            if a.is_finite() && b.is_finite() && c.is_finite() && e.is_finite() {
                // The distance between the four centres, bilinear: its
                // slope at p, per cell, along x and along z.
                let gx = (1.0 - tz) * (b - a) + tz * (e - c);
                let gz = (1.0 - tx) * (c - a) + tx * (e - b);
                let v = -Vec2::new(gx, gz);
                if v.length_squared() > 1e-6 {
                    return Some(v.normalize());
                }
            }
        }
        let i = match self.cell_at(p) {
            Some(i) if self.walk[i] => i,
            _ => self.nearest_walkable(p, 3.0)?,
        };
        if !d[i].is_finite() {
            return None;
        }
        let mut nb = [(0u32, 0.0f32, 0u8); NB];
        let k = self.neighbours(i, &mut nb);
        let best = nb[..k].iter().map(|n| n.0 as usize).filter(|&j| d[j] < d[i]).min_by(|&a, &b| d[a].total_cmp(&d[b]));
        let to = match best {
            Some(j) => self.pos(j),
            // At the edge itself: on toward it.
            None => self.pos(i),
        };
        let v = to - p;
        (v.length_squared() > 1e-6).then(|| v.normalize())
    }

    /// Walkable, cost and water for the cells in `[x0, x1] x [z0, z1]`.
    fn fill_cells(&mut self, terrain: &Terrain, x0: usize, z0: usize, x1: usize, z1: usize) {
        let lo = terrain.min() + EDGE;
        let hi = terrain.max() - EDGE;
        for z in z0..=z1 {
            for x in x0..=x1 {
                let i = z * self.nx + x;
                let p = self.pos(i);
                let inside = p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y;
                // Inside a drum the grid's cells are not walked: its way is
                // (`DrumLink`). A way's door cell is walked whatever the
                // 2 m square round it meets.
                let in_drum = self.drums.iter().any(|&(c, r)| p.distance(c) < r - 0.01);
                let door = self.link_at.contains_key(&(i as u32));
                self.walk[i] = inside && (door || (!in_drum && !terrain.vertex_blocked_at(p.x, p.y)));
                let slope = terrain.slope_at(p.x, p.y);
                let wade = terrain.wade_mult(p.x, p.y);
                self.wet[i] = wade < 1.0;
                // drive: pace = speed / (1 + 3 slope^2) * wade.
                self.cost[i] = (1.0 + 3.0 * slope * slope) / wade;
            }
        }
        self.mark_blocked(x0, z0, x1, z1);
    }

    /// Further sources of blocked ground, applied after the terrain's.
    /// None yet; tree trunks would mark their cells here.
    fn mark_blocked(&mut self, _x0: usize, _z0: usize, _x1: usize, _z1: usize) {}

    /// Euclidean distance to the nearest unwalkable cell, computed over
    /// the window `[wx0, wx1] x [wz0, wz1]` (cells outside it are taken
    /// as open) and written for `[ox0, ox1] x [oz0, oz1]`, capped at
    /// `CLEAR_CAP`. Felzenszwalb and Huttenlocher's two-pass transform.
    #[allow(clippy::too_many_arguments)]
    fn clearance_window(
        &mut self,
        wx0: usize,
        wz0: usize,
        wx1: usize,
        wz1: usize,
        ox0: usize,
        oz0: usize,
        ox1: usize,
        oz1: usize,
    ) {
        let w = wx1 - wx0 + 1;
        let h = wz1 - wz0 + 1;
        let big = 1e12f64;
        let mut f = vec![0.0f64; w * h];
        for z in 0..h {
            for x in 0..w {
                let i = (wz0 + z) * self.nx + wx0 + x;
                f[z * w + x] = if self.walk[i] { big } else { 0.0 };
            }
        }
        let mut col = vec![0.0f64; h.max(w)];
        let mut out = vec![0.0f64; h.max(w)];
        let mut v = vec![0usize; h.max(w)];
        let mut zz = vec![0.0f64; h.max(w) + 1];
        for x in 0..w {
            for z in 0..h {
                col[z] = f[z * w + x];
            }
            edt_1d(&col[..h], &mut out[..h], &mut v, &mut zz);
            for z in 0..h {
                f[z * w + x] = out[z];
            }
        }
        for z in 0..h {
            col[..w].copy_from_slice(&f[z * w..z * w + w]);
            edt_1d(&col[..w], &mut out[..w], &mut v, &mut zz);
            f[z * w..z * w + w].copy_from_slice(&out[..w]);
        }
        for z in oz0..=oz1 {
            for x in ox0..=ox1 {
                let d2 = f[(z - wz0) * w + (x - wx0)];
                self.clear[z * self.nx + x] = ((d2.sqrt() as f32) * CELL).min(CLEAR_CAP);
            }
        }
    }

    /// Label the regions: walkable cells joined by the planner's steps
    /// (`neighbours`) share a label.
    fn label_regions(&mut self) {
        self.region.fill(u32::MAX);
        let mut next = 0u32;
        let mut stack = Vec::new();
        for s in 0..self.walk.len() {
            if !self.walk[s] || self.region[s] != u32::MAX {
                continue;
            }
            self.region[s] = next;
            stack.push(s as u32);
            while let Some(i) = stack.pop() {
                let mut nb = [(0u32, 0.0f32, 0u8); NB];
                let k = self.neighbours(i as usize, &mut nb);
                for &(j, _, _) in &nb[..k] {
                    if self.region[j as usize] == u32::MAX {
                        self.region[j as usize] = next;
                        stack.push(j);
                    }
                }
            }
            next += 1;
        }
        let mut size = vec![0u32; next as usize];
        for &r in &self.region {
            if r != u32::MAX {
                size[r as usize] += 1;
            }
        }
        self.main_region = (0..next).max_by_key(|&r| (size[r as usize], u32::MAX - r)).unwrap_or(0);
    }

    /// The walkable cells one step from walkable cell `i`, with the step's
    /// length and class: 0 along x, 1 along z, 2 along the rising
    /// diagonal, 3 along the other. A diagonal step needs both cells beside
    /// it open: the planner never cuts a corner a block of men cannot.
    #[inline]
    fn neighbours(&self, i: usize, out: &mut [(u32, f32, u8); NB]) -> usize {
        let x = (i % self.nx) as i32;
        let z = (i / self.nx) as i32;
        let open = |x: i32, z: i32| {
            x >= 0
                && z >= 0
                && (x as usize) < self.nx
                && (z as usize) < self.nz
                && self.walk[z as usize * self.nx + x as usize]
        };
        let mut k = 0;
        for (dx, dz, class) in [(1, 0, 0), (-1, 0, 0), (0, 1, 1), (0, -1, 1)] {
            if open(x + dx, z + dz) {
                out[k] = (((z + dz) as usize * self.nx + (x + dx) as usize) as u32, CELL, class);
                k += 1;
            }
        }
        for (dx, dz, class) in [(1, 1, 2), (1, -1, 3), (-1, 1, 3), (-1, -1, 2)] {
            if open(x + dx, z + dz) && open(x + dx, z) && open(x, z + dz) {
                out[k] = (
                    ((z + dz) as usize * self.nx + (x + dx) as usize) as u32,
                    CELL * std::f32::consts::SQRT_2,
                    class,
                );
                k += 1;
            }
        }
        // The ways through the drums from a door cell to the other door.
        if let Some(ways) = self.link_at.get(&(i as u32)) {
            for &w in ways.iter().take(NB - k) {
                let l = &self.links[w as usize];
                let to = if l.ends[0] == i as u32 { l.ends[1] } else { l.ends[0] };
                if self.walk[to as usize] {
                    out[k] = (to, l.len, THROUGH);
                    k += 1;
                }
            }
        }
        k
    }

    /// The way through a drum from cell `a` to cell `b`, its points from
    /// `a`'s door to `b`'s, None where no way joins them.
    fn link_points(&self, a: u32, b: u32) -> Option<Vec<Vec2>> {
        let l = self.link_at.get(&a)?.iter().map(|&w| &self.links[w as usize]).find(|l| l.ends.contains(&b))?;
        let mut pts = l.points.to_vec();
        if l.ends[0] != a {
            pts.reverse();
        }
        Some(pts)
    }

    /// For a man at `p` whose feet are at `feet` going to `to`, where the
    /// straight line between them crosses a drum that has a way: the
    /// farthest point of the way, from the door nearer him to the door
    /// nearer `to`, that he walks to straight the whole way, ending on the
    /// drum's walk-level floor the way lies on. Where no
    /// such way leads him and he stands on a drum's walk-level floor with
    /// `to` outside the drum, the way out of its hall by the door nearer
    /// `to` (`hall_exit`). None where neither leads him: no drum's way lies
    /// between them or none of its points is in his reach, or `to` is not
    /// on the wall's walk (a drum's way leads along the walk, and a place
    /// below the wall that a straight line passes the drum on the way to
    /// is not reached through it), and he stands in no drum's hall.
    pub fn through_drum(&self, p: Vec2, feet: f32, to: Vec2) -> Option<Vec2> {
        self.through_drum_way(p, feet, to).or_else(|| self.hall_exit(p, feet, to))
    }

    /// For a man at `p` whose feet are at `feet` on a drum's walk-level
    /// floor, going to `to` outside the drum: the point he walks to on the
    /// way out of its hall by the door nearer `to`. The drum's own ways on
    /// that floor all start at that door: its stair's legs through the hall
    /// to the stair's foot, before its first tread, and the way to each of
    /// its loops. Along the one he stands nearest that leads him anywhere,
    /// of its points he walks to straight (`walk_line_on`), the one nearest
    /// the door along it. With none in his reach, the first step of the way
    /// on the drum's floors to the door. None outside the drums, off their
    /// walk-level floors, and for `to` inside the drum.
    pub fn hall_exit(&self, p: Vec2, feet: f32, to: Vec2) -> Option<Vec2> {
        let t = self.towers().iter().find(|t| t.holds(p))?;
        if t.holds(to) || !crate::town_fill::steps(feet, t.walk) {
            return None;
        }
        let d = t.door_near(to);
        // The stair's legs on the hall's own floor, before the first tread.
        let stair = &t.stairs[d];
        let hall = &stair[..stair.iter().take_while(|q| q.y < t.walk + 0.05).count()];
        // The hall's way first, then each loop's, nearest him first.
        let way = |k: usize| if k == 0 { hall } else { &t.loop_ways[k - 1][d][..] };
        let mut nearest = crate::util::by_key(1 + t.loop_ways.len(), |k| Some(Self::place_on(way(k), p, feet).1));
        if let Some(q) = nearest.find_map(|k| self.along(way(k), p, feet, false)) {
            return Some(q);
        }
        let r = crate::sim::soldier::ready_body() * 0.5;
        let mut way = self.fine.as_ref()?.way_to(Vec3::new(p.x, feet, p.y), t.doors[d], r * 0.5)?;
        way.next().map(|q| q.xz())
    }

    /// `through_drum` by a drum's way from door to door alone; a man
    /// outside the drum within `DOOR_NEAR` of its rim who sees none of the
    /// way's points takes the way on the drum's floors to its door nearer
    /// him.
    fn through_drum_way(&self, p: Vec2, feet: f32, to: Vec2) -> Option<Vec2> {
        if !crate::town_layout::walk_lane(0.0).contains(to) {
            return None;
        }
        // Where along the line it comes nearest a drum's centre, if it
        // passes through the drum.
        let crosses = |c: Vec2, r: f32| {
            let ab = to - p;
            let t = ((c - p).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            ((p + ab * t).distance(c) < r).then_some(t)
        };
        // The first drum on his way, the one he meets first along the line.
        let (_, l, (c, rad)) = self
            .links
            .iter()
            .filter_map(|l| {
                let mid = l.points[l.points.len() / 2];
                self.drums.iter().filter(|&&(c, r)| mid.distance(c) < r).find_map(|&(c, r)| crosses(c, r).map(|t| (t, l, (c, r))))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        let (first, last) = (l.points[0], *l.points.last().expect("a way has ends"));
        let toward_last = to.distance_squared(last) + p.distance_squared(first) < to.distance_squared(first) + p.distance_squared(last);
        // The way's points from the door he goes to back to the door nearer
        // him.
        let n = l.points.len();
        let order = |k: usize| if toward_last { l.points[n - 1 - k] } else { l.points[k] };
        // The way's points lie on the drum's walk-level floor: a point is
        // in his reach where the whole line to it is walked and ends there.
        let floor = self.towers().iter().find(|t| t.holds(c)).map(|t| t.walk);
        if let Some(q) = (0..n).map(order).find(|&q| self.walk_line_floors(p, q, Some((feet, floor)), f32::INFINITY)) {
            // Inside the drum, a point behind his place on the way would
            // take him back to the door he came in by: he heads on, by the
            // way on its floors to the next point ahead.
            let inside = self.drums.iter().any(|&(c, r)| p.distance(c) < r && l.points[l.points.len() / 2].distance(c) < r);
            // The way from the door nearer him to the other, and his place on it.
            let w = |k: usize| {
                let q = order(n - 1 - k);
                Vec3::new(q.x, feet, q.y)
            };
            let (leg, _) = Self::place_among(n, w, p, feet);
            let at = (0..n).position(|k| w(k).xz() == q).expect("found on the way");
            if inside && at <= leg {
                // The way on the drum's floors from where he stands to the
                // next point ahead, round the stair's casing if he stands in
                // it, and its first point.
                let next = w(leg + 1);
                let r = crate::sim::soldier::ready_body() * 0.5;
                if let Some(step) = self.fine.as_ref().and_then(|f| f.way_to(Vec3::new(p.x, feet, p.y), next, r * 0.5)?.next()) {
                    return Some(step.xz());
                }
            }
            return Some(q);
        }
        // None in his sight from outside the drum, close by it (pushed into
        // the corner beside its door): the way on the drum's floors to the
        // door nearer him, its first step.
        let door = order(n - 1);
        if p.distance(c) >= rad && p.distance(c) < rad + DOOR_NEAR {
            let r = crate::sim::soldier::ready_body() * 0.5;
            let mut way = self.fine.as_ref()?.way_to(Vec3::new(p.x, feet, p.y), Vec3::new(door.x, feet, door.y), r * 0.5)?;
            return way.next().map(|q| q.xz());
        }
        None
    }

    /// For a man at `p` whose feet are at `feet` inside a drum, the point
    /// of its way he walks to toward `toward`: of the way's points he
    /// walks to straight (`walk_line_on`), the one nearest the way's door
    /// nearer `toward`, counted along the way. None outside the drums, or
    /// with no point of the way in his reach.
    pub fn drum_way_point(&self, p: Vec2, feet: f32, toward: Vec2) -> Option<Vec2> {
        let l = self.links.iter().find(|l| {
            let mid = l.points[l.points.len() / 2];
            self.drums.iter().any(|&(c, r)| p.distance(c) < r && mid.distance(c) < r)
        })?;
        let (first, last) = (l.points[0], *l.points.last().expect("a way has ends"));
        let forward = toward.distance_squared(last) < toward.distance_squared(first);
        let sees = |q: &Vec2| self.walk_line_on(p, feet, *q, None);
        let seen = if forward { l.points.iter().rev().copied().find(sees) } else { l.points.iter().copied().find(sees) };
        if let Some(q) = seen {
            return Some(q);
        }
        // None in his reach (he stands in a corner off the way, in the
        // stair's foot): the way on the drum's floors from where he stands
        // to the way's middle, and its first point.
        let fine = self.fine.as_ref()?;
        let mid = l.points[l.points.len() / 2];
        let to = Vec3::new(mid.x, feet, mid.y);
        let r = crate::sim::soldier::ready_body() * 0.5;
        let mut way = fine.way_to(Vec3::new(p.x, feet, p.y), to, r * 0.5)?;
        way.next().map(|q| q.xz())
    }

    /// The drums with a way, as men climb them (town_layout.rs
    /// `DrumTower`): none off the wall maps.
    pub fn towers(&self) -> &[crate::town_layout::DrumTower] {
        self.fine.as_ref().map_or(&[], |f| f.towers())
    }

    /// Where a man at `p` whose feet are at `feet` stands on the line
    /// `line` (points with their floors' heights): the leg nearest him,
    /// his height counted, and how far from it.
    fn place_on(line: &[Vec3], p: Vec2, feet: f32) -> (usize, f32) {
        Self::place_among(line.len(), |j| line[j], p, feet)
    }

    /// `place_on` for a line of `n` points given one at a time by `at`.
    #[inline]
    fn place_among(n: usize, at: impl Fn(usize) -> Vec3, p: Vec2, feet: f32) -> (usize, f32) {
        let me = Vec3::new(p.x, feet, p.y);
        let mut best = (0, f32::MAX);
        for j in 0..n.saturating_sub(1) {
            let (a, b) = (at(j), at(j + 1));
            let ab = b - a;
            let t = ((me - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = me.distance_squared(a + ab * t);
            if d < best.1 {
                best = (j, d);
            }
        }
        (best.0, best.1.sqrt())
    }

    /// For a man at `p` whose feet are at `feet` on the line `line`: the
    /// point of it he walks to straight on his own floor, to the point's
    /// floor (`walk_line_on`), the farthest toward its end (`forward`) or
    /// its start first, then the nearest behind his place on it. None
    /// where he walks to no point of it.
    fn along(&self, line: &[Vec3], p: Vec2, feet: f32, forward: bool) -> Option<Vec2> {
        if line.len() < 2 {
            return None;
        }
        let (leg, _) = Self::place_on(line, p, feet);
        let sees = |q: &Vec3| self.walk_line_on(p, feet, q.xz(), Some(q.y));
        let n = line.len();
        let seen = |j: &usize| sees(&line[*j]);
        let j = if forward { (leg + 1..n).rev().chain((0..=leg).rev()).find(seen) } else { (0..=leg).chain(leg + 1..n).find(seen) }?;
        // The point he stands at leads him nowhere: he heads on for the
        // next, and his body slides along the stone on his way to it.
        let next = if forward { j + 1 } else { j.wrapping_sub(1) };
        if line[j].xz().distance_squared(p) < 0.25 && next < n {
            return Some(line[next].xz());
        }
        Some(line[j].xz())
    }

    /// For a man at `p` whose feet are at `feet` walking the way `way` to
    /// the place at its end: the point a body ahead along it of the spot of
    /// it nearest him, so a man pushed off it walks back onto it, never
    /// across to it; where his body does not walk to that point straight
    /// (`walk_line_on`), the first step of the way on the drum's floors to
    /// it; and whether he keeps his pace (short of the way's end).
    fn follow_way(&self, way: &[Vec3], p: Vec2, feet: f32) -> (Vec2, bool) {
        let end = *way.last().expect("a way has its end");
        let (leg, _) = Self::place_on(way, p, feet);
        let mut aim = None;
        if leg + 1 < way.len() {
            let (a, b) = (way[leg], way[leg + 1]);
            let ab = b - a;
            let s = ((Vec3::new(p.x, feet, p.y) - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let mut left = crate::sim::soldier::ready_body();
            let mut from = a + ab * s;
            for &q in &way[leg + 1..] {
                let d = from.distance(q);
                if d > left {
                    aim = Some(from + (q - from) * (left / d));
                    break;
                }
                left -= d;
                from = q;
            }
        }
        let (aim, through) = match aim {
            Some(aim) => (aim, true),
            None => (end, end.xz().distance_squared(p) > 0.09),
        };
        if !self.walk_line_on(p, feet, aim.xz(), Some(aim.y)) {
            let r = crate::sim::soldier::ready_body() * 0.5;
            if let Some(q) = self.fine.as_ref().and_then(|f| f.way_to(Vec3::new(p.x, feet, p.y), aim, r * 0.5)?.next()) {
                return (q.xz(), true);
            }
        }
        (aim.xz(), through)
    }

    /// `along` forward, and where he walks straight to no point of the
    /// line (he stands in a corner of the drum's floor off it, as in the
    /// pocket under a stair's upper treads): the first step of the way on
    /// the drum's floors (`FineGround::way_to`) to the line's farthest point on
    /// his own floor.
    fn along_or_way(&self, line: &[Vec3], p: Vec2, feet: f32) -> Option<Vec2> {
        if let Some(q) = self.along(line, p, feet, true) {
            return Some(q);
        }
        let to = line.iter().rev().find(|q| crate::town_fill::steps(q.y, feet))?;
        let r = crate::sim::soldier::ready_body() * 0.5;
        let mut way = self.fine.as_ref()?.way_to(Vec3::new(p.x, feet, p.y), *to, r * 0.5)?;
        way.next().map(|q| q.xz())
    }

    /// The stair of the drum `t` a man at `p` with his feet at `feet`
    /// stands nearer: the two run from each door to the same head.
    fn stair_near(t: &crate::town_layout::DrumTower, p: Vec2, feet: f32) -> &[Vec3] {
        let d = |s: &[Vec3]| Self::place_on(s, p, feet).1;
        if d(&t.stairs[1]) < d(&t.stairs[0]) { &t.stairs[1] } else { &t.stairs[0] }
    }

    /// Where a man at `p` whose feet are at `feet` walks in a drum tower,
    /// with `place` the place he holds there (NaN for none) and `slot` where
    /// his regiment's slots put him otherwise; and whether he keeps his
    /// pace. None where the towers ask nothing of him.
    ///
    /// - With a place on a drum's roof: on that roof, along the roof's way
    ///   from the stair's head to his place, a body ahead of the spot of it
    ///   nearest him; in the drum or by its doors, up the stair from
    ///   the door nearer him, the farthest point of it he walks to, or with
    ///   none in his reach the way on the floors to its foot.
    /// - With a place at a drum's loop: in its drum, along the way to it
    ///   from the door nearer him, a body ahead of the spot of it nearest
    ///   him; outside, straight to it where he walks there on his floor,
    ///   else along that way.
    /// - Standing on a drum's upper floor or its stair's treads with his
    ///   place or slot elsewhere:
    ///   down the stair toward the door nearer his place or slot, the
    ///   farthest point toward it he walks to; failing that, on the roof's
    ///   own floor the way on it round the stair's opening to its head,
    ///   elsewhere the stair's nearest point.
    ///
    /// He knows the drum he is in and the place he holds.
    pub fn tower_target(&self, p: Vec2, feet: f32, place: Vec3, slot: Vec2) -> Option<(Vec2, bool)> {
        use crate::town_fill::{over_a_step, steps};
        let towers = self.towers();
        if towers.is_empty() {
            return None;
        }
        let here = towers.iter().position(|t| t.holds(p));
        // A place at a loop, on the walk-level floor: in the drum along the
        // way to it from the door nearer him; outside straight to it where
        // he walks there, else along that way; from an upper floor of its
        // drum, down the stair first.
        if place.x.is_finite()
            && let Some(k) = towers.iter().position(|t| t.holds(place.xz()))
            && steps(place.y, towers[k].walk)
            && !(here == Some(k) && over_a_step(feet, towers[k].walk))
        {
            let t = &towers[k];
            let j = t.loop_at(place.xz());
            if here == Some(k)
                && let Some(j) = j
            {
                return Some(self.follow_way(&t.loop_ways[j][t.door_near(p)], p, feet));
            }
            if self.walk_line_on(p, feet, place.xz(), Some(place.y)) {
                return Some((place.xz(), false));
            }
            if p.distance(t.centre) < t.radius + 3.0 {
                return self.along_or_way(&t.loop_ways[j?][t.door_near(p)], p, feet).map(|q| (q, true));
            }
            return None;
        }
        if place.x.is_finite()
            && let Some(k) = towers.iter().position(|t| t.holds(place.xz()))
            && steps(place.y, towers[k].roof)
        {
            let t = &towers[k];
            // On the roof he walks his post's way from the stair's head
            // (`DrumTower::roof_way`): no roof place stands on the way to
            // another (town_layout.rs `lay_roof`), a straight line across
            // the roof to his post could take him past the men at theirs,
            // and at a gate drum over the stair's opening.
            let on_roof = here == Some(k) && steps(feet, t.roof);
            if on_roof {
                let Some(way) = t.roof_way(place.xz()).filter(|w| !w.is_empty()) else {
                    return Some((place.xz(), place.xz().distance_squared(p) > 0.09));
                };
                return Some(self.follow_way(way, p, feet));
            }
            if here == Some(k) || p.distance(t.centre) < t.radius + 3.0 {
                return self.along_or_way(Self::stair_near(t, p, feet), p, feet).map(|q| (q, true));
            }
            return None;
        }
        let k = here?;
        let t = &towers[k];
        // With no place in a drum and his slot on this one, his slot is
        // where he stands on its floors: the drum asks nothing of him.
        if !self.on_upper(p, feet) || (!place.x.is_finite() && t.holds(slot)) {
            return None;
        }
        let to = if place.x.is_finite() { place.xz() } else { slot };
        // On the roof out of sight of the stair's head: back along the way
        // to the roof place nearest him, which leads from the head.
        let head = t.head();
        if steps(feet, t.roof)
            && !self.walk_line_on(p, feet, head.xz(), Some(head.y))
            && let Some(j) = (0..t.roof_places.len()).min_by(|&a, &b| {
                t.roof_places[a].at.xz().distance_squared(p).total_cmp(&t.roof_places[b].at.xz().distance_squared(p))
            })
            && let Some(q) = self.along(&t.roof_ways[j], p, feet, false)
        {
            return Some((q, true));
        }
        let stair = &t.stairs[t.door_near(to)];
        if let Some(q) = self.along(stair, p, feet, false) {
            return Some((q, true));
        }
        // On the roof's own floor with no point of the stair in his walk
        // (beside the stair's opening, the stair's points across it and
        // under its rim): the next step of the way on the roof's floor
        // round the opening to the stair's head, the first of its points
        // not under him.
        if (feet - t.roof).abs() < ROOF_FLOOR
            && let Some(fine) = self.fine.as_ref()
        {
            let r = crate::sim::soldier::ready_body() * 0.5;
            let me = Vec3::new(p.x, feet, p.y);
            let way = fine.way_to(me, head, r).or_else(|| fine.way_to(me, head, r * 0.5));
            if let Some(q) = way.and_then(|mut w| w.find(|q| q.xz().distance_squared(p) > 0.25 * r * r)) {
                return Some((q.xz(), true));
            }
        }
        let (leg, _) = Self::place_on(stair, p, feet);
        Some((stair[leg].xz(), true))
    }

    /// Whether a man at `p` whose feet are at `feet` stands above a drum's
    /// walk-level floor: a step or more over it (town_layout.rs
    /// `over_a_step`), or on a tread of its stair (a narrow floor,
    /// town_layout.rs `mark_narrow`, higher than the walk's), where a man
    /// pushed off the walk's floor finds himself.
    pub fn on_upper(&self, p: Vec2, feet: f32) -> bool {
        let Some(t) = self.towers().iter().find(|t| t.holds(p)) else { return false };
        crate::town_fill::over_a_step(feet, t.walk)
            || self.fine.as_ref().and_then(|f| f.along_at(p.x, p.y, feet)).is_some_and(|(_, narrow, h)| narrow && h > t.walk + TREAD_SEEN)
    }

    /// For a man at `p` whose feet are at `feet` on a drum's stair: the
    /// point he walks to along it, up toward its head (`up`) or down toward
    /// the door nearer him. None off the drums.
    pub fn stair_step(&self, p: Vec2, feet: f32, up: bool) -> Option<Vec2> {
        let t = self.towers().iter().find(|t| t.holds(p))?;
        let stair = Self::stair_near(t, p, feet);
        Some(self.along(stair, p, feet, up).unwrap_or_else(|| stair[Self::place_on(stair, p, feet).0].xz()))
    }

    /// For a regiment centred at `p` in a drum with a way, the mouth of the
    /// way's door nearer `goal`: where it comes out of the drum. None
    /// outside the drums with a way.
    pub fn drum_exit(&self, p: Vec2, goal: Vec2) -> Option<Vec2> {
        let l = self.links.iter().find(|l| {
            let mid = l.points[l.points.len() / 2];
            self.drums.iter().any(|&(c, r)| p.distance(c) < r && mid.distance(c) < r)
        })?;
        let (a, b) = (l.points[0], *l.points.last().expect("a way has ends"));
        Some(if a.distance_squared(goal) <= b.distance_squared(goal) { a } else { b })
    }

    /// A man at `p` whose feet are at `feet` on a drum's upper floor, in
    /// flight: the point he walks to down the stair nearer him (as
    /// `tower_target`). None off the drums' upper floors.
    pub fn tower_down(&self, p: Vec2, feet: f32) -> Option<Vec2> {
        let t = self.towers().iter().find(|t| t.holds(p))?;
        if !crate::town_fill::over_a_step(feet, t.walk) {
            return None;
        }
        let stair = Self::stair_near(t, p, feet);
        Some(self.along(stair, p, feet, false).unwrap_or_else(|| stair[Self::place_on(stair, p, feet).0].xz()))
    }

    #[inline]
    fn pos(&self, i: usize) -> Vec2 {
        self.origin + Vec2::new((i % self.nx) as f32, (i / self.nx) as f32) * CELL
    }

    /// The cell whose vertex is nearest `p`, None off the field.
    #[inline]
    fn cell_at(&self, p: Vec2) -> Option<usize> {
        let g = ((p - self.origin) / CELL).round();
        if g.x < 0.0 || g.y < 0.0 || g.x >= self.nx as f32 || g.y >= self.nz as f32 {
            return None;
        }
        Some(g.y as usize * self.nx + g.x as usize)
    }

    /// The height a man stands at on the fine ground at `p` off a drum's
    /// floors: the drawn ground there (bilinear, as `Terrain::ground_at`)
    /// and what the pieces add over it (`FineGround::raise`). Zero off the
    /// wall maps.
    #[inline]
    fn fine_height(&self, fine: &crate::town_layout::FineGround, p: Vec2) -> f32 {
        self.drawn_ground(p).map_or(0.0, |h| h + fine.raise(p.x, p.y).unwrap_or(0.0))
    }

    /// The drawn ground's height at `p` on a map with the wall (bilinear,
    /// as `Terrain::ground_at`): the ground the wall's pieces stand on.
    /// None on the other maps.
    #[inline]
    pub fn drawn_ground(&self, p: Vec2) -> Option<f32> {
        if self.ground.is_empty() {
            return None;
        }
        let g = (p - self.origin) / CELL;
        let gx = g.x.clamp(0.0, (self.nx - 2) as f32);
        let gz = g.y.clamp(0.0, (self.nz - 2) as f32);
        let (x0, z0) = (gx as usize, gz as usize);
        let (fx, fz) = (gx - x0 as f32, gz - z0 as f32);
        let h = |x: usize, z: usize| self.ground[z * self.nx + x];
        let a = h(x0, z0) + (h(x0 + 1, z0) - h(x0, z0)) * fx;
        let b = h(x0, z0 + 1) + (h(x0 + 1, z0 + 1) - h(x0, z0 + 1)) * fx;
        Some(a + (b - a) * fz)
    }

    /// The clearance at `p` (m), zero off the field.
    #[inline]
    pub fn clearance_at(&self, p: Vec2) -> f32 {
        self.cell_at(p).map_or(0.0, |i| self.clear[i])
    }

    /// A man at `a` sees no unwalkable ground on the straight line to `b`,
    /// as far as he looks (`SIGHT`). Marches along the line by the
    /// clearance: in open ground a few lookups cover the whole way, next
    /// to a wall it steps half a metre, so a look is at most about a
    /// hundred lookups. Over the wall's pieces it reads the fine ground
    /// and its clearance instead (town_layout.rs `FineGround::line_step`),
    /// the ground his body stands on.
    pub fn walk_line(&self, a: Vec2, b: Vec2) -> bool {
        self.walk_line_floors(a, b, None, SIGHT)
    }

    /// `walk_line` over the whole line to `b`, however far.
    pub fn walk_line_whole(&self, a: Vec2, b: Vec2) -> bool {
        self.walk_line_floors(a, b, None, f32::INFINITY)
    }

    /// `walk_line` for a man whose feet are at `feet`: over a drum's floor
    /// cells the line keeps to his floor, a step up or down at a time
    /// (town_fill.rs `pick`), stepping by that floor's clearance, and with
    /// `floor_b` given it must end within a step of that floor. His height
    /// is carried over the rest of the fine ground too (the walk, a
    /// stair's flight, the ground beside them), so the floor he enters a
    /// drum on, or comes off one onto, is the one his feet reach. Elsewhere
    /// as `walk_line`, and like it only as far as he looks (`SIGHT`).
    pub fn walk_line_on(&self, a: Vec2, feet: f32, b: Vec2, floor_b: Option<f32>) -> bool {
        self.walk_line_floors(a, b, Some((feet, floor_b)), SIGHT)
    }

    /// `walk_line_on` over the whole line to `b`, however far: whether his
    /// body walks straight all the way there on his floor, never only as
    /// far as he looks, and ends on `b`'s floor. A straight way chosen by
    /// the first `SIGHT` of the line is chosen at one spot and lost a step
    /// on, where the end of his look reaches what shuts the line. A route's
    /// point in a drum with a way lies on the way, on the drum's walk-level
    /// floor (the grid crosses a drum only by its way); elsewhere a point
    /// has one floor.
    pub fn walk_line_whole_on(&self, a: Vec2, feet: f32, b: Vec2) -> bool {
        self.walk_line_whole_end(a, feet, b).is_some()
    }

    /// `walk_line_whole_on`, giving the height of the ground his feet
    /// stand on at `b` where he walks there: the floor of the fine ground
    /// he ends on (a drum's floor, the walk, a stair, the ground beside
    /// them), else the grid's ground at `b`.
    pub fn walk_line_whole_end(&self, a: Vec2, feet: f32, b: Vec2) -> Option<f32> {
        let floor = self.towers().iter().find(|t| t.holds(b)).map(|t| t.walk);
        self.walk_line_end(a, b, Some((feet, floor)), f32::INFINITY)
    }

    /// `walk_line_on` over the whole line to `b`, however far, for a `b`
    /// that is a place somebody stands at and no point of a route: in a
    /// drum the line may end on any of its floors, and with `floor_b`
    /// given it must end within a step of that one.
    pub fn walk_line_whole_floors(&self, a: Vec2, feet: f32, b: Vec2, floor_b: Option<f32>) -> bool {
        self.walk_line_floors(a, b, Some((feet, floor_b)), f32::INFINITY)
    }

    /// `walk_line_whole_floors` with no floor asked of `b`, giving the
    /// height of the ground his feet stand on there (as
    /// `walk_line_whole_end`).
    pub fn walk_line_whole_floor(&self, a: Vec2, feet: f32, b: Vec2) -> Option<f32> {
        self.walk_line_end(a, b, Some((feet, None)), f32::INFINITY)
    }

    fn walk_line_floors(&self, a: Vec2, b: Vec2, floors: Option<(f32, Option<f32>)>, reach: f32) -> bool {
        self.walk_line_end(a, b, floors, reach).is_some()
    }

    /// `walk_line_floors`, giving the height of the ground the line ends
    /// on where it is walked: with `floors` given and the end on the fine
    /// ground, the floor his feet reach there; off the fine ground, the
    /// grid's ground there. None where the line is not walked.
    fn walk_line_end(&self, a: Vec2, b: Vec2, mut floors: Option<(f32, Option<f32>)>, reach: f32) -> Option<f32> {
        let d = b - a;
        let full_len = d.length();
        let dir = if full_len > 1e-4 { d / full_len } else { Vec2::ZERO };
        let len = full_len.min(reach);
        // A point is within half a cell's diagonal of its vertex, and an
        // unwalkable cell reaches as far from its own: the free radius
        // around a point is its vertex's clearance less a full diagonal.
        let slack = CELL * std::f32::consts::SQRT_2;
        // On a drum's floors the line is one his body walks: it keeps as
        // far from the model's stone as his body needs, or as he stands
        // now where that is less.
        let mut need = crate::sim::soldier::ready_body() * 0.5;
        let mut first = true;
        // The last read was on a drum's floor: off the drums, unblocked
        // fine cells side by side stand within a step of each other (a
        // cliff between two blocks both, town_layout.rs), so his height is
        // tested only where the line comes off a drum's floor.
        let mut on_drum = false;
        // His height has been read before this read.
        let mut carried = false;
        let mut t = 0.0f32;
        loop {
            let q = a + dir * t.min(len);
            if let Some((feet, floor_b)) = floors.as_mut()
                && let Some(here) = self.fine.as_ref().and_then(|f| f.floors(q.x, q.y))
            {
                let g = crate::town_fill::pick(here, *feet).filter(|g| g.open())?;
                // His body steps down a step at most, as it steps up
                // (town_layout.rs `falls`): a floor more than a step under
                // the last one read, past the rim of a stair's opening or a
                // roof's edge, is no floor the walk reaches.
                if carried && crate::town_fill::over_a_step(*feet, g.h) {
                    return None;
                }
                if std::mem::replace(&mut first, false) {
                    need = need.min(g.sdf);
                }
                if g.sdf < need - 0.02 {
                    return None;
                }
                *feet = g.h;
                (on_drum, carried) = (true, true);
                if t >= len {
                    return (t < full_len || floor_b.is_none_or(|h| crate::town_fill::steps(h, g.h))).then_some(g.h);
                }
                t += (g.clear - crate::town_layout::FINE * std::f32::consts::SQRT_2).max(crate::town_layout::FINE * 0.25);
                continue;
            }
            if let Some(fine) = self.fine.as_deref()
                && let Some(step) = fine.line_step(q)
            {
                let step = step?;
                if let Some((feet, floor_b)) = floors.as_mut() {
                    let h = self.fine_height(fine, q);
                    if std::mem::replace(&mut first, false) && (*feet - h).abs() > 3.0 {
                        return None;
                    }
                    if std::mem::replace(&mut on_drum, false) && !crate::town_fill::steps(*feet, h) {
                        return None;
                    }
                    *feet = h;
                    carried = true;
                    if t >= len {
                        return (t < full_len || floor_b.is_none_or(|fb| (h - fb).abs() <= 3.0)).then_some(h);
                    }
                } else if t >= len {
                    return Some(0.0);
                }
                t += step;
                continue;
            }
            let i = self.cell_at(q)?;
            if !self.walk[i] {
                return None;
            }
            if let Some((feet, floor_b)) = floors.as_mut()
                && let Some(g_q) = self.drawn_ground(q)
            {
                if std::mem::replace(&mut first, false) && (*feet - g_q).abs() > 3.0 {
                    return None;
                }
                if std::mem::replace(&mut on_drum, false) && !crate::town_fill::steps(*feet, g_q) {
                    return None;
                }
                *feet = g_q;
                carried = true;
                if t >= len {
                    return (t < full_len || floor_b.is_none_or(|fb| (g_q - fb).abs() <= 3.0)).then_some(self.heights[i]);
                }
            } else {
                first = false;
                on_drum = false;
                if t >= len {
                    return Some(self.heights[i]);
                }
            }
            t += (self.clear[i] - slack).max(CELL * 0.25);
        }
    }

    /// How far a man walks from the nearest of the points `from` to the
    /// nearest of the points `to` (m), on the grid's walkable cells by its
    /// eight steps, None beyond `max` or with no way. A Dijkstra search
    /// from `from`'s cells that stops at the first of `to`'s it closes or
    /// at `max`: about (max / CELL)^2 cells at most. Points on unwalkable
    /// cells are left out.
    pub fn walk_gap(&self, from: &[Vec2], to: &[Vec2], max: f32) -> Option<f32> {
        let goal: std::collections::HashSet<usize> =
            to.iter().filter_map(|&p| self.cell_at(p)).filter(|&i| self.walk[i]).collect();
        if goal.is_empty() {
            return None;
        }
        let mut best: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
        let mut heap = BinaryHeap::new();
        for i in from.iter().filter_map(|&p| self.cell_at(p)).filter(|&i| self.walk[i]) {
            if best.insert(i, 0.0).is_none() {
                heap.push(Node { f: 0.0, i: i as u32 });
            }
        }
        let mut nb = [(0u32, 0.0f32, 0u8); NB];
        while let Some(Node { f: d, i }) = heap.pop() {
            let i = i as usize;
            if best.get(&i).is_some_and(|&b| d > b) {
                continue;
            }
            if goal.contains(&i) {
                return Some(d);
            }
            let k = self.neighbours(i, &mut nb);
            for &(j, step, _) in &nb[..k] {
                let nd = d + step;
                if nd <= max && best.get(&(j as usize)).is_none_or(|&b| nd < b) {
                    best.insert(j as usize, nd);
                    heap.push(Node { f: nd, i: j });
                }
            }
        }
        None
    }

    /// The ground about `c`: the walkable cells a man walks to from `c`'s
    /// cell by the grid's steps (a drum's way from door to door included)
    /// without leaving the circle of radius `r` about that cell, in index
    /// order. Ground across a wall from `c`, or at the foot of the walk
    /// `c` lies on, is walked to only round the wall's end or by a stair:
    /// it is in here only where that way lies inside the circle. Empty
    /// where `c`'s cell is not walkable. About (r / CELL)^2 * 3 cells.
    pub fn ground_about(&self, c: Vec2, r: f32) -> Vec<u32> {
        let Some(start) = self.cell_at(c).filter(|&i| self.walk[i]) else { return Vec::new() };
        let centre = |i: usize| self.pos(i);
        let mid = centre(start);
        let mut found = vec![start as u32];
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::from([start as u32]);
        let mut nb = [(0u32, 0.0f32, 0u8); NB];
        let mut at = 0;
        while at < found.len() {
            let k = self.neighbours(found[at] as usize, &mut nb);
            at += 1;
            for &(j, _, _) in &nb[..k] {
                if centre(j as usize).distance_squared(mid) <= r * r && seen.insert(j) {
                    found.push(j);
                }
            }
        }
        found.sort_unstable();
        found
    }

    /// The cell `ground_about` starts from for a point `c`, if the grid
    /// holds it.
    pub fn ground_cell(&self, c: Vec2) -> Option<u32> {
        self.cell_at(c).map(|i| i as u32)
    }

    /// `p` stands on the `ground` a `ground_about` found: one of the four
    /// cells round it is of that ground. A place within a cell of stone
    /// has stone's cells among the four, and the ground's on its open side.
    pub fn on_ground(&self, ground: &[u32], p: Vec2) -> bool {
        let g = (p - self.origin) / CELL;
        let (x0, z0) = (g.x.floor(), g.y.floor());
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].iter().any(|&(dx, dz)| {
            let (x, z) = (x0 + dx, z0 + dz);
            x >= 0.0
                && z >= 0.0
                && x < self.nx as f32
                && z < self.nz as f32
                && ground.binary_search(&((z as usize * self.nx + x as usize) as u32)).is_ok()
        })
    }

    /// A man at `p` whose feet are at `feet` steps onto the `ground` a
    /// `ground_about` found: one of its cells within two cells of him is a
    /// straight walk for him on his floor. The grid closes every cell whose
    /// own point lies in stone or in a drum's disc, so a place the fine
    /// ground lets a man stand on beside a drum's base or a stair has no
    /// open cell round it (`on_ground`); the ground it belongs to is the
    /// one he steps onto from it. At most 25 lookups, and a short line
    /// read for each cell of the ground among them.
    pub fn steps_onto(&self, ground: &[u32], p: Vec2, feet: f32) -> bool {
        let Some(i) = self.cell_at(p) else { return false };
        let (x, z) = ((i % self.nx) as i32, (i / self.nx) as i32);
        (-2..=2).any(|dz| {
            (-2..=2).any(|dx| {
                let (cx, cz) = (x + dx, z + dz);
                if cx < 0 || cz < 0 || cx as usize >= self.nx || cz as usize >= self.nz {
                    return false;
                }
                let j = cz as usize * self.nx + cx as usize;
                ground.binary_search(&(j as u32)).is_ok() && self.walk_line_whole_on(p, feet, self.pos(j))
            })
        })
    }

    /// Every point of the line from `a` to `b` stands at least `w` from
    /// unwalkable ground: a block of that half width walks it straight.
    pub fn band_clear(&self, a: Vec2, b: Vec2, w: f32) -> bool {
        let d = b - a;
        let len = d.length();
        let dir = if len > 1e-4 { d / len } else { Vec2::ZERO };
        let need = w.min(CLEAR_CAP - CELL);
        let mut t = 0.0f32;
        loop {
            let q = a + dir * t.min(len);
            let c = self.clearance_at(q);
            if c < need {
                return false;
            }
            if t >= len {
                return true;
            }
            t += (c - need).max(CELL * 0.5);
        }
    }

    /// No water along the line from `a` to `b`.
    pub fn dry_line(&self, a: Vec2, b: Vec2) -> bool {
        if !self.has_water {
            return true;
        }
        let len = a.distance(b);
        let steps = (len / (CELL * 0.5)).ceil().max(1.0) as usize;
        (0..=steps).all(|k| {
            let q = a.lerp(b, k as f32 / steps as f32);
            self.cell_at(q).is_none_or(|i| !self.wet[i])
        })
    }

    /// The grid's ground at `p` is on `floor` (`PlanRequest::floor`):
    /// within a standing man's height of it. True with no floor or off the
    /// field.
    pub fn on_floor(&self, p: Vec2, floor: Option<f32>) -> bool {
        match (floor, self.cell_at(p)) {
            (Some(f), Some(i)) => (self.heights[i] - f).abs() < crate::unit_types::tallest(),
            _ => true,
        }
    }

    /// The straight way from `a` to `b` needs no route: a block of half
    /// width `w` walks it without meeting blocked ground or water.
    pub fn straight_ok(&self, a: Vec2, b: Vec2, w: f32) -> bool {
        self.band_clear(a, b, w) && self.dry_line(a, b)
    }

    /// A block of half extents `he` (axis-aligned, m) centred at `c`
    /// stands wholly on the field's open ground: every point of it,
    /// sampled every cell, is walkable and in the field's region (not a
    /// roof, not a closed room).
    pub fn footprint_clear(&self, c: Vec2, he: Vec2) -> bool {
        let nx = (he.x / CELL).ceil().max(1.0) as i32;
        let nz = (he.y / CELL).ceil().max(1.0) as i32;
        for iz in -nz..=nz {
            for ix in -nx..=nx {
                let p = c + Vec2::new(ix as f32 * he.x / nx as f32, iz as f32 * he.y / nz as f32);
                match self.cell_at(p) {
                    Some(i) if self.walk[i] && self.region[i] == self.main_region => {}
                    _ => return false,
                }
            }
        }
        true
    }

    /// The nearest centre to `c`, within `max_r` metres and passing `ok`,
    /// where a block of half extents `he` stands clear (`footprint_clear`).
    /// Cells with less clearance than the block's narrower half extent
    /// are skipped without the full check.
    pub fn nearest_footprint(&self, c: Vec2, he: Vec2, max_r: f32, ok: impl Fn(Vec2) -> bool) -> Option<Vec2> {
        let need = he.min_element().min(CLEAR_CAP - CELL);
        self.nearest_where(c, max_r, |i| {
            let p = self.pos(i);
            self.clear[i] >= need && ok(p) && self.footprint_clear(p, he)
        })
        .map(|i| self.pos(i))
    }

    /// The unwalkable cells next to walkable ground within `radius` of
    /// `center`: the outline of the blocked ground, for the debug view.
    pub fn edge_cells(&self, center: Vec2, radius: f32) -> Vec<Vec2> {
        let lo = ((center - radius - self.origin) / CELL).floor().max(Vec2::ZERO);
        let hi = ((center + radius - self.origin) / CELL).ceil();
        let (x1, z1) = ((hi.x as usize).min(self.nx - 1), (hi.y as usize).min(self.nz - 1));
        let mut out = Vec::new();
        for z in lo.y as usize..=z1 {
            for x in lo.x as usize..=x1 {
                let i = z * self.nx + x;
                if self.walk[i] {
                    continue;
                }
                let near_open = (x > 0 && self.walk[i - 1])
                    || (x + 1 < self.nx && self.walk[i + 1])
                    || (z > 0 && self.walk[i - self.nx])
                    || (z + 1 < self.nz && self.walk[i + self.nx]);
                if near_open {
                    out.push(self.pos(i));
                }
            }
        }
        out
    }

    /// The walkable cell nearest `p` within `max_r` metres, by distance.
    fn nearest_walkable(&self, p: Vec2, max_r: f32) -> Option<usize> {
        self.nearest_where(p, max_r, |i| self.walk[i])
    }

    /// The cell nearest `p` that passes `ok`, searched ring by ring out
    /// to `max_r` metres.
    fn nearest_where(&self, p: Vec2, max_r: f32, ok: impl Fn(usize) -> bool) -> Option<usize> {
        let g = ((p - self.origin) / CELL).round();
        let (cx, cz) = (g.x as i32, g.y as i32);
        let rings = (max_r / CELL).ceil() as i32;
        let mut best: Option<(f32, usize)> = None;
        for r in 0..=rings {
            // A cell on ring r is at least (r - 1) cells from p.
            if let Some((d, _)) = best
                && d < (r as f32 - 1.0) * CELL
            {
                break;
            }
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dz.abs() != r {
                        continue;
                    }
                    let (x, z) = (cx + dx, cz + dz);
                    if x < 0 || z < 0 || x >= self.nx as i32 || z >= self.nz as i32 {
                        continue;
                    }
                    let i = z as usize * self.nx + x as usize;
                    if !ok(i) {
                        continue;
                    }
                    let d = self.pos(i).distance(p);
                    if best.is_none_or(|(bd, bi)| d < bd || (d == bd && i < bi)) {
                        best = Some((d, i));
                    }
                }
            }
        }
        best.map(|(_, i)| i)
    }

    /// The cost table for regiments of half width `span`, built on first
    /// use. Every cell's cost per metre in each step class is the
    /// ground's own cost times two factors for the room a regiment has
    /// there, read off the line through the cell straight across its way
    /// (the regiment's width long):
    ///
    /// - The squeeze: the regiment's width over the open width on that
    ///   line, when that is less. A block that must pour through less
    ///   width than it has takes that many times as long to pass, its men
    ///   streaming through the lanes there are. A wall gap counts its one
    ///   lane, a field of posts every lane between them. The open width is
    ///   the narrowest of the line straight across and the two at 45
    ///   degrees to it, so a step cannot look roomy by crossing a thin wall
    ///   at a slant. Cells cut off from the field (a block's flat top) are
    ///   not open.
    /// - The room given up: where the line has a spot with more clearance
    ///   (up to the regiment's half width) than this cell, the share of the
    ///   half width given up, times `ROOM`. The men nearest the wall would
    ///   walk into it and wait, so a route keeps to the middle of a passage
    ///   that is wide enough, and hugs nothing it does not have to.
    fn costs(&self, span: Span) -> std::sync::Arc<Costs> {
        if let Some(t) = self.cached_costs(span) {
            return t;
        }
        let passes: Vec<_> = (0..4u8).map(|class| self.class_pass(class, span)).collect();
        self.store_costs(span, &passes, false)
    }

    fn cached_costs(&self, span: Span) -> Option<std::sync::Arc<Costs>> {
        let tables = self.costs.lock().unwrap();
        tables.iter().find(|t| t.span.k_axis == span.k_axis).cloned()
    }

    /// Build the cost tables the plans for `requests` need and do not have
    /// yet, on the pool. Returns whether any had to be built.
    pub fn prepare_costs(&self, requests: &[PlanRequest]) -> bool {
        let mut spans: Vec<Span> = Vec::new();
        for r in requests.iter().filter(|r| !r.man) {
            let span = Span::of(r.half_w.clamp(CELL, CLEAR_CAP - CELL));
            if !spans.iter().any(|s| s.k_axis == span.k_axis) && self.cached_costs(span).is_none() {
                spans.push(span);
            }
        }
        let built = !spans.is_empty();
        for span in spans {
            let t0 = Instant::now();
            let passes = crate::util::sim_scope(|scope| {
                for class in 0..4u8 {
                    scope.spawn(async move { self.class_pass(class, span) });
                }
            });
            self.store_costs(span, &passes, true);
            debug!(
                "[path] cost table for a {:.1} m half width built in {:.2} ms",
                span.half_w,
                t0.elapsed().as_secs_f32() * 1000.0
            );
        }
        built
    }

    /// One step class's lines: per cell, the open share of the line across
    /// it and the largest clearance of the open cells on that line.
    fn class_pass(&self, class: u8, span: Span) -> (Vec<f32>, Vec<f32>) {
        let n = self.walk.len();
        let open = |j: usize| self.region[j] == self.main_region;
        let mut share = vec![1.0f32; n];
        let mut widest = vec![0.0f32; n];
        let mut line = Vec::new();
        let mut pref = Vec::new();
        let mut deque = std::collections::VecDeque::new();
        let (lx, lz) = line_dir(class);
        let k = if class < 2 { span.k_axis } else { span.k_diag } as i64;
        let all = (2 * k + 1) as f32;
        for start in self.line_starts(lx, lz) {
            line.clear();
            let (mut x, mut z) = ((start % self.nx) as i64, (start / self.nx) as i64);
            while x >= 0 && z >= 0 && x < self.nx as i64 && z < self.nz as i64 {
                line.push(z as usize * self.nx + x as usize);
                x += lx;
                z += lz;
            }
            let len = line.len() as i64;
            pref.clear();
            pref.push(0u32);
            for &j in &line {
                pref.push(pref.last().unwrap() + open(j) as u32);
            }
            // Sliding maximum of the open cells' clearance over [t - k, t + k].
            let v = |t: i64| {
                let j = line[t as usize];
                if open(j) { self.clear[j] } else { 0.0 }
            };
            deque.clear();
            for r in 0..len + k {
                if r < len {
                    while deque.back().is_some_and(|&b| v(b) <= v(r)) {
                        deque.pop_back();
                    }
                    deque.push_back(r);
                }
                let t = r - k;
                if t < 0 {
                    continue;
                }
                while deque.front().is_some_and(|&f| f < t - k) {
                    deque.pop_front();
                }
                let j = line[t as usize];
                let (lo, hi) = ((t - k).max(0) as usize, (t + k).min(len - 1) as usize);
                share[j] = (pref[hi + 1] - pref[lo]) as f32 / all;
                widest[j] = v(*deque.front().unwrap());
            }
        }
        (share, widest)
    }

    /// Combine the four classes' passes into the table and keep it, in
    /// parallel strips on the pool when `pooled` (from the sim worker).
    fn store_costs(&self, span: Span, passes: &[(Vec<f32>, Vec<f32>)], pooled: bool) -> std::sync::Arc<Costs> {
        let n = self.walk.len();
        let mut w = vec![[f32::INFINITY; 4]; n];
        let fill = |start: usize, strip: &mut [[f32; 4]]| {
            for (j, wi) in strip.iter_mut().enumerate() {
                let i = start + j;
                if !self.walk[i] {
                    continue;
                }
                for class in 0..4usize {
                    let slants: [usize; 2] = if class < 2 { [2, 3] } else { [0, 1] };
                    let sh = passes[class].0[i].min(passes[slants[0]].0[i]).min(passes[slants[1]].0[i]);
                    let squeeze = (1.0 / sh.max(1e-3)).max(1.0);
                    let lost = ((passes[class].1[i].min(span.half_w) - self.clear[i]) / span.half_w).max(0.0);
                    wi[class] = self.cost[i] * squeeze * (1.0 + ROOM * lost);
                }
            }
        };
        if pooled {
            const STRIP: usize = 16384;
            let fill = &fill;
            crate::util::sim_scope(|scope| {
                for (k, strip) in w.chunks_mut(STRIP).enumerate() {
                    scope.spawn(async move { fill(k * STRIP, strip) });
                }
            });
        } else {
            fill(0, &mut w);
        }
        let table = std::sync::Arc::new(Costs { span, w });
        let mut tables = self.costs.lock().unwrap();
        if let Some(t) = tables.iter().find(|t| t.span.k_axis == span.k_axis) {
            return t.clone();
        }
        tables.push(table.clone());
        table
    }

    /// The first cell of every line of direction `(lx, lz)` across the
    /// grid: the cells whose step back along it leaves the field.
    fn line_starts(&self, lx: i64, lz: i64) -> Vec<usize> {
        let (nx, nz) = (self.nx as i64, self.nz as i64);
        let mut out = Vec::new();
        for z in 0..nz {
            for x in 0..nx {
                let (px, pz) = (x - lx, z - lz);
                if px < 0 || pz < 0 || px >= nx || pz >= nz {
                    out.push((z * nx + x) as usize);
                }
            }
        }
        out
    }

    /// Plan a route for `req` in one go: a search begun and run to its end.
    #[cfg(test)]
    pub fn plan(&self, req: &PlanRequest) -> Plan {
        let mut search = self.begin(req);
        self.advance(&mut search, u32::MAX).expect("an unbounded search finishes")
    }

    /// Begin a route search for `req`: A* over the grid from the cell
    /// nearest the start to the goal's cell, or, when the goal is out of
    /// reach, to the nearest reachable cell with room for the regiment.
    /// `advance` runs it, a budget of cells at a time, so a long search
    /// spreads over ticks and no tick waits for it.
    pub fn begin(&self, req: &PlanRequest) -> Search {
        let t0 = Instant::now();
        let need = if req.man { CELL } else { req.half_w.clamp(CELL, CLEAR_CAP - CELL) };
        let costs = (!req.man).then(|| self.costs(Span::of(need)));
        let mut search = Search {
            req: *req,
            need,
            costs,
            start: 0,
            target: 0,
            reached: false,
            heap: BinaryHeap::new(),
            seen: std::collections::HashMap::new(),
            cells: 0,
            limit: if req.man { MAN_CELLS } else { u32::MAX },
            gave_up: false,
            ticks: 0,
            ms: 0.0,
            done: false,
        };
        let Some(start) = self.nearest_walkable(req.start, CLEAR_CAP) else {
            search.done = true;
            search.ms = t0.elapsed().as_secs_f32() * 1000.0;
            return search;
        };
        let region = self.region[start];
        // A cell on the goal's floor (`PlanRequest::floor`): its ground
        // within a standing man's height of it. A cell at the foot of the
        // wall is no way to men on its walk above.
        let level = |i: usize| self.on_floor(self.pos(i), req.floor);
        let goal_cell = if req.man {
            self.nearest_where(req.goal, MAN_GOAL_NEAR, |i| self.region[i] == region && self.walk_line(self.pos(i), req.goal))
        } else {
            self.cell_at(req.goal).filter(|&i| self.region[i] == region && level(i))
        };
        let (target, reached) = match goal_cell {
            Some(i) => (i, true),
            None if req.man => {
                // No ground he can reach by the goal: no way.
                search.done = true;
                search.ms = t0.elapsed().as_secs_f32() * 1000.0;
                return search;
            }
            None => {
                // The nearest reachable ground where the block fits, else
                // the nearest reachable ground at all, within `NEAR_GOAL`
                // (a ring search costs by the square of its radius); none
                // in reach makes a route of one point, the start.
                // On the goal's floor first (`level`); where no reachable
                // ground on it is near, as for a goal with no floor.
                let roomy = |on: bool| {
                    self.nearest_where(req.goal, NEAR_GOAL, |i| {
                        self.region[i] == region && self.clear[i] >= need && (!on || level(i))
                    })
                };
                let any = |on: bool| self.nearest_where(req.goal, NEAR_GOAL, |i| self.region[i] == region && (!on || level(i)));
                let found = if req.floor.is_some() { roomy(true).or_else(|| any(true)) } else { None };
                match found.or_else(|| roomy(false)).or_else(|| any(false)) {
                    Some(i) => (i, false),
                    None => (start, false),
                }
            }
        };
        search.start = start;
        search.target = target;
        search.reached = reached;
        let goal_p = self.pos(target);
        search.seen.insert(start as u32, Seen { g: 0.0, parent: u32::MAX, closed: false });
        search.heap.push(Node { f: octile(self.pos(start), goal_p), i: start as u32 });
        search.ms = t0.elapsed().as_secs_f32() * 1000.0;
        search
    }

    /// Run `search` for at most `budget` more cells. Returns the plan once
    /// the search is over: the grid path pulled straight wherever a
    /// straight segment keeps the same clearance and costs no more.
    pub fn advance(&self, search: &mut Search, budget: u32) -> Option<Plan> {
        let t0 = Instant::now();
        search.ticks += 1;
        if !search.done {
            let goal_p = self.pos(search.target);
            let h = |i: usize| octile(self.pos(i), goal_p);
            let mut nb = [(0u32, 0.0f32, 0u8); NB];
            let mut spent = 0u32;
            loop {
                if spent >= budget {
                    search.ms += t0.elapsed().as_secs_f32() * 1000.0;
                    return None;
                }
                if search.cells >= search.limit {
                    search.gave_up = true;
                    break;
                }
                let Some(Node { i, .. }) = search.heap.pop() else { break };
                let seen = search.seen.get_mut(&i).expect("a heap entry was seen");
                if seen.closed {
                    continue;
                }
                seen.closed = true;
                let gi = seen.g;
                spent += 1;
                search.cells += 1;
                if i as usize == search.target {
                    break;
                }
                let k = self.neighbours(i as usize, &mut nb);
                for &(j, len, class) in &nb[..k] {
                    let gj = if class == THROUGH {
                        gi + len
                    } else {
                        let class = class as usize;
                        gi + len
                            * 0.5
                            * (self.step_cost(search.costs.as_deref(), i as usize, class)
                                + self.step_cost(search.costs.as_deref(), j as usize, class))
                    };
                    match search.seen.get_mut(&j) {
                        Some(sj) if sj.closed => continue,
                        Some(sj) if gj >= sj.g => continue,
                        Some(sj) => {
                            sj.g = gj;
                            sj.parent = i;
                        }
                        None => {
                            search.seen.insert(j, Seen { g: gj, parent: i, closed: false });
                        }
                    }
                    search.heap.push(Node { f: gj + h(j as usize), i: j });
                }
            }
            search.done = true;
        }
        let req = search.req;
        let mut out = Plan {
            req,
            points: Vec::new(),
            reached: search.reached,
            cells: search.cells,
            ticks: search.ticks,
            ms: search.ms,
        };
        if search.seen.is_empty() || search.gave_up {
            // No walkable ground near the start, or one man's way that ran
            // past its cells.
            out.reached = false;
            out.ms += t0.elapsed().as_secs_f32() * 1000.0;
            return Some(out);
        }
        // The grid path, start to target.
        let mut path = vec![search.target];
        let mut i = search.target as u32;
        while i as usize != search.start {
            let Some(sn) = search.seen.get(&i) else { break };
            if sn.parent == u32::MAX {
                break;
            }
            i = sn.parent;
            path.push(i as usize);
        }
        path.reverse();
        let g_of = |i: usize| search.seen.get(&(i as u32)).map_or(0.0, |sn| sn.g);
        let kept = self.pull_straight(&path, &g_of, search.need, search.costs.as_deref(), req.man);
        // A man's way runs from cell to cell, on ground he stands on at
        // both ends; a regiment's route from its centre to its goal.
        // A regiment standing in a drum (on its roof, its stair or in its
        // hall) has no ground of the grid's there: its route starts on the
        // grid's cell it was searched from.
        let in_drum = self.drums.iter().any(|&(c, r)| req.start.distance(c) < r);
        out.points.push(if req.man || in_drum { self.pos(search.start) } else { req.start });
        for n in 0..kept.len() - 1 {
            // A way through a drum between two kept cells: its points.
            let (a, b) = (path[kept[n]], path[kept[n + 1]]);
            if kept[n + 1] == kept[n] + 1
                && let Some(pts) = self.link_points(a as u32, b as u32)
            {
                out.points.extend_from_slice(&pts[1..pts.len() - 1]);
            }
            if n + 1 < kept.len() - 1 {
                out.points.push(self.pos(b));
            }
        }
        out.points.push(if search.reached && !req.man { req.goal } else { self.pos(search.target) });
        out.ms += t0.elapsed().as_secs_f32() * 1000.0;
        Some(out)
    }

    /// The cost per metre of cell `i` in step class `class`: the regiment's
    /// table, or for one man (no table) the ground's own cost.
    #[inline]
    fn step_cost(&self, costs: Option<&Costs>, i: usize, class: usize) -> f32 {
        match costs {
            Some(c) => c.w[i][class],
            None => self.cost[i],
        }
    }

    /// The indices of `path` kept as waypoints: from each kept cell, the
    /// farthest later cell reachable by a straight segment that is
    /// walkable, keeps the clearance the grid path had between them (up to
    /// the regiment's half width) and costs no more than that stretch; for
    /// one man (`man`), and on the fine ground for a regiment too, also a
    /// segment a man walks straight the whole way (`walk_line_whole`): the
    /// rails, kerbs and cliffs of the wall's pieces lie inside the grid's
    /// walkable cells, and a regiment's men walk its legs.
    fn pull_straight(
        &self,
        path: &[usize],
        g_of: &dyn Fn(usize) -> f32,
        need: f32,
        costs: Option<&Costs>,
        man: bool,
    ) -> Vec<usize> {
        let last = path.len() - 1;
        let mut kept = vec![0];
        let mut i = 0;
        while i < last {
            let mut best = i + 1;
            let mut min_clear = self.clear[path[i]].min(self.clear[path[i + 1]]);
            for j in i + 2..=last {
                min_clear = min_clear.min(self.clear[path[j]]);
                let want = min_clear.min(need);
                let budget = (g_of(path[j]) - g_of(path[i])) * SMOOTH_SLACK + 0.1;
                let (a, b) = (self.pos(path[i]), self.pos(path[j]));
                if self.segment_fits(a, b, want, costs, budget) && (!(man || self.fine.is_some()) || self.walk_line_whole(a, b)) {
                    best = j;
                } else if j > best + 12 {
                    break;
                }
            }
            kept.push(best);
            i = best;
        }
        kept
    }

    /// The straight segment from `a` to `b` is walkable, keeps clearance
    /// `want` everywhere, and costs at most `budget` by `costs`.
    fn segment_fits(&self, a: Vec2, b: Vec2, want: f32, costs: Option<&Costs>, budget: f32) -> bool {
        let len = a.distance(b);
        let d = (b - a).abs();
        let class: usize = if d.x > 2.414 * d.y {
            0
        } else if d.y > 2.414 * d.x {
            1
        } else if (b.x - a.x) * (b.y - a.y) > 0.0 {
            2
        } else {
            3
        };
        let steps = (len / (CELL * 0.5)).ceil().max(1.0) as usize;
        let step = len / steps as f32;
        let mut cost = 0.0;
        for k in 0..=steps {
            let q = a.lerp(b, k as f32 / steps as f32);
            let Some(i) = self.cell_at(q) else { return false };
            if !self.walk[i] || self.clear[i] + 0.01 < want {
                return false;
            }
            let wgt = if k == 0 || k == steps { 0.5 } else { 1.0 };
            cost += self.step_cost(costs, i, class) * step * wgt;
            if cost > budget {
                return false;
            }
        }
        true
    }
}

/// A regiment's half width in cells, across an axis step and across a
/// diagonal one (diagonal cells lie a cell's diagonal apart). Widths are
/// rounded up to `SPAN_STEP` cells, so a battle's regiments share a few
/// cost tables (one is 16 bytes a cell) instead of one per facing.
#[derive(Clone, Copy)]
pub struct Span {
    half_w: f32,
    k_axis: usize,
    k_diag: usize,
}

/// Cells per width class of the cost tables (6 m of half width).
const SPAN_STEP: usize = 3;

impl Span {
    fn of(half_w: f32) -> Self {
        let k_axis = ((half_w / CELL).ceil() as usize).div_ceil(SPAN_STEP).max(1) * SPAN_STEP;
        let half_w = k_axis as f32 * CELL;
        Self {
            half_w,
            k_axis,
            k_diag: (half_w / (CELL * std::f32::consts::SQRT_2)).round() as usize,
        }
    }
}

/// The direction of the line straight across a step of class `class`:
/// across an x step it runs along z, across a z step along x, across a
/// rising diagonal along the falling one, and the other way round.
#[inline]
fn line_dir(class: u8) -> (i64, i64) {
    match class {
        0 => (0, 1),
        1 => (1, 0),
        2 => (-1, 1),
        _ => (1, 1),
    }
}

/// The 8-way grid distance between two points (m).
#[inline]
fn octile(a: Vec2, b: Vec2) -> f32 {
    let d = (a - b).abs();
    let (lo, hi) = if d.x < d.y { (d.x, d.y) } else { (d.y, d.x) };
    hi + (std::f32::consts::SQRT_2 - 1.0) * lo
}

/// The Euclidean distance (m) from each cell of a `w` by `h` grid of
/// `cell`-metre cells to the nearest cell that is not `open`, capped at
/// `cap`; cells beyond the grid count as open. The transform of
/// `clearance_window` over a whole grid of any cell size.
pub(crate) fn clearance(open: &[bool], w: usize, h: usize, cell: f32, cap: f32) -> Vec<f32> {
    let big = 1e12f64;
    let mut f: Vec<f64> = open.iter().map(|&o| if o { big } else { 0.0 }).collect();
    let n = w.max(h);
    let (mut col, mut out, mut v, mut zz) = (vec![0.0f64; n], vec![0.0f64; n], vec![0usize; n], vec![0.0f64; n + 1]);
    for x in 0..w {
        for z in 0..h {
            col[z] = f[z * w + x];
        }
        edt_1d(&col[..h], &mut out[..h], &mut v, &mut zz);
        for z in 0..h {
            f[z * w + x] = out[z];
        }
    }
    for z in 0..h {
        col[..w].copy_from_slice(&f[z * w..z * w + w]);
        edt_1d(&col[..w], &mut out[..w], &mut v, &mut zz);
        f[z * w..z * w + w].copy_from_slice(&out[..w]);
    }
    f.iter().map(|&d2| ((d2.sqrt() as f32) * cell).min(cap)).collect()
}

/// One-dimensional squared distance transform (Felzenszwalb and
/// Huttenlocher): `out[q] = min_p (q - p)^2 + f[p]`.
fn edt_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let inf = f64::INFINITY;
    let meet = |q: usize, p: usize| {
        ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64))
    };
    let mut k = 0usize;
    v[0] = 0;
    z[0] = -inf;
    z[1] = inf;
    for q in 1..n {
        // z[0] is minus infinity, so the first parabola is never popped.
        let mut s = meet(q, v[k]);
        while s <= z[k] {
            k -= 1;
            s = meet(q, v[k]);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = inf;
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        let d = q as f64 - p as f64;
        *o = d * d + f[p];
    }
}

/// An open cell of the search, ordered so the heap pops the lowest `f`,
/// ties to the lower index (the same order on every run).
#[derive(Clone, Copy)]
struct Node {
    f: f32,
    i: u32,
}

impl PartialEq for Node {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Node {
    fn cmp(&self, o: &Self) -> Ordering {
        o.f.total_cmp(&self.f).then_with(|| o.i.cmp(&self.i))
    }
}

/// A route search in progress (`NavGrid::begin`, `advance`), carried
/// across ticks by sim/route.rs. The visited cells live in a map, so a
/// search costs memory for the cells it touched, not for the grid.
pub struct Search {
    pub req: PlanRequest,
    need: f32,
    /// The regiment's cost table; None for one man's way.
    costs: Option<std::sync::Arc<Costs>>,
    start: usize,
    target: usize,
    reached: bool,
    heap: BinaryHeap<Node>,
    seen: std::collections::HashMap<u32, Seen>,
    cells: u32,
    /// Cells it may close before it gives up (`MAN_CELLS` for one man).
    limit: u32,
    gave_up: bool,
    ticks: u32,
    ms: f32,
    done: bool,
}

/// What the search knows of a cell it has touched.
struct Seen {
    g: f32,
    parent: u32,
    closed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obstacle_map::CASES;
    use crate::terrain::{build_terrain, MapKind};

    fn grid() -> NavGrid {
        NavGrid::build(&build_terrain(MapKind::Obstacles)).expect("the obstacle map has a grid")
    }

    fn req(start: Vec2, goal: Vec2) -> PlanRequest {
        PlanRequest { g: 0, serial: 0, start, goal, half_w: 14.3, man: false, floor: None }
    }

    /// Every segment of a route is walkable for a man.
    fn assert_walkable(g: &NavGrid, plan: &Plan) {
        for w in plan.points.windows(2) {
            assert!(g.walk_line(w[0], w[1]), "segment {} -> {} crosses blocked ground", w[0], w[1]);
        }
    }

    #[test]
    fn open_maps_build_no_grid() {
        assert!(NavGrid::build(&build_terrain(MapKind::Grassland)).is_none());
        assert!(NavGrid::build(&build_terrain(MapKind::BigGrassland)).is_none());
        assert!(NavGrid::build(&build_terrain(MapKind::River)).is_some());
    }

    #[test]
    fn clearance_matches_a_brute_force_distance() {
        let g = grid();
        let blocked: Vec<Vec2> = (0..g.walk.len()).filter(|&i| !g.walk[i]).map(|i| g.pos(i)).collect();
        for p in [Vec2::new(-341.0, -100.0), Vec2::new(0.0, -10.0), Vec2::new(340.0, -36.0), Vec2::new(10.0, -320.0)] {
            let i = g.cell_at(p).unwrap();
            let q = g.pos(i);
            let brute = blocked.iter().map(|b| b.distance(q)).fold(f32::MAX, f32::min).min(CLEAR_CAP);
            assert!((g.clear[i] - brute).abs() < 1e-3, "at {q}: {} vs {}", g.clear[i], brute);
        }
    }

    #[test]
    fn every_case_plans_a_walkable_route_and_the_box_is_out_of_reach() {
        let g = grid();
        for case in &CASES {
            let plan = g.plan(&req(case.start, case.goal));
            assert!(plan.points.len() >= 2, "{}: no route", case.name);
            assert_walkable(&g, &plan);
            if case.name == "box" {
                assert!(!plan.reached, "the box's goal was reached");
                let end = *plan.points.last().unwrap();
                assert!(end.distance(case.goal) < 70.0, "box: ended at {end}");
                assert!(g.clearance_at(end) >= 14.0);
            } else {
                assert!(plan.reached, "{}: goal not reached", case.name);
                assert!(!g.straight_ok(case.start, case.goal, 14.3), "{}: straight way clear", case.name);
            }
        }
    }

    #[test]
    fn the_narrow_gap_is_taken_and_the_wide_gap_route_keeps_room() {
        let g = grid();
        let narrow = &CASES[2];
        let plan = g.plan(&req(narrow.start, narrow.goal));
        assert!(plan.length() < narrow.start.distance(narrow.goal) * 1.2, "narrow: {}", plan.length());
        let wide = &CASES[1];
        let plan = g.plan(&req(wide.start, wide.goal));
        // It crosses the wall inside the wide gap, with room.
        let cross = plan
            .points
            .windows(2)
            .find_map(|w| {
                let (a, b) = (w[0], w[1]);
                ((a.y - -291.0) * (b.y - -291.0) <= 0.0).then(|| a.lerp(b, (-291.0 - a.y) / (b.y - a.y)))
            })
            .expect("the route crosses the wall");
        assert!(g.clearance_at(cross) >= 12.0, "wide: crossed at {cross}");
    }

    /// A regiment attacking men who stand on the walk on both sides of a
    /// drum, their centroid in the drum: the route from the plain outside
    /// ends on the walk beside the drum, not on the ground at the drum's
    /// outer foot nearer the centroid. With no floor it ends at that foot.
    #[test]
    fn a_goal_on_the_walk_is_reached_on_the_walk() {
        use crate::town_layout::{TOWERS_X, WALK, WALL_Z};
        let terrain = build_terrain(MapKind::WallDebug);
        let g = NavGrid::build(&terrain).expect("Wall Debug has a grid");
        let start = Vec2::new(TOWERS_X[2], 60.0);
        let goal = Vec2::new(TOWERS_X[2], WALL_Z);
        let walk = terrain.ground_at(goal.x + 12.0, WALL_Z) + WALK;
        let on = g.plan(&PlanRequest { floor: Some(walk), ..req(start, goal) });
        let end = *on.points.last().expect("a route");
        assert!(g.on_floor(end, Some(walk)), "the route ends at {end}, off the walk");
        assert!((end.y - WALL_Z).abs() < 4.0, "the route ends at {end}, off the wall");
        let off = g.plan(&req(start, goal));
        let foot = *off.points.last().expect("a route");
        assert!(!g.on_floor(foot, Some(walk)), "with no floor the route ends at {foot}, on the walk");
    }

    /// The maps with the wall: the plain, the plaza, the plateau behind the
    /// wall and the wall walk are one region (the town's streets too, on
    /// the walled town), the walk reached through the stairs, the towers
    /// and the gatehouse's drums crossed by their ways from door to door;
    /// the drum roofs and the house roofs are cut off; the gate is closed,
    /// so the way from the plain to the plaza goes around an open end of
    /// the wall. The lanes are as wide as the module docs of town_layout.rs
    /// work out: 6 m on the walk and over the gatehouse's bridge, 2 m up a
    /// stair. Wall Debug has no houses, so its house roof check has nothing
    /// to check.
    #[test]
    fn the_walled_town_walk_is_reached_by_its_stairs_and_its_gate_is_closed() {
        use crate::town_layout::{pieces, spots, Kind, STAIRS_X, TOWERS_X, WALL_Z};
        for kind in [MapKind::WalledTown, MapKind::WallDebug] {
            let g = NavGrid::build(&build_terrain(kind)).unwrap_or_else(|| panic!("{kind:?} has a grid"));
            let region = |p: Vec2| g.cell_at(p).filter(|&i| g.walk[i]).map(|i| g.region[i]);
            let main = Some(g.main_region);
            for (name, p) in [
                ("plain", spots::PLAIN),
                ("outside the gate", spots::OUTSIDE_GATE),
                ("plaza", spots::PLAZA),
                ("behind the town", spots::BEHIND_TOWN),
                ("west walk", spots::WALK_WEST),
                ("east walk", spots::WALK_EAST),
                ("bridge", spots::BRIDGE),
            ] {
                assert_eq!(region(p), main, "{kind:?}: {name} at {p} is cut off");
            }
            // The bridge is reached through the gate drums by their ways
            // read from the model: a man's way along the walk from west of
            // the gatehouse to east of it crosses it, with points inside
            // both drums.
            let along = PlanRequest { g: 0, serial: 0, start: Vec2::new(-30.0, WALL_Z), goal: Vec2::new(30.0, WALL_Z), half_w: CELL, man: true, floor: None };
            let plan = g.plan(&along);
            assert!(plan.reached, "{kind:?}: the way along the walk over the bridge");
            for cx in [-10.0, 10.0] {
                assert!(plan.points.iter().any(|q| q.distance(Vec2::new(cx, WALL_Z)) < 6.0), "{kind:?}: through the drum at {cx}");
            }
            for i in 0..STAIRS_X.len() {
                assert_eq!(region(spots::stair_mid(i)), main, "{kind:?}: stair {i} is cut off");
            }
            for &x in &TOWERS_X {
                // Inside a tower the grid's own cells are not walked: its
                // way door to door is.
                assert_eq!(region(Vec2::new(x, WALL_Z + 4.0)), None, "{kind:?}: inside the tower at {x}");
                assert_ne!(region(Vec2::new(x, WALL_Z + 6.0)), main, "{kind:?}: the roof of the tower at {x}");
            }
            for p in pieces(kind).iter().filter(|p| matches!(p.kind, Kind::House(_))) {
                assert_ne!(region(p.pos), main, "{kind:?}: the roof of the house at {}", p.pos);
            }
            // Open vertices across a lane, along z, over the piece's own rows
            // (the ground at its faces is open too).
            let lane = |x: f32, z0: f32, z1: f32| {
                let mut z = z0;
                let mut n = 0;
                while z <= z1 {
                    n += usize::from(region(Vec2::new(x, z)) == main);
                    z += CELL;
                }
                n
            };
            let w = WALL_Z;
            assert_eq!(lane(130.0, w - 4.0, w + 4.0), 3, "{kind:?}: the walk");
            assert_eq!(lane(0.0, w - 4.0, w + 4.0), 3, "{kind:?}: the bridge");
            // The stair's treads: its width less a cell for the rail and a
            // cell for the wall's face, over the cell pitch.
            let stair_w = crate::town_layout::STAIR_W;
            let treads = (stair_w / CELL) as usize - 1;
            assert_eq!(lane(STAIRS_X[2] + 6.0, w - 4.0 - stair_w, w - 4.0), treads, "{kind:?}: the stair");
            // The end towers' doors open onto air: closed.
            for (x, side) in [(TOWERS_X[0], -1.0), (TOWERS_X[3], 1.0)] {
                assert_ne!(region(Vec2::new(x + side * 8.0, w)), main, "{kind:?}: the mouth of the tower at {x}");
                assert_eq!(region(Vec2::new(x - side * 10.0, w)), main, "{kind:?}: the walk at the inner door of the tower at {x}");
            }
            // The ground at the wall's inner and outer faces is open, and the
            // way from a stair's platform onto the walk is two columns wide.
            assert_eq!(region(Vec2::new(130.0, w - 6.0)), main, "{kind:?}: the ground at the inner face");
            assert_eq!(region(Vec2::new(130.0, w + 6.0)), main, "{kind:?}: the ground at the outer face");
            for &s in &STAIRS_X {
                for x in [12.0, 14.0] {
                    assert_eq!(region(Vec2::new(s + x, w - 4.0)), main, "{kind:?}: the landing at {}", s + x);
                }
                let kerb = region(Vec2::new(s + 10.0, w - 4.0));
                assert_ne!(kerb, main, "{kind:?}: the kerb before the landing at {s}");
                assert_ne!(region(Vec2::new(s + 16.0, w - 4.0)), main, "{kind:?}: the return rail at {s}");
            }
            // From the plain to the plaza: around an end, never through the gate.
            let plan = g.plan(&req(spots::OUTSIDE_GATE, spots::PLAZA));
            assert!(plan.reached, "{kind:?}: the plaza is out of reach");
            assert_walkable(&g, &plan);
            for s in plan.points.windows(2) {
                let (a, b) = (s[0], s[1]);
                if (a.y - w) * (b.y - w) <= 0.0 && a.y != b.y {
                    let x = a.x + (b.x - a.x) * (w - a.y) / (b.y - a.y);
                    assert!(x.abs() > TOWERS_X[3], "{kind:?}: the route crosses the wall line at x {x}");
                }
            }
        }
    }

    /// A man fleeing from the wall's walk, of either army, reaches his
    /// own map edge on foot, every step on walkable ground: along the
    /// walk, down a stair, round the wall.
    #[test]
    fn a_man_fleeing_from_the_walk_reaches_his_edge_on_foot() {
        let terrain = crate::terrain::build_terrain(MapKind::WallDebug);
        let g = NavGrid::build(&terrain).expect("a wall map has a grid");
        let (lo, hi) = (terrain.min(), terrain.max());
        for (team, edge) in [(0u8, lo.y), (1u8, hi.y)] {
            let mut p = Vec2::new(-20.0, crate::town_layout::WALL_Z);
            let mut reached = false;
            for _ in 0..4000 {
                let Some(way) = g.flee_dir(team, p) else { panic!("team {team}: no way at {p}") };
                p += way * 0.5;
                let i = g.cell_at(p).expect("on the field");
                assert!(g.walk[i] || g.nearest_walkable(p, 3.0).is_some(), "team {team}: off the ground at {p}");
                if (p.y - edge).abs() < 6.0 {
                    reached = true;
                    break;
                }
            }
            assert!(reached, "team {team} reached {p}, not its edge at z {edge}");
        }
    }

    /// On open ground with nothing between a man and his edge, he flees
    /// straight at it, wherever he stands between the cell centres.
    #[test]
    fn a_man_fleeing_over_open_ground_runs_straight_at_his_edge() {
        let terrain = crate::terrain::build_terrain(MapKind::WallDebug);
        let g = NavGrid::build(&terrain).expect("a wall map has a grid");
        for (team, p, want) in [
            (0u8, crate::town_layout::spots::BEHIND_TOWN + Vec2::new(0.7, -0.3), Vec2::new(0.0, -1.0)),
            (1u8, Vec2::new(0.7, 0.3), Vec2::new(0.0, 1.0)),
        ] {
            let way = g.flee_dir(team, p).expect("open ground has a way");
            assert!((way - want).length() < 1e-3, "team {team} at {p}: {way}, not {want}");
        }
    }

    #[test]
    fn the_same_request_plans_the_same_route() {
        let g = grid();
        let a = g.plan(&req(CASES[4].start, CASES[4].goal));
        let b = g.plan(&req(CASES[4].start, CASES[4].goal));
        assert_eq!(a.points, b.points);
        assert_eq!(a.cells, b.cells);
        // The same search a budget at a time gives the same route.
        let mut search = g.begin(&req(CASES[4].start, CASES[4].goal));
        let mut ticks = 0;
        let c = loop {
            ticks += 1;
            if let Some(plan) = g.advance(&mut search, 4000) {
                break plan;
            }
        };
        assert_eq!(a.points, c.points);
        assert!(ticks > 5, "{ticks} ticks");
    }

    /// On every drum of both wall maps, a lone man of the garrison walked
    /// from every reserve place to every post on the roof (garrison.rs
    /// `places`) by `tower_target`, a quarter metre a step toward the point
    /// it gives him and his feet carried by `Terrain::floor_at`, reaches the
    /// post and keeps his feet on the roof all the way: he never steps
    /// over the stair's opening.
    #[test]
    fn a_reserve_man_walks_the_roof_to_every_post() {
        const STEP: f32 = 0.25;
        const STEPS: usize = 400;
        let mut failed: Vec<String> = Vec::new();
        let mut runs = 0;
        for map in [MapKind::WallDebug, MapKind::WalledTown] {
            let terrain = build_terrain(map);
            let nav = NavGrid::build(&terrain).expect("a wall map has a grid");
            for (d, t) in nav.towers().iter().enumerate() {
                let (posts, reserve) = crate::garrison::places(t);
                for &from in &reserve {
                    for &post in posts.iter().filter(|q| crate::town_fill::steps(q.y, t.roof)) {
                        runs += 1;
                        let (mut q, mut feet) = (from.xz(), from.y);
                        let mut end = Err(format!("still walking at {q}"));
                        for _ in 0..STEPS {
                            if q.distance(post.xz()) < 0.3 {
                                end = Ok(());
                                break;
                            }
                            let Some((at, _)) = nav.tower_target(q, feet, post, post.xz()) else {
                                end = Err(format!("no target at {q}"));
                                break;
                            };
                            let next = q + (at - q).clamp_length_max(STEP);
                            if next == q {
                                end = Err(format!("held at {q}, aiming at {at}"));
                                break;
                            }
                            q = next;
                            feet = terrain.floor_at(q.x, q.y, feet);
                            if !crate::town_fill::steps(feet, t.roof) {
                                end = Err(format!("off the roof at {q}, feet {feet}"));
                                break;
                            }
                        }
                        if let Err(e) = end {
                            failed.push(format!("{map:?} drum {d} at {}: from {from} to {post}: {e}", t.centre));
                        }
                    }
                }
            }
        }
        assert!(runs > 500, "only {runs} runs");
        assert!(failed.is_empty(), "{} of {runs} runs fail:\n{}", failed.len(), failed.join("\n"));
    }
}
