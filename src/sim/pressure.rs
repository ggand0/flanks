//! The crowd's pressure: a mass of soldiers pressed into each other
//! pushes itself apart, and a soldier's own step into it is held.
//!
//! The setting apart of two overlapping bodies (soldier/contact.rs
//! `CORR_GAIN`) moves each of them a share of their overlap a tick. Inside
//! a pressed mass that share comes from both sides alike and cancels, so a
//! mass loosens only from its free edge inward, and the time that takes
//! grows with the square of its depth: minutes for a mass of fifty ranks,
//! while the soldiers walking into its back press it again in seconds.
//!
//! The pressure carries that push over the whole mass at once. The
//! soldiers pressed into a body deeper than a lean (`DEPTH`) are summed on
//! a coarse grid; the cells that hold any are the mass; and a potential
//! over those cells, zero at the mass's edge, is solved a few passes a
//! tick. It is high in the middle of a deep, hard pressed mass and falls
//! to its edge, so its slope at a soldier's place points the shortest way
//! out of the mass, and is the steeper the more soldiers are pressed
//! behind that place: the pressure of every rank adds up.
//!
//! A soldier feels it in two ways, both through what he already does:
//! - in the setting apart he takes more ground from a body up the slope
//!   from him, as far as he has room down the slope
//!   (soldier/contact.rs `Contact::touch`, `lean`), so each soldier is
//!   moved by his own contacts and only as far as bodies are in his own,
//!   and he gives that ground in short steps at his own times
//!   (`step_share`), so a mass that eases is soldiers stepping one by
//!   one and not one sheet sliding;
//! - the part of his own step that leads up the slope, deeper into the
//!   mass, is held, as far as it is faster than the soldiers ahead of him
//!   move that way (soldier/motion.rs `yield_to_pressure`, `flow`), so a
//!   column that moves on together is not held and a soldier does not
//!   walk a standing mass tighter.
//!
//! Nothing is moved by the grid itself. It reads only where bodies are
//! pressed and how they move: no order, no stance, no side.

use bevy::prelude::*;

use crate::terrain::Terrain;

/// The crowd's pressure, with the friction contact. FL_PRESS=0 turns it
/// off.
pub(crate) fn on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::sim::soldier::friction_contact() && crate::util::env_or("FL_PRESS", 1u32) != 0)
}
/// The grid's cell (m): a few soldiers wide, so a cell's sum does not
/// jump as one soldier steps over its edge, and narrow enough for a
/// stair's foot.
const CELL: f32 = 2.5;
/// How deep a body is in a soldier's own before he counts as pressed (m):
/// a lean, the depth a brace holds (soldier/steer.rs `STANCE`).
/// FL_PRESS_DEPTH sets it; deeper, a mass rests tighter and a queue up a
/// stair is faster.
const DEPTH: f32 = 0.10;
/// The potential a cell gains for one metre of pressed depth to the square
/// metre, per square metre of cell (m a tick).
const GAIN: f32 = 0.15;
/// Passes of the solve a tick; the potential is kept from tick to tick.
const PASSES: u32 = 6;
/// Two neighbouring cells whose ground differs by more than this share of
/// the cell's width are a cliff: no pressure passes between them.
const CLIFF: f32 = 0.7;
/// The largest share of a pair's setting apart a soldier takes on top of
/// his own from a body up the slope. FL_PRESS_LEAN sets it, 0 to 1.
const LEAN: f32 = 0.75;
/// The slope (m a tick) at which the pressure acts in full, the lean and
/// the hold alike; under it they act by the share of it.
const FULL_SLOPE: f32 = 0.05;
/// The share of a soldier's own step up the slope that the mass holds
/// where the pressure acts in full. FL_PRESS_HOLD sets it, 0 to 1.
const HOLD: f32 = 1.0;

/// A soldier gives ground to the pressure in steps: `STEP_TICKS` ticks out
/// of every `STEP_EVERY`, each soldier at his own time, and in those ticks
/// by as much more, so over a step's cycle he gives what a steady lean
/// would. A mass that eases then moves as soldiers stepping one by one,
/// not as one sheet sliding. FL_PRESS_STEP=0 gives it steadily.
const STEP_EVERY: u32 = 45;
const STEP_TICKS: u32 = 12;
/// How much of his lean soldier `i` gives on this tick (`STEP_EVERY`): the
/// whole cycle's in his own `STEP_TICKS` of it, nothing in the rest.
#[inline]
pub(crate) fn step_share(i: usize, tick: u32) -> f32 {
    static STEADY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *STEADY.get_or_init(|| crate::util::env_or("FL_PRESS_STEP", 1u32) == 0) {
        return 1.0;
    }
    let own = (crate::units::hash01((i as u32).wrapping_mul(0x2545_F491).wrapping_add(0x9E37)) * STEP_EVERY as f32) as u32;
    if (tick.wrapping_add(own)) % STEP_EVERY < STEP_TICKS { STEP_EVERY as f32 / STEP_TICKS as f32 } else { 0.0 }
}

struct Tune {
    depth: f32,
    lean: f32,
    hold: f32,
}
fn tune() -> &'static Tune {
    static T: std::sync::OnceLock<Tune> = std::sync::OnceLock::new();
    T.get_or_init(|| Tune {
        depth: crate::util::env_or("FL_PRESS_DEPTH", DEPTH).max(0.0),
        lean: crate::util::env_or("FL_PRESS_LEAN", LEAN).clamp(0.0, 1.0),
        hold: crate::util::env_or("FL_PRESS_HOLD", HOLD).clamp(0.0, 1.0),
    })
}
/// `DEPTH`, or what FL_PRESS_DEPTH sets.
#[inline]
pub(crate) fn depth() -> f32 {
    tune().depth
}
/// `LEAN`, or what FL_PRESS_LEAN sets.
#[inline]
pub(crate) fn lean() -> f32 {
    tune().lean
}
/// `HOLD`, or what FL_PRESS_HOLD sets.
#[inline]
pub(crate) fn hold() -> f32 {
    tune().hold
}

/// The part of a soldier's wish `desired` that the mass holds: the part
/// up the slope (`out` points down it, as long as the share of the
/// pressure that acts, `CrowdPressure::out`), less what the soldiers ahead
/// of him move that way (`flow`, m/s), by the share `hold`.
#[inline]
pub(crate) fn held_step(desired: Vec2, out: Vec2, flow: f32, hold: f32) -> Vec2 {
    let share = out.length();
    if share <= 0.0 {
        return Vec2::ZERO;
    }
    let up = -out / share;
    up * ((desired.dot(up) - flow).max(0.0) * share * hold)
}

/// A place on the ground as the grid stores it, and back: x and z
/// swapped. The grid's cells are stored row by row with the rows side by
/// side along the world's x, so the bands of rows the soldiers are summed
/// in (`bands_of`) lie across a battle line that runs along x, and each
/// band holds its share of the line.
#[inline]
fn turn(v: Vec2) -> Vec2 {
    Vec2::new(v.y, v.x)
}

/// The four cell middles round a place: the index of the one at the
/// lower x and z, and how far the place lies toward the next along each.
struct Corner {
    i: usize,
    fx: f32,
    fz: f32,
}

/// The four cell middles round `p` on a grid of `nx` by `nz` cells of
/// `cell` metres from `origin`, both as the grid stores them (`turn`).
#[inline]
fn corner_of(p: Vec2, origin: Vec2, cell: f32, nx: usize, nz: usize) -> Corner {
    let inv = 1.0 / cell;
    let gx = ((p.x - origin.x) * inv - 0.5).clamp(0.0, (nx - 1) as f32);
    let gz = ((p.y - origin.y) * inv - 0.5).clamp(0.0, (nz - 1) as f32);
    let (x0, z0) = ((gx as usize).min(nx - 2), (gz as usize).min(nz - 2));
    Corner { i: z0 * nx + x0, fx: gx - x0 as f32, fz: gz - z0 as f32 }
}

/// A soldier of a mass as his tick read him (soldier/contact.rs `scan`):
/// his place, how much deeper than a lean the deepest body is in his own
/// (0 for a soldier in the mass who is not pressed), and his speed.
#[derive(Clone, Copy)]
pub(crate) struct Pressed {
    pub p: Vec2,
    pub deep: f32,
    pub vel: Vec2,
}
/// The grid's rows are summed in this many bands (`bands_of`), side by
/// side from `BANDS_FROM` soldiers on and one after the other under it.
pub(crate) const BANDS: usize = 8;
const BANDS_FROM: usize = 4096;

/// The pressure's grid: cell-centred, over the field's bounds, stored
/// turned (`turn`): `nx` cells along the world's z in a row, `nz` rows
/// along the world's x.
#[derive(Default)]
pub(crate) struct CrowdPressure {
    live: bool,
    origin: Vec2,
    cell: f32,
    nx: usize,
    nz: usize,
    /// The potential (m^2 a tick): the pressure acts down its slope.
    phi: Vec<f32>,
    /// How far the soldiers of a cell were pressed into each other deeper
    /// than a lean last tick, summed, to the square metre (1/m).
    pressed: Vec<f32>,
    /// The speeds of a mass's soldiers summed over a cell (x, z) and
    /// their count, last tick's.
    moving: Vec<Vec3>,
    /// Bit 0: no pressure passes to the next cell of the row; bit 1: to
    /// the cell of the next row.
    cut: Vec<u8>,
    /// The neighbours pressure passes to: bit 0 the next cell of the row,
    /// bit 1 the cell of the next row, bit 2 and bit 3 the ones before.
    /// Not across a cliff or the field's edge.
    open: Vec<u8>,
    /// The cells of the mass.
    mass: Vec<u32>,
    /// Rows to a band (`bands_of`).
    band_rows: usize,
    /// Per band: whether any soldier was summed in it last tick.
    filled: [bool; BANDS],
    /// Per band: whether it held cells of the mass last tick.
    massed: [bool; BANDS],
    ground_tick: u32,
}

impl CrowdPressure {
    /// The grid for this tick, from the soldiers of a mass as they stood
    /// and moved last tick (`take_pressed`).
    pub(crate) fn rebuild(&mut self, soldiers: usize, terrain: &Terrain, bounds: (Vec2, Vec2), tick: u32) {
        self.live = on() && soldiers > 0;
        if !self.live {
            return;
        }
        let resized = self.fit(bounds.0, bounds.1);
        // The ground under the cells: read again every ten seconds.
        if resized || tick.wrapping_sub(self.ground_tick) >= 300 {
            self.ground_tick = tick;
            self.read_cliffs(terrain);
        }
        self.mark_mass();
        self.solve(PASSES);
        self.dump(tick);
    }

    /// FL_PRESS_DUMP=<folder>: every FL_PRESS_DUMP_EVERY ticks (150) the
    /// grid as it is stored, into `phi-<tick>.bin`: nx, nz (u32), the
    /// origin and the cell (f32), then the potential and the pressed sum
    /// per cell (f32).
    fn dump(&self, tick: u32) {
        static TO: std::sync::OnceLock<Option<(String, u32)>> = std::sync::OnceLock::new();
        let Some((dir, every)) = TO.get_or_init(|| {
            Some((std::env::var("FL_PRESS_DUMP").ok()?, crate::util::env_or("FL_PRESS_DUMP_EVERY", 150u32).max(1)))
        }) else {
            return;
        };
        if !tick.is_multiple_of(*every) {
            return;
        }
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&(self.nx as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.nz as u32).to_le_bytes());
        for v in [self.origin.x, self.origin.y, self.cell] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.phi.iter().chain(self.pressed.iter()) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write(format!("{dir}/phi-{tick:06}.bin"), bytes);
    }

    /// The grid sized to the field; whether it changed.
    fn fit(&mut self, lo: Vec2, hi: Vec2) -> bool {
        let (lo, hi) = (turn(lo), turn(hi));
        let nx = (((hi.x - lo.x) / CELL).ceil() as usize).max(1) + 1;
        let nz = (((hi.y - lo.y) / CELL).ceil() as usize).max(1) + 1;
        if nx == self.nx && nz == self.nz && self.origin == lo {
            return false;
        }
        (self.nx, self.nz, self.origin, self.cell) = (nx, nz, lo, CELL);
        self.band_rows = nz.div_ceil(BANDS);
        (self.filled, self.massed) = ([false; BANDS], [false; BANDS]);
        let n = nx * nz;
        self.phi = vec![0.0; n];
        self.pressed = vec![0.0; n];
        self.moving = vec![Vec3::ZERO; n];
        self.cut = vec![0; n];
        self.open = vec![0; n];
        self.mass.clear();
        true
    }

    /// Where the ground of two neighbouring cells differs by a cliff.
    fn read_cliffs(&mut self, terrain: &Terrain) {
        self.cut.fill(0);
        if terrain.kind.has_blocked_ground() {
            self.cut_at_cliffs(terrain);
        }
        self.open_neighbours();
    }

    /// `open` from `cut` and the grid's edge.
    fn open_neighbours(&mut self) {
        let (nx, nz) = (self.nx, self.nz);
        for i in 0..nx * nz {
            let (cx, cz) = (i % nx, i / nx);
            let mut open = 0u8;
            if cx + 1 < nx && self.cut[i] & 1 == 0 {
                open |= 1;
            }
            if cz + 1 < nz && self.cut[i] & 2 == 0 {
                open |= 2;
            }
            if cx > 0 && self.cut[i - 1] & 1 == 0 {
                open |= 4;
            }
            if cz > 0 && self.cut[i - nx] & 2 == 0 {
                open |= 8;
            }
            self.open[i] = open;
        }
    }

    /// The cliffs between neighbouring cells, into `cut`.
    fn cut_at_cliffs(&mut self, terrain: &Terrain) {
        let (nx, nz, cell) = (self.nx, self.nz, self.cell);
        let ground: Vec<f32> = (0..nx * nz)
            .map(|i| {
                let c = turn(self.origin + Vec2::new((i % nx) as f32 + 0.5, (i / nx) as f32 + 0.5) * cell);
                terrain.height_at(c.x, c.y)
            })
            .collect();
        for i in 0..nx * nz {
            let (cx, cz) = (i % nx, i / nx);
            if cx + 1 < nx && (ground[i + 1] - ground[i]).abs() > CLIFF * cell {
                self.cut[i] |= 1;
            }
            if cz + 1 < nz && (ground[i + nx] - ground[i]).abs() > CLIFF * cell {
                self.cut[i] |= 2;
            }
        }
    }

    /// The four cell middles round the world's `p`.
    #[inline]
    fn corner(&self, p: Vec2) -> Corner {
        corner_of(turn(p), self.origin, self.cell, self.nx, self.nz)
    }

    /// Which band of the grid's rows a soldier at `p` is summed in, and
    /// the next one too when the four cells round him lie across two.
    #[inline]
    pub(crate) fn bands_of(&self, p: Vec2) -> (usize, Option<usize>) {
        let row = self.corner(p).i / self.nx;
        let (first, last) = (row / self.band_rows, (row + 1) / self.band_rows);
        (first, (last != first).then_some(last))
    }

    /// The soldiers of a mass this tick (soldier/contact.rs `scan`), by
    /// chunk and by the band of rows each is summed in (`bands_of`): summed
    /// over the cells for the next tick's mass, each soldier over the four
    /// cells round him by how near their middles are. The bands are summed
    /// side by side, each reading its own soldiers chunk by chunk, so a
    /// cell's sum is added in the same order whatever the threads do.
    pub(crate) fn take_pressed(&mut self, chunks: &[[Vec<Pressed>; BANDS]]) {
        if !self.live {
            return;
        }
        let (nx, nz) = (self.nx, self.nz);
        let (origin, cell) = (self.origin, self.cell);
        let band_rows = self.band_rows;
        let sum_band = move |band: usize, pressed: &mut [f32], moving: &mut [Vec3]| {
            pressed.fill(0.0);
            moving.fill(Vec3::ZERO);
            let first_row = band * band_rows;
            let rows = pressed.len() / nx;
            let per = 1.0 / (cell * cell);
            let mut any = false;
            for e in chunks.iter().flat_map(|c| &c[band]) {
                any = true;
                let Corner { i, fx, fz } = corner_of(turn(e.p), origin, cell, nx, nz);
                let (x0, z0) = (i % nx, i / nx);
                let v = Vec3::new(e.vel.x, e.vel.y, 1.0);
                for (row, wz) in [(z0, 1.0 - fz), (z0 + 1, fz)] {
                    if row < first_row || row >= first_row + rows {
                        continue;
                    }
                    let j = (row - first_row) * nx + x0;
                    pressed[j] += e.deep * per * (1.0 - fx) * wz;
                    pressed[j + 1] += e.deep * per * fx * wz;
                    moving[j] += v * ((1.0 - fx) * wz);
                    moving[j + 1] += v * (fx * wz);
                }
            }
            any
        };
        let count: usize = chunks.iter().flatten().map(Vec::len).sum();
        let bands = self.pressed.chunks_mut(band_rows * nx).zip(self.moving.chunks_mut(band_rows * nx));
        let filled: Vec<bool> = if count < BANDS_FROM {
            bands.enumerate().map(|(k, (pressed, moving))| sum_band(k, pressed, moving)).collect()
        } else {
            let sum_band = &sum_band;
            let mut done = crate::util::sim_scope(|scope| {
                for (k, (pressed, moving)) in bands.enumerate() {
                    scope.spawn(async move { (k, sum_band(k, pressed, moving)) });
                }
            });
            done.sort_unstable_by_key(|d| d.0);
            done.into_iter().map(|d| d.1).collect()
        };
        for (k, any) in filled.into_iter().enumerate() {
            self.filled[k] = any;
        }
    }

    /// The mass: the cells that hold pressed soldiers. Everywhere else
    /// the potential is zero. Only the bands that hold soldiers of a mass,
    /// or held cells of one last tick, are read.
    fn mark_mass(&mut self) {
        for &i in &self.mass {
            if self.pressed[i as usize] <= 0.0 {
                self.phi[i as usize] = 0.0;
            }
        }
        self.mass.clear();
        let band = self.band_rows * self.nx;
        for k in 0..BANDS {
            if !(self.filled[k] || self.massed[k]) {
                continue;
            }
            let from = (k * band).min(self.pressed.len());
            let to = ((k + 1) * band).min(self.pressed.len());
            let before = self.mass.len();
            for i in from..to {
                if self.pressed[i] > 0.0 {
                    self.mass.push(i as u32);
                }
            }
            self.massed[k] = self.mass.len() > before;
        }
    }

    /// The solve, in place, from the last tick's potential: in each cell of
    /// the mass the potential's curve is what the cell's pressed soldiers
    /// put in. Across a cliff or the field's edge the neighbour counts as
    /// the cell itself (`open`).
    fn solve(&mut self, passes: u32) {
        let nx = self.nx;
        let k = self.cell * self.cell * GAIN;
        for _ in 0..passes {
            for &i in &self.mass {
                let i = i as usize;
                let own = self.phi[i];
                let open = self.open[i];
                let xp = if open & 1 != 0 { self.phi[i + 1] } else { own };
                let zp = if open & 2 != 0 { self.phi[i + nx] } else { own };
                let xm = if open & 4 != 0 { self.phi[i - 1] } else { own };
                let zm = if open & 8 != 0 { self.phi[i - nx] } else { own };
                self.phi[i] = 0.25 * (xp + xm + zp + zm + k * self.pressed[i]);
            }
        }
    }

    /// How fast the soldiers one cell from `p` along `way` move along it
    /// (m/s, their mean, never under 0).
    #[inline]
    pub(crate) fn flow(&self, p: Vec2, way: Vec2) -> f32 {
        let nx = self.nx;
        let Corner { i, fx, fz } = self.corner(p + way * self.cell);
        let sum = self.moving[i] * ((1.0 - fx) * (1.0 - fz))
            + self.moving[i + 1] * (fx * (1.0 - fz))
            + self.moving[i + nx] * ((1.0 - fx) * fz)
            + self.moving[i + nx + 1] * (fx * fz);
        if sum.z < 1e-3 {
            return 0.0;
        }
        (Vec2::new(sum.x, sum.y).dot(way) / sum.z).max(0.0)
    }

    /// The pressure on a soldier at `p`: a vector down the potential's
    /// slope, of length 1 where the slope is `FULL_SLOPE` or more and
    /// shorter under it. Zero outside a mass.
    #[inline]
    pub(crate) fn out(&self, p: Vec2) -> Vec2 {
        if !self.live || self.mass.is_empty() {
            return Vec2::ZERO;
        }
        (self.slope(p) * (1.0 / FULL_SLOPE)).clamp_length_max(1.0)
    }

    /// Down the potential's slope at `p` (m a tick), between the four cell
    /// middles round it. A middle across a cliff from the cell `p` is in
    /// counts as that cell.
    #[inline]
    fn slope(&self, p: Vec2) -> Vec2 {
        let nx = self.nx;
        let Corner { i, fx, fz } = self.corner(p);
        let (mut a, mut b, mut c, mut d) = (self.phi[i], self.phi[i + 1], self.phi[i + nx], self.phi[i + nx + 1]);
        if a == 0.0 && b == 0.0 && c == 0.0 && d == 0.0 {
            return Vec2::ZERO;
        }
        // a-b across +x of a, a-c across +z of a, b-d across +z of b, c-d
        // across +x of c.
        let (ab, ac) = (self.cut[i] & 1 != 0, self.cut[i] & 2 != 0);
        let (bd, cd) = (self.cut[i + 1] & 2 != 0, self.cut[i + nx] & 1 != 0);
        if ab || ac || bd || cd {
            let via = |first: bool, second: bool, other_first: bool, other_second: bool| {
                (!first && !second) || (!other_first && !other_second)
            };
            // Which middles he reaches from his own cell's by steps along
            // x and z that cross no cliff.
            let (own, reach) = match (fx >= 0.5, fz >= 0.5) {
                (false, false) => (a, [true, !ab, !ac, via(ab, bd, ac, cd)]),
                (true, false) => (b, [!ab, true, via(ab, ac, bd, cd), !bd]),
                (false, true) => (c, [!ac, via(ac, ab, cd, bd), true, !cd]),
                (true, true) => (d, [via(bd, ab, cd, ac), !bd, !cd, true]),
            };
            for (v, ok) in [&mut a, &mut b, &mut c, &mut d].into_iter().zip(reach) {
                if !ok {
                    *v = own;
                }
            }
        }
        let inv = 1.0 / self.cell;
        let dx = ((b - a) * (1.0 - fz) + (d - c) * fz) * inv;
        let dz = ((c - a) * (1.0 - fx) + (d - b) * fx) * inv;
        turn(-Vec2::new(dx, dz))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of 20 by 4 cells of 2 m as it is stored, with a slab of pressed
    /// soldiers over columns 6 to 13, solved to rest. The tests give places
    /// as the grid stores them and `turn` them to the world's.
    fn slab() -> CrowdPressure {
        let mut f = CrowdPressure { live: true, cell: 2.0, nx: 20, nz: 4, ..Default::default() };
        let n = f.nx * f.nz;
        f.phi = vec![0.0; n];
        f.cut = vec![0; n];
        f.open = vec![0; n];
        f.open_neighbours();
        f.pressed = vec![0.0; n];
        f.moving = vec![Vec3::ZERO; n];
        f.band_rows = f.nz.div_ceil(BANDS);
        f.filled = [true; BANDS];
        for cz in 0..f.nz {
            for cx in 6..14 {
                f.pressed[cz * f.nx + cx] = 0.5;
            }
        }
        f.mark_mass();
        f.solve(400);
        f
    }

    /// Soldiers into the lists of the bands each is summed in, as the scan
    /// files them.
    fn by_band(f: &CrowdPressure, soldiers: &[Pressed]) -> [Vec<Pressed>; BANDS] {
        let mut lists: [Vec<Pressed>; BANDS] = Default::default();
        for &e in soldiers {
            let (first, second) = f.bands_of(e.p);
            lists[first].push(e);
            if let Some(second) = second {
                lists[second].push(e);
            }
        }
        lists
    }

    /// The potential of a slab of pressed soldiers is zero outside it and
    /// highest in its middle, and its slope points out of the slab on both
    /// sides, steeper at the edge than near the middle.
    #[test]
    fn a_slab_is_pushed_apart_from_its_middle() {
        let f = slab();
        let nx = f.nx;
        assert!(f.phi[nx + 9] > f.phi[nx + 6] && f.phi[nx + 6] > 0.0 && f.phi[nx + 3] == 0.0);
        let left = turn(f.slope(turn(Vec2::new(13.0, 4.0))));
        let right = turn(f.slope(turn(Vec2::new(27.0, 4.0))));
        assert!(left.x < 0.0 && right.x > 0.0, "{left} {right}");
        assert!(left.x.abs() > turn(f.slope(turn(Vec2::new(19.0, 4.0)))).x.abs());
        assert_eq!(turn(f.slope(turn(Vec2::new(2.0, 4.0)))), Vec2::ZERO);
        assert_eq!(f.out(turn(Vec2::new(2.0, 4.0))), Vec2::ZERO);
        assert!(f.out(turn(Vec2::new(13.0, 4.0))).length() <= 1.0);
    }

    /// A deeper slab pushes its edge harder: the pressure of every rank
    /// adds up.
    #[test]
    fn a_deeper_mass_pushes_its_edge_harder() {
        let shallow = slab();
        let mut deep = slab();
        for cz in 0..deep.nz {
            for cx in 2..18 {
                deep.pressed[cz * deep.nx + cx] = 0.5;
            }
        }
        deep.filled = [true; BANDS];
        deep.mark_mass();
        deep.solve(1000);
        // Each slab's own edge cell: column 6 of the shallow, 2 of the deep.
        let s = turn(shallow.slope(turn(Vec2::new(13.0, 4.0)))).x.abs();
        let d = turn(deep.slope(turn(Vec2::new(5.0, 4.0)))).x.abs();
        assert!(d > 1.5 * s, "{d} {s}");
    }

    /// No pressure passes a cliff: with a cliff along the slab's middle
    /// the slope at a place beside it does not read the cells across it.
    #[test]
    fn no_pressure_passes_a_cliff() {
        let mut f = slab();
        // Empty the far side of a cliff between columns 9 and 10.
        for cz in 0..f.nz {
            f.cut[cz * f.nx + 9] |= 1;
            for cx in 10..14 {
                f.pressed[cz * f.nx + cx] = 0.0;
            }
        }
        f.open_neighbours();
        f.filled = [true; BANDS];
        f.mark_mass();
        f.solve(1000);
        // Just short of the cliff the potential is at its highest, as at a
        // wall: nothing is drawn across to the empty side.
        let at_cliff = turn(f.slope(turn(Vec2::new(19.5, 4.0))));
        assert!(at_cliff.x <= 1e-6, "{at_cliff}");
        let nx = f.nx;
        assert!(f.phi[nx + 9] > f.phi[nx + 8] && f.phi[nx + 10] == 0.0);
    }

    /// The mass holds the part of a step that leads into it, by the share
    /// of the pressure that acts, and none of a step along it or out of it;
    /// what the soldiers ahead move that way is free.
    #[test]
    fn the_mass_holds_a_step_into_it() {
        let out = Vec2::new(0.0, -1.0);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), out, 0.0, 1.0), Vec2::new(0.0, 3.0));
        assert_eq!(held_step(Vec2::new(2.0, 3.0), out, 0.0, 1.0), Vec2::new(0.0, 3.0));
        assert_eq!(held_step(Vec2::new(2.0, -3.0), out, 0.0, 1.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), out * 0.5, 0.0, 1.0), Vec2::new(0.0, 1.5));
        assert_eq!(held_step(Vec2::new(0.0, 3.0), out, 2.0, 1.0), Vec2::new(0.0, 1.0));
        assert_eq!(held_step(Vec2::new(0.0, 3.0), out, 4.0, 1.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), Vec2::ZERO, 0.0, 1.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), out, 0.0, 0.0), Vec2::ZERO);
    }

    /// The soldiers ahead: their mean speed along the way, one cell on,
    /// and nothing where nobody stands or they come the other way.
    #[test]
    fn the_flow_is_the_mean_speed_one_cell_ahead() {
        let mut f = slab();
        let at = turn(Vec2::new(13.0, 3.0));
        let two = [Pressed { p: at, deep: 0.0, vel: turn(Vec2::new(2.0, 0.0)) }, Pressed { p: at, deep: 0.2, vel: turn(Vec2::new(4.0, 0.0)) }];
        f.take_pressed(&[by_band(&f, &two)]);
        let ahead = f.flow(turn(Vec2::new(11.0, 3.0)), turn(Vec2::X));
        assert!((ahead - 3.0).abs() < 1e-4, "{ahead}");
        assert_eq!(f.flow(turn(Vec2::new(15.0, 3.0)), turn(Vec2::NEG_X)), 0.0);
        assert_eq!(f.flow(turn(Vec2::new(30.0, 3.0)), turn(Vec2::X)), 0.0);
    }

    /// The soldiers of a mass are summed over the four cells round each,
    /// a pressed depth to the square metre in all, and the sums are the
    /// same whether the rows are summed in one band or in several.
    #[test]
    fn the_pressed_sum_is_a_depth_to_the_square_metre() {
        let mut f = slab();
        let e = Pressed { p: turn(Vec2::new(12.5, 3.5)), deep: 0.2, vel: Vec2::ZERO };
        f.take_pressed(&[by_band(&f, &[e])]);
        let sum: f32 = f.pressed.iter().sum();
        assert!((sum * f.cell * f.cell - 0.2).abs() < 1e-6, "{sum}");
        assert_eq!(f.pressed.iter().filter(|&&s| s > 0.0).count(), 4);
    }

    /// Over a cycle of his steps a soldier gives what a steady lean gives,
    /// in one run of `STEP_TICKS` ticks, and the soldiers do not all step
    /// on the same ticks.
    #[test]
    fn a_soldier_gives_ground_in_steps_of_his_own() {
        let mut starts = std::collections::BTreeSet::new();
        for i in 0..200usize {
            let shares: Vec<f32> = (0..STEP_EVERY).map(|t| step_share(i, t)).collect();
            let sum: f32 = shares.iter().sum();
            assert!((sum - STEP_EVERY as f32).abs() < 1e-3, "{i}: {sum}");
            assert_eq!(shares.iter().filter(|&&s| s > 0.0).count(), STEP_TICKS as usize);
            // One run, counting the wrap from the cycle's end to its start.
            let n = shares.len();
            let begins = (0..n).filter(|&t| shares[t] > 0.0 && shares[(t + n - 1) % n] == 0.0).count();
            assert_eq!(begins, 1, "{i}");
            starts.insert((0..n).find(|&t| shares[t] > 0.0 && shares[(t + n - 1) % n] == 0.0));
        }
        assert!(starts.len() > STEP_EVERY as usize / 2, "{}", starts.len());
    }
}
