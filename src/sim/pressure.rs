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
//! a coarse grid; the cells that hold any are the mass, with the cells
//! round them where soldiers stand body to body, since the pressure passes
//! through a crowd in contact (`mark_mass`); and a potential over those
//! cells, zero where the crowd ends, is solved a few passes a tick. It is
//! high in the middle of a deep, hard pressed mass and falls to its edge,
//! so its slope at a soldier's place points the shortest way out of the
//! mass, and is the steeper the more soldiers are pressed behind that
//! place: the pressure of every rank adds up.
//!
//! A soldier feels it in two ways, both through what he already does:
//! - in the setting apart he takes more ground from a body up the slope
//!   from him, as far as he has room down the slope
//!   (soldier/contact.rs `Contact::touch`, `lean`), so each soldier is
//!   moved by his own contacts and only as far as bodies are in his own.
//!   He takes it in the rhythm of his own steps (`step_share`): his share
//!   rises and falls smoothly over his own period, so the soldiers of a
//!   mass that eases do not slide as one sheet, and none is moved in a
//!   burst that the bodies round him push back;
//! - his own step into a deep pressed mass is held to what the soldiers
//!   ahead of him leave him (soldier/contact.rs `Ahead`, soldier/motion.rs
//!   `yield_to_pressure`): he walks no faster than the body ahead on his
//!   way moves on, and closes the room between them without running into
//!   him. A soldier who stands sets off only when the soldier ahead has
//!   made room for him, by his own margin, so a file that is let go starts
//!   one soldier after the other and not as a block. How much of this acts
//!   is read from the potential a few ranks ahead on the soldier's own way
//!   (`level_ahead`): in full into a deep, hard pressed mass, hardly at
//!   all at the foot of a stair or in a crossing, where soldiers press on
//!   as they do without it (`slack_at`).
//!
//! A shallow crowd is told apart by what pressing gets a soldier. At a
//! stair's foot and in a crossing it gets him forward. Behind his own
//! unit's fight it gets him nowhere: the men ahead of him would go on if
//! they could. A soldier who presses on a man of his own unit and makes no
//! way for some seconds, each for his own time, gives it up and keeps his
//! distance to that man as he would in a deep mass, until he has walked
//! free again or his wish turns another way (`tired_next`, `tired_along`,
//! `tired_share`): a soldier ordered off a fight presses his way out of
//! his own ranks like a fresh one. On a soldier of another unit he keeps
//! pressing, which is how units pass through each other.
//!
//! Nothing is moved by the grid itself, and nothing a soldier does is
//! timed by it. The potential tells where bodies are pressed and how deep
//! the mass ahead is, and both change slowly; when a soldier starts, stops
//! or turns comes from the bodies round him. The speed of the soldiers
//! ahead or the slope's direction, read off the grid, reaches every soldier
//! of a patch on the same tick, and they would move as one. No order, no
//! stance, no side is read; of the body ahead only whether he is a man of
//! the soldier's own unit.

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
/// A cell that holds this many soldiers standing body to body is full of
/// the crowd: all the pressure that comes to it passes on. A cell with
/// fewer leaks the share it lacks, as if that share of its ground were
/// open (`LEAK`, the weight of that open ground against the cell's four
/// neighbours).
const CROWD_FULL: f32 = 4.0;
const LEAK: f32 = 12.0;
/// Two neighbouring cells whose ground differs by more than this share of
/// the cell's width are a cliff: no pressure passes between them.
const CLIFF: f32 = 0.7;
/// The largest share of a pair's setting apart a soldier takes on top of
/// his own from a body up the slope. FL_PRESS_LEAN sets it, 0 to 1.
const LEAN: f32 = 0.75;
/// The slope (m a tick) at which the lean acts in full; under it, by the
/// share of it.
const FULL_SLOPE: f32 = 0.05;
/// The share that the mass holds of what a soldier's own step is over what
/// the bodies ahead leave him and his slack (`held_step`). FL_PRESS_HOLD
/// sets it, 0 to 1.
const HOLD: f32 = 1.0;
/// The potential (m^2 a tick) ahead of a soldier at which the mass holds
/// his step in full (`held_share`). The potential's slope is as steep at
/// the foot of a stair as behind a mass fifty ranks deep. Its height is
/// not: it grows with the square of a pressed mass's depth, under 1 in a
/// queue at a stair, in a crossing and where two regiments meet head-on,
/// 2 to 5 and more in a mass of tens of thousands. FL_PRESS_LEVEL sets it:
/// lower, shallower crowds are held too, and soldiers at a stair and in a
/// crossing press on less, so those take longer.
const FULL_LEVEL: f32 = 2.0;
/// How far ahead on his own way (m) a soldier's hold reads the potential
/// (`level_ahead`): a few ranks into the mass he walks at. At its edge the
/// potential is still low where he stands; and a soldier whose way leads
/// out of the mass reads less of it, and none once that place lies
/// outside it.
const REACH: f32 = 7.5;
/// Where the potential ahead is under `FULL_LEVEL`, a soldier may walk
/// faster than the bodies ahead leave him and press on them: by `SLACK`
/// (m/s) at half of `FULL_LEVEL`, by more under it (`slack_at`), and by
/// nothing from `FULL_LEVEL` on.
const SLACK: f32 = 1.5;
/// A soldier closes the room to the body ahead of him in about this long
/// (s): he walks faster than that body by the room over `CLOSE_T`
/// (`leaves`), so he arrives without speed and does not run into it.
const CLOSE_T: f32 = 0.4;
/// A soldier who stands sets off when the room to the body ahead is more
/// than his own margin, each soldier's own between these two (m,
/// `start_margin`). The soldiers behind one who steps forward then follow
/// one after the other, each at his own moment.
const MARGIN: (f32, f32) = (0.2, 0.45);
/// The speed along his way (m/s) from which a soldier walks: he closes up
/// to the body ahead without his margin (soldier/contact.rs `Ahead`). A
/// soldier who only creeps counts as standing and waits for his margin.
/// With the line at a creep (0.15), a step forward at the front of a mass
/// that creeps ran back through it as a wave: each soldier followed the one
/// ahead within a tick or two, a hundred in a chain, and they stopped
/// together again. From 0.4 to 0.55 the longest chain is nine; from 1.0
/// soldiers who close up at a walk are stopped short, in groups.
pub(crate) const GO: f32 = 0.4;
/// The slack (m/s) from which a soldier who presses on the body ahead is
/// not leaned out of the mass at all (`pressing`), and the room to that
/// body (m) up to which he counts as pressing on it.
const PRESS_ON: f32 = 0.5;
pub(crate) const TOUCH_ROOM: f32 = 0.1;
/// A soldier who presses on a man of his own unit and gets nowhere gives
/// it up within this long (s), each soldier's own between the two
/// (`tired_next`), and from then on keeps his distance to that man as he
/// would in a deep mass (`tired_share`).
const GIVE_UP: (f32, f32) = (2.0, 4.0);
/// Pressing on that gets him forward at this speed (m/s) neither tires
/// nor rests him: faster rests him, slower tires him. A queue at a stair
/// creeps faster than this; the ranks behind a fight do not move at all.
const GAIN_PACE: f32 = 0.05;
/// The metres of free way (no man of his own unit ahead that he presses
/// on) that rest a soldier in full. A step up to the man ahead is free way
/// and rests him by a tenth.
const REST: f32 = 10.0;
/// His push is whole until he is this far tired, and gone from the second
/// on (`tired_share`): the step by step noise of his way, a centimetre
/// forward and a centimetre back, then moves neither end.
const TIRED: (f32, f32) = (0.2, 0.8);

/// A soldier gives ground to the pressure in the rhythm of his own steps:
/// over a period of about `STEP_PERIOD` ticks, each soldier's own between
/// 0.8 and 1.25 of it and begun at his own time, his share of the lean
/// rises smoothly from nothing to twice the steady share and falls back.
/// Over a period he gives what a steady lean would. The soldiers of a mass
/// that eases then move each at his own moment and not as one sheet. The
/// share has no jump in it: a soldier moved by a burst of it runs into the
/// bodies down the slope, which push him part of the way back when the
/// burst ends, again and again. FL_PRESS_STEP=0 gives it steadily.
const STEP_PERIOD: f32 = 40.0;
/// How much of his lean soldier `i` gives on this tick (`STEP_PERIOD`),
/// 0 to 2.
#[inline]
pub(crate) fn step_share(i: usize, tick: u32) -> f32 {
    if tune().steady {
        return 1.0;
    }
    let i = i as u32;
    let begun = crate::units::hash01(i.wrapping_mul(0x2545_F491).wrapping_add(0x9E37));
    let pace = (1.0 / STEP_PERIOD) * (0.8 + 0.45 * crate::units::hash01(i.wrapping_mul(0x7FEB_352D).wrapping_add(0x51F7)));
    // How far he is from the middle of his step, 0 at it and 1 between
    // two steps, and the smooth fall from 2 to 0 over that: no sine, this
    // runs for every pressed soldier every tick.
    let x = (2.0 * (tick as f32 * pace + begun).fract() - 1.0).abs();
    2.0 - 2.0 * x * x * (3.0 - 2.0 * x)
}

struct Tune {
    depth: f32,
    lean: f32,
    hold: f32,
    steady: bool,
    full_level: f32,
    give_up: bool,
}
fn tune() -> &'static Tune {
    static T: std::sync::OnceLock<Tune> = std::sync::OnceLock::new();
    T.get_or_init(|| Tune {
        depth: crate::util::env_or("FL_PRESS_DEPTH", DEPTH).max(0.0),
        lean: crate::util::env_or("FL_PRESS_LEAN", LEAN).clamp(0.0, 1.0),
        hold: crate::util::env_or("FL_PRESS_HOLD", HOLD).clamp(0.0, 1.0),
        steady: crate::util::env_or("FL_PRESS_STEP", 1u32) == 0,
        full_level: crate::util::env_or("FL_PRESS_LEVEL", FULL_LEVEL).max(1e-3),
        give_up: crate::util::env_or("FL_PRESS_GIVEUP", 1u32) != 0,
    })
}
/// Whether a soldier gives up a press on his own unit's men that gets him
/// nowhere (`tired_next`). FL_PRESS_GIVEUP=0 turns it off.
#[inline]
pub(crate) fn gives_up() -> bool {
    tune().give_up && on()
}

/// How far soldier `i` has given up pressing after this tick, 0 fresh to 1,
/// from `tired` before it. `presses` is how far he presses on a man of his
/// own unit this tick (0 to 1: he wants to go faster than the bodies ahead
/// leave him, by how far he touches that man), `along` the speed he really
/// made along his wish last tick (m/s), `dt` the tick (s). Pressing that
/// gets him nowhere tires him in his own time (`GIVE_UP`); pressing that
/// gets him forward faster than `GAIN_PACE` rests him; so does free way, in
/// full over `REST` metres.
#[inline]
pub(crate) fn tired_next(i: usize, tired: f32, presses: f32, along: f32, dt: f32) -> f32 {
    let own = crate::units::hash01((i as u32).wrapping_mul(0x85EB_CA6B).wrapping_add(0x3C6E));
    let time = GIVE_UP.0 + (GIVE_UP.1 - GIVE_UP.0) * own;
    let pressed = presses * (1.0 - along * (1.0 / GAIN_PACE)) * dt / time;
    let free = (1.0 - presses) * along.max(0.0) * dt * (1.0 / REST);
    (tired + pressed - free).clamp(0.0, 1.0)
}

/// A wish within 45 degrees of the way he pressed is still that press.
const SAME_WAY: f32 = 0.707;
/// How far a soldier has given up pressing along `way` (a unit vector), 0
/// to 1: the length of `gave_up`, the way he pressed and how far he gave
/// it up, while his wish still points that way (`SAME_WAY`), and nothing
/// once it has turned off. A soldier ordered somewhere else is fresh for
/// the new way.
#[inline]
pub(crate) fn tired_along(gave_up: Vec2, way: Vec2) -> f32 {
    let tired = gave_up.length();
    if tired > 0.0 && gave_up.dot(way) >= SAME_WAY * tired { tired.min(1.0) } else { 0.0 }
}

/// The share of the hold on a soldier who has given up pressing by `tired`,
/// against a man of his own unit: the potential's share `share` while he is
/// fresh, the whole hold once he has given it up (`TIRED`), whatever the
/// potential.
#[inline]
pub(crate) fn tired_share(share: f32, tired: f32) -> f32 {
    share + (1.0 - share) * ((tired - TIRED.0) * (1.0 / (TIRED.1 - TIRED.0))).clamp(0.0, 1.0)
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

/// The share of the hold that acts on a soldier with the potential
/// `level` ahead on his way (`CrowdPressure::level_ahead`, `FULL_LEVEL` or
/// what FL_PRESS_LEVEL sets).
#[inline]
pub(crate) fn held_share(level: f32) -> f32 {
    (level * (1.0 / tune().full_level)).min(1.0)
}

/// How much faster than the bodies ahead leave him a soldier may walk
/// (m/s, `SLACK`) where the hold acts by `share`, which is over 0.
#[inline]
pub(crate) fn slack_at(share: f32) -> f32 {
    SLACK * (1.0 / share - 1.0)
}

/// Soldier `i`'s own margin (`MARGIN`, metres). It counts by the share of
/// the hold that acts on him (soldier/contact.rs `Ahead`): the whole of it
/// where the hold acts in full, less where it acts in part, so soldiers in
/// a queue at a stair close up as before.
#[inline]
pub(crate) fn start_margin(i: usize) -> f32 {
    let own = crate::units::hash01((i as u32).wrapping_mul(0x9E37_79B1).wrapping_add(0x7F4A));
    MARGIN.0 + (MARGIN.1 - MARGIN.0) * own
}

/// The speed along his way that a body ahead leaves a soldier (m/s):
/// `room` is the room between their bodies (m, under 0 for a body in his
/// own), `ahead` that body's speed along his way, `margin` his margin (0
/// for a soldier who walks, `start_margin` for one who stands). With more
/// room than his margin he may go as fast as the body ahead moves on, and
/// faster by what closes the room in `CLOSE_T`. With less, a soldier who
/// walks may still go as fast as that body, and a soldier who stands may
/// not go at all.
#[inline]
pub(crate) fn leaves(room: f32, ahead: f32, margin: f32) -> f32 {
    if room > margin {
        ahead.max(0.0) + room * (1.0 / CLOSE_T)
    } else if margin > 0.0 {
        0.0
    } else {
        ahead.max(0.0)
    }
}

/// How far a soldier touches the body ahead of him, 0 to 1: in full with
/// no room between their bodies, not at all from `TOUCH_ROOM` on.
#[inline]
pub(crate) fn touches(room: f32) -> f32 {
    (1.0 - room * (1.0 / TOUCH_ROOM)).clamp(0.0, 1.0)
}

/// The slack of a soldier `room` metres from the body ahead of him (m/s),
/// from his whole slack `slack` (`slack_at`): the slack is for pressing on
/// a body he touches. On his way up to it he only closes the room
/// (`leaves`), and a soldier who stands short of it waits for his margin.
/// With a slack to walk up by, the soldiers of a patch would all set off
/// as soon as the soldiers ahead moved.
#[inline]
pub(crate) fn slack_on(slack: f32, room: f32) -> f32 {
    let touches = touches(room);
    if touches <= 0.0 { 0.0 } else { slack.min(1e6) * touches }
}

/// How far a soldier presses on the body ahead with his slack, 0 to 1:
/// `slack` m/s (`slack_at`), `room` metres from it. While he presses on he
/// is not leaned out of the mass (soldier/contact.rs `scan`): a soldier at
/// the mass's edge with both would walk in and be set back out in the
/// rhythm of his lean, again and again.
#[inline]
pub(crate) fn pressing(slack: f32, room: f32) -> f32 {
    (slack_on(slack, room) * (1.0 / PRESS_ON)).min(1.0)
}

/// The part of a soldier's wish `desired` that the mass holds: what his
/// wish is faster than `may`, the speed the bodies ahead on his way leave
/// him, and `slack` on top (both m/s), by the share `hold`. The wish is cut
/// along its own way and never turned: a soldier who is held slows on his
/// heading, and neither steps nor faces to the side.
#[inline]
pub(crate) fn held_step(desired: Vec2, may: f32, slack: f32, hold: f32) -> Vec2 {
    let speed = desired.length();
    let over = speed - may - slack;
    if over <= 0.0 || speed <= 0.0 {
        return Vec2::ZERO;
    }
    desired * (over * hold / speed)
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
/// his place and how much deeper than a lean the deepest body is in his
/// own (0 for a soldier in the mass who is not pressed).
#[derive(Clone, Copy)]
pub(crate) struct Pressed {
    pub p: Vec2,
    pub deep: f32,
    /// A living body is in his own at all: he stands in the crowd, and the
    /// pressure passes through him.
    pub touching: bool,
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
    /// How many soldiers of a cell stood body to body with another last
    /// tick (`Pressed::touching`).
    crowd: Vec<f32>,
    /// Per cell of the mass, one over 4 plus the cell's leak (`solve`).
    inv: Vec<f32>,
    /// Bit 0: no pressure passes to the next cell of the row; bit 1: to
    /// the cell of the next row.
    cut: Vec<u8>,
    /// The ground's height at each cell's middle, on a field with blocked
    /// ground; empty on any other (`level_ahead`).
    ground: Vec<f32>,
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
    /// last tick (`take_pressed`).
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
        self.crowd = vec![0.0; n];
        self.inv = vec![0.25; n];
        self.cut = vec![0; n];
        self.ground.clear();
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
        self.mark_cliffs(&ground);
        self.ground = ground;
    }

    /// `cut` from the ground's height at each cell's middle.
    fn mark_cliffs(&mut self, ground: &[f32]) {
        let (nx, nz, cell) = (self.nx, self.nz, self.cell);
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
        let sum_band = move |band: usize, pressed: &mut [f32], crowd: &mut [f32]| {
            pressed.fill(0.0);
            crowd.fill(0.0);
            let first_row = band * band_rows;
            let rows = pressed.len() / nx;
            let per = 1.0 / (cell * cell);
            let mut any = false;
            for e in chunks.iter().flat_map(|c| &c[band]) {
                any = true;
                let Corner { i, fx, fz } = corner_of(turn(e.p), origin, cell, nx, nz);
                let (x0, z0) = (i % nx, i / nx);
                let one = e.touching as u32 as f32;
                for (row, wz) in [(z0, 1.0 - fz), (z0 + 1, fz)] {
                    if row < first_row || row >= first_row + rows {
                        continue;
                    }
                    let j = (row - first_row) * nx + x0;
                    pressed[j] += e.deep * per * (1.0 - fx) * wz;
                    pressed[j + 1] += e.deep * per * fx * wz;
                    crowd[j] += one * (1.0 - fx) * wz;
                    crowd[j + 1] += one * fx * wz;
                }
            }
            any
        };
        let count: usize = chunks.iter().flatten().map(Vec::len).sum();
        let bands = self.pressed.chunks_mut(band_rows * nx).zip(self.crowd.chunks_mut(band_rows * nx));
        let filled: Vec<bool> = if count < BANDS_FROM {
            bands.enumerate().map(|(k, (pressed, crowd))| sum_band(k, pressed, crowd)).collect()
        } else {
            let sum_band = &sum_band;
            let mut done = crate::util::sim_scope(|scope| {
                for (k, (pressed, crowd)) in bands.enumerate() {
                    scope.spawn(async move { (k, sum_band(k, pressed, crowd)) });
                }
            });
            done.sort_unstable_by_key(|d| d.0);
            done.into_iter().map(|d| d.1).collect()
        };
        for (k, any) in filled.into_iter().enumerate() {
            self.filled[k] = any;
        }
    }

    /// The mass: the cells that hold pressed soldiers, and the cells that
    /// hold soldiers who stand body to body where the pressure reaches
    /// them: it passes through a crowd that stands in contact, and a
    /// place in it where nobody is pressed deeper than a lean is no free
    /// edge. Everywhere else the potential is zero. A cell with fewer
    /// than `CROWD_FULL` such soldiers leaks by the share it lacks
    /// (`solve`), so the mass's edge does not jump as one soldier steps
    /// over a cell's. Only the bands that hold soldiers of a mass, or held
    /// cells of one last tick, are read.
    fn mark_mass(&mut self) {
        let member = |pressed: f32, crowd: f32| pressed > 0.0 || crowd > 0.0;
        for &i in &self.mass {
            let i = i as usize;
            if !member(self.pressed[i], self.crowd[i]) {
                self.phi[i] = 0.0;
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
                if member(self.pressed[i], self.crowd[i]) {
                    self.mass.push(i as u32);
                    let lacks = 1.0 - (self.crowd[i] * (1.0 / CROWD_FULL)).min(1.0);
                    self.inv[i] = 1.0 / (4.0 + LEAK * lacks);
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
                self.phi[i] = self.inv[i] * (xp + xm + zp + zm + k * self.pressed[i]);
            }
        }
    }

    /// The cell the world's `p` lies in.
    #[inline]
    fn cell_at(&self, p: Vec2) -> usize {
        let q = (turn(p) - self.origin) * (1.0 / self.cell);
        let cx = (q.x.max(0.0) as usize).min(self.nx - 1);
        let cz = (q.y.max(0.0) as usize).min(self.nz - 1);
        cz * self.nx + cx
    }

    /// The potential `REACH` ahead of a soldier at `p` on his way `way` (a
    /// unit vector), between the four cell middles round that place: how
    /// deep and how hard pressed the mass is that he walks at. Nothing
    /// outside a mass. On a field with blocked ground no pressure is read
    /// across a cliff: the way is walked a cell at a time, and the
    /// potential is read short of the first step whose ground differs by a
    /// cliff, nothing with a cliff at his feet.
    #[inline]
    pub(crate) fn level_ahead(&self, p: Vec2, way: Vec2) -> f32 {
        if !self.live || self.mass.is_empty() {
            return 0.0;
        }
        let mut at = p + way * REACH;
        if !self.ground.is_empty() {
            let steps = (REACH / self.cell).ceil().max(1.0);
            let mut ground = self.ground[self.cell_at(p)];
            let mut reached = 0.0;
            for k in 1..=steps as usize {
                let next = self.ground[self.cell_at(p + way * (REACH * k as f32 / steps))];
                if (next - ground).abs() > CLIFF * self.cell {
                    break;
                }
                (ground, reached) = (next, k as f32);
            }
            if reached == 0.0 {
                return 0.0;
            }
            at = p + way * (REACH * reached / steps);
        }
        let nx = self.nx;
        let Corner { i, fx, fz } = self.corner(at);
        (self.phi[i] * (1.0 - fx) + self.phi[i + 1] * fx) * (1.0 - fz)
            + (self.phi[i + nx] * (1.0 - fx) + self.phi[i + nx + 1] * fx) * fz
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
        f.crowd = vec![0.0; n];
        f.inv = vec![0.25; n];
        f.band_rows = f.nz.div_ceil(BANDS);
        f.filled = [true; BANDS];
        for cz in 0..f.nz {
            for cx in 6..14 {
                f.pressed[cz * f.nx + cx] = 0.5;
                f.crowd[cz * f.nx + cx] = CROWD_FULL;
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
                deep.crowd[cz * deep.nx + cx] = CROWD_FULL;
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
                f.crowd[cz * f.nx + cx] = 0.0;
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

    /// The mass holds what a wish is over the speed the bodies ahead leave
    /// and the slack, along the wish's own way; under the two, nothing.
    #[test]
    fn the_mass_holds_a_step_on_its_own_way() {
        let near = |a: Vec2, b: Vec2| (a - b).length() < 1e-5;
        assert_eq!(held_step(Vec2::new(0.0, 3.0), 0.0, 0.0, 1.0), Vec2::new(0.0, 3.0));
        assert_eq!(held_step(Vec2::new(0.0, 3.0), 2.0, 0.0, 1.0), Vec2::new(0.0, 1.0));
        assert_eq!(held_step(Vec2::new(0.0, 3.0), 0.5, 1.0, 1.0), Vec2::new(0.0, 1.5));
        assert_eq!(held_step(Vec2::new(0.0, 3.0), 4.0, 0.0, 1.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), f32::INFINITY, 0.0, 1.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), 0.0, f32::INFINITY, 1.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::new(0.0, 3.0), 0.0, 0.0, 0.0), Vec2::ZERO);
        assert_eq!(held_step(Vec2::ZERO, 0.0, 0.0, 1.0), Vec2::ZERO);
        // What is left points as the wish did.
        let wish = Vec2::new(3.0, 4.0);
        let left = wish - held_step(wish, 1.0, 0.5, 1.0);
        assert!(near(left, wish * 0.3), "{left}");
    }

    /// The hold acts in full from `FULL_LEVEL` on and by the share of it
    /// under that; the slack is none in full, `SLACK` at half and more
    /// under that.
    #[test]
    fn the_hold_acts_by_the_potential_ahead() {
        assert_eq!(held_share(0.0), 0.0);
        assert_eq!(held_share(0.5 * FULL_LEVEL), 0.5);
        assert_eq!(held_share(3.0 * FULL_LEVEL), 1.0);
        assert_eq!(slack_at(1.0), 0.0);
        assert_eq!(slack_at(0.5), SLACK);
        assert!(slack_at(0.25) > 2.9 * SLACK && slack_at(0.0) == f32::INFINITY);
    }

    /// A soldier who walks may go as fast as the body ahead and closes the
    /// room to it; one who stands waits for his margin, then sets off; a
    /// body that comes at him leaves him only the room.
    #[test]
    fn a_soldier_follows_the_body_ahead_and_starts_after_it() {
        // Walking: the body's speed, and the room closed in CLOSE_T.
        assert_eq!(leaves(0.0, 1.2, 0.0), 1.2);
        assert_eq!(leaves(-0.1, 1.2, 0.0), 1.2);
        assert!((leaves(0.2, 1.0, 0.0) - (1.0 + 0.2 / CLOSE_T)).abs() < 1e-6);
        assert!((leaves(0.2, -2.0, 0.0) - 0.2 / CLOSE_T).abs() < 1e-6);
        // Standing: nothing until the room is over his margin.
        assert_eq!(leaves(0.1, 1.0, 0.3), 0.0);
        assert_eq!(leaves(-0.05, 1.0, 0.3), 0.0);
        assert!(leaves(0.31, 0.0, 0.3) > 0.7);
        // Every soldier has his own margin, spread over the range, and less
        // of it where the hold acts in part.
        let margins: Vec<f32> = (0..500).map(start_margin).collect();
        assert!(margins.iter().all(|m| (MARGIN.0..=MARGIN.1).contains(m)));
        let low = margins.iter().filter(|&&m| m < MARGIN.0 + 0.25 * (MARGIN.1 - MARGIN.0)).count();
        let high = margins.iter().filter(|&&m| m > MARGIN.1 - 0.25 * (MARGIN.1 - MARGIN.0)).count();
        assert!(low > 80 && high > 80, "{low} {high}");
    }

    /// Pressing on the body ahead with his slack he is not leaned out;
    /// with no slack, or away from that body, he is.
    #[test]
    fn a_soldier_who_presses_on_is_not_leaned_out() {
        assert_eq!(pressing(1.0, 0.0), 1.0);
        assert_eq!(pressing(1.0, -0.2), 1.0);
        assert_eq!(pressing(0.0, 0.0), 0.0);
        assert_eq!(pressing(1.0, TOUCH_ROOM), 0.0);
        assert_eq!(pressing(1.0, f32::INFINITY), 0.0);
        assert!((pressing(0.5 * PRESS_ON, 0.0) - 0.5).abs() < 1e-6);
        // The slack itself: whole on a body he touches, none on his way up
        // to it, and never a number that is not one.
        assert_eq!(slack_on(1.5, 0.0), 1.5);
        assert_eq!(slack_on(1.5, -0.3), 1.5);
        assert_eq!(slack_on(1.5, TOUCH_ROOM), 0.0);
        assert_eq!(slack_on(f32::INFINITY, 0.5), 0.0);
        assert!(slack_on(f32::INFINITY, 0.0).is_finite());
    }

    /// The potential ahead on a soldier's way: read `REACH` on, so a
    /// soldier outside the slab who walks at it reads its potential, one
    /// who walks away from it reads none, and one in it who walks out
    /// reads less than one who walks in.
    #[test]
    fn the_hold_reads_the_potential_ahead_on_his_way() {
        let f = slab();
        // The slab lies over columns 6 to 13 of 2 m cells: 12 m to 28 m.
        let at = |x: f32| turn(Vec2::new(x, 4.0));
        let (east, west) = (turn(Vec2::X), turn(Vec2::NEG_X));
        assert!(f.level_ahead(at(8.0), east) > 0.0);
        assert_eq!(f.level_ahead(at(8.0), west), 0.0);
        assert_eq!(f.level_ahead(at(1.0), east), 0.0);
        assert!(f.level_ahead(at(14.0), east) > f.level_ahead(at(14.0), west));
        assert_eq!(CrowdPressure::default().level_ahead(at(14.0), east), 0.0);
        // No pressure is read across a cliff: with a cliff between him and
        // the slab he reads none of it, and with one inside the slab he
        // reads the potential short of it.
        let mut walled = slab();
        walled.ground = vec![0.0; walled.nx * walled.nz];
        for cz in 0..walled.nz {
            for cx in 5..walled.nx {
                walled.ground[cz * walled.nx + cx] = 6.0;
            }
        }
        assert_eq!(walled.level_ahead(at(8.0), east), 0.0);
        assert!(walled.level_ahead(at(11.0), east) > 0.0);
        assert_eq!(walled.level_ahead(at(9.5), east), 0.0);
    }

    /// The soldiers of a mass are summed over the four cells round each,
    /// a pressed depth to the square metre in all, and the sums are the
    /// same whether the rows are summed in one band or in several.
    #[test]
    fn the_pressed_sum_is_a_depth_to_the_square_metre() {
        let mut f = slab();
        let e = Pressed { p: turn(Vec2::new(12.5, 3.5)), deep: 0.2, touching: true };
        f.take_pressed(&[by_band(&f, &[e])]);
        let sum: f32 = f.pressed.iter().sum();
        assert!((sum * f.cell * f.cell - 0.2).abs() < 1e-6, "{sum}");
        assert_eq!(f.pressed.iter().filter(|&&s| s > 0.0).count(), 4);
    }

    /// The pressure passes through a place in the crowd where nobody is
    /// pressed deeper than a lean, and it does not pass open ground: with
    /// no pressed soldier in the slab's middle columns the potential there
    /// stays up while soldiers stand body to body in them, and falls to
    /// nothing when nobody stands there.
    #[test]
    fn the_pressure_passes_through_a_crowd_in_contact() {
        let mut f = slab();
        for cz in 0..f.nz {
            for cx in 9..11 {
                f.pressed[cz * f.nx + cx] = 0.0;
            }
        }
        f.mark_mass();
        f.solve(1000);
        let nx = f.nx;
        assert!(f.phi[nx + 9] > f.phi[nx + 7] && f.phi[nx + 7] > 0.0, "{} {}", f.phi[nx + 9], f.phi[nx + 7]);
        for cz in 0..f.nz {
            for cx in 9..11 {
                f.crowd[cz * f.nx + cx] = 0.0;
            }
        }
        f.mark_mass();
        f.solve(1000);
        assert_eq!(f.phi[nx + 9], 0.0);
        // A cell half full of the crowd holds less than a full one.
        let mut half = slab();
        let full = half.phi[nx + 6];
        for cz in 0..half.nz {
            half.crowd[cz * half.nx + 6] = 0.5 * CROWD_FULL;
        }
        half.mark_mass();
        half.solve(1000);
        assert!(half.phi[nx + 6] < full && half.phi[nx + 6] > 0.0);
    }

    /// Over his period a soldier gives what a steady lean gives, his share
    /// never jumps, and the soldiers do not step at the same times.
    #[test]
    fn a_soldier_gives_ground_in_the_rhythm_of_his_own_steps() {
        let mut at_once = Vec::new();
        for i in 0..200usize {
            let shares: Vec<f32> = (0..4000).map(|t| step_share(i, t)).collect();
            let mean = shares.iter().sum::<f32>() / shares.len() as f32;
            assert!((mean - 1.0).abs() < 0.02, "{i}: {mean}");
            assert!(shares.iter().all(|&s| (0.0..=2.0).contains(&s)), "{i}");
            let jump = shares.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
            assert!(jump < 0.25, "{i}: {jump}");
            at_once.push(shares[100]);
        }
        let low = at_once.iter().filter(|&&s| s < 0.5).count();
        let high = at_once.iter().filter(|&&s| s > 1.5).count();
        assert!(low > 30 && high > 30, "{low} {high}");
    }

    /// A soldier who presses on a man of his own unit and gets nowhere has
    /// given it up within his own time, between `GIVE_UP`'s two. Pressing
    /// that gets him forward at `GAIN_PACE` leaves him as he is and faster
    /// rests him; being set back tires him sooner. Free way rests him, in
    /// full over `REST` metres and by under a tenth over one step up to
    /// the man ahead. Standing without pressing changes nothing.
    #[test]
    fn a_press_that_gets_nowhere_is_given_up() {
        let dt = 1.0 / 30.0;
        let mut times = Vec::new();
        for i in [0usize, 7, 123, 4567, 99_999] {
            let (mut tired, mut ticks) = (0.0, 0);
            while tired < 1.0 {
                tired = tired_next(i, tired, 1.0, 0.0, dt);
                ticks += 1;
                assert!(ticks < 1000, "{i}: never gives up");
            }
            let secs = ticks as f32 * dt;
            assert!((GIVE_UP.0 - 0.05..=GIVE_UP.1 + 0.05).contains(&secs), "{i}: gave up after {secs} s");
            times.push(ticks);
        }
        assert!(times.iter().max() > times.iter().min(), "every soldier gives up at the same time");
        assert!((tired_next(3, 0.5, 1.0, GAIN_PACE, dt) - 0.5).abs() < 1e-6);
        assert!(tired_next(3, 0.5, 1.0, 0.3, dt) < 0.5);
        assert!(tired_next(3, 0.5, 1.0, -0.5, dt) > tired_next(3, 0.5, 1.0, 0.0, dt));
        assert_eq!(tired_next(3, 0.99, 1.0, -5.0, dt), 1.0);
        assert_eq!(tired_next(3, 0.5, 0.0, 0.0, dt), 0.5);
        // Half touching, he tires half as fast.
        let (whole, half) = (tired_next(3, 0.0, 1.0, 0.0, dt), tired_next(3, 0.0, 0.5, 0.0, dt));
        assert!((half - 0.5 * whole).abs() < 1e-7);
        let mut tired = 1.0;
        for _ in 0..(REST / (1.5 * dt)).ceil() as usize + 1 {
            tired = tired_next(3, tired, 0.0, 1.5, dt);
        }
        assert_eq!(tired, 0.0);
        let mut tired = 1.0;
        for _ in 0..18 {
            tired = tired_next(3, tired, 0.0, 1.5, dt);
        }
        assert!((1.0 - tired - 0.9 / REST).abs() < 1e-3, "a step up of 0.9 m rested him by {}", 1.0 - tired);
    }

    /// The hold acts on a fresh soldier by the potential's share and on one
    /// who has given up pressing in full, whatever the potential; between
    /// `TIRED`'s two it goes from the one to the other, and his slack falls
    /// with it.
    #[test]
    fn a_soldier_who_has_given_up_is_held_in_full() {
        assert_eq!(tired_share(0.3, 0.0), 0.3);
        assert_eq!(tired_share(0.3, TIRED.0), 0.3);
        assert_eq!(tired_share(0.3, TIRED.1), 1.0);
        assert_eq!(tired_share(0.3, 1.0), 1.0);
        assert_eq!(tired_share(0.0, 1.0), 1.0);
        assert_eq!(tired_share(1.0, 0.5), 1.0);
        assert!((tired_share(0.0, 0.5) - 0.5).abs() < 1e-6);
        assert!(slack_at(tired_share(0.25, 0.6)) < slack_at(0.25));
        assert_eq!(slack_at(tired_share(0.25, 1.0)), 0.0);
    }

    /// What a soldier has given up counts while his wish points the way he
    /// pressed, within 45 degrees; a wish turned off that way finds him
    /// fresh, and so does one turned back.
    #[test]
    fn a_new_way_finds_him_fresh() {
        let gave_up = Vec2::new(0.0, 0.8);
        assert_eq!(tired_along(gave_up, Vec2::new(0.0, 1.0)), 0.8);
        assert!((tired_along(gave_up, Vec2::new(0.5, 0.866_025_4)) - 0.8).abs() < 1e-6);
        assert_eq!(tired_along(gave_up, Vec2::new(0.866_025_4, 0.5)), 0.0);
        assert_eq!(tired_along(gave_up, Vec2::new(1.0, 0.0)), 0.0);
        assert_eq!(tired_along(gave_up, Vec2::new(0.0, -1.0)), 0.0);
        assert_eq!(tired_along(Vec2::ZERO, Vec2::new(0.0, 1.0)), 0.0);
        assert_eq!(tired_along(Vec2::new(0.0, 1.5), Vec2::new(0.0, 1.0)), 1.0);
    }
}
