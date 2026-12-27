//! The stone wall across the hill map's plateau, on two maps: the walled
//! town (`FL_MAP=walled_town`), with a town of houses behind the wall, and
//! Wall Debug (`FL_MAP=wall_debug`), the same wall with no houses. Every
//! piece is listed once here (`pieces`, per map), and both the drawn
//! models (town.rs) and the sim's ground (`sim_ground`) come from that
//! list, so the two cannot drift.
//!
//! The sim reads the ground on a 2 m vertex grid: a soldier stands on
//! the vertex nearest him, and a vertex is open or blocked
//! (`Terrain::blocked_at`). Natural ground is blocked by the step rule
//! (a 4-neighbour 2 m or more away in height, `terrain::SLOPE_BLOCK`),
//! which cannot see a kerb, a rail or a stair leaning on a wall. So the
//! pieces state outright which vertices are open: each piece names its
//! clear surface (`Piece::surface`), and a vertex within a cell of a
//! piece is open when the 2 m square around it meets nothing solid, and
//! blocked otherwise. The ground beside a vertical face is open: a man
//! can stand at the foot of a wall. A soldier's body is round and stops
//! with its edge at the blocked ground's (`Terrain::body_step`): at the
//! boundary of the open vertices, half a cell from the blocked row less
//! his own radius, and at a fine cell's own edge over the pieces
//! (`FineGround`).
//!
//! - Wall units (2 m along the wall, 8 m deep, the walk at 8 m): the
//!   walk's clear 6 m is three open rows, the parapet and kerb strips
//!   are solid.
//! - Landing units: the kerb removed, so the clear surface reaches the
//!   stair's platform. Three per stair, the last two over the platform
//!   and one beside the flight's top, so the way onto the walk is two
//!   open columns wide.
//! - Drum towers and the gatehouse: read from their models (town_fill.rs).
//!   A man in one stands on the floor at his own feet, the room, a door,
//!   a recess, a stair's tread or the roof, and the model's stone stops
//!   his body (terrain.rs `floor_at`, `body_step_on`). The vertex grid
//!   and the readers without a man's feet see a drum at the walk's height:
//!   its doors, room and hall clear, the rest solid; seen from above it is
//!   still its roof with a passage at the walk's height (`Piece::top`).
//! - Stairs: an 8 m rise over 12 m along the flight (1.33 m per cell,
//!   so the slope slows men but never blocks), then the platform at 8 m;
//!   the treads and the platform are clear, the rail along the open side
//!   and across the far end solid. `STAIR_W` is the model's width.
//! - Houses: their 10 by 14 m rectangle raised 6 m, solid.
//!
//! Pieces stand on levelled ground: the wall run on one flat terrace,
//! each house on its own pad, blended out into the hill's slopes. The
//! drawn ground is that levelled ground; the sim's copy adds the pieces.
//!
//! Vertices sit on even metres. The wall's line, its ends and the towers'
//! centres are even, so a strip's faces fall on vertex rows; the houses'
//! centres are odd, so their faces (5 and 7 m out) do too.
//!
//! The walk is also a place units are put: `walk_lane` is where a man's
//! centre may stand on it, and orders along it take the walk's own rows
//! (orders.rs `lane_layout`).

use bevy::math::{Vec2, Vec3, Vec3Swizzles};

use crate::terrain::{MapKind, CELL};

/// The wall's centre line (z, m): its outer face at +4 looks south down
/// the climb, the town lies north of its inner face at -4.
pub const WALL_Z: f32 = -130.0;
/// Half the wall's thickness (m): its faces at `WALL_Z` -4 and +4.
pub const WALL_HALF: f32 = 4.0;
/// The walk's height over the levelled ground (m).
pub const WALK: f32 = 8.0;
/// The drum roofs' height over the levelled ground (m).
pub const ROOF: f32 = 12.0;
/// The houses' sim height over their pads (m): the eaves.
pub const EAVES: f32 = 6.0;
/// The drum towers' centres along the wall (x, m), the gatehouse at 0.
pub const TOWERS_X: [f32; 4] = [-152.0, -80.0, 80.0, 152.0];
/// The stairs' feet (x, m), one per curtain, each rising toward +x.
pub const STAIRS_X: [f32; 4] = [-124.0, -52.0, 36.0, 108.0];
/// The stair model's width across the flight (m).
pub const STAIR_W: f32 = 4.0;
/// The stair's rail: this thick, along the flight's open side and across
/// the platform's far end.
const RAIL: f32 = 0.5;
/// How far the stair's rail, the walk's inner kerb and its outer parapet
/// rise over the floor beside them (m), and the merlons' tips over the
/// walk: one merlon 1 m wide at the middle of each 2 m wall unit, 1 m
/// gaps between, as in the wall's models. A drum's roof has the
/// same parapet and merlons around its rim.
const KERB: f32 = 0.5;
const MERLON: f32 = 1.5;
/// Half a merlon's width along the wall and the gatehouse's bridge (m).
const MERLON_HALF: f32 = 0.5;
/// How deep the wall's edge strips are, the parapet with its merlons and
/// the kerb, and a drum roof's rim (m).
const EDGE: f32 = 1.0;
/// Half the walk's clear width between the strips (m).
const WALK_HALF: f32 = WALL_HALF - EDGE;
/// The highest any piece reaches over its ground (m): the merlons on a
/// drum's roof.
pub const TALLEST: f32 = ROOF + MERLON;
/// A drum tower's radius (m): its disc on the ground, which a lane's
/// places skip (`drum_stretches`). Its floors and stone are its model's
/// (town_fill.rs).
const TOWER_R: f32 = 8.0;
/// The gatehouse's drums: their centres either side of the gate (x, m)
/// and their radius (m).
const GATE_DRUM_X: f32 = 10.0;
const GATE_DRUM_R: f32 = 6.0;
/// The stair's flight along its length (m), its platform after it.
const FLIGHT: f32 = 12.0;
/// The house grid: columns and rows of centres on a 30 m pitch.
const HOUSE_PITCH: f32 = 30.0;
const HOUSE_COLS: i32 = 10;
const HOUSE_ROWS: i32 = 5;
/// The first column's centre and the first row's (31 m behind the wall's
/// line: 16 m of street between the stairs and the houses' faces).
const HOUSE_X0: f32 = -135.0;
const HOUSE_Z0: f32 = WALL_Z - 31.0;
/// How far the levelled ground blends back into the hill (m).
const WALL_BLEND: f32 = 12.0;
const HOUSE_BLEND: f32 = 5.0;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum House {
    Humble,
    Market,
    Workshop,
    Merchant,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    Wall,
    /// A wall unit with no inner kerb, where a stair's platform meets the
    /// walk.
    Landing,
    Stair,
    Tower,
    Gatehouse,
    House(House),
}

/// One placed piece: its model's origin on the ground and its turn about
/// the vertical in quarter turns (counter-clockwise seen from above, so
/// one turn faces the model's +z toward +x).
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub kind: Kind,
    pub pos: Vec2,
    pub turns: u8,
}

/// What a point of a piece's footprint is to a soldier.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Surface {
    /// Floor a man walks on: the walk, a passage, a tread, the platform.
    Clear,
    /// A kerb, a parapet, a rail, a face, a roof: nothing stands there.
    Solid,
}

impl Piece {
    pub fn yaw(&self) -> f32 {
        self.turns as f32 * std::f32::consts::FRAC_PI_2
    }

    /// `(cos, sin)` of the yaw, exact.
    fn rot(&self) -> (f32, f32) {
        match self.turns % 4 {
            0 => (1.0, 0.0),
            1 => (0.0, 1.0),
            2 => (-1.0, 0.0),
            _ => (0.0, -1.0),
        }
    }

    /// The model's local x and z of the world point `p`.
    fn local(&self, p: Vec2) -> Vec2 {
        let (c, s) = self.rot();
        let d = p - self.pos;
        Vec2::new(d.x * c - d.y * s, d.x * s + d.y * c)
    }

    /// The model's local x and z of the world point `p`: where the model's
    /// own frame has it.
    pub fn local_point(&self, p: Vec2) -> Vec2 {
        self.local(p)
    }

    /// The model's local bounds on the ground, min and max.
    fn local_bounds(&self) -> (Vec2, Vec2) {
        match self.kind {
            Kind::Wall | Kind::Landing => (Vec2::new(-1.0, -4.0), Vec2::new(1.0, 4.0)),
            Kind::Stair => (Vec2::new(0.0, -STAIR_W), Vec2::new(16.0, 0.0)),
            Kind::Tower => (Vec2::splat(-8.0), Vec2::splat(8.0)),
            Kind::Gatehouse => (Vec2::new(-16.0, -6.0), Vec2::new(16.0, 6.0)),
            Kind::House(_) => (Vec2::new(-5.0, -7.0), Vec2::new(5.0, 7.0)),
        }
    }

    /// The world rectangle the piece stands on.
    pub fn bounds(&self) -> (Vec2, Vec2) {
        let (lo, hi) = self.local_bounds();
        let (c, s) = self.rot();
        let to_world = |l: Vec2| self.pos + Vec2::new(l.x * c + l.y * s, -l.x * s + l.y * c);
        let (a, b) = (to_world(lo), to_world(hi));
        (a.min(b), a.max(b))
    }

    /// The piece's height over the ground at the world point `p`, None
    /// off its footprint.
    fn raise(&self, p: Vec2) -> Option<f32> {
        const E: f32 = 0.01;
        let l = self.local(p);
        let (lo, hi) = self.local_bounds();
        if l.x < lo.x - E || l.x > hi.x + E || l.y < lo.y - E || l.y > hi.y + E {
            return None;
        }
        self.raise_local(l)
    }

    /// `raise` at the point of the footprint nearest `p`: the height of a
    /// part that reaches past the footprint, the stair's return rail over
    /// the wall's strip. Nothing where even that point is off the piece
    /// (a tower's square corner outside its disc).
    pub fn raise_clamped(&self, p: Vec2) -> f32 {
        let (lo, hi) = self.local_bounds();
        self.raise_local(self.local(p).clamp(lo, hi)).unwrap_or(0.0)
    }

    /// The top of the piece's solid part at `p` over the ground: the walk's
    /// inner kerb and outer parapet, the merlons, the stair's rail, a
    /// house's eaves. What the ground is seen from above there
    /// (`FineGround::raise`). A drum tower and the gatehouse have their
    /// models' stone (`FineGround::column`).
    pub fn top(&self, p: Vec2) -> f32 {
        let (lo, hi) = self.local_bounds();
        let l = self.local(p).clamp(lo, hi);
        match self.kind {
            Kind::Wall | Kind::Landing if l.y > WALK_HALF => {
                WALK + if l.x.abs() <= MERLON_HALF { MERLON } else { KERB }
            }
            Kind::Wall | Kind::Landing => WALK + KERB,
            Kind::Stair => WALK * (l.x / FLIGHT).clamp(0.0, 1.0) + KERB,
            _ => self.raise_clamped(p),
        }
    }

    /// The rise per metre of the piece's floor at `p`, as a world vector:
    /// up the stair's flight, nothing on every level floor.
    pub fn rise(&self, p: Vec2) -> Vec2 {
        let l = self.local(p);
        if self.kind == Kind::Stair && (0.0..FLIGHT).contains(&l.x) {
            let (c, s) = self.rot();
            Vec2::new(c, -s) * (WALK / FLIGHT)
        } else {
            Vec2::ZERO
        }
    }

    /// `raise` at the local point `l`, which is on the footprint. None on
    /// a drum tower and the gatehouse, whose floors come from their models
    /// (town_fill.rs).
    fn raise_local(&self, l: Vec2) -> Option<f32> {
        match self.kind {
            Kind::Wall | Kind::Landing => Some(WALK),
            Kind::House(_) => Some(EAVES),
            // The flight, then the platform from 12 m on.
            Kind::Stair => Some(WALK * (l.x / FLIGHT).clamp(0.0, 1.0)),
            Kind::Tower | Kind::Gatehouse => None,
        }
    }

    /// What the world point `p` is on this piece, None off it. The clear
    /// surfaces are the models': the walk's 6 m between the parapet and the
    /// kerb, the landing's 7 m, the stair's treads and platform inside its
    /// rail. None on a drum tower and the gatehouse, whose floors come from
    /// their models (town_fill.rs `walk_read`, `piece_floors`).
    pub fn surface(&self, p: Vec2) -> Option<Surface> {
        let l = self.local(p);
        let (lo, hi) = self.local_bounds();
        let inside = l.x >= lo.x && l.x <= hi.x && l.y >= lo.y && l.y <= hi.y;
        match self.kind {
            Kind::Wall => inside.then_some(if l.y.abs() <= WALK_HALF { Surface::Clear } else { Surface::Solid }),
            Kind::Landing => inside.then_some(if l.y <= WALK_HALF { Surface::Clear } else { Surface::Solid }),
            Kind::House(_) => inside.then_some(Surface::Solid),
            Kind::Stair => {
                // The return rail across the far end reaches a metre over
                // the wall's inner strip.
                if l.x >= 16.0 - RAIL && l.x <= 16.0 && l.y >= -STAIR_W && l.y <= 1.0 {
                    return Some(Surface::Solid);
                }
                if !inside {
                    return None;
                }
                let rail = l.y <= -STAIR_W + RAIL || l.x >= 16.0 - RAIL;
                Some(if rail { Surface::Solid } else { Surface::Clear })
            }
            Kind::Tower | Kind::Gatehouse => None,
        }
    }

    /// A drum tower or the gatehouse: its floors and stone come from its
    /// model.
    pub fn is_drum(&self) -> bool {
        matches!(self.kind, Kind::Tower | Kind::Gatehouse)
    }
}

/// The stretches of the walk (x, from and to, west to east) a lane's
/// places skip: each tower's and each gatehouse drum's disc, and half the
/// body the contact uses more on either side, the room a man needs beside
/// the drum's curve at its door. The bridge between the gate's drums is
/// walk. A drum's inside is no place to stand in a formation: a run laid
/// across one stands on both sides of it (`lane_u`, `lane_skip`).
pub fn drum_stretches() -> [(f32, f32); 6] {
    let m = crate::sim::soldier::ready_body() * 0.5;
    let at = |x: f32, r: f32| (x - r - m, x + r + m);
    [
        at(TOWERS_X[0], TOWER_R),
        at(TOWERS_X[1], TOWER_R),
        at(-GATE_DRUM_X, GATE_DRUM_R),
        at(GATE_DRUM_X, GATE_DRUM_R),
        at(TOWERS_X[2], TOWER_R),
        at(TOWERS_X[3], TOWER_R),
    ]
}

/// The lane's own measure along the walk at the world's `x`: metres of
/// walk west of it with the drums' stretches left out, so a run's width in
/// it is its files' width alone.
pub fn lane_u(x: f32) -> f32 {
    drum_stretches().iter().fold(x, |u, &(a, b)| if x > a { u - (x.min(b) - a) } else { u })
}

/// The world's x of the lane's measure `u` (`lane_u`): past every drum
/// stretch it reaches, a measure that falls on a drum's edge on the drum's
/// far side.
pub fn lane_x(u: f32) -> f32 {
    let mut x = u;
    for (a, b) in drum_stretches() {
        if x >= a {
            x += b - a;
        } else {
            break;
        }
    }
    x
}

/// How far along the walk from the point at `x`, outside every drum
/// stretch, a place `off` along the lane's measure stands in the world:
/// `off` and the length of each drum stretch it crosses, so a place that
/// crosses none stands exactly `off` from it. A point on a stretch's east
/// end (`lane_x` of a measure there) is past it to within a millimetre.
pub fn lane_skip(x: f32, off: f32) -> f32 {
    let (ua, up) = (lane_u(x), lane_u(x) + off);
    let mut out = off;
    for (a, b) in drum_stretches() {
        let us = lane_u(a);
        if off > 0.0 && us > ua && us <= up {
            out += b - a;
        } else if off < 0.0 && us <= ua && us > up && x >= b - 1e-3 {
            out -= b - a;
        }
    }
    out
}

/// The wall units of one curtain: centres every 2 m from `a` to `b`.
fn curtain(out: &mut Vec<Piece>, a: f32, b: f32) {
    let mut x = a;
    while x <= b + 0.01 {
        // A stair's platform spans 12 to 16 m from its foot: the two units
        // there are landings, and the one before them, beside the flight's
        // top, so the way onto the walk is two open columns wide (the
        // module docs).
        let landing = STAIRS_X.iter().any(|&s| x > s + 10.0 && x < s + 16.0);
        let kind = if landing { Kind::Landing } else { Kind::Wall };
        out.push(Piece { kind, pos: Vec2::new(x, WALL_Z), turns: 0 });
        x += 2.0;
    }
}

/// Every piece of the map `kind`, a map with the wall: the curtains west
/// to east, the towers, the gatehouse, the stairs, then on the walled
/// town the houses row by row.
pub fn pieces(kind: MapKind) -> Vec<Piece> {
    let mut out = Vec::new();
    // The first wall centres sit 7 m from a tower's centre and 15 m from
    // the gatehouse's, as the models join.
    let gate = Piece { kind: Kind::Gatehouse, pos: Vec2::new(0.0, WALL_Z), turns: 0 };
    let ends = [TOWERS_X[0], TOWERS_X[1], 0.0, TOWERS_X[2], TOWERS_X[3]];
    for w in ends.windows(2) {
        let from = w[0] + if w[0] == 0.0 { 15.0 } else { 7.0 };
        let to = w[1] - if w[1] == 0.0 { 15.0 } else { 7.0 };
        curtain(&mut out, from, to);
    }
    for &x in &TOWERS_X {
        out.push(Piece { kind: Kind::Tower, pos: Vec2::new(x, WALL_Z), turns: 0 });
    }
    out.push(gate);
    // The stair's origin is its foot on the wall's inner face.
    for &x in &STAIRS_X {
        out.push(Piece { kind: Kind::Stair, pos: Vec2::new(x, WALL_Z - 4.0), turns: 0 });
    }
    if kind == MapKind::WalledTown {
        houses(&mut out);
    }
    out
}

/// The houses: the grid less the plaza inside the gate and one in eight
/// for yards. The plaza's sides get merchant and market fronts facing
/// it, and the avenue north from it merchant and market houses; the rest
/// face one of the four ways at random.
fn houses(out: &mut Vec<Piece>) {
    let mut k = 0u32;
    for row in 0..HOUSE_ROWS {
        for col in 0..HOUSE_COLS {
            k += 1;
            let pos = Vec2::new(HOUSE_X0 + col as f32 * HOUSE_PITCH, HOUSE_Z0 - row as f32 * HOUSE_PITCH);
            let plaza = row < 2;
            let avenue = pos.x.abs() < 20.0;
            if plaza && avenue {
                continue;
            }
            let roll = |salt: u32| crate::units::hash01(k.wrapping_mul(0x9E37_79B1) ^ salt);
            let beside_plaza = plaza && pos.x.abs() < 50.0;
            if !avenue && !beside_plaza && roll(1) < 0.125 {
                continue;
            }
            let (kind, turns) = if beside_plaza {
                // Fronts toward the plaza: the east side faces west.
                let kind = if row == 0 { House::Merchant } else { House::Market };
                (kind, if pos.x > 0.0 { 3 } else { 1 })
            } else if avenue {
                // Fronts toward the avenue would put a house's 14 m length
                // across it; these face its ends, toward a neighbour, so
                // the avenue stays 20 m wide.
                let kind = if row % 2 == 0 { House::Merchant } else { House::Market };
                (kind, if roll(2) < 0.5 { 0 } else { 2 })
            } else {
                let kind = match (roll(3) * 5.0) as u32 {
                    0 | 1 => House::Humble,
                    2 => House::Workshop,
                    3 => House::Market,
                    _ => House::Merchant,
                };
                (kind, (roll(4) * 4.0) as u8 % 4)
            };
            out.push(Piece { kind: Kind::House(kind), pos, turns });
        }
    }
}

/// A flat pad the ground is levelled to, blended back over `blend` m.
struct Pad {
    lo: Vec2,
    hi: Vec2,
    blend: f32,
}

impl Pad {
    /// Vertex index ranges of the pad with its blend, clipped to the grid.
    fn span(&self, origin: Vec2, (vx, vz): (usize, usize), extra: f32) -> (usize, usize, usize, usize) {
        let lo = ((self.lo - extra - origin) / CELL).floor().max(Vec2::ZERO);
        let hi = ((self.hi + extra - origin) / CELL).ceil();
        (lo.x as usize, lo.y as usize, (hi.x as usize).min(vx - 1), (hi.y as usize).min(vz - 1))
    }

    /// Level `heights` to `level` on the pad, blending back out.
    fn apply(&self, heights: &mut [f32], origin: Vec2, dims: (usize, usize), level: f32) {
        let (x0, z0, x1, z1) = self.span(origin, dims, self.blend);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let p = origin + Vec2::new(x as f32, z as f32) * CELL;
                let d = (self.lo - p).max(p - self.hi).max(Vec2::ZERO).length();
                let t = (d / self.blend).clamp(0.0, 1.0);
                let w = 1.0 - t * t * (3.0 - 2.0 * t);
                let h = &mut heights[z * dims.0 + x];
                *h += (level - *h) * w;
            }
        }
    }

    /// The lowest and highest height on the pad, and the mean.
    fn stats(&self, heights: &[f32], origin: Vec2, dims: (usize, usize)) -> (f32, f32, f32) {
        let (x0, z0, x1, z1) = self.span(origin, dims, 0.0);
        let (mut lo, mut hi, mut sum, mut n) = (f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let h = heights[z * dims.0 + x];
                lo = lo.min(h);
                hi = hi.max(h);
                sum += h;
                n += 1.0;
            }
        }
        (lo, hi, sum / n)
    }
}

/// The wall run's pad: everything on the wall line, from the west
/// tower's edge to the east one's and from the stairs to the drums'
/// fronts, with a cell of margin.
fn wall_pad(pieces: &[Piece]) -> Pad {
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for p in pieces.iter().filter(|p| !matches!(p.kind, Kind::House(_))) {
        let (a, b) = p.bounds();
        lo = lo.min(a);
        hi = hi.max(b);
    }
    Pad { lo: lo - CELL, hi: hi + CELL, blend: WALL_BLEND }
}

/// Level the hill's heights for the town: the wall run to the middle of
/// the heights under it (so it cuts and fills the least), then each house
/// to the mean under its own pad. Returns the wall run's level.
pub fn level_ground(heights: &mut [f32], origin: Vec2, dims: (usize, usize), pieces: &[Piece]) -> f32 {
    let pad = wall_pad(pieces);
    let (lo, hi, _) = pad.stats(heights, origin, dims);
    let wall_level = (lo + hi) * 0.5;
    pad.apply(heights, origin, dims, wall_level);
    for p in pieces.iter().filter(|p| matches!(p.kind, Kind::House(_))) {
        let (a, b) = p.bounds();
        let pad = Pad { lo: a - CELL, hi: b + CELL, blend: HOUSE_BLEND };
        let (_, _, mean) = pad.stats(heights, origin, dims);
        pad.apply(heights, origin, dims, mean);
    }
    wall_level
}

/// The sim's ground over the town: the heights with every piece raised
/// on the levelled ground, and per vertex whether it is open or blocked
/// where a piece decides that (None where the step rule does).
pub struct SimGround {
    pub heights: Vec<f32>,
    pub open: Vec<Option<bool>>,
}

/// The sim's ground: the levelled ground with every piece raised on it
/// (where pieces overlap the higher wins, a drum over the walk's strip),
/// and the open vertices by the pieces' surfaces (the module docs): a
/// vertex within a cell of a piece is open unless the 2 m square around
/// it meets something solid.
pub fn sim_ground(
    ground: &[f32],
    origin: Vec2,
    dims: (usize, usize),
    pieces: &[Piece],
    models: &crate::town_fill::Models,
) -> SimGround {
    let tallest = crate::unit_types::tallest();
    // A drum is read from its model at the walk's height (town_fill.rs
    // `walk_read`): its doors, room and hall clear, the rest solid.
    let raise_at = |p: &Piece, v: Vec2| {
        if p.is_drum() { crate::town_fill::walk_read(models, p, v, WALK, tallest).map(|r| r.1) } else { p.raise(v) }
    };
    let surface_at = |p: &Piece, v: Vec2| {
        if p.is_drum() {
            crate::town_fill::walk_read(models, p, v, WALK, tallest).map(|r| if r.0 { Surface::Clear } else { Surface::Solid })
        } else {
            p.surface(v)
        }
    };
    let mut raise = vec![0.0f32; ground.len()];
    let mut near: Vec<Vec<u16>> = vec![Vec::new(); ground.len()];
    for (k, p) in pieces.iter().enumerate() {
        let (a, b) = p.bounds();
        let pad = Pad { lo: a, hi: b, blend: 0.0 };
        let (x0, z0, x1, z1) = pad.span(origin, dims, 0.0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let i = z * dims.0 + x;
                if let Some(r) = raise_at(p, origin + Vec2::new(x as f32, z as f32) * CELL) {
                    raise[i] = raise[i].max(r);
                }
            }
        }
        let (x0, z0, x1, z1) = pad.span(origin, dims, CELL);
        for z in z0..=z1 {
            for x in x0..=x1 {
                near[z * dims.0 + x].push(k as u16);
            }
        }
    }
    let heights: Vec<f32> = ground.iter().zip(&raise).map(|(g, r)| g + r).collect();
    // The square's samples stop just short of its edges, so a surface
    // that ends exactly on the neighbouring vertex's line is not read.
    const D: f32 = 0.99;
    let solid: Vec<Option<bool>> = near
        .iter()
        .enumerate()
        .map(|(i, cands)| {
            if cands.is_empty() {
                return None;
            }
            let v = origin + Vec2::new((i % dims.0) as f32, (i / dims.0) as f32) * CELL;
            Some([-D, 0.0, D].iter().any(|&dx| {
                [-D, 0.0, D].iter().any(|&dz| {
                    let s = v + Vec2::new(dx, dz);
                    cands.iter().any(|&k| surface_at(&pieces[k as usize], s) == Some(Surface::Solid))
                })
            }))
        })
        .collect();
    // A vertex that meets nothing solid is still blocked where a cliff
    // runs between it and a neighbour that meets nothing solid either:
    // an end tower's passage opening onto air, a platform's edge. Solid
    // neighbours do not count, so the ground at a face stays open.
    let cliff = crate::terrain::SLOPE_BLOCK * CELL;
    let open = (0..heights.len())
        .map(|i| {
            let s = solid[i]?;
            if s {
                return Some(false);
            }
            let (x, z) = (i % dims.0, i / dims.0);
            let mut around = Vec::with_capacity(4);
            if x > 0 {
                around.push(i - 1);
            }
            if x + 1 < dims.0 {
                around.push(i + 1);
            }
            if z > 0 {
                around.push(i - dims.0);
            }
            if z + 1 < dims.1 {
                around.push(i + dims.0);
            }
            let drop = around
                .iter()
                .any(|&j| solid[j] != Some(true) && (heights[i] - heights[j]).abs() >= cliff);
            Some(!drop)
        })
        .collect();
    SimGround { heights, open }
}

/// The fine ground's cell (m): a quarter of a metre, so a man's body
/// stops within an eighth of a metre of a rail, a kerb or a face.
pub const FINE: f32 = 0.25;
/// The highest step a man takes from one floor onto the next (m): two of
/// the stair model's 0.2 m risers. Between two fine cells a man could
/// stand on, a rise this high or more is a cliff.
pub(crate) const STEP: f32 = 0.5;
/// How far under `STEP` a rise must stay to be a step (m): a millimetre,
/// past the rounding of heights read back from a man's body or averaged
/// over a cell's sub-samples, so a riser the model makes exactly a step
/// high reads the same wherever it is read.
const STEP_EPS: f32 = 1e-3;
/// The least rise that is no step.
const NO_STEP: f32 = STEP - STEP_EPS;

/// A floor at `h` lies a step or more over `base`: a man standing at
/// `base` does not step up onto it, and one standing on it does not step
/// down to `base`. A rise of exactly a step is a wall going up and a drop
/// going down. Every reader of the step rule asks this: the height pick
/// (town_fill.rs `pick`), the searches over the floors, the straight-line
/// reads, the step rule per floor and the ledge marking, so a man never
/// stands where no search finds a way off.
#[inline]
pub(crate) fn over_a_step(h: f32, base: f32) -> bool {
    h - base >= NO_STEP
}

/// A man steps between floors at heights `a` and `b`, up or down: neither
/// lies a step or more over the other (`over_a_step`). False where either
/// is no height (NaN).
#[inline]
pub(crate) fn steps(a: f32, b: f32) -> bool {
    (a - b).abs() < NO_STEP
}
/// A fine cell on no piece.
const NO_PIECE: u16 = u16::MAX;
/// A fine cell's flags: no man stands there; a piece's solid part; a
/// drum's model has stone there, so the cell has its floors
/// (`FineGround::floors`).
const F_BLOCKED: u8 = 1;
const F_SOLID: u8 = 2;
const F_FLOORS: u8 = 4;

/// The ground over the pieces as the sim reads it, on a `FINE` grid: per
/// cell, whether a man may stand there and which piece's surface it is.
/// The 2 m vertex grid can open only whole 2 m squares, so on a stair
/// whose clear tread is 3.5 m wide it opens one row of vertices and gives
/// a man's centre 0.75 m of it, and a point beside a face blends the two
/// levels across the cell. Read here, a man stands where the model's
/// floor is, at the floor's own height.
///
/// A cell is solid where its centre is on a piece's solid part, clear
/// where it is on a piece's clear surface and on no solid part, and
/// otherwise off the pieces, where the drawn ground's own step rule
/// (`natural_blocked`) decides. On a drum's cell (`F_FLOORS`) the drum is
/// clear where it has an open floor within a step of the walk and solid
/// elsewhere, and a man reads the cell's floors at his own feet. A clear or natural cell is also blocked
/// where it lies a `STEP` or more above or below a 4-neighbour that is
/// not solid: an end tower's passage onto air. Its height is the drawn
/// ground plus the piece's (`Piece::raise`), exact at any point, so the
/// stair is one slope from its foot to its platform.
#[derive(Clone)]
pub struct FineGround {
    origin: Vec2,
    nx: usize,
    nz: usize,
    piece: Vec<u16>,
    flags: Vec<u8>,
    /// Per cell, the distance to the nearest blocked cell (m), capped at
    /// `CLEAR_CAP`: how far a straight line steps from it.
    clear: Vec<f32>,
    pieces: Vec<Piece>,
    /// Per `BLOCK` of cells, row-major `bx` wide: whether a piece's bounds,
    /// a metre and a cell more, reach into it.
    by_piece: Vec<bool>,
    bx: usize,
    bz: usize,
    /// The drums' floors (town_fill.rs), one entry per tower and gatehouse,
    /// and per block the entry whose drum reaches into it (`NO_DRUM` for
    /// none): no two drums share a block.
    drums: Vec<crate::town_fill::PieceFloors>,
    block_drum: Vec<u8>,
    /// Per block a piece reaches into, where its cells' stone columns
    /// start in `col` (`u32::MAX` for the others): each cell's column is
    /// the union of the models' over it, slices over the drawn ground.
    col_base: Vec<u32>,
    col: Vec<u64>,
    /// Per cell with a column, laid out as `col`: the height of the top of
    /// its stone, its sub-samples' among it, or of the drawn ground where it
    /// has none, as the map was built. A line that passes over it meets
    /// nothing in the cell (`walk_stone`).
    col_tops: Vec<f32>,
    /// Per block, laid out as `col_base`: the highest of its cells'
    /// `col_tops`, infinite for a block with no columns. A line that passes
    /// over it meets nothing in the block (`passes_over`).
    block_tops: Vec<f32>,
    /// Per cell with a column, laid out as `col`: where in `sub` its
    /// sixteen sub-samples' columns are (`u32::MAX` where they are all the
    /// cell's), row by row, a sixteenth of a metre each: a cell the face
    /// of the stone crosses, read finer than its cell.
    sub_base: Vec<u32>,
    sub: Vec<[u64; SUBS]>,
    /// The way through each drum from door to door, read from its floors
    /// (`drum_ways`).
    ways: Vec<DrumWay>,
    /// Each drum with a way, its stairs and roof (`drum_towers`).
    towers: Vec<DrumTower>,
    /// The places at the walk's battlement's gaps, west to east
    /// (`find_gaps`).
    walk_gaps: Vec<Gap>,
    /// The ways to the goals men have walked to on the drums' floors
    /// (`way_to`).
    goal_fields: GoalFields,
}

/// The way through one drum from one door to the other, at the walk's
/// height: the drum's disc (its centre and radius on the ground), and the
/// points of the way from the first door's mouth on the drum's rim to the
/// other's, at the floor's height, where a straight walk on the floor
/// breaks (`FineGround::way`).
#[derive(Clone, Debug)]
pub struct DrumWay {
    pub centre: Vec2,
    pub radius: f32,
    pub points: Vec<Vec3>,
}

impl DrumWay {
    /// The way's length (m).
    pub fn length(&self) -> f32 {
        self.points.windows(2).map(|w| w[0].distance(w[1])).sum()
    }

    /// The narrowest clear width along the way inside the drum, wall to
    /// wall (m): every tenth of a metre, the floor's width straight across
    /// the way, from where it meets stone or a drop on one side
    /// (`Floor::sdf` gone to nothing, no floor within a step) to where it
    /// does on the other, read in steps of 5 cm.
    pub fn narrowest(&self, fine: &FineGround) -> f32 {
        let clear_to = |q: Vec3, d: Vec2| {
            let mut t = 0.0f32;
            let mut feet = q.y;
            while t < 6.0 {
                let p = q.xz() + d * (t + 0.05);
                let Some(f) = fine.floors(p.x, p.y).and_then(|fl| crate::town_fill::pick(fl, feet)) else { break };
                if f.sdf <= 0.0 || !steps(f.h, feet) || f.flags & crate::town_fill::FL_STAND == 0 {
                    break;
                }
                feet = f.h;
                t += 0.05;
            }
            t
        };
        let mut least = f32::INFINITY;
        for w in self.points.windows(2) {
            let dir = (w[1].xz() - w[0].xz()).normalize_or_zero();
            let side = Vec2::new(-dir.y, dir.x);
            let n = (w[0].xz().distance(w[1].xz()) / 0.1).ceil().max(1.0) as usize;
            for k in 0..=n {
                let q = w[0].lerp(w[1], k as f32 / n as f32);
                if q.xz().distance(self.centre) > self.radius - 1.0 {
                    continue;
                }
                least = least.min(clear_to(q, side) + clear_to(q, -side));
            }
        }
        least
    }
}

/// A place a man stands at in a drum: where his feet are, and how far he
/// walks to it on the drum's floors from where the men come onto that
/// floor (m).
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub at: Vec3,
    pub dist: f32,
    /// It stands in the ring at the parapet: no other place farther out
    /// from the drum's centre in its direction.
    pub ring: bool,
}

/// A drum with a way through it, as men climb it: its disc, the height of
/// its floor at the walk's level and of its roof, its doors' mouths on its
/// rim, from each door the way up its stair to the roof (the first point
/// the door's mouth, the last the stair's head on the roof), and the places
/// on its roof with the way from the stair's head to each. All read from
/// the model's floors (`FineGround::towers`).
#[derive(Clone, Debug)]
pub struct DrumTower {
    pub centre: Vec2,
    pub radius: f32,
    pub walk: f32,
    pub roof: f32,
    pub doors: [Vec3; 2],
    pub stairs: [Vec<Vec3>; 2],
    /// A point half a metre inside each door, where the searches of its
    /// floors start. A drum with one door that leads somewhere has it as
    /// both.
    pub entries: [Vec3; 2],
    /// Nearest the stair's head first.
    pub roof_places: Vec<Place>,
    pub roof_ways: Vec<Vec<Vec3>>,
    /// The places at the drum's arrow loops, one man each (`find_loops`):
    /// where he stands, the way he faces out through the slit, and the way
    /// from each door to it.
    pub loops: Vec<Vec3>,
    pub loop_face: Vec<Vec2>,
    pub loop_ways: Vec<[Vec<Vec3>; 2]>,
    /// Each loop's slit (`Slit`).
    pub loop_slit: Vec<Slit>,
    /// The gaps of its roof's battlement, a man's place at each
    /// (`find_gaps`); those places are the roof's front row.
    pub gaps: Vec<Gap>,
    /// Per gap, the way over the roof from the stair's head to its place
    /// and to its cover spot (empty where it has none), the search of the
    /// roof's floor from the head as a roof place's way is (`lay_roof`).
    pub gap_ways: Vec<[Vec<Vec3>; 2]>,
    /// Where a man waiting to climb may stand in the drum (`find_wait_spots`):
    /// on the walk-level floor, a body clear of the ways from the stair's
    /// mouth to the doors and from door to door, of the loops' places and of
    /// the mouth; the nearest the mouth first.
    pub wait_spots: Vec<Vec3>,
}

/// An arrow loop's slit, as its model has it: the point on its axis where
/// the slit's narrowest stretch begins coming from the recess, its inner
/// end, and the heights of its sill and its head there. An archer at the
/// loop puts his arrow into the slit there.
#[derive(Clone, Copy, Debug)]
pub struct Slit {
    pub pivot: Vec2,
    pub sill: f32,
    pub head: f32,
}

/// A man's place at a gap of a battlement: an opening on a piece's outer
/// edge with stone up to a sill and open air over it, between stone on
/// both sides (the merlons). Where his feet are, right behind the sill as
/// far forward as his body stands clear of stone, in the gap's middle (a
/// gap wide enough for two bodies has two such places, a body apart); the
/// middle of the sill's inner edge straight out from there; the way out
/// through the gap; the height of the sill's top; and the middle of the
/// sill's outer edge straight out from the place, where the stone grid
/// holds the sill's stone no farther (`sill_edge`). A man at the place
/// shoots and looks out through the gap from over its sill, leaning out
/// to its outer edge (sim/soldier/fight.rs `bow_at`). On a drum's roof
/// also the spot behind the merlon beside the gap where a man of the
/// tower's garrison reloads in cover (`find_covers`); NaN on the walk and
/// where the roof has none.
#[derive(Clone, Copy, Debug)]
pub struct Gap {
    pub at: Vec3,
    pub mouth: Vec2,
    pub face: Vec2,
    pub sill: f32,
    pub outer: Vec2,
    pub cover: Vec3,
}

impl Gap {
    /// A man at `p` with his feet at `feet` stands at this place: his body
    /// over it and his feet on its floor.
    #[inline]
    pub fn stands(&self, p: Vec2, feet: f32) -> bool {
        self.at.xz().distance_squared(p) <= (0.5 * crate::sim::soldier::ready_body()).powi(2) && steps(feet, self.at.y)
    }
}

/// How high over a battlement's floor a gap is read: stone at the lower
/// height (its sill), open air at the upper (a standing man's waist over
/// it, under every merlon's top), m.
const GAP_SILL: f32 = 0.25;
const GAP_OPEN: f32 = 1.0;
/// The widths an opening in a battlement may have to be a gap a man
/// stands at (m): wider is no battlement, narrower no man's.
const GAP_WIDTH: (f32, f32) = (0.3, 2.5);

/// The runs of open samples in `open` that have a closed sample on both
/// sides, as (first, length); `ring` when the samples go round a circle.
/// A sample that is neither (`None`, off the stone read) ends a run with
/// no side.
fn bounded_runs(open: &[Option<bool>], ring: bool) -> Vec<(usize, usize)> {
    let n = open.len();
    let start = if ring { open.iter().position(|o| *o != Some(true)) } else { Some(0) };
    let Some(start) = start else { return Vec::new() };
    let at = |j: usize| open[(start + j) % n];
    let mut out = Vec::new();
    let mut j = 0;
    while j < n {
        if at(j) != Some(true) {
            j += 1;
            continue;
        }
        let len = (j..n).take_while(|&q| at(q) == Some(true)).count();
        let before = if j == 0 { if ring { at(n - 1) } else { None } } else { at(j - 1) };
        let after = if j + len >= n { if ring { at(0) } else { None } } else { at(j + len) };
        if before == Some(false) && after == Some(false) {
            out.push(((start + j) % n, len));
        }
        j += len;
    }
    out
}

/// The places across a gap `width` wide (m): one in its middle, or two a
/// body apart about it when two bodies fit; each as its offset across.
fn gap_offsets(width: f32) -> Vec<f32> {
    let body = crate::sim::soldier::ready_body();
    if width >= 2.0 * body { vec![-0.5 * body, 0.5 * body] } else { vec![0.0] }
}

/// One gap of the walk's battlement as the wall's models have it: the x of
/// a man's place there, the z of the place (as far out as his body stands
/// clear of the stone, the sill's inner face less his radius) and of the
/// sill's inner face, and the sill's top over the walk.
#[derive(Clone, Copy, Debug)]
pub struct WalkGap {
    pub x: f32,
    pub place_z: f32,
    pub mouth_z: f32,
    pub sill: f32,
}

/// The gaps of the walk's battlement on its outer edge (+z), read from
/// the stone of the models of the pieces along it (the curtains and the
/// gatehouse's bridge; the drums' discs are their roofs'): every
/// sixty-fourth of a metre along the walk a little in from the outer face,
/// stone at `GAP_SILL` over the walk and open air at `GAP_OPEN`, in runs
/// with stone on both sides and of a gap's width (`GAP_WIDTH`), outside the
/// drums' stretches of the walk. West to east. The same on both maps with
/// the wall, whose wall pieces are one.
pub fn walk_gaps() -> &'static [WalkGap] {
    static G: std::sync::OnceLock<Vec<WalkGap>> = std::sync::OnceLock::new();
    G.get_or_init(|| find_walk_gaps(&crate::town_fill::models(), &pieces(MapKind::WallDebug)))
}

fn find_walk_gaps(models: &crate::town_fill::Models, pieces: &[Piece]) -> Vec<WalkGap> {
    let r = crate::sim::soldier::ready_body() * 0.5;
    let discs = drum_discs_on(MapKind::WallDebug);
    let lane = walk_lane(r);
    // The stone's spans over the world point `p` in the models' frame
    // (their ground at 0): those of every piece whose footprint holds it.
    let spans = |p: Vec2| -> Option<Vec<[f32; 2]>> {
        if discs.iter().any(|&(c, rad)| p.distance(c) < rad + 0.05) {
            return None;
        }
        let mut out = Vec::new();
        let mut any = false;
        for pc in pieces.iter().filter(|pc| !matches!(pc.kind, Kind::House(_) | Kind::Stair)) {
            let (a, b) = pc.bounds();
            if p.x < a.x || p.y < a.y || p.x > b.x || p.y > b.y {
                continue;
            }
            any = true;
            out.extend_from_slice(models.of(pc.kind).sub_at(pc.local_point(p)));
        }
        any.then_some(out)
    };
    let covers = |sp: &[[f32; 2]], h: f32| sp.iter().any(|s| s[0] <= h && s[1] >= h);
    let face = WALL_Z + WALL_HALF - 0.05;
    let step = 1.0 / 64.0;
    let n = ((lane.along.1 - lane.along.0) / step) as usize;
    let xs: Vec<f32> = (0..n).map(|j| lane.along.0 + (j as f32 + 0.5) * step).collect();
    let open: Vec<Option<bool>> = xs
        .iter()
        .map(|&x| spans(Vec2::new(x, face)).map(|sp| covers(&sp, WALK + GAP_SILL) && !covers(&sp, WALK + GAP_OPEN)))
        .collect();
    let mut out = Vec::new();
    for (first, len) in bounded_runs(&open, false) {
        let width = len as f32 * step;
        if !(GAP_WIDTH.0..GAP_WIDTH.1).contains(&width) {
            continue;
        }
        let mid = xs[first] + (len as f32 - 1.0) * 0.5 * step;
        for off in gap_offsets(width) {
            let x = mid + off;
            // In from the face to where the sill's stone ends: the walk.
            let mut z = face;
            while z > WALL_Z && spans(Vec2::new(x, z)).is_some_and(|sp| covers(&sp, WALK + GAP_SILL)) {
                z -= step;
            }
            let mouth_z = z + step;
            let sill = spans(Vec2::new(x, face)).map_or(WALK, |sp| sp.iter().filter(|s| s[1] < WALK + GAP_OPEN).map(|s| s[1]).fold(0.0, f32::max)) - WALK;
            // A drum's stretch of the walk is no place in a formation
            // (`drum_stretches`): a gap beside its curve holds none.
            if drum_stretches().iter().any(|&(a, b)| x > a && x < b) {
                continue;
            }
            out.push(WalkGap { x, place_z: mouth_z - r, mouth_z, sill });
        }
    }
    out
}

impl DrumTower {
    /// The slit of the loop whose place is at `at`, if a loop's place is
    /// there.
    pub fn slit_at(&self, at: Vec2) -> Option<(Slit, Vec2)> {
        let k = self.loop_at(at)?;
        Some((*self.loop_slit.get(k)?, self.loop_face[k]))
    }

    /// `p` lies on the drum's disc.
    #[inline]
    pub fn holds(&self, p: Vec2) -> bool {
        p.distance_squared(self.centre) < self.radius * self.radius
    }

    /// The stair's head on the roof.
    pub fn head(&self) -> Vec3 {
        *self.stairs[0].last().expect("a stair has a head")
    }

    /// The door whose mouth is nearer `p`.
    pub fn door_near(&self, p: Vec2) -> usize {
        (self.doors[1].xz().distance_squared(p) < self.doors[0].xz().distance_squared(p)) as usize
    }

    /// The loop place at `p`, if one stands there.
    pub fn loop_at(&self, p: Vec2) -> Option<usize> {
        self.loops.iter().position(|q| q.xz().distance_squared(p) < 1e-4)
    }

    /// The roof place at `p`, if one stands there.
    pub fn roof_place_at(&self, p: Vec2) -> Option<usize> {
        self.roof_places.iter().position(|q| q.at.xz().distance_squared(p) < 1e-4)
    }

    /// The way over the roof from the stair's head to the post at `p` a
    /// man of the garrison holds on the roof: a roof place's (`roof_ways`),
    /// a gap's place's or its cover spot's (`gap_ways`). None for any
    /// other point.
    pub fn roof_way(&self, p: Vec2) -> Option<&[Vec3]> {
        if let Some(j) = self.roof_place_at(p) {
            return Some(&self.roof_ways[j]);
        }
        let at = |q: Vec3| q.xz().distance_squared(p) < 1e-4;
        self.gaps.iter().zip(&self.gap_ways).find_map(|(g, w)| {
            if at(g.at) {
                Some(&w[0][..])
            } else if at(g.cover) {
                Some(&w[1][..])
            } else {
                None
            }
        })
    }

    /// The gap whose cover spot (`Gap::cover`) is at `p`, if one is there.
    pub fn cover_at(&self, p: Vec2) -> Option<&Gap> {
        self.gaps.iter().find(|g| g.cover.xz().distance_squared(p) < 1e-4)
    }

    /// The way a man at the drum's place `at` faces, if the place has one:
    /// at a loop out along its slit, on the roof's ring at the parapet and
    /// at a gap's cover spot out from the drum's centre. None for the roof's inner places, whose men
    /// keep their regiment's facing.
    pub fn place_face(&self, at: Vec3) -> Option<Vec2> {
        if let Some(k) = self.loop_at(at.xz()) {
            return self.loop_face.get(k).copied();
        }
        if self.cover_at(at.xz()).is_some() {
            return Some((at.xz() - self.centre).normalize_or_zero());
        }
        let k = self.roof_place_at(at.xz())?;
        self.roof_places[k].ring.then(|| (at.xz() - self.centre).normalize_or_zero())
    }
}

/// A search of a drum's floors (`FineGround::field`): per (cell, floor)
/// node, its walking distance and the node it was reached from.
type Field = std::collections::HashMap<(usize, usize), (f32, (usize, usize))>;

/// A block with no drum in it.
const NO_DRUM: u8 = u8::MAX;

/// The eight steps from a cell to its neighbours, as the floors' searches
/// take them.
const AROUND: [(isize, isize); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// `GoalField::next` of a node no way leads from, and of the goal.
const NO_WAY: u8 = u8::MAX;
const AT_GOAL: u8 = u8::MAX - 1;

/// The ways to one goal from every floor of the drums it is walked to
/// from (`FineGround::goal_field`): per drum (an index into
/// `FineGround::drums`, empty where no way from it reaches the goal) and
/// per floor of its cells, the next step, its direction in `AROUND` and
/// in bit 3 the floor stepped onto.
struct GoalField {
    next: Vec<Vec<u8>>,
}

/// The goal fields searched so far, by the goal's cell and floor and the
/// body's radius. The floors stand still all battle, so a field is searched
/// once and read by every man who walks to that goal. A drum has a few
/// thousand floors and a field one byte for each. A copy starts with none.
#[derive(Default)]
struct GoalFields(std::sync::RwLock<std::collections::HashMap<(usize, usize, u32), std::sync::Arc<GoalField>>>);

impl Clone for GoalFields {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// How much more than a body's radius a stair's legs keep clear of stone
/// (`drum_towers`), m.
const STAIR_SLACK: f32 = 0.15;

/// The fine ground's clearance cap (m), and a drum floor's.
const CLEAR_CAP: f32 = 8.0;
const FLOOR_CLEAR_CAP: f32 = 2.0;
/// The side of the fine ground's square blocks of cells (cells): 4 m.
const BLOCK: usize = 16;
/// How far over a cell's top a line passes it over (m): more than the
/// rounding of either height.
const TOP_SLACK: f32 = 0.01;
/// A cell's sub-samples along a side, and in all.
const SUB: usize = crate::town_fill::SUB;
const SUBS: usize = SUB * SUB;

impl FineGround {
    /// The cell holding `(x, z)`, None off the grid.
    #[inline]
    fn index(&self, x: f32, z: f32) -> Option<usize> {
        let g = (Vec2::new(x, z) - self.origin) / FINE;
        if g.x < 0.0 || g.y < 0.0 {
            return None;
        }
        let (i, k) = (g.x as usize, g.y as usize);
        (i < self.nx && k < self.nz).then(|| k * self.nx + i)
    }

    /// Whether `(x, z)` is on the grid, and if so whether a man may not
    /// stand there.
    #[inline]
    pub fn blocked(&self, x: f32, z: f32) -> Option<bool> {
        self.index(x, z).map(|i| self.flags[i] & F_BLOCKED != 0)
    }

    /// Whether `(x, z)` is on the grid, and if so whether a man whose feet
    /// are at `feet` may not stand there: on a drum's floor cell his floor
    /// there is not open (town_fill.rs `Floor::open`), elsewhere the cell
    /// is blocked. One cell read.
    #[inline]
    pub fn blocked_on(&self, x: f32, z: f32, feet: f32) -> Option<bool> {
        let i = self.index(x, z)?;
        if self.flags[i] & F_FLOORS == 0 {
            return Some(self.flags[i] & F_BLOCKED != 0);
        }
        let floors = self.cell_floors(i % self.nx, i / self.nx).expect("a floor cell has floors");
        Some(crate::town_fill::pick(floors, feet).is_none_or(|f| !f.open()))
    }

    /// Whether `(x, z)` is in a block a piece reaches into (false off the
    /// grid): where a reader of the pieces' heights reads every cell.
    #[inline]
    pub fn by_a_piece(&self, x: f32, z: f32) -> bool {
        self.index(x, z).is_some_and(|_| {
            let b = ((Vec2::new(x, z) - self.origin) / (FINE * BLOCK as f32)).floor();
            self.by_piece[b.y as usize * self.bx + b.x as usize]
        })
    }

    /// How far along `dir` (a unit vector) from `p` the line reaches the
    /// first block a piece reaches into (`by_a_piece`), within `max` m: 0
    /// where `p` is in one, None where the line meets none by then. A
    /// reader that strides over open ground stops there, so no stride
    /// steps over a piece. Walks the line block by block: one or two
    /// blocks per 4 m of `max`.
    pub fn to_piece(&self, p: Vec2, dir: Vec2, max: f32) -> Option<f32> {
        let size = FINE * BLOCK as f32;
        let mut t = if self.index(p.x, p.y).is_some() { 0.0 } else { self.entry(p, dir)? };
        if t > max {
            return None;
        }
        let g = (p + dir * t - self.origin) / size;
        let (mut bx, mut bz) = ((g.x.floor().max(0.0) as usize).min(self.bx - 1), (g.y.floor().max(0.0) as usize).min(self.bz - 1));
        // Per axis: the distance along the line to the block's next edge,
        // and between edges; infinite along an axis the line keeps to.
        let axis = |p: f32, d: f32, o: f32, b: usize| {
            if d.abs() < 1e-9 {
                (f32::INFINITY, f32::INFINITY)
            } else {
                let edge = o + (b as f32 + if d > 0.0 { 1.0 } else { 0.0 }) * size;
                ((edge - p) / d, size / d.abs())
            }
        };
        let (mut next_x, step_x) = axis(p.x, dir.x, self.origin.x, bx);
        let (mut next_z, step_z) = axis(p.y, dir.y, self.origin.y, bz);
        loop {
            if self.by_piece[bz * self.bx + bx] {
                return Some(t);
            }
            t = next_x.min(next_z);
            if t > max {
                return None;
            }
            // Into the neighbouring block, None past the grid's.
            let (b, n, d, step, next) =
                if next_x < next_z { (&mut bx, self.bx, dir.x, step_x, &mut next_x) } else { (&mut bz, self.bz, dir.y, step_z, &mut next_z) };
            *next += step;
            if d > 0.0 {
                *b += 1;
                if *b >= n {
                    return None;
                }
            } else if *b == 0 {
                return None;
            } else {
                *b -= 1;
            }
        }
    }

    /// How far along `dir` (a unit vector) from `p` the grid begins: None
    /// where `p` is on it already or the line never meets it.
    fn entry(&self, p: Vec2, dir: Vec2) -> Option<f32> {
        let (lo, hi) = (self.origin, self.origin + Vec2::new(self.nx as f32, self.nz as f32) * FINE);
        let (mut t0, mut t1) = (0.0f32, f32::INFINITY);
        for (p, d, lo, hi) in [(p.x, dir.x, lo.x, hi.x), (p.y, dir.y, lo.y, hi.y)] {
            if d.abs() < 1e-9 {
                if p < lo || p >= hi {
                    return None;
                }
                continue;
            }
            let (a, b) = ((lo - p) / d, (hi - p) / d);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        (t0 > 0.0 && t0 <= t1).then_some(t0)
    }

    /// The floors of the drum cell holding `(x, z)`: None off the grid and
    /// where no drum's model has stone.
    #[inline]
    pub fn floors(&self, x: f32, z: f32) -> Option<&[crate::town_fill::Floor; 2]> {
        let i = self.index(x, z)?;
        self.cell_floors(i % self.nx, i / self.nx)
    }

    /// The floors of the drum cell `(i, k)`, None off the drums' models.
    #[inline]
    pub fn cell_floors(&self, i: usize, k: usize) -> Option<&[crate::town_fill::Floor; 2]> {
        let at = k * self.nx + i;
        if self.flags[at] & F_FLOORS == 0 {
            return None;
        }
        let d = &self.drums[self.block_drum[(k / BLOCK) * self.bx + i / BLOCK] as usize];
        Some(&d.cells[(k - d.k0) * d.w + i - d.i0])
    }

    /// The room a man whose feet are at `feet` has at `(x, z)` on a drum's
    /// floor: his floor's distance to stone or a drop (`Floor::sdf`) between
    /// the four cells' centres around the point, a corner with no floor
    /// within a step of his own taking his cell's, as his body reads it
    /// (terrain.rs `room_on`). None off the drums' floor cells.
    pub fn room_at(&self, x: f32, z: f32, feet: f32) -> Option<f32> {
        use crate::town_fill::pick;
        let here = self.floors(x, z)?;
        let own = *pick(here, feet).or_else(|| here.iter().find(|fl| fl.is_some()))?;
        let g = (Vec2::new(x, z) - self.origin) / FINE - 0.5;
        let (i0, k0) = (g.x.floor(), g.y.floor());
        let (fx, fz) = (g.x - i0, g.y - k0);
        let corner = |di: f32, dk: f32| {
            let (i, k) = (i0 + di, k0 + dk);
            if i < 0.0 || k < 0.0 || i as usize >= self.nx || k as usize >= self.nz {
                return own.sdf;
            }
            match self.cell_floors(i as usize, k as usize).and_then(|cf| pick(cf, feet)) {
                Some(c) if steps(c.h, own.h) && c.flags & crate::town_fill::FL_LEDGE == 0 => c.sdf,
                _ => own.sdf,
            }
        };
        let (a, b, c, d) = (corner(0.0, 0.0), corner(1.0, 0.0), corner(0.0, 1.0), corner(1.0, 1.0));
        let top = a + (b - a) * fx;
        let bottom = c + (d - c) * fx;
        Some(top + (bottom - top) * fz)
    }

    /// The ways through the drums, door to door (`DrumWay`).
    pub fn ways(&self) -> &[DrumWay] {
        &self.ways
    }

    /// The way on the drums' floors from `from` to `to` (each a point on
    /// the ground and the height of the feet there) for a body of radius
    /// `r`: a search over the floors of the drum cells, from each cell to
    /// its eight neighbours on a floor within a step, where the floor is
    /// open and the body clear of stone (`Floor::sdf` at least `r`);
    /// then the farthest point of it each point walks to straight on its
    /// floor (`body_line`). None where no such way joins them. A door's
    /// way and a stair's are the same search with other ends. Read as the
    /// map loads; a man in a battle reads `way_to`.
    pub fn way(&self, from: Vec3, to: Vec3, r: f32) -> Option<Vec<Vec3>> {
        let cells = self.way_cells(from, to, r)?;
        self.way_path(from, to, r, cells)
    }

    /// The cells of `way`'s search from `to`'s node back to `from`'s.
    fn way_cells(&self, from: Vec3, to: Vec3, r: f32) -> Option<Vec<(usize, usize)>> {
        use crate::town_fill::pick;
        let (start, goal) = (self.floor_node(from)?, self.floor_node(to)?);
        // A step enters only a node the body fits on: a goal it does not
        // fit on, other than the start, no way reaches.
        if goal != start && !self.node_fits(goal, r) {
            return None;
        }
        let h_of = |n: (usize, usize)| self.cell_floors(n.0 % self.nx, n.0 / self.nx).map_or(0.0, |fl| fl[n.1].h);
        let mut dist = Field::new();
        let mut heap = std::collections::BinaryHeap::new();
        dist.insert(start, (0.0, start));
        heap.push((std::cmp::Reverse(0u32), start));
        while let Some((std::cmp::Reverse(d), n)) = heap.pop() {
            let d = d as f32 / 1000.0;
            if dist.get(&n).is_some_and(|e| e.0 < d - 1e-3) {
                continue;
            }
            if n == goal {
                break;
            }
            let (ci, ck) = ((n.0 % self.nx) as isize, (n.0 / self.nx) as isize);
            let h = h_of(n);
            for (dx, dk) in AROUND {
                let (i2, k2) = (ci + dx, ck + dk);
                if i2 < 0 || k2 < 0 || i2 as usize >= self.nx || k2 as usize >= self.nz {
                    continue;
                }
                let j = k2 as usize * self.nx + i2 as usize;
                let Some(fl) = self.cell_floors(i2 as usize, k2 as usize) else { continue };
                let Some(g) = pick(fl, h) else { continue };
                if !steps(g.h, h) {
                    continue;
                }
                let slot = fl.iter().position(|x| std::ptr::eq(x, g)).expect("a picked floor is the cell's");
                if !self.node_fits((j, slot), r) {
                    continue;
                }
                // A step costs more near stone, so the way keeps off the
                // walls where it has room.
                let near = 1.0 + 0.5 * (1.0 - (fl[slot].sdf - r)).clamp(0.0, 1.0);
                let nd = d + FINE * ((dx * dx + dk * dk) as f32).sqrt() * near;
                if dist.get(&(j, slot)).is_none_or(|e| nd < e.0) {
                    dist.insert((j, slot), (nd, n));
                    heap.push((std::cmp::Reverse((nd * 1000.0) as u32), (j, slot)));
                }
            }
        }
        dist.get(&goal)?;
        let mut cells = vec![goal];
        while *cells.last().expect("the way has its goal") != start {
            cells.push(dist.get(cells.last().expect("the way has its goal")).expect("a reached node has its step").1);
        }
        Some(cells)
    }

    /// `way` from its search's cells on (from the goal's back to the
    /// start's): the path through their centres and its farthest points each
    /// walks to straight.
    fn way_path(&self, from: Vec3, to: Vec3, r: f32, mut cells: Vec<(usize, usize)>) -> Option<Vec<Vec3>> {
        cells.reverse();
        Some(std::iter::once(from).chain(self.legs(from, to, r, &cells)).collect())
    }

    /// The path from `from` through the nodes `cells` to `to`, as the
    /// points it is walked by: from each the farthest one a body of radius
    /// `r` walks to straight (`body_line`), `from` left out. Each is read
    /// as it is asked for.
    fn legs<'a>(&'a self, from: Vec3, to: Vec3, r: f32, cells: &[(usize, usize)]) -> impl Iterator<Item = Vec3> + use<'a> {
        let path: Vec<Vec3> = std::iter::once(from).chain(cells.iter().map(|&n| self.node_point(n))).chain(std::iter::once(to)).collect();
        let mut k = 0;
        std::iter::from_fn(move || {
            if k + 1 >= path.len() {
                return None;
            }
            k = (k + 2..path.len()).rev().find(|&j| self.body_line(path[k], path[j], r)).unwrap_or(k + 1);
            Some(path[k])
        })
    }

    /// `way` for a man in a battle: the points after `from`, each read as it
    /// is asked for. The floors are searched once per goal, from the goal
    /// back to every floor it is walked to from (`goal_field`), and each man
    /// reads his way there off that search. The way costs what `way`'s does;
    /// of two ways that cost the same it may be the other one.
    pub fn way_to(&self, from: Vec3, to: Vec3, r: f32) -> Option<impl Iterator<Item = Vec3> + use<'_>> {
        let cells = self.cells_to(from, to, r)?;
        Some(self.legs(from, to, r, &cells))
    }

    /// The cells of `way_to` from `from`'s node to `to`'s, in order.
    fn cells_to(&self, from: Vec3, to: Vec3, r: f32) -> Option<Vec<(usize, usize)>> {
        let (start, goal) = (self.floor_node(from)?, self.floor_node(to)?);
        let mut cells = vec![start];
        if start == goal {
            return Some(cells);
        }
        // No step enters a floor the body does not fit on.
        if !self.node_fits(goal, r) {
            return None;
        }
        let key = (goal.0, goal.1, r.to_bits());
        let known = self.goal_fields.0.read().unwrap().get(&key).cloned();
        let field = known.unwrap_or_else(|| {
            let f = std::sync::Arc::new(self.goal_field(goal, r));
            self.goal_fields.0.write().unwrap().entry(key).or_insert(f).clone()
        });
        let mut n = start;
        loop {
            let (d, at) = self.drum_slot(n)?;
            match field.next[d].get(at).copied().unwrap_or(NO_WAY) {
                NO_WAY => return None,
                AT_GOAL => return Some(cells),
                step => {
                    let (dx, dk) = AROUND[(step & 7) as usize];
                    let cell = (n.0 as isize + dk * self.nx as isize + dx) as usize;
                    n = (cell, (step >> 3) as usize);
                    cells.push(n);
                }
            }
        }
    }

    /// The node (a cell and its floor) a man at `p` with his feet at its
    /// height stands on, None off the drums' floors.
    fn floor_node(&self, p: Vec3) -> Option<(usize, usize)> {
        let i = self.index(p.x, p.z)?;
        let fl = self.cell_floors(i % self.nx, i / self.nx)?;
        let f = crate::town_fill::pick(fl, p.y)?;
        Some((i, fl.iter().position(|g| std::ptr::eq(g, f))?))
    }

    /// Whether a body of radius `r` fits on the node `n`: its floor is open
    /// and clear of stone by `r`.
    fn node_fits(&self, n: (usize, usize), r: f32) -> bool {
        self.cell_floors(n.0 % self.nx, n.0 / self.nx).is_some_and(|fl| fl[n.1].open() && fl[n.1].sdf >= r)
    }

    /// The drum the node `n` is in (an index into `drums`) and the node's
    /// place among its floors. None off the drums' floors.
    fn drum_slot(&self, n: (usize, usize)) -> Option<(usize, usize)> {
        if self.flags[n.0] & F_FLOORS == 0 {
            return None;
        }
        let (i, k) = (n.0 % self.nx, n.0 / self.nx);
        let j = self.block_drum[(k / BLOCK) * self.bx + i / BLOCK] as usize;
        let d = &self.drums[j];
        Some((j, ((k - d.k0) * d.w + i - d.i0) * 2 + n.1))
    }

    /// The search of `way` for a body of radius `r`, run backwards from the
    /// node `goal` over every floor a way to it starts on: the same steps at
    /// the same costs. A man may start on a floor his body does not fit on;
    /// no way leads over one.
    fn goal_field(&self, goal: (usize, usize), r: f32) -> GoalField {
        use crate::town_fill::pick;
        let mut next: Vec<Vec<u8>> = vec![Vec::new(); self.drums.len()];
        let mut dist: Vec<Vec<f32>> = vec![Vec::new(); self.drums.len()];
        let mut heap = std::collections::BinaryHeap::new();
        // A drum's floors get their entries when the search first comes to it.
        let mut reach = |n: (usize, usize), d: f32, step: u8| -> bool {
            let Some((j, at)) = self.drum_slot(n) else { return false };
            if next[j].is_empty() {
                let len = self.drums[j].cells.len() * 2;
                next[j] = vec![NO_WAY; len];
                dist[j] = vec![f32::INFINITY; len];
            }
            let nearer = d < dist[j][at];
            if nearer {
                dist[j][at] = d;
                next[j][at] = step;
            }
            nearer
        };
        // A node found again nearer is in the heap twice; its first time out
        // is its nearest.
        let mut done = std::collections::HashSet::new();
        reach(goal, 0.0, AT_GOAL);
        heap.push((std::cmp::Reverse(0.0f32.to_bits()), goal));
        while let Some((std::cmp::Reverse(bits), n)) = heap.pop() {
            if !done.insert(n) {
                continue;
            }
            let d = f32::from_bits(bits);
            let (ci, ck) = ((n.0 % self.nx) as isize, (n.0 / self.nx) as isize);
            let Some(here) = self.cell_floors(ci as usize, ck as usize) else { continue };
            let onto = &here[n.1];
            // The cost of the step onto this floor: more near stone, as in
            // `way_cells`.
            let near = 1.0 + 0.5 * (1.0 - (onto.sdf - r)).clamp(0.0, 1.0);
            for (a, (dx, dk)) in AROUND.into_iter().enumerate() {
                let (i2, k2) = (ci - dx, ck - dk);
                if i2 < 0 || k2 < 0 || i2 as usize >= self.nx || k2 as usize >= self.nz {
                    continue;
                }
                let Some(fl) = self.cell_floors(i2 as usize, k2 as usize) else { continue };
                for (slot, g) in fl.iter().enumerate() {
                    // A man on the floor `g` steps onto this one.
                    if !g.is_some() || !steps(onto.h, g.h) || !pick(here, g.h).is_some_and(|f| std::ptr::eq(f, onto)) {
                        continue;
                    }
                    let m = (k2 as usize * self.nx + i2 as usize, slot);
                    let nd = d + FINE * ((dx * dx + dk * dk) as f32).sqrt() * near;
                    if reach(m, nd, a as u8 | (n.1 as u8) << 3) && self.node_fits(m, r) {
                        heap.push((std::cmp::Reverse(nd.to_bits()), m));
                    }
                }
            }
        }
        GoalField { next }
    }

    /// How far in a drum a man whose feet are at `feet` stands at `(x, z)`
    /// (`Floor::along`), whether on a narrow way, and his floor's height
    /// there: None off the drums' floors a body walks.
    #[inline]
    pub fn along_at(&self, x: f32, z: f32, feet: f32) -> Option<(f32, bool, f32)> {
        let f = crate::town_fill::pick(self.floors(x, z)?, feet)?;
        f.along.is_finite().then_some((f.along, f.flags & crate::town_fill::FL_NARROW != 0, f.h))
    }

    /// The place at a battlement's gap a man at `p` with his feet at `feet`
    /// stands at (`Gap::stands`), if any: on a drum's roof one of its gaps',
    /// on the walk one of the walk's.
    pub fn gap_at(&self, p: Vec2, feet: f32) -> Option<&Gap> {
        if let Some(t) = self.towers.iter().find(|t| t.holds(p)) {
            return t.gaps.iter().find(|g| g.stands(p, feet));
        }
        let reach = 0.5 * crate::sim::soldier::ready_body();
        let from = self.walk_gaps.partition_point(|g| g.at.x < p.x - reach);
        self.walk_gaps[from..].iter().take_while(|g| g.at.x <= p.x + reach).find(|g| g.stands(p, feet))
    }

    /// The gap of a battlement whose place is nearest the point `p` on the
    /// floor at `feet`, if `p` lies nearer it than halfway to the gap next
    /// to it: on a drum's roof one of its gaps', on the walk one of the
    /// walk's. Every point of a battlement's row of gaps lies so near one
    /// of them, and a point past the row's end within the same distance.
    pub fn gap_near(&self, p: Vec2, feet: f32) -> Option<&Gap> {
        let half_to_next = |gaps: &[Gap], k: usize| {
            gaps.iter().enumerate().filter(|&(j, _)| j != k).map(|(_, o)| o.at.xz().distance(gaps[k].at.xz())).fold(f32::INFINITY, f32::min) * 0.5
        };
        let (gaps, k) = if let Some(t) = self.towers.iter().find(|t| t.holds(p)) {
            let k = (0..t.gaps.len()).min_by(|&a, &b| t.gaps[a].at.xz().distance_squared(p).total_cmp(&t.gaps[b].at.xz().distance_squared(p)))?;
            (&t.gaps[..], k)
        } else {
            let w = &self.walk_gaps;
            let j = w.partition_point(|g| g.at.x < p.x);
            let k = [j.wrapping_sub(1), j].into_iter().filter(|&k| k < w.len()).min_by(|&a, &b| w[a].at.xz().distance_squared(p).total_cmp(&w[b].at.xz().distance_squared(p)))?;
            // The walk's gaps go west to east: the next gap is a neighbour.
            let lo = k.saturating_sub(1);
            let hi = (k + 2).min(w.len());
            (&w[lo..hi], k - lo)
        };
        let g = &gaps[k];
        (steps(feet, g.at.y) && g.at.xz().distance(p) <= half_to_next(gaps, k)).then_some(g)
    }

    /// The gap a man whose place is `place` on the floor at `feet` steps
    /// to and shoots through: on a drum's roof the gap whose cover spot his
    /// place is (`DrumTower::cover_at`), else the gap nearest his place
    /// (`gap_near`).
    pub fn gap_of(&self, place: Vec2, feet: f32) -> Option<&Gap> {
        if let Some(g) = self.towers.iter().find(|t| t.holds(place)).and_then(|t| t.cover_at(place)) {
            return steps(feet, g.at.y).then_some(g);
        }
        self.gap_near(place, feet)
    }

    /// The places at the walk's battlement's gaps (`find_gaps`).
    pub fn walk_gaps(&self) -> &[Gap] {
        &self.walk_gaps
    }

    /// The drums with a way, as men climb them (`DrumTower`).
    pub fn towers(&self) -> &[DrumTower] {
        &self.towers
    }

    /// The search of `way` from `from` with no goal, over the cells `keep`
    /// lets in: per (cell, floor) node it reaches, its walking distance
    /// from `from` (steps near stone cost more, as in `way`) and the node
    /// it was reached from.
    fn field(&self, from: Vec3, r: f32, keep: impl Fn(Vec2) -> bool) -> Field {
        use crate::town_fill::pick;
        let mut dist = std::collections::HashMap::new();
        let Some(i) = self.index(from.x, from.z) else { return dist };
        let Some(fl) = self.cell_floors(i % self.nx, i / self.nx) else { return dist };
        let Some(f) = pick(fl, from.y) else { return dist };
        let start = (i, fl.iter().position(|g| std::ptr::eq(g, f)).expect("a picked floor is the cell's"));
        let mut heap = std::collections::BinaryHeap::new();
        dist.insert(start, (0.0, start));
        heap.push((std::cmp::Reverse(0u32), start));
        // The floor a body steps onto at cell (i, k) from a floor at `h`.
        let step_on = |i: isize, k: isize, h: f32| -> Option<(&crate::town_fill::Floor, usize)> {
            if i < 0 || k < 0 || i as usize >= self.nx || k as usize >= self.nz || !keep(self.cell_centre(i as usize, k as usize)) {
                return None;
            }
            let fl = self.cell_floors(i as usize, k as usize)?;
            let g = pick(fl, h)?;
            if !steps(g.h, h) || !g.open() || g.sdf < r {
                return None;
            }
            Some((g, fl.iter().position(|x| std::ptr::eq(x, g)).expect("a picked floor is the cell's")))
        };
        while let Some((std::cmp::Reverse(d), n)) = heap.pop() {
            let d = d as f32 / 1000.0;
            if dist.get(&n).is_some_and(|e| e.0 < d - 1e-3) {
                continue;
            }
            let (ci, ck) = ((n.0 % self.nx) as isize, (n.0 / self.nx) as isize);
            let h = self.cell_floors(ci as usize, ck as usize).map_or(0.0, |fl| fl[n.1].h);
            for (dx, dk) in AROUND {
                let (i2, k2) = (ci + dx, ck + dk);
                let Some((g, slot)) = step_on(i2, k2, h) else { continue };
                // A diagonal step cuts no corner the body does not fit.
                if dx != 0 && dk != 0 && (step_on(ci + dx, ck, h).is_none() || step_on(ci, ck + dk, h).is_none()) {
                    continue;
                }
                let near = 1.0 + 0.5 * (1.0 - (g.sdf - r)).clamp(0.0, 1.0);
                let nd = d + FINE * ((dx * dx + dk * dk) as f32).sqrt() * near;
                let j = (k2 as usize * self.nx + i2 as usize, slot);
                if dist.get(&j).is_none_or(|e| nd < e.0) {
                    dist.insert(j, (nd, n));
                    heap.push((std::cmp::Reverse((nd * 1000.0) as u32), j));
                }
            }
        }
        dist
    }

    /// The point of the node `n` (a cell and its floor): the cell's centre
    /// at the floor's height.
    fn node_point(&self, n: (usize, usize)) -> Vec3 {
        let (i, k) = (n.0 % self.nx, n.0 / self.nx);
        let c = self.cell_centre(i, k);
        Vec3::new(c.x, self.cell_floors(i, k).map_or(0.0, |fl| fl[n.1].h), c.y)
    }

    /// The node of `field` holding the point `p` on the floor at its
    /// height (within a step).
    fn node_of(&self, p: Vec3) -> Option<(usize, usize)> {
        let i = self.index(p.x, p.z)?;
        let fl = self.cell_floors(i % self.nx, i / self.nx)?;
        let f = crate::town_fill::pick(fl, p.y)?;
        steps(f.h, p.y).then(|| (i, fl.iter().position(|g| std::ptr::eq(g, f)).expect("a picked floor is the cell's")))
    }

    /// The way `field` found from its start to the node `n`, as points,
    /// simplified to where a body of radius `r` walking straight breaks
    /// (`body_line`), looking at most `reach` nodes past the last good one.
    fn field_way(&self, field: &Field, n: (usize, usize), r: f32, reach: usize) -> Vec<Vec3> {
        let mut cells = vec![n];
        while let Some(&(_, back)) = field.get(cells.last().expect("the way has its end")) {
            if back == *cells.last().expect("the way has its end") {
                break;
            }
            cells.push(back);
        }
        cells.reverse();
        let path: Vec<Vec3> = cells.iter().map(|&c| self.node_point(c)).collect();
        let mut out = vec![path[0]];
        let mut k = 0;
        while k + 1 < path.len() {
            let mut best = k + 1;
            for j in k + 2..path.len() {
                if self.body_line(path[k], path[j], r) {
                    best = j;
                } else if j > best + reach {
                    break;
                }
            }
            out.push(path[best]);
            k = best;
        }
        out
    }

    /// A body of radius `r` walks straight from `a` to `b` on the drums'
    /// floors: every tenth of a metre the floor at its feet, a step at a
    /// time from `a`'s, is open and clear of stone by `r`. Off the drums'
    /// floor cells the line is the other pieces' (`blocked`).
    pub fn body_line(&self, a: Vec3, b: Vec3, r: f32) -> bool {
        let n = (a.xz().distance(b.xz()) / 0.1).ceil().max(1.0) as usize;
        let mut feet = a.y;
        for k in 0..=n {
            let q = a.lerp(b, k as f32 / n as f32);
            match self.floors(q.x, q.z) {
                Some(fl) => {
                    let Some(f) = crate::town_fill::pick(fl, feet) else { return false };
                    if !f.open() || f.sdf < r || !steps(f.h, feet) {
                        return false;
                    }
                    feet = f.h;
                }
                None => {
                    if self.blocked(q.x, q.z) != Some(false) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// The cells along x and z.
    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        (self.nx, self.nz)
    }

    /// The centre of cell `(i, k)`.
    #[inline]
    pub fn cell_centre(&self, i: usize, k: usize) -> Vec2 {
        self.origin + (Vec2::new(i as f32, k as f32) + 0.5) * FINE
    }

    /// The grid's min corner.
    #[inline]
    pub fn origin(&self) -> Vec2 {
        self.origin
    }

    /// The stone column of the cell holding `(x, z)`: slice `s`, a quarter
    /// metre each over the drawn ground, in bit `s`. Nothing off the grid
    /// and away from the pieces.
    #[inline]
    pub fn column(&self, x: f32, z: f32) -> u64 {
        let Some(i) = self.index(x, z) else { return 0 };
        let (ci, ck) = (i % self.nx, i / self.nx);
        let b = (ck / BLOCK) * self.bx + ci / BLOCK;
        match self.col_base[b] {
            u32::MAX => 0,
            base => self.col[base as usize + (ck % BLOCK) * BLOCK + ci % BLOCK],
        }
    }

    /// The stone column of the cell `(i, k)`, and where its sub-samples'
    /// columns differ, theirs (`sub_base`).
    #[inline]
    fn cell_stone(&self, i: usize, k: usize) -> (u64, Option<&[u64; SUBS]>) {
        match self.col_base[(k / BLOCK) * self.bx + i / BLOCK] {
            u32::MAX => (0, None),
            base => {
                let j = base as usize + (k % BLOCK) * BLOCK + i % BLOCK;
                (self.col[j], (self.sub_base[j] != u32::MAX).then(|| &self.sub[self.sub_base[j] as usize]))
            }
        }
    }

    /// The stone along the flat line from `p` along `dir` (a unit vector),
    /// from `s0` to `s1` m along it: every fine cell it crosses in order,
    /// and in a cell the face of the stone crosses, every sub-sample's
    /// square of it the line crosses, so a slit narrower than a cell is
    /// open where the model has it open. `visit` gets the stretch of the
    /// line there (from, to), the cell's centre and the stone column there
    /// (slices over the drawn ground), and stops the walk by returning
    /// false, which this returns. Cells off the grid are passed over, and
    /// so is a cell the line passes over: `low` gives the lowest height the
    /// reader asks about over a stretch, and where that is over the cell's
    /// top (`col_tops`) the cell has nothing for him.
    pub fn walk_stone(
        &self,
        p: Vec2,
        dir: Vec2,
        s0: f32,
        s1: f32,
        low: impl Fn(f32, f32) -> f32,
        mut visit: impl FnMut(f32, f32, Vec2, u64) -> bool,
    ) -> bool {
        grid_walk(self.origin, FINE, p, dir, s0, s1, |i, k, a, b| {
            if i < 0 || k < 0 || i as usize >= self.nx || k as usize >= self.nz {
                return true;
            }
            let (i, k) = (i as usize, k as usize);
            let base = self.col_base[(k / BLOCK) * self.bx + i / BLOCK];
            if base != u32::MAX && low(a, b) > self.col_tops[base as usize + (k % BLOCK) * BLOCK + i % BLOCK] + TOP_SLACK {
                return true;
            }
            let centre = self.cell_centre(i, k);
            match self.cell_stone(i, k) {
                (c, None) => visit(a, b, centre, c),
                (_, Some(subs)) => grid_walk(centre - Vec2::splat(FINE * 0.5), crate::town_fill::SUB_M, p, dir, a, b, |si, sk, sa, sb| {
                    let last = SUB as i64 - 1;
                    visit(sa, sb, centre, subs[sk.clamp(0, last) as usize * SUB + si.clamp(0, last) as usize])
                }),
            }
        })
    }

    /// Whether a line whose reader asks about no height under `low` in the
    /// block of cells (`BLOCK`) holding `p` passes over every cell of it:
    /// `walk_stone` would visit none there. False off the grid and in a
    /// block with no columns.
    #[inline]
    pub fn passes_over(&self, p: Vec2, low: f32) -> bool {
        self.index(p.x, p.y).is_some_and(|_| {
            let b = ((p - self.origin) / (FINE * BLOCK as f32)).floor();
            low > self.block_tops[b.y as usize * self.bx + b.x as usize] + TOP_SLACK
        })
    }

    /// The stone column at `(x, z)` read as fine as the stone is held: the
    /// sub-sample's where the cell's sub-samples differ, else the cell's.
    pub fn column_at(&self, x: f32, z: f32) -> u64 {
        let Some(i) = self.index(x, z) else { return 0 };
        let (ci, ck) = (i % self.nx, i / self.nx);
        match self.cell_stone(ci, ck) {
            (c, None) => c,
            (_, Some(subs)) => {
                let corner = self.cell_centre(ci, ck) - Vec2::splat(FINE * 0.5);
                let g = ((Vec2::new(x, z) - corner) / crate::town_fill::SUB_M).floor();
                let last = (SUB - 1) as f32;
                subs[g.y.clamp(0.0, last) as usize * SUB + g.x.clamp(0.0, last) as usize]
            }
        }
    }

    /// How far along `dir` (a unit vector) from `p` the line leaves the
    /// block of cells (`BLOCK`) holding `p`.
    pub fn block_exit(&self, p: Vec2, dir: Vec2) -> f32 {
        let size = FINE * BLOCK as f32;
        let g = ((p - self.origin) / size).floor();
        let out = |q: f32, d: f32, o: f32, b: f32| {
            if d.abs() < 1e-9 { f32::INFINITY } else { (o + (b + if d > 0.0 { 1.0 } else { 0.0 }) * size - q) / d }
        };
        out(p.x, dir.x, self.origin.x, g.x).min(out(p.y, dir.y, self.origin.y, g.y)).max(0.0)
    }

    /// Whether `(x, z)` is on a piece's solid part (false off the grid).
    #[inline]
    pub fn solid(&self, x: f32, z: f32) -> bool {
        self.index(x, z).is_some_and(|i| self.flags[i] & F_SOLID != 0)
    }

    /// On the grid: the height the pieces add over the drawn ground at
    /// `(x, z)`, nothing off them: a floor's height on a clear cell, the
    /// top of the solid part on a solid one (`Piece::top`), and on a drum's
    /// cell the drum's top, the ground seen from above. A man there reads
    /// the floor at his own feet (terrain.rs `floor_at`).
    #[inline]
    pub fn raise(&self, x: f32, z: f32) -> Option<f32> {
        let i = self.index(x, z)?;
        if self.flags[i] & F_FLOORS != 0 {
            return Some(crate::town_fill::col_top(self.column(x, z)));
        }
        let k = self.piece[i];
        Some(if k == NO_PIECE {
            0.0
        } else if self.flags[i] & F_SOLID != 0 {
            self.pieces[k as usize].top(Vec2::new(x, z))
        } else {
            self.pieces[k as usize].raise_clamped(Vec2::new(x, z))
        })
    }

    /// On the grid: the rise per metre the pieces add at `(x, z)`, as a
    /// world vector: the stair's flight, nothing elsewhere.
    #[inline]
    pub fn rise(&self, x: f32, z: f32) -> Option<Vec2> {
        let i = self.index(x, z)?;
        let k = self.piece[i];
        Some(if k == NO_PIECE || self.flags[i] & (F_SOLID | F_FLOORS) != 0 {
            Vec2::ZERO
        } else {
            self.pieces[k as usize].rise(Vec2::new(x, z))
        })
    }

    /// On the grid: None where `p` is blocked, else how far a straight
    /// line from `p` may step before it can meet a blocked cell (its
    /// cell's clearance less a cell's diagonal, at least a quarter cell).
    #[inline]
    pub fn line_step(&self, p: Vec2) -> Option<Option<f32>> {
        let i = self.index(p.x, p.y)?;
        Some((self.flags[i] & F_BLOCKED == 0).then(|| (self.clear[i] - FINE * std::f32::consts::SQRT_2).max(FINE * 0.25)))
    }

    /// Whether the box from `lo` to `hi` reaches onto the grid.
    #[inline]
    pub fn meets(&self, lo: Vec2, hi: Vec2) -> bool {
        let end = self.origin + Vec2::new(self.nx as f32, self.nz as f32) * FINE;
        hi.x >= self.origin.x && hi.y >= self.origin.y && lo.x < end.x && lo.y < end.y
    }

    /// Whether a drum's floors (`floors`) reach into a block of cells the
    /// box from `lo` to `hi` (on the grid, narrower than a block) reaches
    /// into.
    #[inline]
    fn drum_near(&self, lo: Vec2, hi: Vec2) -> bool {
        let size = FINE * BLOCK as f32;
        let block = |p: Vec2| {
            let b = ((p - self.origin) / size).floor();
            (b.x as usize).min(self.bx - 1) + (b.y as usize).min(self.bz - 1) * self.bx
        };
        [lo, hi, Vec2::new(lo.x, hi.y), Vec2::new(hi.x, lo.y)].iter().any(|&p| self.block_drum[block(p)] != NO_DRUM)
    }

    /// The blocked cells that reach into the square of half-side `r` round
    /// `c`, each given to `f` as its two corners and whether it is a drum's
    /// floor cell read at `feet`: what a body of radius `r` at `c` can touch
    /// (`Terrain::body_touch`). A cell on the grid is blocked by its own
    /// flag; with `feet` given, a drum's floor cell is blocked where the man
    /// whose feet are there may not stand on it (`blocked_on`). Where the
    /// square reaches past the grid's edge the cells are continued there,
    /// and `off_grid` tells whether the one with the given centre is
    /// blocked. With the square on the grid, the clearance of `c`'s cell
    /// over `r` and a cell's diagonal, and no drum's floor cell to read at
    /// `feet` near, nothing is read.
    #[inline]
    pub fn blocked_cells(&self, c: Vec2, r: f32, feet: Option<f32>, off_grid: impl Fn(Vec2) -> bool, mut f: impl FnMut(Vec2, Vec2, bool)) {
        let (lo, hi) = (c - Vec2::splat(r), c + Vec2::splat(r));
        if self.index(lo.x, lo.y).is_some()
            && self.index(hi.x, hi.y).is_some()
            && self.index(c.x, c.y).is_some_and(|i| self.clear[i] - FINE * std::f32::consts::SQRT_2 >= r)
            && (feet.is_none() || !self.drum_near(lo, hi))
        {
            return;
        }
        let (a, b) = (((lo - self.origin) / FINE).floor(), ((hi - self.origin) / FINE).floor());
        for k in a.y as i64..=b.y as i64 {
            for i in a.x as i64..=b.x as i64 {
                let corner = self.origin + Vec2::new(i as f32, k as f32) * FINE;
                let on = i >= 0 && k >= 0 && (i as usize) < self.nx && (k as usize) < self.nz;
                let (blocked, floor) = if on {
                    let at = k as usize * self.nx + i as usize;
                    match feet {
                        Some(feet) if self.flags[at] & F_FLOORS != 0 => {
                            let floors = self.cell_floors(i as usize, k as usize).expect("a floor cell has floors");
                            (crate::town_fill::pick(floors, feet).is_none_or(|fl| !fl.open()), true)
                        }
                        _ => (self.flags[at] & F_BLOCKED != 0, false),
                    }
                } else {
                    (off_grid(corner + Vec2::splat(0.5 * FINE)), false)
                };
                if blocked {
                    f(corner, corner + Vec2::splat(FINE), floor);
                }
            }
        }
    }

    /// Whether a drum's floor cell (`floors`) lies in the box from `lo` to
    /// `hi`.
    #[inline]
    pub fn floors_in(&self, lo: Vec2, hi: Vec2) -> bool {
        if !self.meets(lo, hi) || !self.drum_near(lo, hi) {
            return false;
        }
        let (a, b) = (((lo - self.origin) / FINE).floor(), ((hi - self.origin) / FINE).floor());
        let (i0, k0) = (a.x.max(0.0) as usize, a.y.max(0.0) as usize);
        let (i1, k1) = ((b.x as usize).min(self.nx - 1), (b.y as usize).min(self.nz - 1));
        (k0..=k1).any(|k| (i0..=i1).any(|i| self.flags[k * self.nx + i] & F_FLOORS != 0))
    }

    /// The floor a man whose feet are at `feet` stands on in the drum cell
    /// `(i, k)`: the cell's floor at his feet (town_fill.rs `pick`) where it
    /// is within a step of them and no closed ledge. None elsewhere.
    #[inline]
    pub fn floor_of(&self, i: usize, k: usize, feet: f32) -> Option<&crate::town_fill::Floor> {
        let fl = crate::town_fill::pick(self.cell_floors(i, k)?, feet)?;
        (crate::town_fill::steps(fl.h, feet) && fl.flags & crate::town_fill::FL_LEDGE == 0).then_some(fl)
    }

    /// How far from `p` the stone and drops of the floors a man whose feet
    /// are at `feet` stands on lie, as those floors' cells read them: the
    /// least, over the drum cells round `p` with a floor of his
    /// (`floor_of`), of the way to the cell's centre and on from it to its
    /// stone (`Floor::sdf`). `cap` where that is `cap` or more. Off the
    /// drums' cells this carries their floors' distance out onto the
    /// ground beside them (the walk outside a door).
    pub fn floor_cone(&self, p: Vec2, feet: f32, cap: f32) -> f32 {
        let (a, b) = (((p - Vec2::splat(cap) - self.origin) / FINE).floor(), ((p + Vec2::splat(cap) - self.origin) / FINE).floor());
        let (i0, k0) = (a.x.max(0.0) as usize, a.y.max(0.0) as usize);
        let (i1, k1) = ((b.x.max(0.0) as usize).min(self.nx - 1), (b.y.max(0.0) as usize).min(self.nz - 1));
        let mut best = cap;
        for k in k0..=k1 {
            for i in i0..=i1 {
                if self.flags[k * self.nx + i] & F_FLOORS == 0 {
                    continue;
                }
                let Some(fl) = self.floor_of(i, k, feet) else { continue };
                best = best.min(p.distance(self.cell_centre(i, k)) + fl.sdf);
            }
        }
        best
    }
}

/// The square cells of side `size` from `origin` that the flat line from
/// `p` along `dir` (a unit vector) crosses from `s0` to `s1` m along it, in
/// order: `f` gets each cell's column and row and the stretch of the line
/// in it (from, to), and stops the walk by returning false, which this
/// returns. A line that only touches a cell's corner passes it by; with
/// `s1` at `s0`, the cell holding that point.
fn grid_walk(origin: Vec2, size: f32, p: Vec2, dir: Vec2, s0: f32, s1: f32, mut f: impl FnMut(i64, i64, f32, f32) -> bool) -> bool {
    let q = p + dir * s0;
    let g = (q - origin) / size;
    let (mut i, mut k) = (g.x.floor() as i64, g.y.floor() as i64);
    if s1 <= s0 {
        return f(i, k, s0, s0);
    }
    // Per axis: where along the line it meets the cell's next edge, the
    // stretch between edges and the way the index goes.
    let axis = |d: f32, c: i64, o: f32, q: f32| {
        if d.abs() < 1e-9 {
            (f32::INFINITY, f32::INFINITY, 0)
        } else {
            let edge = o + (c + i64::from(d > 0.0)) as f32 * size;
            (s0 + (edge - q) / d, size / d.abs(), if d > 0.0 { 1 } else { -1 })
        }
    };
    let (mut nx, dx, sx) = axis(dir.x, i, origin.x, q.x);
    let (mut nz, dz, sz) = axis(dir.y, k, origin.y, q.y);
    let mut a = s0;
    loop {
        let b = nx.min(nz).min(s1);
        if b > a + 1e-6 && !f(i, k, a, b) {
            return false;
        }
        if b >= s1 {
            return true;
        }
        a = a.max(b);
        if nx < nz {
            nx += dx;
            i += sx;
        } else {
            nz += dz;
            k += sz;
        }
    }
}

/// `FineGround::col_tops` of `fine`, whose columns are laid.
fn column_tops(fine: &FineGround, ground: &impl Fn(Vec2) -> f32) -> Vec<f32> {
    let mut tops = vec![0.0f32; fine.col.len()];
    for (b, &base) in fine.col_base.iter().enumerate().filter(|(_, b)| **b != u32::MAX) {
        for c in 0..BLOCK * BLOCK {
            let (i, k) = (b % fine.bx * BLOCK + c % BLOCK, b / fine.bx * BLOCK + c / BLOCK);
            let j = base as usize + c;
            let subs = if fine.sub_base[j] == u32::MAX { 0 } else { fine.sub[fine.sub_base[j] as usize].iter().fold(0, |a, &c| a | c) };
            tops[j] = ground(fine.cell_centre(i, k)) + crate::town_fill::col_top(fine.col[j] | subs);
        }
    }
    tops
}

/// The fine ground over `pieces` (`FineGround`). `ground` is the drawn
/// ground's height at a point and `natural_blocked` its step rule there,
/// for the cells off the pieces.
pub fn fine_ground(
    pieces: &[Piece],
    models: &crate::town_fill::Models,
    ground: impl Fn(Vec2) -> f32,
    natural_blocked: impl Fn(Vec2) -> bool,
) -> FineGround {
    // The pieces' bounds and two vertex cells more on every side. The
    // vertex grid's piece rules (`sim_ground`) block a vertex up to a cell
    // past a piece's bounds, and a point reads its nearest vertex, so off
    // this grid such a vertex's square would block ground up to a cell
    // and a half out: past an end tower's tip, the grass beside its
    // passage's cliff. On the grid a cell is decided by its own rules. The
    // stair's return rail, a metre past the stair's bounds, is on it too.
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for p in pieces {
        let (a, b) = p.bounds();
        lo = lo.min(a);
        hi = hi.max(b);
    }
    let margin = 2.0 * CELL;
    let origin = lo - Vec2::splat(margin);
    let (nx, nz) =
        (((hi.x - origin.x + margin) / FINE).ceil() as usize, ((hi.y - origin.y + margin) / FINE).ceil() as usize);
    let centre = |i: usize, k: usize| origin + (Vec2::new(i as f32, k as f32) + 0.5) * FINE;
    // The pieces near each 4 m block of cells, so a cell asks a few.
    let (bx, bz) = (nx.div_ceil(BLOCK), nz.div_ceil(BLOCK));
    let mut near: Vec<Vec<u16>> = vec![Vec::new(); bx * bz];
    for (k, p) in pieces.iter().enumerate() {
        let (a, b) = p.bounds();
        let (a, b) = (a - Vec2::splat(1.0 + FINE), b + Vec2::splat(1.0 + FINE));
        let to = |v: Vec2| (((v - origin) / (FINE * BLOCK as f32)).max(Vec2::ZERO)).floor();
        let (ia, ib) = (to(a), to(b));
        for zb in ia.y as usize..=(ib.y as usize).min(bz - 1) {
            for xb in ia.x as usize..=(ib.x as usize).min(bx - 1) {
                near[zb * bx + xb].push(k as u16);
            }
        }
    }
    let by_piece: Vec<bool> = near.iter().map(|n| !n.is_empty()).collect();
    let t0 = std::time::Instant::now();
    // Each cell's stone column near the pieces, the union of the models'.
    let mut col_base = vec![u32::MAX; bx * bz];
    let mut col = Vec::new();
    let (mut sub_base, mut sub) = (Vec::new(), Vec::new());
    for (b, list) in near.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        col_base[b] = col.len() as u32;
        let (xb, zb) = (b % bx, b / bx);
        for dk in 0..BLOCK {
            for di in 0..BLOCK {
                let c = centre(xb * BLOCK + di, zb * BLOCK + dk);
                col.push(list.iter().fold(0, |acc, &j| {
                    let p = &pieces[j as usize];
                    acc | models.of(p.kind).col_at(p.local_point(c))
                }));
                let corner = c - Vec2::splat(FINE * 0.5);
                let subs: [u64; SUBS] = std::array::from_fn(|q| {
                    let at = corner + (Vec2::new((q % SUB) as f32, (q / SUB) as f32) + 0.5) * crate::town_fill::SUB_M;
                    list.iter().fold(0, |acc, &j| {
                        let p = &pieces[j as usize];
                        acc | models.of(p.kind).sub_col_at(p.local_point(at))
                    })
                });
                if subs.iter().all(|&v| v == subs[0]) {
                    sub_base.push(u32::MAX);
                } else {
                    sub_base.push(sub.len() as u32);
                    sub.push(subs);
                }
            }
        }
    }
    // Each drum's floors, from its model and the curtain units' ends over
    // its rim.
    let near_of = |p: Vec2| {
        let g = ((p - origin) / (FINE * BLOCK as f32)).floor();
        let (xb, zb) = ((g.x.max(0.0) as usize).min(bx - 1), (g.y.max(0.0) as usize).min(bz - 1));
        near[zb * bx + xb].clone()
    };
    let tallest = crate::unit_types::tallest();
    let mut drums: Vec<crate::town_fill::PieceFloors> = Vec::new();
    let mut block_drum = vec![NO_DRUM; bx * bz];
    let mut piece = vec![NO_PIECE; nx * nz];
    let mut flags = vec![0u8; nx * nz];
    let mut crowded = 0;
    for (k, p) in pieces.iter().enumerate() {
        if !p.is_drum() {
            continue;
        }
        let (d, n) = crate::town_fill::piece_floors(models, pieces, k, origin, &near_of, tallest, ground(p.pos));
        crowded += n;
        for ck in 0..d.d {
            for ci in 0..d.w {
                let (i, kk) = (d.i0 + ci, d.k0 + ck);
                block_drum[(kk / BLOCK) * bx + i / BLOCK] = drums.len() as u8;
                if d.model[ck * d.w + ci] {
                    flags[kk * nx + i] |= F_FLOORS;
                }
            }
        }
        drums.push(d);
    }
    // The floors of the drum cell (i, k), None off the drums' models.
    let floors_of = |drums: &[crate::town_fill::PieceFloors], flags: &[u8], i: usize, k: usize| {
        (flags[k * nx + i] & F_FLOORS != 0).then(|| {
            let d = &drums[block_drum[(k / BLOCK) * bx + i / BLOCK] as usize];
            d.cells[(k - d.k0) * d.w + i - d.i0]
        })
    };
    // The step rule per floor on the drums: a floor is blocked where a
    // 4-neighbour has no floor within a step of it but a lower one, a drop.
    // A neighbour whose floors all lie higher is stone, which stops the
    // body (`sdf`), not a cliff.
    let around = |i: usize, k: usize| {
        let mut out = [None; 4];
        if i > 0 {
            out[0] = Some((i - 1, k));
        }
        if i + 1 < nx {
            out[1] = Some((i + 1, k));
        }
        if k > 0 {
            out[2] = Some((i, k - 1));
        }
        if k + 1 < nz {
            out[3] = Some((i, k + 1));
        }
        out
    };
    // The height a man at `feet` stands at on cell (i, k), None where
    // stone stands there (no floor he steps onto, a solid part). Off the
    // drums' floor cells a cell is what the other pieces make it.
    let stand = |drums: &[crate::town_fill::PieceFloors], i: usize, k: usize, feet: f32| -> Option<f32> {
        match floors_of(drums, &flags, i, k) {
            Some(fl) => crate::town_fill::pick(&fl, feet).filter(|g| g.flags & crate::town_fill::FL_STAND != 0).map(|g| g.h),
            None => {
                let c = centre(i, k);
                let (mut solid, mut clear) = (false, None::<f32>);
                for &j in &near[(k / BLOCK) * bx + i / BLOCK] {
                    let p = &pieces[j as usize];
                    match p.surface(c) {
                        Some(Surface::Solid) => solid = true,
                        Some(Surface::Clear) => clear = Some(clear.map_or(p.raise_clamped(c), |h| h.max(p.raise_clamped(c)))),
                        None => {}
                    }
                }
                (!solid).then(|| ground(c) + clear.unwrap_or(0.0)).filter(|&h| !over_a_step(h, feet))
            }
        }
    };
    let mut blocked_floors = Vec::new();
    for (di, d) in drums.iter().enumerate() {
        for ck in 0..d.d {
            for ci in 0..d.w {
                let (i, k) = (d.i0 + ci, d.k0 + ck);
                for (slot, f) in d.cells[ck * d.w + ci].iter().enumerate().filter(|(_, f)| f.is_some()) {
                    let falls = around(i, k).iter().flatten().any(|&(i2, k2)| stand(&drums, i2, k2, f.h).is_some_and(|g| over_a_step(f.h, g)));
                    if falls {
                        blocked_floors.push((di, ck * d.w + ci, slot));
                    }
                }
            }
        }
    }
    for &(di, c, slot) in &blocked_floors {
        drums[di].cells[c][slot].flags |= crate::town_fill::FL_BLOCKED;
    }
    // Each cell's piece and what it is at the walk's height: on a drum's
    // cell its floor within a step of the walk, else its top floor, solid.
    let mut raise = vec![0.0f32; nx * nz];
    for k in 0..nz {
        for i in 0..nx {
            let c = centre(i, k);
            let at = k * nx + i;
            // The highest solid part and the highest clear surface there.
            let (mut solid, mut clear) = (None::<(f32, u16)>, None::<(f32, u16)>);
            for &j in &near[(k / BLOCK) * bx + i / BLOCK] {
                let p = &pieces[j as usize];
                let (h, surface) = if p.is_drum() {
                    let Some(floors) = floors_of(&drums, &flags, i, k) else { continue };
                    if drums[block_drum[(k / BLOCK) * bx + i / BLOCK] as usize].piece != j {
                        continue;
                    }
                    let base = ground(p.pos);
                    let walk = floors.iter().rev().find(|f| f.open() && steps(f.h, base + WALK));
                    match walk {
                        Some(f) => (f.h - base, Surface::Clear),
                        None => (floors.iter().filter(|f| f.is_some()).map(|f| f.h - base).fold(0.0, f32::max), Surface::Solid),
                    }
                } else {
                    match p.surface(c) {
                        Some(s) => (p.raise_clamped(c), s),
                        None => continue,
                    }
                };
                let best = |b: Option<(f32, u16)>| if b.is_none_or(|(bh, _)| h > bh) { Some((h, j)) } else { b };
                match surface {
                    Surface::Solid => solid = best(solid),
                    Surface::Clear => clear = best(clear),
                }
            }
            if let Some((h, j)) = solid {
                piece[at] = j;
                flags[at] |= F_SOLID | F_BLOCKED;
                raise[at] = h;
            } else if let Some((h, j)) = clear {
                piece[at] = j;
                raise[at] = h;
            } else if natural_blocked(c) {
                flags[at] |= F_BLOCKED;
            }
        }
    }
    // A cliff between two cells a man could stand on blocks both: the side
    // of the flight's top beside the landing, an end tower's door onto air.
    let height = |i: usize, k: usize| ground(centre(i, k)) + raise[k * nx + i];
    let mut drop = vec![false; nx * nz];
    for k in 0..nz {
        for i in 0..nx {
            if flags[k * nx + i] & F_SOLID != 0 {
                continue;
            }
            let h = height(i, k);
            let mut look = |i2: usize, k2: usize| {
                if flags[k2 * nx + i2] & F_SOLID == 0 && !steps(height(i2, k2), h) {
                    drop[k * nx + i] = true;
                }
            };
            if i > 0 {
                look(i - 1, k);
            }
            if i + 1 < nx {
                look(i + 1, k);
            }
            if k > 0 {
                look(i, k - 1);
            }
            if k + 1 < nz {
                look(i, k + 1);
            }
        }
    }
    for (f, d) in flags.iter_mut().zip(&drop) {
        if *d {
            *f |= F_BLOCKED;
        }
    }
    let open: Vec<bool> = flags.iter().map(|f| f & F_BLOCKED == 0).collect();
    let clear = crate::nav::clearance(&open, nx, nz, FINE, CLEAR_CAP);
    // Each floor's clearance: the distance to the nearest cell with no
    // floor a man stands on within a step of it, up to `FLOOR_CLEAR_CAP`.
    let reach = (FLOOR_CLEAR_CAP / FINE).ceil() as isize;
    let open_at = |drums: &[crate::town_fill::PieceFloors], i: usize, k: usize, h: f32| match floors_of(drums, &flags, i, k) {
        Some(fl) => crate::town_fill::pick(&fl, h).is_some_and(|g| g.open() && steps(g.h, h)),
        None => flags[k * nx + i] & F_BLOCKED == 0 && steps(height(i, k), h),
    };
    let mut clears = Vec::new();
    for (di, d) in drums.iter().enumerate() {
        for ck in 0..d.d {
            for ci in 0..d.w {
                let (i, k) = ((d.i0 + ci) as isize, (d.k0 + ck) as isize);
                for (slot, f) in d.cells[ck * d.w + ci].iter().enumerate().filter(|(_, f)| f.is_some()) {
                    let mut best = FLOOR_CLEAR_CAP * FLOOR_CLEAR_CAP;
                    for dk in -reach..=reach {
                        for dx in -reach..=reach {
                            let dd = ((dx * dx + dk * dk) as f32) * FINE * FINE;
                            let (i2, k2) = (i + dx, k + dk);
                            if dd >= best || i2 < 0 || k2 < 0 || i2 as usize >= nx || k2 as usize >= nz {
                                continue;
                            }
                            if !open_at(&drums, i2 as usize, k2 as usize, f.h) {
                                best = dd;
                            }
                        }
                    }
                    clears.push((di, ck * d.w + ci, slot, best.sqrt()));
                }
            }
        }
    }
    for &(di, c, slot, v) in &clears {
        drums[di].cells[c][slot].clear = v;
    }
    let floor_cells = flags.iter().filter(|f| *f & F_FLOORS != 0).count();
    bevy::log::info!(
        "[terrain] model floors: {floor_cells} cells on {} drums ({crowded} with more than two floors, the lowest two kept), \
         {:.2} MB, stone columns {:.2} MB ({} cells read finer, {:.2} MB), in {:.0} ms",
        drums.len(),
        drums.iter().map(|d| d.bytes()).sum::<usize>() as f32 / 1e6,
        col.len() as f32 * 8.0 / 1e6,
        sub.len(),
        (sub_base.len() * 4 + sub.len() * SUBS * 8) as f32 / 1e6,
        t0.elapsed().as_secs_f32() * 1000.0
    );
    let mut fine = FineGround {
        origin,
        nx,
        nz,
        piece,
        flags,
        clear,
        pieces: pieces.to_vec(),
        by_piece,
        bx,
        bz,
        drums,
        block_drum,
        col_base,
        col,
        col_tops: Vec::new(),
        block_tops: Vec::new(),
        sub_base,
        sub,
        ways: Vec::new(),
        towers: Vec::new(),
        walk_gaps: Vec::new(),
        goal_fields: GoalFields::default(),
    };
    fine.col_tops = column_tops(&fine, &ground);
    fine.block_tops = fine
        .col_base
        .iter()
        .map(|&base| match base {
            u32::MAX => f32::INFINITY,
            base => fine.col_tops[base as usize..base as usize + BLOCK * BLOCK].iter().copied().fold(f32::NEG_INFINITY, f32::max),
        })
        .collect();
    let t1 = std::time::Instant::now();
    fine.ways = drum_ways(&fine, pieces, &ground);
    let entrances = drum_entrances(&fine, pieces, &ground);
    fine.towers = drum_towers(&fine, &entrances);
    mark_ledges(&mut fine);
    find_loops(&mut fine, models, pieces);
    find_gaps(&mut fine, models, pieces, &ground);
    mark_narrow(&mut fine);
    find_wait_spots(&mut fine);
    for t in &fine.towers {
        let len = |s: &[Vec3]| s.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>();
        bevy::log::info!(
            "[terrain] drum at ({:.0}, {:.0}): stair from the walk at {:.2} to the roof at {:.2}, head ({:.2}, {:.2}), \
             {} and {} points, {:.1} and {:.1} m from the doors; {} roof places",
            t.centre.x,
            t.centre.y,
            t.walk,
            t.roof,
            t.head().x,
            t.head().z,
            t.stairs[0].len(),
            t.stairs[1].len(),
            len(&t.stairs[0]),
            len(&t.stairs[1]),
            t.roof_places.len()
        );
    }
    for w in &fine.ways {
        bevy::log::info!(
            "[terrain] drum at ({:.0}, {:.0}): way door to door {:.1} m, {} points, narrowest {:.2} m wall to wall",
            w.centre.x,
            w.centre.y,
            w.length(),
            w.points.len(),
            w.narrowest(&fine)
        );
    }
    bevy::log::info!("[terrain] drum ways in {:.0} ms", t1.elapsed().as_secs_f32() * 1000.0);
    fine
}

/// The drums' discs of a placed piece in the model's frame: its centre's
/// x along the wall and its radius. A tower is one drum, the gatehouse two
/// with its bridge between them.
fn drum_discs(kind: Kind) -> &'static [(f32, f32)] {
    match kind {
        Kind::Tower => &[(0.0, TOWER_R)],
        Kind::Gatehouse => &[(-GATE_DRUM_X, GATE_DRUM_R), (GATE_DRUM_X, GATE_DRUM_R)],
        _ => &[],
    }
}

/// The drums' discs of the map `kind` on the ground: each centre and
/// radius.
pub fn drum_discs_on(kind: MapKind) -> Vec<(Vec2, f32)> {
    let mut out = Vec::new();
    for p in pieces(kind).iter().filter(|p| p.is_drum()) {
        let (c, s) = p.rot();
        for &(cx, r) in drum_discs(p.kind) {
            out.push((p.pos + Vec2::new(cx * c, -cx * s), r));
        }
    }
    out
}

/// Each drum's way from one door to the other at the walk's height
/// (`FineGround::way`), for the body the contact uses: its ends are the
/// doors' mouths on the drum's rim, the search runs between the doors'
/// middles half a metre in from it.
fn drum_ways(fine: &FineGround, pieces: &[Piece], ground: &impl Fn(Vec2) -> f32) -> Vec<DrumWay> {
    let r = crate::sim::soldier::ready_body() * 0.5;
    let mut out = Vec::new();
    for p in pieces.iter().filter(|p| p.is_drum()) {
        let (c, s) = p.rot();
        let world = |l: Vec2| p.pos + Vec2::new(l.x * c + l.y * s, -l.x * s + l.y * c);
        let walk = ground(p.pos) + WALK;
        for &(cx, rad) in drum_discs(p.kind) {
            let at = |dx: f32| {
                let q = world(Vec2::new(cx + dx, 0.0));
                Vec3::new(q.x, walk, q.y)
            };
            // A door onto air (an end tower's outer one) leads nowhere: a
            // drum has a way only where both doors open onto a piece's walk.
            if !onto_walk(fine, at(-(rad + 0.6)), walk) || !onto_walk(fine, at(rad + 0.6), walk) {
                continue;
            }
            let Some(inner) = fine.way(at(-(rad - 0.5)), at(rad - 0.5), r) else {
                bevy::log::warn!("[terrain] no way through the drum at {}", world(Vec2::new(cx, 0.0)));
                continue;
            };
            let mut points = vec![at(-rad)];
            points.extend(inner);
            points.push(at(rad));
            out.push(DrumWay { centre: world(Vec2::new(cx, 0.0)), radius: rad, points });
        }
    }
    out
}

/// A drum's doors that lead somewhere: its disc, and for each door that
/// joins a floor outside (a piece's walk) the door's mouth on the rim and
/// a point half a metre inside it. A door onto a drop (an end tower's
/// outer one) is no entrance. The doors in the order of the drum's way
/// where it has one.
struct Entrance {
    centre: Vec2,
    radius: f32,
    doors: Vec<(Vec3, Vec3)>,
}

/// Every drum's entrances (`Entrance`), the drums with a way first in the
/// order of `fine.ways`, then those with one door that leads somewhere.
fn drum_entrances(fine: &FineGround, pieces: &[Piece], ground: &impl Fn(Vec2) -> f32) -> Vec<Entrance> {
    let mut out: Vec<Entrance> = fine
        .ways
        .iter()
        .map(|w| {
            let n = w.points.len();
            Entrance { centre: w.centre, radius: w.radius, doors: vec![(w.points[0], w.points[1]), (w.points[n - 1], w.points[n - 2])] }
        })
        .collect();
    for p in pieces.iter().filter(|p| p.is_drum()) {
        let (c, s) = p.rot();
        let world = |l: Vec2| p.pos + Vec2::new(l.x * c + l.y * s, -l.x * s + l.y * c);
        let walk = ground(p.pos) + WALK;
        for &(cx, rad) in drum_discs(p.kind) {
            let centre = world(Vec2::new(cx, 0.0));
            if out.iter().any(|e| e.centre.distance(centre) < 0.1) {
                continue;
            }
            let at = |dx: f32| {
                let q = world(Vec2::new(cx + dx, 0.0));
                Vec3::new(q.x, walk, q.y)
            };
            let doors: Vec<(Vec3, Vec3)> = [-1.0f32, 1.0]
                .into_iter()
                .filter(|&side| onto_walk(fine, at(side * (rad + 0.6)), walk))
                .map(|side| (at(side * rad), at(side * (rad - 0.5))))
                .collect();
            if !doors.is_empty() {
                out.push(Entrance { centre, radius: rad, doors });
            }
        }
    }
    out
}

/// The point `q` (at the walk's height `walk`) outside a drum's door is a
/// floor a man stands on: an open floor of the drums' within a step of the
/// walk's, or a piece's walkable top.
fn onto_walk(fine: &FineGround, q: Vec3, walk: f32) -> bool {
    match fine.floors(q.x, q.z) {
        Some(fl) => crate::town_fill::pick(fl, walk).is_some_and(|f| f.open() && steps(f.h, walk)),
        None => fine.index(q.x, q.z).is_some_and(|i| fine.piece[i] != NO_PIECE && fine.flags[i] & F_BLOCKED == 0),
    }
}

/// Each drum with an entrance (`drum_entrances`), as men climb it, for the
/// body the contact uses. A drum with one entrance has it as both its
/// doors. From each door the search of its floors inside its disc
/// (`FineGround::field`) reaches every floor a body walks to; the highest
/// is the roof, and the roof's node nearest the doors' way is the stair's
/// head. The stair from a door is that search's way to the head. The roof's
/// places are a lattice at the walk's normal pitch (formation.rs
/// `lane_pitch`), every other row shifted half a file, on the roof's nodes
/// the search from the head reaches, a body clear of the stair's last legs
/// so a man coming off the stair has his way free; each place has its
/// walking distance from the head and the way to it.
fn drum_towers(fine: &FineGround, entrances: &[Entrance]) -> Vec<DrumTower> {
    let r = crate::sim::soldier::ready_body() * 0.5;
    let mut out = Vec::new();
    for e in entrances {
        let (centre, radius) = (e.centre, e.radius);
        let inside = |p: Vec2| p.distance(centre) < radius;
        let (a, b) = (e.doors[0], *e.doors.last().expect("an entrance"));
        let doors = [a.0, b.0];
        let entries = [a.1, b.1];
        let walk = doors[0].y;
        let fields = [fine.field(entries[0], r, inside), fine.field(entries[1], r, inside)];
        // The roof: of the floors above the walk's a body reaches, the
        // widest level one (a kerb or a guard a step above it is narrow).
        let mut levels: std::collections::BTreeMap<i32, usize> = std::collections::BTreeMap::new();
        for &k in fields[0].keys() {
            let h = fine.node_point(k).y;
            if over_a_step(h, walk) {
                *levels.entry((h * 10.0).round() as i32).or_default() += 1;
            }
        }
        let Some((&tenths, _)) = levels.iter().max_by_key(|(t, n)| (**n, **t)) else { continue };
        let roof = tenths as f32 / 10.0;
        let on_roof = |k: (usize, usize)| (fine.node_point(k).y - roof).abs() < 0.1;
        let Some(head) = fields[0]
            .iter()
            .filter(|(k, _)| on_roof(**k))
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0).then(a.0.cmp(b.0)))
            .map(|(k, _)| *k)
        else {
            continue;
        };
        // A stair's legs keep a body a sixth of a metre clear of stone
        // more than it needs: a man a little off the way still walks
        // each of them straight, on a spiral narrower than two bodies too.
        let stair = |d: usize| {
            let mut s = vec![doors[d]];
            s.extend(fine.field_way(&fields[d], head, r + STAIR_SLACK, usize::MAX));
            s
        };
        let stairs = [stair(0), stair(1)];
        out.push(DrumTower {
            centre,
            radius,
            walk,
            roof,
            doors,
            stairs,
            entries,
            roof_places: Vec::new(),
            roof_ways: Vec::new(),
            loops: Vec::new(),
            loop_face: Vec::new(),
            loop_ways: Vec::new(),
            loop_slit: Vec::new(),
            gaps: Vec::new(),
            gap_ways: Vec::new(),
            wait_spots: Vec::new(),
        });
        let t = out.last_mut().expect("just pushed");
        (t.roof_places, t.roof_ways) = lay_roof(fine, t, &[]);
    }
    out
}

/// The places on drum `t`'s roof and the way from the stair's head to each:
/// the places `front` first (its battlement's gaps' and the row behind
/// them, `find_gaps`), then a lattice at the lane's normal pitch, every
/// other row shifted half a file, less its places that stand nearer one of
/// those than the lattice's own places stand to each other. None within
/// two bodies of the stair's head or a body of the stair's last legs, so
/// the last man up steps off past nobody; each where a body fits as it
/// reads the stone there and the roof's body-wide floor from the head
/// reaches it. Sorted by walking distance from the head; a place a body
/// from the way to a nearer place is left out: a man standing there would
/// stand where a man walking to the nearer place has to pass. The ring at
/// the parapet:
/// the places with no other place farther out from the centre in their
/// direction (within half a body of the ray through them), in the drum's
/// outer half.
fn lay_roof(fine: &FineGround, t: &DrumTower, front: &[Vec2]) -> (Vec<Place>, Vec<Vec<Vec3>>) {
    let r = crate::sim::soldier::ready_body() * 0.5;
    let (centre, radius, roof) = (t.centre, t.radius, t.roof);
    let inside = |p: Vec2| p.distance(centre) < radius;
    let on_roof = |k: (usize, usize)| (fine.node_point(k).y - roof).abs() < 0.1;
    // The stair's legs at the roof's height: the way a man comes off it.
    let mut approach: Vec<(Vec2, Vec2)> = Vec::new();
    for s in &t.stairs {
        for l in s.windows(2) {
            if l[0].y > roof - 1.0 || l[1].y > roof - 1.0 {
                approach.push((l[0].xz(), l[1].xz()));
            }
        }
    }
    let to_leg = |p: Vec2, (a, b): (Vec2, Vec2)| {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        p.distance(a + ab * t)
    };
    let head_p = t.head();
    let roof_field = fine.field(head_p, r, inside);
    let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
    let body = crate::sim::soldier::ready_body();
    let rows = (radius / pitch.y).ceil() as i32;
    let files = (radius / pitch.x).ceil() as i32 + 1;
    let mut spots: Vec<Vec2> = front.to_vec();
    // The lattice's places stand `pitch.x` from their nearest: one nearer
    // a front place than that is crowding it.
    let apart = pitch.x - 1e-3;
    for j in -rows..=rows {
        for i in -files..=files {
            let shift = if j.rem_euclid(2) == 1 { 0.5 } else { 0.0 };
            let p = centre + Vec2::new((i as f32 + shift) * pitch.x, j as f32 * pitch.y);
            if !front.iter().any(|f| f.distance(p) < apart) {
                spots.push(p);
            }
        }
    }
    let mut found: Vec<(Place, Vec<Vec3>)> = Vec::new();
    for p in spots {
        if !inside(p) || p.distance(head_p.xz()) < 2.0 * body || approach.iter().any(|&l| to_leg(p, l) < body) {
            continue;
        }
        let Some(k) = fine.node_of(Vec3::new(p.x, roof, p.y)) else { continue };
        // His body fits at the place itself as it reads the stone there,
        // not only at its cell's centre: a place by a merlon a man cannot
        // reach without his clearance falling holds him in the embrasure
        // beside it.
        if !on_roof(k) || fine.room_at(p.x, p.y, roof).is_none_or(|s| s < r) {
            continue;
        }
        let Some(&(dist, _)) = roof_field.get(&k) else { continue };
        let at = Vec3::new(p.x, fine.node_point(k).y, p.y);
        let mut way = fine.field_way(&roof_field, k, r, 12);
        *way.last_mut().expect("a way has its end") = at;
        found.push((Place { at, dist, ring: false }, way));
    }
    let outermost: Vec<bool> = found
        .iter()
        .map(|(a, _)| {
            let pa = a.at.xz() - centre;
            let dir = pa.normalize_or_zero();
            pa.length() > 0.5 * radius
                && !found.iter().any(|(b, _)| {
                    let pb = b.at.xz() - centre;
                    pb.dot(dir) > pa.length() + 0.3 && dir.perp_dot(pb).abs() < 0.5 * body
                })
        })
        .collect();
    for ((p, _), o) in found.iter_mut().zip(outermost) {
        p.ring = o;
    }
    found.sort_by(|a, b| a.0.dist.total_cmp(&b.0.dist));
    let mut kept: Vec<(Place, Vec<Vec3>)> = Vec::new();
    for (p, way) in found {
        let on_a_way = kept.iter().any(|(_, w)| w.windows(2).any(|l| to_leg(p.at.xz(), (l[0].xz(), l[1].xz())) < body));
        if !on_a_way {
            kept.push((p, way));
        }
    }
    kept.into_iter().unzip()
}

/// Each drum tower's arrow loops and the place a man stands at each, read
/// from the model. A loop is a gap in the drum's outer face at a standing
/// man's chest (1.5 m over the walk-level floor) with stone under it (the
/// sill, 0.3 m over the floor): a slit, which a door, open down to the
/// floor, is not. Read round the face every tenth of a degree from the
/// model's own stone (town_fill.rs `Model::sub_at`); a gap less than a
/// metre wide is a slit, its middle its axis. The place is the outermost
/// spot on the axis, going in, on the walk-level floor where a body stands
/// clear of stone (`Floor::sdf`) and that the doors' search of the drum's
/// floors reaches (`FineGround::field`); its ways from the doors are that
/// search's.
fn find_loops(fine: &mut FineGround, models: &crate::town_fill::Models, pieces: &[Piece]) {
    use crate::town_fill::pick;
    let r = crate::sim::soldier::ready_body() * 0.5;
    // Per drum: its index, and its loops' places, faces, ways and slits.
    type Loops = (usize, Vec<Vec3>, Vec<Vec2>, Vec<[Vec<Vec3>; 2]>, Vec<Slit>);
    let mut found: Vec<Loops> = Vec::new();
    for (k, t) in fine.towers.iter().enumerate() {
        // The piece and the drum's disc in its frame.
        let Some((piece, cx)) = pieces.iter().filter(|p| p.is_drum()).find_map(|p| {
            let (c, s) = p.rot();
            drum_discs(p.kind).iter().find_map(|&(cx, _)| ((p.pos + Vec2::new(cx * c, -cx * s)).distance(t.centre) < 0.1).then_some((p, cx)))
        }) else {
            continue;
        };
        let model = models.of(piece.kind);
        let covers = |l: Vec2, h: f32| model.sub_at(l).iter().any(|sp| sp[0] <= h && sp[1] >= h);
        let (chest, sill) = (WALK + 1.5, WALK + 0.3);
        let face = t.radius - 0.05;
        let n = 3600;
        let open: Vec<bool> = (0..n)
            .map(|j| {
                let a = j as f32 / n as f32 * std::f32::consts::TAU;
                let l = Vec2::new(cx + face * a.cos(), face * a.sin());
                !covers(l, chest) && covers(l, sill)
            })
            .collect();
        // Runs of open samples round the circle, from a closed one.
        let Some(start) = open.iter().position(|&o| !o) else { continue };
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut j = 0;
        while j < n {
            let at = (start + j) % n;
            if open[at] {
                let len = (j..n).take_while(|&q| open[(start + q) % n]).count();
                runs.push((at, len));
                j += len;
            } else {
                j += 1;
            }
        }
        let inside = |p: Vec2| p.distance(t.centre) < t.radius;
        let fields = [fine.field(t.entries[0], r, inside), fine.field(t.entries[1], r, inside)];
        let (mut places, mut faces, mut ways, mut slits) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (c, s) = piece.rot();
        let world = |l: Vec2| piece.pos + Vec2::new(l.x * c + l.y * s, -l.x * s + l.y * c);
        let base = t.walk - WALK;
        // The opening's width across the axis at `at` (a model point) at the
        // height `h`, the axis along `dir`: open sub-samples either side, a
        // sixty-fourth of a metre at a time, to a metre.
        let across = |at: Vec2, dir: Vec2, h: f32| {
            let side = Vec2::new(-dir.y, dir.x);
            let reach = |sgn: f32| (0..64).take_while(|&j| !covers(at + side * (sgn * j as f32 / 64.0), h)).count() as f32 / 64.0;
            if covers(at, h) { 0.0 } else { reach(1.0) + reach(-1.0) }
        };
        for (first, len) in runs {
            let width = len as f32 / n as f32 * std::f32::consts::TAU * face;
            if !(0.05..1.0).contains(&width) {
                continue;
            }
            let a = (first as f32 + len as f32 * 0.5) / n as f32 * std::f32::consts::TAU;
            let out = (world(Vec2::new(cx + a.cos(), a.sin())) - t.centre).normalize();
            let mut d = t.radius - 0.3;
            let mut spot = None;
            while d > t.radius - 3.5 {
                let q = t.centre + out * d;
                if let Some(f) = fine.floors(q.x, q.y).and_then(|fl| pick(fl, t.walk + 0.05))
                    && (f.h - t.walk).abs() < 0.1
                    && f.open()
                    && f.sdf >= r
                    && let Some(node) = fine.node_of(Vec3::new(q.x, f.h, q.y))
                    && fields.iter().all(|fd| fd.contains_key(&node))
                {
                    spot = Some((Vec3::new(q.x, f.h, q.y), node));
                    break;
                }
                d -= 0.05;
            }
            let Some((at, node)) = spot else { continue };
            let way = |d: usize| {
                let mut v = vec![t.doors[d]];
                v.extend(fine.field_way(&fields[d], node, r, 12));
                *v.last_mut().expect("a way has its end") = at;
                v
            };
            // The slit: along the axis out from the place to the face, the
            // opening's width at chest height; its inner end is the first
            // point from the place where it is as narrow as anywhere out to
            // the face, within a sub-sample.
            let dir = Vec2::new(a.cos(), a.sin());
            let along = |r: f32| Vec2::new(cx, 0.0) + dir * r;
            let from = at.xz().distance(t.centre);
            let steps = ((face - from) / 0.01).ceil() as usize;
            let widths: Vec<(f32, f32)> = (0..=steps).map(|j| from + j as f32 * 0.01).map(|r| (r, across(along(r), dir, chest))).collect();
            let least = widths.iter().map(|w| w.1).fold(f32::INFINITY, f32::min);
            let Some(&(pivot_r, _)) = widths.iter().find(|w| w.1 <= least + crate::town_fill::SUB_M) else { continue };
            // Its sill and head there: the stone under and over chest height.
            let spans = model.sub_at(along(pivot_r));
            let sill = spans.iter().filter(|sp| sp[1] <= chest).map(|sp| sp[1]).fold(0.0, f32::max);
            let head = spans.iter().filter(|sp| sp[0] >= chest).map(|sp| sp[0]).fold(f32::INFINITY, f32::min);
            places.push(at);
            faces.push(out);
            ways.push([way(0), way(1)]);
            slits.push(Slit { pivot: world(along(pivot_r)), sill: base + sill, head: base + head });
        }
        found.push((k, places, faces, ways, slits));
    }
    for (k, places, faces, ways, slits) in found {
        let t = &mut fine.towers[k];
        bevy::log::info!("[terrain] drum at ({:.0}, {:.0}): {} arrow loops with a place", t.centre.x, t.centre.y, places.len());
        for (p, sl) in places.iter().zip(&slits) {
            bevy::log::info!(
                "[terrain]   loop at ({:.2}, {:.2}): slit's inner end ({:.2}, {:.2}), {:.2} m from the face, sill {:.2}, head {:.2} over the walk",
                p.x,
                p.z,
                sl.pivot.x,
                sl.pivot.y,
                t.radius - sl.pivot.distance(t.centre),
                sl.sill - t.walk,
                sl.head - t.walk
            );
        }
        t.loops = places;
        t.loop_face = faces;
        t.loop_ways = ways;
        t.loop_slit = slits;
    }
}

/// Each drum's roof battlement's gaps and a man's place at each, read from
/// the model as the loops are (`find_loops`): round the parapet a little in
/// from the drum's face every tenth of a degree, stone at `GAP_SILL` over
/// the roof and open air at `GAP_OPEN`, in runs with stone on both sides of
/// a gap's width (`GAP_WIDTH`). A place is the outermost spot on the gap's
/// axis (or one of two a body apart across a wide gap), going in, on the
/// roof where a body stands clear of the stone (`room_at`, which reads the
/// closed embrasure floor as stone, `mark_ledges`) and the roof's body-wide
/// floor from the stair's head reaches; its mouth is where the sill's stone
/// begins straight out from it. The roof's places are laid again with
/// these first and a row behind them, a row's pitch in from each, in the
/// gaps' files (`lay_roof`). Also the walk's gaps (`walk_gaps`) on the
/// ground's floors.
fn find_gaps(fine: &mut FineGround, models: &crate::town_fill::Models, pieces: &[Piece], ground: &impl Fn(Vec2) -> f32) {
    use crate::town_fill::pick;
    let r = crate::sim::soldier::ready_body() * 0.5;
    let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
    // Per drum: its index, its gaps and each gap's ways (`DrumTower::gap_ways`).
    type Gaps = (usize, Vec<Gap>, Vec<[Vec<Vec3>; 2]>);
    let mut found: Vec<Gaps> = Vec::new();
    for (k, t) in fine.towers.iter().enumerate() {
        let Some((piece, cx)) = pieces.iter().filter(|p| p.is_drum()).find_map(|p| {
            let (c, s) = p.rot();
            drum_discs(p.kind).iter().find_map(|&(cx, _)| ((p.pos + Vec2::new(cx * c, -cx * s)).distance(t.centre) < 0.1).then_some((p, cx)))
        }) else {
            continue;
        };
        let model = models.of(piece.kind);
        let base = t.walk - WALK;
        let roof = t.roof - base;
        let covers = |l: Vec2, h: f32| model.sub_at(l).iter().any(|sp| sp[0] <= h && sp[1] >= h);
        let (c, s) = piece.rot();
        let world = |l: Vec2| piece.pos + Vec2::new(l.x * c + l.y * s, -l.x * s + l.y * c);
        let local = |w: Vec2| piece.local_point(w);
        let face = t.radius - 0.05;
        let n = 3600;
        let open: Vec<Option<bool>> = (0..n)
            .map(|j| {
                let a = j as f32 / n as f32 * std::f32::consts::TAU;
                let l = Vec2::new(cx + face * a.cos(), face * a.sin());
                Some(covers(l, roof + GAP_SILL) && !covers(l, roof + GAP_OPEN))
            })
            .collect();
        let inside = |p: Vec2| p.distance(t.centre) < t.radius;
        let field = fine.field(t.head(), r, inside);
        let mut gaps = Vec::new();
        for (first, len) in bounded_runs(&open, true) {
            let width = len as f32 / n as f32 * std::f32::consts::TAU * face;
            if !(GAP_WIDTH.0..GAP_WIDTH.1).contains(&width) {
                continue;
            }
            let a = (first as f32 + (len as f32 - 1.0) * 0.5) / n as f32 * std::f32::consts::TAU;
            let out = (world(Vec2::new(cx + a.cos(), a.sin())) - t.centre).normalize();
            let side = Vec2::new(-out.y, out.x);
            for off in gap_offsets(width) {
                let mut d = t.radius - 0.3;
                let mut spot = None;
                while d > t.radius - 3.5 {
                    let q = t.centre + out * d + side * off;
                    if let Some(f) = fine.floors(q.x, q.y).and_then(|fl| pick(fl, t.roof + 0.05))
                        && steps(f.h, t.roof)
                        && f.open()
                        && fine.room_at(q.x, q.y, t.roof).is_some_and(|room| room >= r)
                        && let Some(node) = fine.node_of(Vec3::new(q.x, f.h, q.y))
                        && field.contains_key(&node)
                    {
                        spot = Some(Vec3::new(q.x, f.h, q.y));
                        break;
                    }
                    d -= 0.01;
                }
                let Some(at) = spot else { continue };
                // Out from the place to the sill's stone.
                let mut e = 0.0;
                while e < 2.0 && !covers(local(at.xz() + out * e), roof + GAP_SILL) {
                    e += 1.0 / 64.0;
                }
                let mouth = at.xz() + out * e;
                let spans = model.sub_at(local(mouth + out * 0.1));
                let sill = spans.iter().filter(|sp| sp[1] < roof + GAP_OPEN).map(|sp| sp[1]).fold(roof, f32::max);
                let outer = sill_edge(fine, ground, mouth, out, base + sill);
                gaps.push(Gap { at, mouth, face: out, sill: base + sill, outer, cover: Vec3::NAN });
            }
        }
        find_covers(fine, t, &mut gaps, &field, &|w: Vec2, h: f32| covers(local(w), h - base));
        // Each post's way from the stair's head, as a roof place's.
        let way = |at: Vec3| {
            let Some(node) = fine.node_of(at).filter(|n| field.contains_key(n)) else { return Vec::new() };
            let mut way = fine.field_way(&field, node, r, 12);
            *way.last_mut().expect("a way has its end") = at;
            way
        };
        let ways: Vec<[Vec<Vec3>; 2]> = gaps.iter().map(|g| [way(g.at), if g.cover.x.is_finite() { way(g.cover) } else { Vec::new() }]).collect();
        found.push((k, gaps, ways));
    }
    for (k, gaps, gap_ways) in found {
        // The front row, and a row's pitch in from each of its places the
        // row behind, in its file.
        let mut front: Vec<Vec2> = gaps.iter().map(|g| g.at.xz()).collect();
        front.extend(gaps.iter().map(|g| g.at.xz() - g.face * pitch.y));
        let before = fine.towers[k].roof_places.len();
        let (places, ways) = lay_roof(fine, &fine.towers[k], &front);
        let t = &mut fine.towers[k];
        let manned = gaps.iter().filter(|g| places.iter().any(|p| p.at.xz().distance_squared(g.at.xz()) < 1e-6)).count();
        bevy::log::info!(
            "[terrain] drum at ({:.0}, {:.0}): {} battlement gaps with a place, {manned} of them roof places; {} roof places (lattice alone {before})",
            t.centre.x,
            t.centre.y,
            gaps.len(),
            places.len()
        );
        let steps: Vec<f32> = gaps.iter().filter(|g| g.cover.x.is_finite()).map(|g| g.cover.xz().distance(g.at.xz())).collect();
        bevy::log::info!(
            "[terrain] drum at ({:.0}, {:.0}): {} gaps with a cover spot behind a merlon, the step from it to the gap {:.2} to {:.2} m, {:.2} to {:.2} m in from the gap's place",
            t.centre.x,
            t.centre.y,
            steps.len(),
            steps.iter().copied().fold(f32::INFINITY, f32::min),
            steps.iter().copied().fold(0.0, f32::max),
            gaps.iter().filter(|g| g.cover.x.is_finite()).map(|g| g.at.xz().distance(t.centre) - g.cover.xz().distance(t.centre)).fold(f32::INFINITY, f32::min),
            gaps.iter().filter(|g| g.cover.x.is_finite()).map(|g| g.at.xz().distance(t.centre) - g.cover.xz().distance(t.centre)).fold(f32::NEG_INFINITY, f32::max)
        );
        (t.roof_places, t.roof_ways) = (places, ways);
        (t.gaps, t.gap_ways) = (gaps, gap_ways);
    }
    fine.walk_gaps = walk_gaps()
        .iter()
        .map(|w| {
            let at = Vec2::new(w.x, w.place_z);
            let mouth = Vec2::new(w.x, w.mouth_z);
            let sill = ground(mouth) + WALK + w.sill;
            let outer = sill_edge(fine, ground, mouth, Vec2::Y, sill);
            Gap { at: Vec3::new(at.x, ground(at) + WALK, at.y), mouth, face: Vec2::Y, sill, outer, cover: Vec3::NAN }
        })
        .collect();
    let depth = |gaps: &mut dyn Iterator<Item = &Gap>| gaps.map(|g| g.outer.distance(g.mouth)).fold((f32::INFINITY, 0.0f32), |(a, b), d| (a.min(d), b.max(d)));
    let (walk_lo, walk_hi) = depth(&mut fine.walk_gaps.iter());
    let (roof_lo, roof_hi) = depth(&mut fine.towers.iter().flat_map(|t| t.gaps.iter()));
    bevy::log::info!(
        "[terrain] the walk's battlement: {} gaps with a place; sills {walk_lo:.2} to {walk_hi:.2} m deep on the walk, {roof_lo:.2} to {roof_hi:.2} m on the drums' roofs",
        fine.walk_gaps.len()
    );
}

/// The middle of a battlement's gap's sill's outer edge straight out from
/// the middle of its inner edge `mouth` along `face`, as the stone grid
/// holds the sill (`FineGround::column_at`, the stone the arrows and the
/// sight lines read): out from `mouth` every sixty-fourth of a metre, the
/// first point past the sill's stone, stone in the slice under the sill's
/// top `sill` over the drawn ground `ground` at the point's cell's centre.
/// The mouth itself where the grid holds no such stone within 2 m of it,
/// the reach the mouth is looked for in (`find_gaps`).
fn sill_edge(fine: &FineGround, ground: &impl Fn(Vec2) -> f32, mouth: Vec2, face: Vec2, sill: f32) -> Vec2 {
    use crate::town_fill::{SLICE, SLICES};
    const GRAIN: f32 = 1.0 / 64.0;
    let stone = |q: Vec2| {
        let Some(i) = fine.index(q.x, q.y) else { return false };
        let k = ((sill - 0.5 * SLICE - ground(fine.cell_centre(i % fine.nx, i / fine.nx))) / SLICE).floor();
        k >= 0.0 && (k as usize) < SLICES && fine.column_at(q.x, q.y) >> k as u32 & 1 == 1
    };
    let mut e = 0.0;
    while e < 2.0 && !stone(mouth + face * e) {
        e += GRAIN;
    }
    while e < 2.0 && stone(mouth + face * e) {
        e += GRAIN;
    }
    if e < 2.0 { mouth + face * e } else { mouth }
}

/// The spot behind a merlon where a garrison man of a drum's gap reloads
/// in cover (`Gap::cover`), read from the model as the gaps are, for each
/// of the roof's gaps `gaps`: round the drum from the gap's place toward
/// the merlon on one side (the same side for every gap, so each merlon
/// shelters one man), the first spot on the roof in the parapet's ring (no
/// more than a body in from the gap's place), as far out as it stands,
/// where his body stands clear of the stone (`room_at`), the roof's floor
/// from the stair's head reaches (`field`), every straight line out from
/// the drum through his body's width meets stone at the height the gaps
/// are open (`GAP_OPEN`), and he stands a body clear of every other gap's
/// place and every other cover spot. A gap with no such spot on that side
/// takes one on the other; one with none on either has none. The spots are
/// read every sixty-fourth of a metre. `stone` tells
/// whether the world point holds stone at the height.
fn find_covers(fine: &FineGround, t: &DrumTower, gaps: &mut [Gap], field: &Field, stone: &impl Fn(Vec2, f32) -> bool) {
    use crate::town_fill::pick;
    // The read's grain: the gaps' own (`find_gaps`).
    const GRAIN: f32 = 1.0 / 64.0;
    let body = crate::sim::soldier::ready_body();
    let r = 0.5 * body;
    let h = t.roof + GAP_OPEN;
    let angle = |p: Vec2| (p.y - t.centre.y).atan2(p.x - t.centre.x);
    let turn = |a: f32| (a + std::f32::consts::TAU) % std::f32::consts::TAU;
    // Every straight line out from the drum through his body's width meets
    // stone before the drum's face.
    let sheltered = |q: Vec2| {
        let out = (q - t.centre).normalize();
        let side = Vec2::new(-out.y, out.x);
        let lanes = (body / GRAIN).ceil() as i32;
        (0..=lanes).all(|j| {
            let u = -r + body * j as f32 / lanes as f32;
            let from = q + side * u;
            let reach = t.radius - from.distance(t.centre);
            let n = (reach / GRAIN).ceil() as i32;
            (0..=n).any(|k| stone(from + out * (k as f32 * GRAIN), h))
        })
    };
    let places: Vec<Vec2> = gaps.iter().map(|g| g.at.xz()).collect();
    let mut taken: Vec<Vec2> = Vec::new();
    for (k, g) in gaps.iter_mut().enumerate() {
        let a0 = angle(g.at.xz());
        let rad = g.at.xz().distance(t.centre);
        let clear = |q: Vec2, taken: &[Vec2]| places.iter().enumerate().all(|(j, &p)| j == k || p.distance(q) >= body) && taken.iter().all(|&c| c.distance(q) >= body);
        let mut found = None;
        'sides: for sign in [1.0f32, -1.0] {
            // As far round as the next gap's place on this side.
            let span = places.iter().enumerate().filter(|&(j, _)| j != k).map(|(_, &p)| turn(sign * (angle(p) - a0))).fold(std::f32::consts::TAU, f32::min);
            let da = GRAIN / rad;
            let mut a = da;
            while a < span {
                let dir = Vec2::new((a0 + sign * a).cos(), (a0 + sign * a).sin());
                let mut d = rad;
                while d > rad - body {
                    let q = t.centre + dir * d;
                    d -= GRAIN;
                    let Some(f) = fine.floors(q.x, q.y).and_then(|fl| pick(fl, t.roof + 0.05)) else { continue };
                    if !steps(f.h, t.roof)
                        || !f.open()
                        || !fine.room_at(q.x, q.y, t.roof).is_some_and(|room| room >= r)
                        || !fine.node_of(Vec3::new(q.x, f.h, q.y)).is_some_and(|n| field.contains_key(&n))
                    {
                        continue;
                    }
                    if clear(q, &taken) && sheltered(q) {
                        found = Some(Vec3::new(q.x, f.h, q.y));
                        break 'sides;
                    }
                }
                a += da;
            }
        }
        if let Some(c) = found {
            taken.push(c.xz());
            g.cover = c;
        }
    }
}

/// The ledges on the drums' roofs that are no standing floor: a floor
/// raised over the roof, less than a step, where the body a man stands in
/// fits nowhere that the roof's body-wide floor joins (the field of the
/// body from the stair's head, `FineGround::field`) is closed (`FL_BLOCKED`).
/// The models' embrasures are such ledges: their floor is half a metre
/// over the roof between two merlons a metre apart. Open, a man pushed onto
/// one could not come back down, his body's room falling on the way off;
/// closed, he neither steps up onto one nor is pushed there, and the roof
/// beside it is read without it (`FL_LEDGE`).
fn mark_ledges(fine: &mut FineGround) {
    use crate::town_fill::{pick, FL_BLOCKED, FL_LEDGE};
    let r = crate::sim::soldier::ready_body() * 0.5;
    let mut marks: Vec<(usize, usize)> = Vec::new();
    for t in &fine.towers {
        let (centre, radius) = (t.centre, t.radius);
        let inside = |p: Vec2| p.distance(centre) < radius;
        let field = fine.field(t.head(), r, inside);
        let (lo, hi) = (((centre - radius - fine.origin) / FINE).floor(), ((centre + radius - fine.origin) / FINE).ceil());
        for k in lo.y.max(0.0) as usize..(hi.y.max(0.0) as usize).min(fine.nz) {
            for i in lo.x.max(0.0) as usize..(hi.x.max(0.0) as usize).min(fine.nx) {
                if !inside(fine.cell_centre(i, k)) {
                    continue;
                }
                let Some(fl) = fine.cell_floors(i, k) else { continue };
                let Some(g) = pick(fl, t.roof) else { continue };
                let slot = fl.iter().position(|x| std::ptr::eq(x, g)).expect("a picked floor is the cell's");
                let raised = g.h > t.roof + crate::town_fill::SLICE * 0.5 && !over_a_step(g.h, t.roof);
                if raised && !field.contains_key(&(k * fine.nx + i, slot)) {
                    marks.push((k * fine.nx + i, slot));
                }
            }
        }
    }
    for (n, slot) in &marks {
        let (i, k) = (n % fine.nx, n / fine.nx);
        let d = fine.block_drum[(k / BLOCK) * fine.bx + i / BLOCK] as usize;
        let pf = &mut fine.drums[d];
        pf.cells[(k - pf.k0) * pf.w + i - pf.i0][*slot].flags |= FL_BLOCKED | FL_LEDGE;
    }
    // A closed ledge stops a man on the roof beside it as stone does: the
    // room of every roof floor near one (`Floor::sdf`) is at most the way
    // from its cell's centre to the ledge's nearest raised sub-sample, read
    // as the floors' own distance to stone is (town_fill.rs). Read without
    // it, the room beside a ledge grows toward it, and a man who comes there
    // can step nowhere his room does not fall.
    use crate::town_fill::{col_top, SDF_REACH, SLICE, SUB, SUB_M};
    // Per ledge cell, its sub-samples raised over the roof, its floor and
    // its roof's.
    let mut raised: std::collections::HashMap<(isize, isize), (Vec<Vec2>, f32, f32)> = std::collections::HashMap::new();
    for &(n, slot) in &marks {
        let (i, k) = (n % fine.nx, n / fine.nx);
        let corner = fine.cell_centre(i, k) - Vec2::splat(FINE * 0.5);
        let Some(t) = fine.towers.iter().find(|t| t.holds(corner + Vec2::splat(FINE * 0.5))) else { continue };
        let head = t.head();
        let ground = t.roof - col_top(fine.column_at(head.x, head.z));
        let subs: Vec<Vec2> = (0..SUB * SUB)
            .map(|s| corner + (Vec2::new((s % SUB) as f32, (s / SUB) as f32) + 0.5) * SUB_M)
            .filter(|q| ground + col_top(fine.column_at(q.x, q.y)) > t.roof + SLICE * 0.5)
            .collect();
        let h = fine.cell_floors(i, k).expect("a ledge is a floor cell")[slot].h;
        raised.insert((i as isize, k as isize), (subs, h, t.roof));
    }
    let reach = (SDF_REACH / FINE).ceil() as isize;
    let near: std::collections::BTreeSet<(isize, isize)> =
        raised.keys().flat_map(|&(i, k)| (-reach..=reach).flat_map(move |dk| (-reach..=reach).map(move |di| (i + di, k + dk)))).collect();
    let mut capped = 0;
    for (i, k) in near {
        if i < 0 || k < 0 || i as usize >= fine.nx || k as usize >= fine.nz || fine.cell_floors(i as usize, k as usize).is_none() {
            continue;
        }
        let q = fine.cell_centre(i as usize, k as usize);
        // The ledges in reach, each its nearest raised sub-sample, its floor
        // and its roof's.
        let ledges: Vec<(f32, f32, f32)> = (-reach..=reach)
            .flat_map(|dk| (-reach..=reach).map(move |di| (i + di, k + dk)))
            .filter_map(|c| raised.get(&c))
            .filter_map(|(subs, h, roof)| subs.iter().map(|r| (r.distance(q) - SUB_M * 0.5).max(0.0)).reduce(f32::min).map(|d| (d, *h, *roof)))
            .collect();
        let (i, k) = (i as usize, k as usize);
        let d = fine.block_drum[(k / BLOCK) * fine.bx + i / BLOCK] as usize;
        let pf = &mut fine.drums[d];
        for f in pf.cells[(k - pf.k0) * pf.w + i - pf.i0].iter_mut() {
            if !f.is_some() || f.flags & FL_LEDGE != 0 {
                continue;
            }
            // A floor of the roof's level lower than the ledge: the ledge is
            // stone to a man on it, whether it lies under a step over him
            // (closed as no body reaches it) or a step (no step at all).
            let room = ledges.iter().filter(|(_, h, roof)| f.h < *h && steps(f.h, *roof)).map(|l| l.0).fold(f.sdf, f32::min);
            if room < f.sdf {
                f.sdf = room;
                capped += 1;
            }
        }
    }
    // A roof place where a body does not fit beside a ledge is no place.
    let keeps: Vec<Vec<bool>> = fine
        .towers
        .iter()
        .map(|t| t.roof_places.iter().map(|p| fine.room_at(p.at.x, p.at.z, p.at.y).is_some_and(|s| s >= r)).collect())
        .collect();
    let mut dropped = 0;
    for (t, keep) in fine.towers.iter_mut().zip(keeps) {
        let mut k = keep.iter();
        t.roof_ways.retain(|_| *k.next().expect("a way per place"));
        let mut k = keep.iter();
        t.roof_places.retain(|_| *k.next().expect("a flag per place"));
        dropped += keep.iter().filter(|&&x| !x).count();
    }
    bevy::log::info!("[terrain] drum roofs: {} cells of ledges no body stands on closed, {capped} roof floors beside them read against them, {dropped} roof places dropped", marks.len());
}

/// The narrow ways in the drums with an entrance: a floor a body stands on where
/// two bodies do not fit abreast, no floor within a body of it (on its own
/// floor, a step either way) being a body clear of stone (`Floor::sdf`),
/// flagged `FL_NARROW`. On every floor of the drum a man's centre walks to,
/// `Floor::along` is the walking distance to it from the drum's first door
/// (`FineGround::field`), which grows up a stair from its foot to its head:
/// how far in along the way a man there stands.
fn mark_narrow(fine: &mut FineGround) {
    use crate::town_fill::pick;
    let body = crate::sim::soldier::ready_body();
    let reach = (body / FINE).ceil() as isize;
    let mut marks: Vec<((usize, usize), f32)> = Vec::new();
    for t in &fine.towers {
        let (centre, radius) = (t.centre, t.radius);
        // Every open floor a man's centre stands on, his body against the
        // stone or not.
        let field = fine.field(t.entries[0], 0.0, |p| p.distance(centre) < radius);
        for (&n, &(dist, _)) in &field {
            let (ci, ck) = ((n.0 % fine.nx) as isize, (n.0 / fine.nx) as isize);
            let h = fine.node_point(n).y;
            let mut wide = false;
            'look: for dk in -reach..=reach {
                for di in -reach..=reach {
                    let (i, k) = (ci + di, ck + dk);
                    if (di * di + dk * dk) as f32 * FINE * FINE > body * body || i < 0 || k < 0 {
                        continue;
                    }
                    let Some(fl) = fine.cell_floors(i as usize, k as usize) else { continue };
                    if pick(fl, h).is_some_and(|g| steps(g.h, h) && g.open() && g.sdf >= body) {
                        wide = true;
                        break 'look;
                    }
                }
            }
            marks.push((n, if wide { dist } else { -dist - 1.0 }));
        }
    }
    marks.sort_by_key(|m| m.0);
    for (n, dist) in marks {
        let (i, k) = (n.0 % fine.nx, n.0 / fine.nx);
        let d = fine.block_drum[(k / BLOCK) * fine.bx + i / BLOCK] as usize;
        let pf = &mut fine.drums[d];
        let f = &mut pf.cells[(k - pf.k0) * pf.w + i - pf.i0][n.1];
        if dist < 0.0 {
            f.flags |= crate::town_fill::FL_NARROW;
        }
        f.along = if dist < 0.0 { -dist - 1.0 } else { dist };
    }
}

/// Each drum's spots where a man waiting for its stair stands
/// (`DrumTower::wait_spots`): a lattice a body apart on the walk-level floor
/// the doors' search reaches, each with its body clear of stone, a body
/// clear of the stair's legs at the walk's level (the ways from its mouth
/// to each door) and of its first tread, of the way from door to door, and
/// of the loops' places, and two bodies from the stair's mouth, so the men
/// coming out of the stair and through the drum walk past nobody standing.
/// Sorted by distance to the mouth.
fn find_wait_spots(fine: &mut FineGround) {
    use crate::town_fill::pick;
    let body = crate::sim::soldier::ready_body();
    let r = body * 0.5;
    let mut found: Vec<(usize, Vec<Vec3>)> = Vec::new();
    for (k, t) in fine.towers.iter().enumerate() {
        let inside = |p: Vec2| p.distance(t.centre) < t.radius;
        let field = fine.field(t.entries[0], r, inside);
        // The stair's mouth: its first point over the walk's floor.
        let mouth = t.stairs[0].iter().find(|q| q.y > t.walk + 0.1).copied().unwrap_or(t.head());
        let mut legs: Vec<(Vec2, Vec2)> = Vec::new();
        for st in &t.stairs {
            for l in st.windows(2) {
                if !over_a_step(l[0].y, t.walk) {
                    legs.push((l[0].xz(), l[1].xz()));
                }
            }
        }
        if let Some(w) = fine.ways.iter().find(|w| w.centre.distance(t.centre) < 0.1) {
            legs.extend(w.points.windows(2).map(|l| (l[0].xz(), l[1].xz())));
        }
        let to_leg = |p: Vec2, (a, b): (Vec2, Vec2)| {
            let ab = b - a;
            let s = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            p.distance(a + ab * s)
        };
        let n = (t.radius / body).ceil() as i32;
        let mut spots = Vec::new();
        for j in -n..=n {
            for i in -n..=n {
                let p = t.centre + Vec2::new(i as f32, j as f32) * body;
                if !inside(p) || p.distance(mouth.xz()) < 2.0 * body || legs.iter().any(|&l| to_leg(p, l) < body) || t.loops.iter().any(|q| q.xz().distance(p) < body) {
                    continue;
                }
                let Some(f) = fine.floors(p.x, p.y).and_then(|fl| pick(fl, t.walk + 0.05)) else { continue };
                if (f.h - t.walk).abs() > 0.1 || !f.open() || f.sdf < r {
                    continue;
                }
                let Some(node) = fine.node_of(Vec3::new(p.x, f.h, p.y)) else { continue };
                if field.contains_key(&node) {
                    spots.push(Vec3::new(p.x, f.h, p.y));
                }
            }
        }
        spots.sort_by(|a, b| a.xz().distance(mouth.xz()).total_cmp(&b.xz().distance(mouth.xz())));
        found.push((k, spots));
    }
    for (k, spots) in found {
        bevy::log::info!("[terrain] drum at ({:.0}, {:.0}): {} spots to wait for its stair", fine.towers[k].centre.x, fine.towers[k].centre.y, spots.len());
        fine.towers[k].wait_spots = spots;
    }
}

/// A straight stretch of ground with fixed rows a unit stands in: the
/// wall's walk. Along x, facing +z.
#[derive(Clone, Copy, Debug)]
pub struct Lane {
    /// Where a man's centre may stand across the lane (z), back to front.
    pub across: (f32, f32),
    /// Where a man's centre may stand along it (x).
    pub along: (f32, f32),
}

impl Lane {
    /// `p` is on the lane: on the walk's open rows, between its ends.
    pub fn contains(&self, p: Vec2) -> bool {
        (p.y - WALL_Z).abs() <= 3.0 && p.x >= self.along.0 && p.x <= self.along.1
    }

    /// An order at `p` means the lane: anywhere on the wall, its strips
    /// and faces included, since a click or a drag end on the parapet,
    /// the kerb or a face is meant for the walk. The picked point of a
    /// click on a face lies on the cell beside it, a cell further out
    /// than the wall's 8 m.
    pub fn catches(&self, p: Vec2) -> bool {
        (p.y - WALL_Z).abs() <= 6.0 && p.x >= self.along.0 && p.x <= self.along.1
    }

    /// The yaw of a unit standing on the lane: facing +z, out over the
    /// wall toward the plain.
    pub fn facing(&self) -> f32 {
        crate::formation::facing_of(Vec2::Y)
    }
}

/// The walk as a lane for a man of radius `r`: its rows give the centres
/// of the men standing on it the walk's 6 m less his radius at the
/// parapet and, at the kerb, less a man's body of floor along the back of
/// the walk where nobody stands, so the men coming to their places and
/// passing a standing block walk there. At the walk's normal pitch it
/// holds five ranks. Its open columns run from the west tower's far side
/// to the east one's.
pub fn walk_lane(r: f32) -> Lane {
    let (west, east) = (TOWERS_X[0] - 7.0, TOWERS_X[3] + 7.0);
    Lane { across: (WALL_Z - WALK_HALF + r + crate::sim::soldier::ready_body(), WALL_Z + WALK_HALF - r), along: (west + r, east - r) }
}

/// Points the scripted scenes and the tests use.
pub mod spots {
    use super::*;

    /// Open plateau north of the town, where the defender stands.
    pub const BEHIND_TOWN: Vec2 = Vec2::new(0.0, -330.0);
    /// The plaza inside the gate.
    pub const PLAZA: Vec2 = Vec2::new(0.0, -175.0);
    /// The plain at the foot of the climb.
    pub const PLAIN: Vec2 = Vec2::new(0.0, 200.0);
    /// On the walk of the eastern curtains, between the towers at x = 80
    /// and x = 152.
    pub const WALK_EAST: Vec2 = Vec2::new(130.0, WALL_Z);
    /// On the walk of the western curtains, west of the gatehouse.
    pub const WALK_WEST: Vec2 = Vec2::new(-30.0, WALL_Z);
    /// The foot of the stair east of the gate.
    pub const STAIR_FOOT_EAST: Vec2 = Vec2::new(STAIRS_X[2], WALL_Z - 4.0 - STAIR_W * 0.5);
    /// On the gatehouse's bridge.
    #[cfg(test)]
    pub const BRIDGE: Vec2 = Vec2::new(0.0, WALL_Z);
    /// Right outside the gate, on the attackers' side.
    #[cfg(test)]
    pub const OUTSIDE_GATE: Vec2 = Vec2::new(0.0, WALL_Z + 20.0);
    /// A stair's middle row, halfway up its flight.
    #[cfg(test)]
    pub fn stair_mid(i: usize) -> Vec2 {
        Vec2::new(STAIRS_X[i] + 6.0, WALL_Z - 6.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::build_terrain;

    /// Wall Debug is the walled town less its houses: the same wall pieces
    /// in the same order, so its ground and models are the town's wall.
    #[test]
    fn the_wall_debug_pieces_are_the_walled_town_less_its_houses() {
        let key = |p: &Piece| (p.kind, p.pos.x.to_bits(), p.pos.y.to_bits(), p.turns);
        let town: Vec<_> = pieces(MapKind::WalledTown)
            .iter()
            .filter(|p| !matches!(p.kind, Kind::House(_)))
            .map(key)
            .collect();
        let debug = pieces(MapKind::WallDebug);
        assert_eq!(debug.iter().map(key).collect::<Vec<_>>(), town);
        let count = |k: Kind| debug.iter().filter(|p| p.kind == k).count();
        assert!(!debug.iter().any(|p| matches!(p.kind, Kind::House(_))));
        assert_eq!(count(Kind::Tower), 4);
        assert_eq!(count(Kind::Stair), 4);
        assert_eq!(count(Kind::Gatehouse), 1);
    }

    /// A stair's floor is one slope from its foot to its platform at
    /// every point across its tread: the drawn ground plus 8 m over the
    /// 12 m flight, with no step where the 2 m grid's cells meet.
    #[test]
    fn a_stairs_floor_is_one_slope_across_its_whole_tread() {
        let t = build_terrain(MapKind::WallDebug);
        for &s in &STAIRS_X {
            let foot = WALL_Z - 4.0;
            let mut z = foot - STAIR_W + RAIL + 0.05;
            while z < foot {
                let mut lx = 0.05f32;
                while lx < 12.0 {
                    let (x, h) = (s + lx, t.height_at(s + lx, z));
                    let want = t.ground_at(x, z) + WALK * lx / 12.0;
                    assert!((h - want).abs() < 1e-3, "stair at {s}: height {h} at ({x}, {z}), the slope gives {want}");
                    lx += 0.05;
                }
                z += 0.1;
            }
        }
    }

    /// On a stair a man's centre may stand anywhere on the tread less his
    /// body's radius on either side: from the rail to the wall's face, as
    /// wide as the model's 3.5 m tread, to within a fine cell.
    #[test]
    fn a_man_stands_across_a_stairs_whole_tread() {
        let t = build_terrain(MapKind::WallDebug);
        let r = t.body_radius();
        let foot = WALL_Z - 4.0;
        for &s in &STAIRS_X {
            for lx in [1.0f32, 4.0, 8.0] {
                let free = |z: f32| t.body_free(s + lx, z, r, 0.0, 1.0) && t.body_free(s + lx, z, r, 0.0, -1.0);
                let (mut lo, mut hi) = (foot - 2.0, foot - 2.0);
                assert!(free(lo), "stair at {s}: the tread's middle at {lx} m is not free");
                while free(lo - 0.01) {
                    lo -= 0.01;
                }
                while free(hi + 0.01) {
                    hi += 0.01;
                }
                let (want_lo, want_hi) = (foot - STAIR_W + RAIL + r, foot - r);
                assert!((lo - want_lo).abs() <= FINE && (hi - want_hi).abs() <= FINE,
                    "stair at {s}, {lx} m up: centres from {lo} to {hi}, the tread gives {want_lo} to {want_hi}");
            }
        }
    }

    /// Each drum with a way has a stair from each door to its roof, 4 m
    /// over its walk-level floor, and places on its roof: each on the
    /// roof's floor, its body clear of stone, a body from every other, and
    /// a straight body's walk from the stair's head along its way. The
    /// standalone towers' roofs hold more than the gate drums'.
    #[test]
    fn each_drum_has_a_stair_to_its_roof_and_places_on_it() {
        for map in [MapKind::WallDebug, MapKind::WalledTown] {
            let t = build_terrain(map);
            let fine = t.fine().expect("a wall map has the fine ground");
            let towers = fine.towers();
            // Every drum with a door onto the walk is entered, the end
            // towers by their one door.
            assert_eq!(towers.len(), 6, "{map:?}: the two standalone towers, the two gate drums and the two end towers");
            let r = crate::sim::soldier::ready_body() * 0.5;
            for d in towers {
                assert!((d.roof - d.walk - (ROOF - WALK)).abs() < 0.1, "{map:?} drum at {}: walk {} roof {}", d.centre, d.walk, d.roof);
                for s in &d.stairs {
                    assert!((s[0].y - d.walk).abs() < 0.1 && (s.last().unwrap().y - d.roof).abs() < 0.1, "{map:?} drum at {}: stair {s:?}", d.centre);
                    for l in s.windows(2).skip(1) {
                        assert!(fine.body_line(l[0], l[1], r), "{map:?} drum at {}: stair leg {} -> {}", d.centre, l[0], l[1]);
                    }
                }
                let want = if d.radius > 7.0 { 80 } else { 30 };
                assert!(d.roof_places.len() >= want, "{map:?} drum at {}: {} roof places", d.centre, d.roof_places.len());
                for (k, (p, way)) in d.roof_places.iter().zip(&d.roof_ways).enumerate() {
                    let f = fine.floors(p.at.x, p.at.z).and_then(|fl| crate::town_fill::pick(fl, p.at.y)).expect("a place has a floor");
                    assert!((f.h - d.roof).abs() < 0.1 && f.sdf >= r - FINE, "{map:?} place {}: floor {} sdf {}", p.at, f.h, f.sdf);
                    for q in &d.roof_places[k + 1..] {
                        assert!(p.at.xz().distance(q.at.xz()) > 0.9, "{map:?}: places {} and {} overlap", p.at, q.at);
                    }
                    assert!(way[0].distance(d.head()) < 1e-3 && *way.last().unwrap() == p.at, "{map:?} place {}: way {way:?}", p.at);
                }
            }
            assert!(towers.iter().filter(|d| d.radius > 7.0).all(|d| d.roof_places.len() > towers.iter().filter(|g| g.radius < 7.0).map(|g| g.roof_places.len()).max().unwrap()));
        }
    }

    /// A man pushed at a stair's rail stops with his body's edge at the
    /// rail, not with his edge past it on the ground beyond: the rail is
    /// thinner than his radius.
    #[test]
    fn a_man_pushed_at_a_rail_stops_at_the_rail() {
        let t = build_terrain(MapKind::WallDebug);
        let r = t.body_radius();
        let rail = WALL_Z - 4.0 - STAIR_W + RAIL;
        for &s in &STAIRS_X {
            for lx in [3.0f32, 9.0, 14.0] {
                let x = s + lx;
                assert!(!t.body_free(x, rail + r - 0.05, r, 0.0, -1.0), "stair at {s}, {lx} m: a body steps into the rail");
                assert!(t.body_free(x, rail + r + 0.05, r, 0.0, -1.0), "stair at {s}, {lx} m: a body stops short of the rail");
                let off = t.body_overlap(x, rail + r - 0.2, r);
                assert!((off.y - 0.2).abs() < 1e-3, "stair at {s}, {lx} m: a body 0.2 m into the rail moves {off}");
            }
        }
    }

    /// Round the two middle stairs, from each foot's rail end to its
    /// platform, no step from open ground ends further from its start than
    /// it was long, at any speed to 18 m/s: the ground takes from a step
    /// what went into it and adds nothing. A man the crowd pushes east past
    /// the rail's end, his side within his radius of it, is turned round
    /// the end in steps of his own length. The same beside the
    /// landing, where a quarter-metre strip at the flight's top stands out
    /// from the wall's face.
    #[test]
    fn round_a_stair_the_ground_never_moves_a_man_further_than_he_stepped() {
        let t = build_terrain(MapKind::WallDebug);
        let (r, ease) = (t.body_radius(), 0.8 / 30.0);
        let foot = WALL_Z - WALL_HALF;
        let mut turned = 0;
        for &s in &STAIRS_X[1..3] {
            let mut z = foot - STAIR_W - 2.0;
            while z < foot {
                let mut x = s - 2.0;
                while x < s + FLIGHT + 5.0 {
                    let from = Vec2::new(x, z);
                    x += 0.11;
                    if t.body_touch(from, r).is_some_and(|(deep, _)| deep > 1e-3) {
                        continue;
                    }
                    for k in 0..16 {
                        let a = k as f32 * std::f32::consts::TAU / 16.0;
                        for len in [0.04f32, 0.2, 0.6] {
                            let to = from + Vec2::new(a.cos(), a.sin()) * len;
                            let on = t.body_step(from, to, r, ease);
                            if on == to {
                                continue;
                            }
                            turned += 1;
                            assert!(on.distance(from) <= 1.05 * len + 2e-3, "from {from} to {to}: ends at {on}, {} m off", on.distance(from));
                            assert!(!t.blocked_at(on.x, on.y), "from {from} to {to}: ends on blocked ground at {on}");
                            assert!(t.body_touch(on, r).is_none_or(|(deep, _)| deep <= 2e-3), "from {from} to {to}: ends over blocked ground at {on}");
                        }
                    }
                }
                z += 0.11;
            }
        }
        assert!(turned > 10_000, "{turned} steps turned");
    }

    /// From each clear start in `starts` (a point and the feet of the man
    /// standing there), steps of 0.04, 0.2 and 0.6 m in 16 headings on the
    /// floor he stands on (`Terrain::body_step_on`): the steps the ground
    /// turned, and the worst of them by how much further from its start
    /// it ends than `body_step`'s bound (its length and the twentieth an
    /// arc round a corner adds) and how deep over stone it ends, on the
    /// floor the step read.
    fn floor_steps(t: &crate::terrain::Terrain, starts: &[(Vec2, f32)]) -> (usize, f32, f32, String) {
        let (r, ease) = (t.body_radius(), 0.8 / 30.0);
        let (mut turned, mut worst, mut deepest, mut at) = (0, f32::MIN, 0.0f32, String::new());
        for &(from, feet) in starts {
            if t.blocked_on(from.x, from.y, feet) || t.body_touch_on(from, r, feet).is_some_and(|(deep, _)| deep > 1e-3) {
                continue;
            }
            for k in 0..16 {
                let a = k as f32 * std::f32::consts::TAU / 16.0;
                for len in [0.04f32, 0.2, 0.6] {
                    let to = from + Vec2::new(a.cos(), a.sin()) * len;
                    let on = t.body_step_on(from, to, r, ease, feet);
                    if on == to {
                        continue;
                    }
                    turned += 1;
                    let over = on.distance(from) - (1.05 * len + 2e-3);
                    if over > worst {
                        worst = over;
                        at = format!("from {from} (feet {feet}) to {to}: ends at {on}, {} m off", on.distance(from));
                    }
                    deepest = deepest.max(t.body_touch_on(on, r, feet).map_or(0.0, |(deep, _)| deep));
                }
            }
        }
        (turned, worst, deepest, at)
    }

    /// At the doors of every drum, the jambs and the walk outside them: no
    /// step from open ground on the walk-level floor ends further from its
    /// start than it was long (and the twentieth of an arc round a corner),
    /// inside the hall where the body reads its floor's room and outside
    /// where it reads the cells, and across the line between the two.
    #[test]
    fn at_a_drums_door_jamb_the_ground_never_moves_a_man_further_than_he_stepped() {
        let t = build_terrain(MapKind::WallDebug);
        let fine = t.fine().expect("a wall map has the fine ground");
        let mut starts = Vec::new();
        for d in fine.towers() {
            for door in &d.doors {
                let mut z = -2.5f32;
                while z <= 2.5 {
                    let mut x = -2.5f32;
                    while x <= 2.5 {
                        let p = door.xz() + Vec2::new(x, z);
                        starts.push((p, t.floor_at(p.x, p.y, d.walk)));
                        x += 0.07;
                    }
                    z += 0.07;
                }
            }
        }
        let (turned, worst, deepest, at) = floor_steps(&t, &starts);
        assert!(turned > 10_000, "{turned} steps turned");
        assert!(worst <= 0.0, "{at}");
        assert!(deepest <= 2e-3, "ends {deepest} m over stone");
    }

    /// On every drum's spiral stair, foot to roof, with the man's feet on
    /// the tread under him: no step from open ground ends further from its
    /// start than it was long (and the twentieth of an arc round a corner).
    #[test]
    fn on_a_drums_spiral_stair_the_ground_never_moves_a_man_further_than_he_stepped() {
        let t = build_terrain(MapKind::WallDebug);
        let fine = t.fine().expect("a wall map has the fine ground");
        let mut starts = Vec::new();
        for d in fine.towers() {
            for stair in &d.stairs {
                for leg in stair.windows(2) {
                    let n = (leg[0].xz().distance(leg[1].xz()) / 0.1).ceil().max(1.0) as usize;
                    for k in 0..n {
                        let c = leg[0].lerp(leg[1], k as f32 / n as f32);
                        for (dx, dz) in [(0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2), (0.35, 0.35), (-0.35, -0.35)] {
                            let p = c.xz() + Vec2::new(dx, dz);
                            starts.push((p, t.floor_at(p.x, p.y, c.y)));
                        }
                    }
                }
            }
        }
        let (turned, worst, deepest, at) = floor_steps(&t, &starts);
        assert!(turned > 1_000, "{turned} steps turned");
        assert!(worst <= 0.0, "{at}");
        assert!(deepest <= 2e-3, "ends {deepest} m over stone");
    }

    /// A man walked east at the rail's end from the open ground west of
    /// the stair's foot, 0.2 m a tick, on every line across the rail and
    /// to his radius either side of it: no tick moves him more than his
    /// step (and the twentieth an arc round the end's corner adds), and he
    /// goes round the end, on to the tread or past the stair's side.
    #[test]
    fn a_man_walked_at_a_rails_end_goes_round_it_step_by_step() {
        let t = build_terrain(MapKind::WallDebug);
        let (r, ease, step) = (t.body_radius(), 0.8 / 30.0, 0.2f32);
        let rail = WALL_Z - WALL_HALF - STAIR_W + RAIL;
        for &s in &STAIRS_X {
            let mut z0 = rail - RAIL - r - 0.2;
            while z0 < rail + r + 0.2 {
                let mut c = Vec2::new(s - 1.5, z0);
                assert!(t.body_touch(c, r).is_none(), "stair at {s}: {c} is not open");
                for tick in 0..40 {
                    let on = t.body_step(c, c + Vec2::X * step, r, ease);
                    assert!(on.distance(c) <= 1.05 * step + 1e-3, "stair at {s}, line {z0}, tick {tick}: {c} to {on}");
                    assert!(t.body_touch(on, r).is_none_or(|(deep, _)| deep <= 2e-3), "stair at {s}, line {z0}: over blocked ground at {on}");
                    c = on;
                }
                // Past the end by his radius and more unless the end took
                // him square on: within a cell of the rail's middle line.
                let square_on = (z0 - (rail - 0.5 * RAIL)).abs() < FINE;
                assert!(square_on || c.x > s + r, "stair at {s}, line {z0}: still at {c}");
                assert!(c.y >= rail + r - 2e-3 || c.y <= rail - RAIL - r + 2e-3 || c.x <= s - r + 2e-3, "stair at {s}, line {z0}: {c} is over the rail");
                z0 += 0.05;
            }
        }
    }

    /// A step into a stair's rail does not pass it however long, from the
    /// tread or from the ground beside the stair: the rail is thinner than
    /// a body's radius.
    #[test]
    fn no_step_passes_a_rail() {
        let t = build_terrain(MapKind::WallDebug);
        let (r, ease) = (t.body_radius(), 0.8 / 30.0);
        let rail = WALL_Z - WALL_HALF - STAIR_W + RAIL;
        for &s in &STAIRS_X {
            for lx in [3.0f32, 9.0, 14.0] {
                for len in [0.1f32, 0.5, 1.0, 2.0] {
                    let tread = Vec2::new(s + lx, rail + r + 0.01);
                    let on = t.body_step(tread, tread - Vec2::Y * len, r, ease);
                    assert!((on - Vec2::new(tread.x, rail + r)).length() < 2e-3, "stair at {s}, {lx} m, {len} m off the tread: {on}");
                    let beside = Vec2::new(s + lx, rail - RAIL - r - 0.01);
                    let on = t.body_step(beside, beside + Vec2::Y * len, r, ease);
                    assert!((on - Vec2::new(beside.x, rail - RAIL - r)).length() < 2e-3, "stair at {s}, {lx} m, {len} m from beside: {on}");
                }
            }
        }
    }

    /// A man placed over a rail steps off it at the pace given, toward the
    /// side his centre is nearer: from 0.3 m over it on the tread, and with
    /// his centre in the rail itself. Inside a house he steps toward its
    /// nearest face.
    #[test]
    fn a_man_placed_over_a_rail_steps_off_it_at_the_pace_given() {
        let t = build_terrain(MapKind::WallDebug);
        let (r, ease) = (t.body_radius(), 0.8 / 30.0);
        let rail = WALL_Z - WALL_HALF - STAIR_W + RAIL;
        let x = STAIRS_X[2] + 6.0;
        for (z0, out, rest) in [(rail + r - 0.3, 1.0f32, rail + r), (rail - 0.1, 1.0, rail + r), (rail - RAIL + 0.1, -1.0, rail - RAIL - r)] {
            let mut c = Vec2::new(x, z0);
            let mut ticks = 0;
            while t.body_touch(c, r).is_some_and(|(deep, _)| deep > 2e-3) {
                // Pushed further on to the rail every tick.
                let on = t.body_step(c, c - Vec2::Y * out * 0.1, r, ease);
                assert!(on.distance(c) <= ease + 1e-4 && (on.y - c.y) * out > 0.0 && on.x == c.x, "from {z0}: {c} to {on}");
                c = on;
                ticks += 1;
                assert!(ticks < 100, "from {z0}: still over the rail at {c}");
            }
            let want = ((rest - z0).abs() / ease) as i32;
            assert!((c.y - rest).abs() < 3e-3 && (ticks - want).abs() <= 1, "from {z0}: at {c} after {ticks} ticks, {want} wanted");
        }
        let town = build_terrain(MapKind::WalledTown);
        let house = pieces(MapKind::WalledTown).into_iter().find(|p| matches!(p.kind, Kind::House(_))).unwrap().bounds();
        let c = Vec2::new(house.0.x + 1.6, 0.5 * (house.0.y + house.1.y));
        let (deep, out) = town.body_touch(c, r).unwrap();
        assert!((out - Vec2::NEG_X).length() < 0.1 && (deep - (r + 1.6)).abs() < 2.0 * FINE, "{deep} {out}");
        let on = town.body_step(c, c, r, ease);
        assert!((on - (c + out * ease)).length() < 1e-4, "{c} to {on}");
    }

    /// The wall's terrace is levelled before the house pads, so the wall
    /// stands at the same height on both maps: the walk, the bridge, a
    /// tower's passage and the stairs, in the sim's ground and the drawn.
    #[test]
    fn the_wall_stands_at_the_same_height_on_both_maps() {
        let (town, debug) = (build_terrain(MapKind::WalledTown), build_terrain(MapKind::WallDebug));
        let mut points = vec![spots::WALK_WEST, spots::WALK_EAST, spots::BRIDGE, Vec2::new(TOWERS_X[1], WALL_Z)];
        points.extend((0..STAIRS_X.len()).map(spots::stair_mid));
        points.push(spots::STAIR_FOOT_EAST);
        for p in points {
            assert_eq!(town.height_at(p.x, p.y), debug.height_at(p.x, p.y), "the sim's height at {p}");
            assert_eq!(town.ground_at(p.x, p.y), debug.ground_at(p.x, p.y), "the drawn ground at {p}");
            assert_eq!(town.blocked_at(p.x, p.y), debug.blocked_at(p.x, p.y), "blocked at {p}");
        }
    }

    /// Past an end tower's tip, where its passage ends in air 8 m up, the
    /// grass is open: on both maps a man stands and walks every way at
    /// every point from 2 to 3 m past the tower, across the passage's
    /// width and more.
    #[test]
    fn a_man_walks_on_the_grass_past_an_end_towers_tip() {
        for map in [MapKind::WallDebug, MapKind::WalledTown] {
            let t = build_terrain(map);
            let r = t.body_radius();
            let towers: Vec<_> = pieces(map).into_iter().filter(|p| p.kind == Kind::Tower).map(|p| p.bounds()).collect();
            let west = towers.iter().map(|b| b.0.x).fold(f32::INFINITY, f32::min);
            let east = towers.iter().map(|b| b.1.x).fold(f32::NEG_INFINITY, f32::max);
            for (tip, out) in [(west, -1.0f32), (east, 1.0)] {
                let mut d = 2.0f32;
                while d <= 3.0 {
                    let x = tip + out * d;
                    let mut z = WALL_Z - 5.0;
                    while z <= WALL_Z + 5.0 {
                        let walks = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)].iter().all(|&(dx, dz)| t.body_free(x, z, r, dx, dz));
                        assert!(walks && t.body_overlap(x, z, r) == Vec2::ZERO, "{map:?}: a man cannot stand and walk at ({x}, {z}), {d} m past the tower");
                        z += 0.05;
                    }
                    d += 0.05;
                }
            }
        }
    }

    /// Off the drums' floor cells, and on every map without the wall, the
    /// reads with a man's feet are the reads without them, bit for bit:
    /// height, blocked, slope, and for a body all of whose reach and a cell
    /// more is off the drums' floor cells, its freedom to move each way,
    /// how deep it is over blocked ground and its shift off it. Read at
    /// three points of every fine cell near the pieces, at feet from the
    /// ground to the roofs.
    #[test]
    fn off_the_drums_floors_the_reads_with_feet_are_the_old_reads() {
        let maps = [MapKind::WallDebug, MapKind::WalledTown, MapKind::Grassland, MapKind::Obstacles];
        for map in maps {
            let t = build_terrain(map);
            let r = t.body_radius().max(0.45);
            let feet = |q: Vec2| [t.height_at(q.x, q.y), t.ground_at(q.x, q.y), t.ground_at(q.x, q.y) + WALK, t.ground_at(q.x, q.y) + ROOF];
            let check = |q: Vec2, on_floors: &dyn Fn(Vec2) -> bool| {
                if on_floors(q) {
                    return;
                }
                for fe in feet(q) {
                    assert_eq!(t.floor_at(q.x, q.y, fe).to_bits(), t.height_at(q.x, q.y).to_bits(), "{map:?} at {q}: height");
                    assert_eq!(t.blocked_on(q.x, q.y, fe), t.blocked_at(q.x, q.y), "{map:?} at {q}: blocked");
                    assert_eq!(t.slope_on(q.x, q.y, fe).to_bits(), t.slope_at(q.x, q.y).to_bits(), "{map:?} at {q}: slope");
                    // Every cell the body's square and a cell more reach
                    // (the floors' read reaches a cell past the body so it
                    // is one read across a door's line), a cell apart, and
                    // as far again as the short step `body_free` reads.
                    let e = r + FINE + 0.02;
                    let n = (e / FINE).ceil() as i32 + 1;
                    let reach: Vec<(f32, f32)> =
                        (-n..=n).flat_map(|k| (-n..=n).map(move |i| ((i as f32 * FINE).clamp(-e, e), (k as f32 * FINE).clamp(-e, e)))).collect();
                    if reach.iter().any(|&(dx, dz)| on_floors(q + Vec2::new(dx, dz))) {
                        continue;
                    }
                    assert_eq!(t.body_touch_on(q, r, fe), t.body_touch(q, r), "{map:?} at {q}: body touch");
                    // The shift off blocked ground, where it ends with the
                    // body's reach off the floor cells too: past them it
                    // reads the floor's room.
                    let off = t.body_overlap(q.x, q.y, r);
                    if !reach.iter().any(|&(dx, dz)| on_floors(q + off + Vec2::new(dx, dz))) {
                        assert_eq!(t.body_overlap_on(q.x, q.y, fe, r), off, "{map:?} at {q}: body overlap");
                    }
                }
            };
            match t.fine() {
                Some(f) => {
                    let on_floors = |q: Vec2| f.floors(q.x, q.y).is_some();
                    for k in 0..f.nz {
                        for i in 0..f.nx {
                            if !f.by_a_piece(f.cell_centre(i, k).x, f.cell_centre(i, k).y) {
                                continue;
                            }
                            for off in [Vec2::splat(0.5), Vec2::new(0.13, 0.81), Vec2::new(0.92, 0.27)] {
                                check(f.origin + (Vec2::new(i as f32, k as f32) + off) * FINE, &on_floors);
                            }
                        }
                    }
                }
                None => {
                    // A map without the wall has no floors: a sweep over it.
                    let (lo, hi) = (t.min(), t.max());
                    let mut z = lo.y + 3.1;
                    while z < hi.y - 3.0 {
                        let mut x = lo.x + 3.3;
                        while x < hi.x - 3.0 {
                            check(Vec2::new(x, z), &|_| false);
                            x += 7.7;
                        }
                        z += 7.3;
                    }
                }
            }
        }
    }

    /// A rise of exactly a step is no step for any reader: a man on a drum's
    /// floor never stands on the floor a step over a neighbour cell's (the
    /// bridge's fire-steps, the embrasure sills beside the gate drums), the
    /// height pick never puts him there from the floor below, and no search
    /// steps from one to the other either way.
    #[test]
    fn a_rise_of_exactly_a_step_is_climbed_by_no_reader() {
        for map in [MapKind::WallDebug, MapKind::WalledTown] {
            let t = build_terrain(map);
            let f = t.fine().expect("a wall map has its fine ground");
            let mut pairs = 0;
            for k in 0..f.nz - 1 {
                for i in 0..f.nx - 1 {
                    for (i2, k2) in [(i + 1, k), (i, k + 1)] {
                        if f.cell_floors(i, k).is_none() || f.cell_floors(i2, k2).is_none() {
                            continue;
                        }
                        for (lo_cell, lo, hi_cell, hi) in [(i, k, i2, k2), (i2, k2, i, k)].iter().flat_map(|&(a, b, c, d)| {
                            let (fa, fc) = (f.cell_floors(a, b).expect("read"), f.cell_floors(c, d).expect("read"));
                            fa.iter().filter(|x| x.is_some()).flat_map(move |x| fc.iter().filter(|y| y.is_some()).map(move |y| ((a, b), *x, (c, d), *y)))
                        }) {
                            if ((hi.h - lo.h) - STEP).abs() > 1e-4 || crate::town_fill::pick(f.cell_floors(lo_cell.0, lo_cell.1).expect("read"), hi.h).is_none_or(|g| g.h != lo.h) {
                                continue;
                            }
                            pairs += 1;
                            let (a, b) = (f.cell_centre(lo_cell.0, lo_cell.1), f.cell_centre(hi_cell.0, hi_cell.1));
                            assert!(!hi.open(), "{map:?}: ({b}) {} a step over ({a}) {} stands open", hi.h, lo.h);
                            let onto = crate::town_fill::pick(f.cell_floors(hi_cell.0, hi_cell.1).expect("read"), lo.h);
                            assert!(onto.is_none_or(|g| g.h != hi.h), "{map:?}: a man at ({a}) steps up onto ({b})");
                            assert!(!steps(lo.h, hi.h));
                            assert!(f.way(Vec3::new(a.x, lo.h, a.y), Vec3::new(b.x, hi.h, b.y), 0.0).is_none(), "{map:?}: a way up from ({a}) to ({b})");
                        }
                    }
                }
            }
            assert!(pairs > 100, "{map:?}: {pairs} rises of exactly a step");
        }
    }

    /// On every drum of both wall maps, from floor nodes all over it to its
    /// doors, loops and some of its stair's points and roof places, for both radii men's ways are
    /// read with: `way_to` finds a way where `way` finds one and nowhere
    /// else, over steps `way` takes, at the same cost.
    #[test]
    fn a_way_read_back_from_its_goal_costs_what_the_search_to_it_does() {
        for map in [MapKind::WallDebug, MapKind::WalledTown] {
            let t = build_terrain(map);
            let f = t.fine().expect("a wall map has its fine ground");
            let cost = |cells: &[(usize, usize)], r: f32| -> f32 {
                cells
                    .windows(2)
                    .map(|w| {
                        let (a, b) = (f.node_point(w[0]), f.node_point(w[1]));
                        assert!(steps(a.y, b.y) && f.node_fits(w[1], r), "{map:?}: a step from {a} to {b}");
                        let sdf = f.cell_floors(w[1].0 % f.nx, w[1].0 / f.nx).expect("a floor")[w[1].1].sdf;
                        a.xz().distance(b.xz()) * (1.0 + 0.5 * (1.0 - (sdf - r)).clamp(0.0, 1.0))
                    })
                    .sum()
            };
            let (mut found, mut none) = (0, 0);
            for d in f.towers() {
                let goals: Vec<Vec3> = d.doors.iter().chain(d.stairs[0].iter().step_by(3)).chain(&d.loops).copied().chain(d.roof_places.iter().step_by(4).map(|p| p.at)).collect();
                let starts: Vec<Vec3> = (0..f.nx * f.nz)
                    .filter(|&i| d.holds(f.cell_centre(i % f.nx, i / f.nx)))
                    .filter_map(|i| f.cell_floors(i % f.nx, i / f.nx).map(|fl| (i, fl)))
                    .flat_map(|(i, fl)| (0..2).filter(|&s| fl[s].is_some()).map(move |s| f.node_point((i, s))))
                    .collect();
                for r in [0.5, 0.25].map(|k| k * crate::sim::soldier::ready_body()) {
                    for &to in &goals {
                        for &from in starts.iter().skip(found % 601).step_by(601) {
                            match (f.way_cells(from, to, r), f.cells_to(from, to, r)) {
                                (Some(mut a), Some(b)) => {
                                    a.reverse();
                                    let (ca, cb) = (cost(&a, r), cost(&b, r));
                                    assert!((ca - cb).abs() < 0.02 + 0.002 * ca, "{map:?}: from {from} to {to}: {ca} m and {cb} m");
                                    assert_eq!((a[0], a.last()), (b[0], b.last()));
                                    found += 1;
                                }
                                (None, None) => none += 1,
                                (a, b) => panic!("{map:?}: from {from} to {to} r {r}: found {} and {}", a.is_some(), b.is_some()),
                            }
                        }
                    }
                }
            }
            assert!(found > 1000, "{map:?}: {found} ways, {none} without");
        }
    }

    /// Within two vertex cells of any piece's bounds every point is on the
    /// fine ground, and it is blocked exactly where the fine ground's own
    /// rules block it: on a solid part, at a cliff of a `STEP` or more to
    /// a 4-neighbour that is not solid, or off the pieces by the drawn
    /// ground's step rule. The vertex grid never answers there.
    #[test]
    fn near_the_pieces_the_fine_grounds_own_rules_block() {
        for map in [MapKind::WallDebug, MapKind::WalledTown] {
            let t = build_terrain(map);
            let f = t.fine().expect("the fine ground");
            let dims = t.grid_verts();
            let natural = |c: Vec2| {
                let g = ((c - t.min()) / CELL).round();
                let (x, z) = ((g.x.max(0.0) as usize).min(dims.0 - 1), (g.y.max(0.0) as usize).min(dims.1 - 1));
                crate::terrain::vertex_blocked(t.ground_heights(), dims, x, z)
            };
            // A drum's cell at the walk's height: its open floor within a
            // step of the walk, else its top floor.
            let walk_height = |c: Vec2| match f.floors(c.x, c.y) {
                Some(fl) => {
                    let walk = t.ground_at(c.x, c.y) + WALK;
                    fl.iter().rev().find(|g| g.open() && steps(g.h, walk)).map_or_else(
                        || fl.iter().filter(|g| g.is_some()).map(|g| g.h).fold(f32::NEG_INFINITY, f32::max),
                        |g| g.h,
                    )
                }
                None => t.height_at(c.x, c.y),
            };
            let mut seen = vec![false; f.nx * f.nz];
            for p in pieces(map) {
                let (a, b) = p.bounds();
                let (a, b) = (a - Vec2::splat(2.0 * CELL), b + Vec2::splat(2.0 * CELL));
                let (i0, k0) = (((a.x - f.origin.x) / FINE).floor() as i64, ((a.y - f.origin.y) / FINE).floor() as i64);
                let (i1, k1) = (((b.x - f.origin.x) / FINE).ceil() as i64, ((b.y - f.origin.y) / FINE).ceil() as i64);
                for k in k0..k1 {
                    for i in i0..i1 {
                        let c = f.origin + (Vec2::new(i as f32, k as f32) + 0.5) * FINE;
                        if c.x < a.x || c.x > b.x || c.y < a.y || c.y > b.y {
                            continue;
                        }
                        let at = f.index(c.x, c.y).unwrap_or_else(|| panic!("{map:?}: ({c}) is off the fine ground"));
                        if std::mem::replace(&mut seen[at], true) {
                            continue;
                        }
                        let solid = f.solid(c.x, c.y);
                        let h = walk_height(c);
                        let cliff = !solid
                            && [(FINE, 0.0), (-FINE, 0.0), (0.0, FINE), (0.0, -FINE)].iter().any(|&(dx, dz)| {
                                let n = c + Vec2::new(dx, dz);
                                f.index(n.x, n.y).is_some() && !f.solid(n.x, n.y) && !steps(walk_height(n), h)
                            });
                        let off = f.piece[at] == NO_PIECE && natural(c);
                        assert_eq!(t.blocked_at(c.x, c.y), solid || cliff || off,
                            "{map:?}: ({c}) solid {solid}, cliff {cliff}, natural {off}");
                    }
                }
            }
        }
    }

    /// The battlements' gaps are read from the models: the walk's, one
    /// every 2 m along the curtains, each place on the walk's front edge
    /// (the sill's inner face less a body's radius) with its sill half a
    /// metre over the walk; each drum's roof, every gap's place a roof place
    /// on the parapet ring, hugging the sill (its body clear of the stone
    /// by no more than a tenth of a metre, the grain of the room read beside
    /// the closed embrasure floor), its sill half a metre over the roof.
    #[test]
    fn the_battlements_gaps_are_read_from_the_models() {
        let t = build_terrain(MapKind::WallDebug);
        let fine = t.fine().expect("the wall's stone");
        let r = 0.5 * crate::sim::soldier::ready_body();
        let lane = walk_lane(r);
        let gaps = fine.walk_gaps();
        assert!(gaps.len() > 100, "{} gaps on the walk", gaps.len());
        for g in gaps {
            assert!((g.at.z - lane.across.1).abs() < 0.02, "the place {:?} is on the walk's front edge {}", g.at, lane.across.1);
            assert!((g.sill - g.at.y - 0.5).abs() < 0.05, "the sill {} is half a metre over the walk {}", g.sill, g.at.y);
            assert_eq!(g.face, Vec2::Y);
        }
        // Along a curtain (the stair's landing at x 46 to 52 aside) one
        // every 2 m.
        let curtain: Vec<f32> = gaps.iter().map(|g| g.at.x).filter(|x| (16.0..44.0).contains(x)).collect();
        assert!(curtain.windows(2).all(|w| (w[1] - w[0] - 2.0).abs() < 0.05), "{curtain:?}");
        for d in fine.towers() {
            assert!(d.gaps.len() >= 16, "{} gaps on the drum at {}", d.gaps.len(), d.centre);
            for g in &d.gaps {
                let k = d.roof_place_at(g.at.xz()).unwrap_or_else(|| panic!("the gap place {:?} is a roof place", g.at));
                assert!(d.roof_places[k].ring, "the gap place {:?} is on the parapet ring", g.at);
                let room = fine.room_at(g.at.x, g.at.z, g.at.y).expect("a floor");
                assert!(room >= r - 1e-4 && room < r + 0.1, "the place {:?} hugs the sill: room {room}", g.at);
                assert!((g.sill - d.roof - 0.5).abs() < 0.05, "the sill {} is half a metre over the roof {}", g.sill, d.roof);
            }
        }
    }

    /// Every gap of a drum's roof with a roof place at it has its cover
    /// spot behind a merlon: on the roof, the body clear of the stone, a
    /// body clear of every other gap's place and every other cover spot.
    #[test]
    fn every_roof_gap_has_its_cover_spot() {
        let t = build_terrain(MapKind::WallDebug);
        let fine = t.fine().expect("the wall's stone");
        let body = crate::sim::soldier::ready_body();
        for d in fine.towers() {
            for (k, g) in d.gaps.iter().enumerate() {
                if d.roof_place_at(g.at.xz()).is_none() {
                    continue;
                }
                let c = g.cover;
                assert!(c.x.is_finite(), "the gap {:?} of the drum at {} has a cover spot", g.at, d.centre);
                assert!(steps(c.y, d.roof), "the cover spot {c:?} is on the roof {}", d.roof);
                let room = fine.room_at(c.x, c.z, d.roof).expect("a floor");
                assert!(room >= 0.5 * body - 1e-4, "the body at {c:?} is clear of the stone: room {room}");
                for (j, o) in d.gaps.iter().enumerate().filter(|&(j, _)| j != k) {
                    assert!(o.at.xz().distance(c.xz()) >= body - 1e-4, "the cover spot {c:?} is a body clear of the gap's place {:?}", o.at);
                    if o.cover.x.is_finite() {
                        assert!(o.cover.xz().distance(c.xz()) >= body - 1e-4, "the cover spots {c:?} and {:?} ({k}, {j}) are a body apart", o.cover);
                    }
                }
                assert_eq!(d.cover_at(c.xz()).map(|o| o.at), Some(g.at));
            }
        }
    }
}
