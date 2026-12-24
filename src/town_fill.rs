//! The town's stone as its models have it: read once from the GLBs at
//! load, so the sim's ground can have more than one floor in one place
//! (a drum tower's room under its roof, the gate's passage under its
//! bridge) and the walls, posts and ceilings are where the models put
//! them.
//!
//! Per kind of piece, in the model's own frame, on the fine ground's
//! quarter-metre cells: vertical rays at sixteenth-metre sub-samples
//! meet the model's triangles, and their crossings, sorted and paired per
//! closed part, are the stone's spans. A sub-sample's stone is the union
//! of every part's spans there. Pieces stand on whole metres and turn in
//! quarter turns, so a model's cells and sub-samples fall on the world's
//! for every copy.
//!
//! - A cell's stone column: 64 slices of a quarter metre over the
//!   piece's ground, a slice stone where it is stone at more than half of
//!   the cell's sub-samples.
//! - A drum's floors (`Floor`), per world cell, from the stone of every
//!   piece there: the tops of the stone a man could stand on, with the
//!   stone over them, at most two per cell.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use bevy::math::{Vec2, Vec3, Vec3Swizzles};

use crate::town_layout::{Kind, Piece, FINE};

/// A stone column's slices: this high each, this many over the piece's
/// ground (16 m, past the merlons' 13.5 m).
pub const SLICE: f32 = 0.25;
pub const SLICES: usize = 64;
/// Sub-samples per cell side: a sixteenth of a metre apart.
pub const SUB: usize = 4;
pub const SUB_M: f32 = FINE / SUB as f32;
/// A ray's offset off the sub-sample's centre, a fraction of a millimetre,
/// so no ray runs exactly along a model's edge or through its vertex.
const JITTER: Vec2 = Vec2::new(0.000_137, 0.000_291);
/// The highest step a man takes onto the next floor: tops closer than
/// this in one cell are one floor.
pub(crate) use crate::town_layout::{over_a_step, steps, STEP};
/// How far out the distance to stone is looked for (m).
pub(crate) const SDF_REACH: f32 = 1.0;

/// One kind's model read for the sim.
pub struct Model {
    /// The model's ground rectangle's min corner, on whole cells, and its
    /// cells along x and z.
    pub lo: Vec2,
    pub nx: usize,
    pub nz: usize,
    /// Per sub-sample, row-major `nx * SUB` wide: its spans' range in
    /// `spans`.
    off: Vec<u32>,
    spans: Vec<[f32; 2]>,
    /// Per cell, row-major: the stone column, slice `s` in bit `s`.
    pub col: Vec<u64>,
    /// Per sub-sample, laid out as `off`: its own stone column, a slice
    /// stone where the slice's middle is stone there.
    sub_col: Vec<u64>,
    /// Rays that met some part an odd number of times: a part that is not
    /// closed there.
    pub odd: usize,
    /// The triangles, each with its part, and per cell the triangles whose
    /// ground rectangle meets it: for rays at any point (`spans_at`).
    tris: Vec<([Vec3; 3], u16)>,
    bin_off: Vec<u32>,
    bin: Vec<u32>,
}

/// The kinds read, in `Models::of` order.
const KINDS: [Kind; 9] = [
    Kind::Wall,
    Kind::Landing,
    Kind::Stair,
    Kind::Tower,
    Kind::Gatehouse,
    Kind::House(crate::town_layout::House::Humble),
    Kind::House(crate::town_layout::House::Market),
    Kind::House(crate::town_layout::House::Workshop),
    Kind::House(crate::town_layout::House::Merchant),
];

/// Every kind's model.
pub struct Models {
    models: Vec<Model>,
    /// How long the read took (ms).
    pub load_ms: f32,
}

impl Models {
    pub fn of(&self, kind: Kind) -> &Model {
        &self.models[KINDS.iter().position(|&k| k == kind).expect("every kind is read")]
    }

    /// The models' memory (bytes): the columns and the sub-samples' spans.
    pub fn bytes(&self) -> usize {
        self.models.iter().map(|m| m.col.len() * 8 + m.sub_col.len() * 8 + m.off.len() * 4 + m.spans.len() * 8).sum()
    }

    pub fn cells(&self) -> usize {
        self.models.iter().map(|m| m.nx * m.nz).sum()
    }
}

/// The models, read once per launch from assets/town.
pub fn models() -> Arc<Models> {
    static M: OnceLock<Arc<Models>> = OnceLock::new();
    M.get_or_init(|| {
        let t0 = std::time::Instant::now();
        let dir = crate::util::game_root().join("assets/town");
        let models = KINDS
            .iter()
            .map(|&kind| {
                let file = crate::town::FILES.iter().find(|f| f.0 == kind).expect("every kind has a file").1;
                Model::read(&dir.join(file)).unwrap_or_else(|e| panic!("town stone: {file}: {e}"))
            })
            .collect();
        let mut out = Models { models, load_ms: 0.0 };
        out.load_ms = t0.elapsed().as_secs_f32() * 1000.0;
        bevy::log::info!(
            "[terrain] model stone: {} cells of {} models in {:.0} ms, {:.2} MB",
            out.cells(),
            KINDS.len(),
            out.load_ms,
            out.bytes() as f32 / 1e6
        );
        Arc::new(out)
    })
    .clone()
}

/// Merge spans into disjoint ones, low to high.
fn merge(spans: &mut Vec<[f32; 2]>) {
    spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(spans.len());
    for s in spans.drain(..) {
        match out.last_mut() {
            Some(l) if s[0] <= l[1] => l[1] = l[1].max(s[1]),
            _ => out.push(s),
        }
    }
    *spans = out;
}

impl Model {
    fn read(path: &Path) -> Result<Model, String> {
        let mut tris = Vec::new();
        for (k, part) in crate::town::read_glb(path)?.into_iter().enumerate() {
            let p: Vec<Vec3> = part.positions.iter().map(|&v| part.matrix.transform_point3(Vec3::from(v))).collect();
            for t in part.indices.chunks_exact(3) {
                tris.push(([p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]], k as u16));
            }
        }
        let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
        for (t, _) in &tris {
            for v in t {
                lo = lo.min(v.xz());
                hi = hi.max(v.xz());
            }
        }
        let lo = (lo / FINE).floor() * FINE;
        let hi = (hi / FINE).ceil() * FINE;
        let (nx, nz) = (((hi.x - lo.x) / FINE).round() as usize, ((hi.y - lo.y) / FINE).round() as usize);
        // Bin the triangles by the cells their ground rectangle meets; a
        // triangle seen edge on from above is met by no vertical ray.
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nx * nz];
        for (j, (t, _)) in tris.iter().enumerate() {
            let (a, b, c) = (t[0].xz(), t[1].xz(), t[2].xz());
            if (b - a).perp_dot(c - a).abs() < 1e-9 {
                continue;
            }
            let (tlo, thi) = (a.min(b).min(c), a.max(b).max(c));
            let (i0, k0) = (((tlo.x - lo.x) / FINE).floor().max(0.0) as usize, ((tlo.y - lo.y) / FINE).floor().max(0.0) as usize);
            let (i1, k1) = ((((thi.x - lo.x) / FINE).floor() as usize).min(nx - 1), (((thi.y - lo.y) / FINE).floor() as usize).min(nz - 1));
            for k in k0..=k1 {
                for i in i0..=i1 {
                    lists[k * nx + i].push(j as u32);
                }
            }
        }
        let mut bin_off = Vec::with_capacity(nx * nz + 1);
        let mut bin = Vec::new();
        for l in &lists {
            bin_off.push(bin.len() as u32);
            bin.extend_from_slice(l);
        }
        bin_off.push(bin.len() as u32);
        let mut m = Model { lo, nx, nz, off: Vec::new(), spans: Vec::new(), col: vec![0; nx * nz], sub_col: Vec::new(), odd: 0, tris, bin_off, bin };
        let (sx, sz) = (nx * SUB, nz * SUB);
        let mut off = Vec::with_capacity(sx * sz + 1);
        let mut spans = Vec::new();
        let mut odd = 0;
        for k in 0..sz {
            for i in 0..sx {
                off.push(spans.len() as u32);
                let p = lo + (Vec2::new(i as f32, k as f32) + 0.5) * SUB_M + JITTER;
                let (s, o) = m.cast(p);
                odd += o as usize;
                spans.extend(s);
            }
        }
        off.push(spans.len() as u32);
        (m.off, m.spans, m.odd) = (off, spans, odd);
        // Each sub-sample's column: the slices whose middles its spans
        // cover; a cell's column has the slices stone at more than half of
        // its sub-samples.
        m.sub_col = (0..sx * sz)
            .map(|j| {
                m.sub(j % sx, j / sx).iter().fold(0u64, |c, s| {
                    let (a, b) = (((s[0] / SLICE) - 0.5).ceil().max(0.0) as usize, ((s[1] / SLICE) - 0.5).floor());
                    if b < 0.0 || a >= SLICES {
                        return c;
                    }
                    let b = (b as usize).min(SLICES - 1);
                    if a > b { c } else { c | ((!0u64 >> (SLICES - 1 - b)) & (!0u64 << a)) }
                })
            })
            .collect();
        for k in 0..nz {
            for i in 0..nx {
                let mut count = [0u8; SLICES];
                for dz in 0..SUB {
                    for dx in 0..SUB {
                        let c = m.sub_col[(k * SUB + dz) * sx + i * SUB + dx];
                        for (s, n) in count.iter_mut().enumerate() {
                            *n += (c >> s & 1) as u8;
                        }
                    }
                }
                m.col[k * nx + i] = count.iter().enumerate().filter(|c| *c.1 as usize * 2 > SUB * SUB).fold(0, |c, (s, _)| c | 1 << s);
            }
        }
        Ok(m)
    }

    /// The stone's spans on the vertical through the model point `p`, low
    /// to high, and whether some part was met an odd number of times.
    fn cast(&self, p: Vec2) -> (Vec<[f32; 2]>, bool) {
        let g = (p - self.lo) / FINE;
        if g.x < 0.0 || g.y < 0.0 || g.x as usize >= self.nx || g.y as usize >= self.nz {
            return (Vec::new(), false);
        }
        let c = g.y as usize * self.nx + g.x as usize;
        let mut hits: Vec<(u16, f32)> = Vec::new();
        for &j in &self.bin[self.bin_off[c] as usize..self.bin_off[c + 1] as usize] {
            let (t, part) = &self.tris[j as usize];
            let (a, b, cc) = (t[0].xz(), t[1].xz(), t[2].xz());
            let area = (b - a).perp_dot(cc - a);
            let (w0, w1, w2) = ((b - p).perp_dot(cc - p) / area, (cc - p).perp_dot(a - p) / area, (a - p).perp_dot(b - p) / area);
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                hits.push((*part, w0 * t[0].y + w1 * t[1].y + w2 * t[2].y));
            }
        }
        hits.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let mut spans = Vec::new();
        let mut odd = false;
        for part in hits.chunk_by(|a, b| a.0 == b.0) {
            odd |= part.len() % 2 == 1;
            spans.extend(part.chunks_exact(2).map(|w| [w[0].1, w[1].1]));
        }
        merge(&mut spans);
        (spans, odd)
    }

    /// The spans of the sub-sample at `(i, k)` of the sub-sample grid.
    fn sub(&self, i: usize, k: usize) -> &[[f32; 2]] {
        let s = k * self.nx * SUB + i;
        &self.spans[self.off[s] as usize..self.off[s + 1] as usize]
    }

    /// The spans of the sub-sample holding the model point `l`, none off
    /// the model.
    pub fn sub_at(&self, l: Vec2) -> &[[f32; 2]] {
        let g = (l - self.lo) / SUB_M;
        if g.x < 0.0 || g.y < 0.0 || g.x as usize >= self.nx * SUB || g.y as usize >= self.nz * SUB {
            return &[];
        }
        self.sub(g.x as usize, g.y as usize)
    }

    /// The stone's spans on the vertical through the model point `l`
    /// exactly, low to high: a ray cast there.
    pub fn spans_at(&self, l: Vec2) -> Vec<[f32; 2]> {
        self.cast(l + JITTER).0
    }
}

/// What the world point `p` is on the drum `piece` at the walk's height
/// `walk` over its ground, by its model's stone at the sub-sample there:
/// clear, with the floor's height, where a floor the tallest man stands
/// on lies within a step of the walk (a door, the room, the hall, the
/// stair's foot); else solid, with the stone's top. None off the model's
/// stone. The 2 m vertex grid the route planner walks reads the drums so.
pub fn walk_read(models: &Models, piece: &Piece, p: Vec2, walk: f32, tallest: f32) -> Option<(bool, f32)> {
    let spans = models.of(piece.kind).sub_at(piece.local_point(p));
    let top = spans.last()?[1];
    let floor = surfaces(spans).filter(|t| t.1 - t.0 >= tallest && steps(t.0, walk)).map(|t| t.0).last();
    Some(floor.map_or((false, top), |h| (true, h)))
}

/// The highest surface under `y` over the ground, with the stone over it,
/// on the vertical through the world point `p` exactly: rays cast there
/// through every piece's model, their stone joined.
pub fn floor_under_at(models: &Models, pieces: &[Piece], p: Vec2, y: f32) -> Option<(f32, f32)> {
    let mut spans = Vec::new();
    for q in pieces {
        spans.extend(models.of(q.kind).spans_at(q.local_point(p)));
    }
    merge(&mut spans);
    surfaces(&spans).filter(|t| t.0 <= y).last()
}

/// The top of a stone column over its ground: the highest stone slice's
/// top, nothing for no stone.
#[inline]
pub fn col_top(c: u64) -> f32 {
    (SLICES - c.leading_zeros() as usize) as f32 * SLICE
}

impl Model {

    /// The stone column of the cell holding the model point `l`, nothing
    /// off the model.
    pub fn col_at(&self, l: Vec2) -> u64 {
        let g = (l - self.lo) / FINE;
        if g.x < 0.0 || g.y < 0.0 || g.x as usize >= self.nx || g.y as usize >= self.nz {
            return 0;
        }
        self.col[g.y as usize * self.nx + g.x as usize]
    }

    /// The stone column of the sub-sample holding the model point `l`,
    /// nothing off the model.
    pub fn sub_col_at(&self, l: Vec2) -> u64 {
        let g = (l - self.lo) / SUB_M;
        if g.x < 0.0 || g.y < 0.0 || g.x as usize >= self.nx * SUB || g.y as usize >= self.nz * SUB {
            return 0;
        }
        self.sub_col[g.y as usize * self.nx * SUB + g.x as usize]
    }
}

/// The surfaces on a vertical with the stone `spans`: the ground, where
/// no stone covers it, and each span's top, each with the bottom of the
/// stone over it (infinite under the sky).
fn surfaces(spans: &[[f32; 2]]) -> impl Iterator<Item = (f32, f32)> + '_ {
    let ground = spans.first().is_none_or(|s| s[0] > 0.01).then(|| (0.0, spans.first().map_or(f32::INFINITY, |s| s[0])));
    ground.into_iter().chain(
        spans
            .iter()
            .enumerate()
            .filter(|(_, s)| s[1] > 0.01)
            .map(|(j, s)| (s[1], spans.get(j + 1).map_or(f32::INFINITY, |n| n[0]))),
    )
}

/// One floor of a fine cell: its height (the mean of its sub-samples'
/// tops, so where a cell lies across a step of the spiral it is between
/// the two treads), the bottom of the stone over it, the distance from
/// the cell's centre to stone in a standing man's body over it or to a
/// drop off it (`sdf`, capped at a metre), how far a straight line from
/// it may go on floors within a step of it (`clear`, capped), and its
/// flags. Heights are the world's, the piece's ground included.
#[derive(Clone, Copy, Debug)]
pub struct Floor {
    pub h: f32,
    pub ceil: f32,
    pub sdf: f32,
    pub clear: f32,
    pub flags: u8,
    /// In a drum with a way (town_layout.rs `mark_narrow`), how far a man
    /// walks to here from its first door (m): further in along a stair is
    /// further up it. NaN elsewhere.
    pub along: f32,
}

/// A floor's flags: there is one; the tallest man stands under its
/// ceiling; its tops in the cell span a `STEP` or more (the cell lies
/// across more than one of the spiral's risers, or near its post); a
/// 4-neighbour drops a `STEP` or more from it with no floor between, so
/// no man's centre stands on it.
pub const FL_SOME: u8 = 1;
pub const FL_STAND: u8 = 2;
pub const FL_STEEP: u8 = 4;
pub const FL_BLOCKED: u8 = 8;
/// Two bodies do not fit abreast on it (town_layout.rs `mark_narrow`).
pub const FL_NARROW: u8 = 16;
/// A ledge no man stands on (town_layout.rs `mark_ledges`): closed, and no
/// footing for the floor read between the cells beside it either.
pub const FL_LEDGE: u8 = 32;

impl Floor {
    pub const NONE: Floor = Floor { h: 0.0, ceil: 0.0, sdf: 0.0, clear: 0.0, flags: 0, along: f32::NAN };

    pub fn is_some(&self) -> bool {
        self.flags & FL_SOME != 0
    }

    /// A man's centre may stand on it: the tallest man stands under its
    /// ceiling, no drop is beside it, and the cell's centre is half a cell
    /// clear of stone, so a stair's casing thinner than a cell still
    /// stands between the cells on either side of it.
    pub fn open(&self) -> bool {
        self.flags & (FL_SOME | FL_STAND | FL_BLOCKED) == FL_SOME | FL_STAND && self.sdf >= FINE * 0.5
    }
}

/// Of the floors `floors`, the one a man whose feet are at `feet` stands
/// on: the highest he steps up onto, less than a step above his feet
/// (town_layout.rs `over_a_step`). None where every floor is higher.
#[inline]
pub fn pick(floors: &[Floor; 2], feet: f32) -> Option<&Floor> {
    floors.iter().rev().find(|f| f.is_some() && !over_a_step(f.h, feet))
}

/// One drum piece's floors (a tower or the gatehouse): per world cell of
/// its rectangle, row-major from `(i0, k0)` on the fine grid, `w` wide,
/// whether its model has stone there and the cell's floors.
#[derive(Clone)]
pub struct PieceFloors {
    pub piece: u16,
    pub i0: usize,
    pub k0: usize,
    pub w: usize,
    pub d: usize,
    pub model: Vec<bool>,
    pub cells: Vec<[Floor; 2]>,
}

impl PieceFloors {
    pub fn bytes(&self) -> usize {
        self.cells.len() * std::mem::size_of::<[Floor; 2]>() + self.model.len()
    }
}

/// The floors of the drum `pieces[k]` on the fine grid at `origin`, from
/// the stone of every piece over each sub-sample (`near_of(x, z)` lists
/// the pieces that may stand over the world point): the curtain units'
/// ends overlap the drum's rim. `base` is the ground the pieces stand on.
/// Also counts the cells that had more than two floors, of which the
/// lowest two are kept.
pub fn piece_floors(
    models: &Models,
    pieces: &[Piece],
    k: usize,
    origin: Vec2,
    near_of: &impl Fn(Vec2) -> Vec<u16>,
    tallest: f32,
    base: f32,
) -> (PieceFloors, usize) {
    let piece = &pieces[k];
    let (a, b) = piece.bounds();
    let (i0, k0) = (((a.x - origin.x) / FINE).round() as usize, ((a.y - origin.y) / FINE).round() as usize);
    let (w, d) = (((b.x - a.x) / FINE).round() as usize, ((b.y - a.y) / FINE).round() as usize);
    // The world sub-samples over the rectangle and a reach more, with the
    // union of every piece's stone at each.
    let m = (SDF_REACH / SUB_M).ceil() as usize;
    let (sw, sd) = (w * SUB + 2 * m, d * SUB + 2 * m);
    let s0 = origin + Vec2::new(i0 as f32, k0 as f32) * FINE - Vec2::splat(m as f32 * SUB_M);
    let mut off = Vec::with_capacity(sw * sd + 1);
    let mut spans: Vec<[f32; 2]> = Vec::new();
    let mut here = Vec::new();
    let mut list: Option<(Vec2, Vec<u16>)> = None;
    for sk in 0..sd {
        for si in 0..sw {
            off.push(spans.len() as u32);
            let p = s0 + (Vec2::new(si as f32, sk as f32) + 0.5) * SUB_M;
            // The pieces near a 4 m block are the same for all of it.
            let key = (p / (FINE * 16.0)).floor();
            if list.as_ref().is_none_or(|l| l.0 != key) {
                list = Some((key, near_of(p)));
            }
            here.clear();
            for &j in &list.as_ref().expect("just set").1 {
                let q = &pieces[j as usize];
                here.extend_from_slice(models.of(q.kind).sub_at(q.local_point(p)));
            }
            merge(&mut here);
            spans.extend_from_slice(&here);
        }
    }
    off.push(spans.len() as u32);
    let at = |si: usize, sk: usize| &spans[off[sk * sw + si] as usize..off[sk * sw + si + 1] as usize];
    let own = models.of(piece.kind);
    let mut model = vec![false; w * d];
    let mut cells = vec![[Floor::NONE; 2]; w * d];
    let mut crowded = 0;
    for ck in 0..d {
        for ci in 0..w {
            let c = origin + (Vec2::new((i0 + ci) as f32, (k0 + ck) as f32) + 0.5) * FINE;
            let has = (0..SUB * SUB).any(|s| {
                let off = (Vec2::new((s % SUB) as f32, (s / SUB) as f32) + 0.5) * SUB_M - FINE * 0.5;
                !own.sub_at(piece.local_point(c + off)).is_empty()
            });
            if !has {
                continue;
            }
            model[ck * w + ci] = true;
            // The tops of the cell's sub-samples, low to high, cut into
            // floors where two tops are a step or more apart: the spiral's
            // treads, a third of a metre each, are one floor, a ramp.
            // A gap under stone lower than the tallest man (under a tread's
            // slab) holds no one and is no floor.
            let mut tops: Vec<(f32, f32)> = Vec::new();
            for dz in 0..SUB {
                for dx in 0..SUB {
                    tops.extend(surfaces(at(m + ci * SUB + dx, m + ck * SUB + dz)).filter(|t| t.1 - t.0 >= tallest));
                }
            }
            tops.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut floors: Vec<Floor> = Vec::new();
            for g in tops.chunk_by(|a, b| steps(a.0, b.0)) {
                let h = g.iter().map(|t| t.0).sum::<f32>() / g.len() as f32;
                let ceil = g.iter().map(|t| t.1).fold(f32::INFINITY, f32::min);
                let steep = over_a_step(g.last().expect("a floor has a top").0, g[0].0);
                let mut flags = FL_SOME;
                if ceil - h >= tallest {
                    flags |= FL_STAND;
                }
                if steep {
                    flags |= FL_STEEP;
                }
                floors.push(Floor { h, ceil, sdf: 0.0, clear: 0.0, flags, along: f32::NAN });
            }
            crowded += (floors.len() > 2) as usize;
            for (slot, f) in cells[ck * w + ci].iter_mut().zip(floors) {
                *slot = f;
            }
            // Each floor's distance to the nearest sub-sample that stops a
            // standing man: stone in his body over the floor, or no surface
            // near it but a lower one, a drop. Near him a step stops
            // neither; farther off, the rise or fall that counts grows as
            // ground steeper than walkable ground does (`SLOPE_BLOCK` per
            // metre), so the next treads of a stair round him, a third of
            // a metre a tread, are footing, not a wall or a drop.
            let centre = Vec2::new((m + ci * SUB) as f32 + SUB as f32 * 0.5, (m + ck * SUB) as f32 + SUB as f32 * 0.5);
            for f in cells[ck * w + ci].iter_mut().filter(|f| f.is_some()) {
                let mut best = SDF_REACH * SDF_REACH / (SUB_M * SUB_M);
                let (mut best_free, mut inside) = (f32::INFINITY, false);
                let r = m as isize;
                for dk in -r..=r {
                    for di in -r..=r {
                        let (si, sk) = ((centre.x as isize + di) as usize, (centre.y as isize + dk) as usize);
                        let dd = (si as f32 + 0.5 - centre.x).powi(2) + (sk as f32 + 0.5 - centre.y).powi(2);
                        if dd >= best && dd >= best_free {
                            continue;
                        }
                        let allow = STEP + crate::terrain::SLOPE_BLOCK * dd.sqrt() * SUB_M;
                        let (lo, hi) = (f.h + allow, f.h + tallest);
                        let s = at(si, sk);
                        let stone = s.iter().any(|sp| sp[0] < hi && sp[1] > lo);
                        let under = surfaces(s).map(|t| t.0).filter(|&t| t <= lo).fold(f32::NEG_INFINITY, f32::max);
                        let blocked = stone || under < f.h - allow;
                        if blocked {
                            best = best.min(dd);
                        } else {
                            best_free = best_free.min(dd);
                        }
                        inside |= blocked && dd <= 0.5;
                    }
                }
                f.sdf = if inside && best_free.sqrt() > best.sqrt() {
                    -(best_free.sqrt() - 0.5) * SUB_M
                } else {
                    ((best.sqrt() - 0.5) * SUB_M).min(SDF_REACH)
                };
            }
            for f in cells[ck * w + ci].iter_mut().filter(|f| f.is_some()) {
                f.h += base;
                f.ceil += base;
            }
        }
    }
    (PieceFloors { piece: k as u16, i0, k0, w, d, model, cells }, crowded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::MapKind;
    use crate::town_layout::{pieces, Surface};

    /// Every part of every model is closed: no ray meets one an odd number
    /// of times.
    #[test]
    fn every_models_parts_are_closed() {
        let ms = models();
        for (kind, m) in KINDS.iter().zip(&ms.models) {
            assert_eq!(m.odd, 0, "{kind:?}: {} rays meet a part an odd number of times", m.odd);
        }
    }

    /// The wall units, the landings and the stairs are prisms: away from
    /// their edges the stone column's top is the hand-written top of the
    /// piece's solid parts (`Piece::top`) on them and its floor on its
    /// clear surface (`Piece::raise_clamped`), within one slice. A house is
    /// not a prism (its upper storey overhangs, a market's ground floor is
    /// open, a workshop has a lean-to, its roof is pitched): away from its
    /// edges its column has stone.
    #[test]
    fn the_prisms_columns_meet_the_hand_written_tops() {
        let ms = models();
        for p in pieces(MapKind::WalledTown) {
            if matches!(p.kind, Kind::Tower | Kind::Gatehouse) {
                continue;
            }
            let m = ms.of(p.kind);
            let (a, b) = p.bounds();
            let mut checked = 0;
            let mut y = a.y + FINE * 0.5;
            while y < b.y {
                let mut x = a.x + FINE * 0.5;
                while x < b.x {
                    let c = Vec2::new(x, y);
                    x += FINE;
                    let around = [(0.0, 0.0), (FINE, 0.0), (-FINE, 0.0), (0.0, FINE), (0.0, -FINE), (FINE, FINE), (-FINE, -FINE), (FINE, -FINE), (-FINE, FINE)];
                    let want = |q: Vec2| match p.surface(q) {
                        Some(Surface::Solid) => Some(p.top(q)),
                        Some(Surface::Clear) => Some(p.raise_clamped(q)),
                        None => None,
                    };
                    let Some(w) = want(c) else { continue };
                    // Away from an edge: the cell and its eight neighbours
                    // have the same top by hand and, except under a house's
                    // pitched roof, by the model, and the
                    // cell is half a metre inside the bounds.
                    let even = around.iter().all(|&(dx, dz)| {
                        let q = c + Vec2::new(dx * 2.0, dz * 2.0);
                        want(q).is_some_and(|v| (v - w).abs() < 0.3)
                            && (matches!(p.kind, Kind::House(_))
                                || (col_top(m.col_at(p.local_point(q))) - col_top(m.col_at(p.local_point(c)))).abs() < 0.01)
                    });
                    // A house's upper storey overhangs its ground floor.
                    let inset = if matches!(p.kind, Kind::House(_)) { 1.5 } else { 0.5 };
                    if !even || c.x < a.x + inset || c.x > b.x - inset || c.y < a.y + inset || c.y > b.y - inset {
                        continue;
                    }
                    let col = m.col_at(p.local_point(c));
                    checked += 1;
                    if let Kind::House(_) = p.kind {
                        assert!(col != 0, "{p:?} at {c}: no stone over the house's floor");
                    } else {
                        let top = col_top(col);
                        assert!((top - w).abs() <= SLICE + 1e-4, "{p:?} at {c}: the column's top {top}, by hand {w}");
                    }
                }
                y += FINE;
            }
            assert!(checked > 0, "{p:?}: no cell away from its edges");
        }
    }

    /// A drum by the asset builder's own numbers: its kind, its centre's
    /// x, its radius, its stair's axis (z), the radii of the stair's
    /// walking lines, its hall's ceiling and the z of its stair's landings.
    struct Drum {
        kind: Kind,
        cx: f32,
        r: f32,
        axis_z: f32,
        lines: &'static [f32],
        hall: f32,
        landing_z: f32,
        casing_r: f32,
    }

    /// The standalone tower centred at x = 0, the gatehouse's drums at -10
    /// and 10.
    fn drums() -> [Drum; 3] {
        let gate = |cx: f32| Drum { kind: Kind::Gatehouse, cx, r: 6.0, axis_z: -0.8, lines: &[1.0], hall: 11.02, landing_z: 0.4, casing_r: 1.82 };
        [Drum { kind: Kind::Tower, cx: 0.0, r: 8.0, axis_z: -1.2, lines: &[0.95, 2.15], hall: 11.1, landing_z: 0.8, casing_r: 2.92 }, gate(-10.0), gate(10.0)]
    }

    /// The highest top under `y` on the vertical at `l`, and the stone
    /// over it.
    fn floor_under(m: &Model, l: Vec2, y: f32) -> (f32, f32) {
        surfaces(&m.spans_at(l)).filter(|t| t.0 <= y).last().expect("a floor")
    }

    /// Each of a spiral's 12 treads is 8 + (i + 1) / 3 m up at its middle,
    /// 20 degrees per tread from 330 degrees on, on each walking line, as
    /// the asset's builder lays them.
    #[test]
    fn the_treads_stand_where_the_builder_put_them() {
        let ms = models();
        for d in drums() {
            let m = ms.of(d.kind);
            for &rad in d.lines {
                for i in 0..12 {
                    let a = (330.0 + (i as f32 + 0.5) * 20.0f32).to_radians();
                    let l = Vec2::new(d.cx + rad * a.cos(), d.axis_z - rad * a.sin());
                    let want = 8.0 + (i + 1) as f32 / 3.0;
                    let (h, _) = floor_under(m, l, want + 0.1);
                    assert!((h - want).abs() <= 0.02, "{:?} at {}: tread {i} at {l} is {h} m, the builder's {want}", d.kind, d.cx);
                }
            }
        }
    }

    /// The ceilings the asset's builder gives over the 8 m floor: the
    /// door's lintel at 11 m, the hall's ceiling (11.1 m in the standalone
    /// tower's room, 11.02 in a gate drum's hall), the stair's entrance at
    /// 11, the roof landing's underside over the foot landing at 11.72 and
    /// an arrow loop's recess at 10.6.
    #[test]
    fn the_ceilings_stand_where_the_builder_put_them() {
        let ms = models();
        for d in drums() {
            let m = ms.of(d.kind);
            let ceil = |l: Vec2| floor_under(m, Vec2::new(d.cx, 0.0) + l, 8.1);
            let near = |what: &str, (f, c): (f32, f32), want: f32| {
                assert!((f - 8.0).abs() <= 0.06 && (c - want).abs() <= 0.02, "{:?} at {}: {what}: floor {f}, ceiling {c}, the builder's {want}", d.kind, d.cx);
            };
            near("the door", ceil(Vec2::new(d.r - 0.5, 0.0)), 11.0);
            near("the hall", ceil(Vec2::new(-(d.r - 2.5), 0.5)), d.hall);
            near("the stair's entrance", ceil(Vec2::new(0.0, d.axis_z + d.casing_r)), 11.0);
            near("the foot landing", ceil(Vec2::new(0.0, d.landing_z)), 11.72);
            near("the outer recess", ceil(Vec2::new(0.0, d.r - 1.7)), 10.6);
        }
    }
}
