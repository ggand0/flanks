//! Places on shared ground. A regiment's places are its own grid
//! (formation.rs `assign_slots`), and two friendly regiments ordered onto
//! the same ground have two grids on it: 1.4 m apart each, with bodies of
//! 0.9 m, so nearly every place of one lies within a body of a place of
//! the other and no soldier can stand on it. A place the bodies cannot
//! hold is no place: the soldiers of both walk at them for good.
//!
//! So the places are dealt. The regiment ordered to its ground first has
//! it by right and keeps its grid. A soldier of a regiment ordered there
//! later whose own place lies within a body of a place already dealt
//! takes the nearest point that is clear of them, at the middle of the
//! room it has there: between four soldiers of a grid in normal order
//! that is the middle of the four, 0.99 m from each. He walks to it and
//! holds it as any soldier holds his place. Where there is no such point
//! within `REACH` of his own place the ground is full (three regiments
//! on one spot, or the last few of a regiment laid exactly on another),
//! and he takes the first clear point at the crowd's edge, on the line
//! from the middle of the places already dealt out through his own: the
//! surplus stands round the ground, each at a place with room.
//!
//! Getting there: a soldier stopped short of his place on shared ground
//! changes places with a soldier nearer to it (`change_places`).
//!
//! Dealt on events, never per tick: when a regiment's ground changes (an
//! order, a re-dress, the open order, closed ranks), it and the regiments
//! whose blocks reach its old or new ground are dealt again, the earlier
//! ordered first. `Units::home` holds the place a soldier walks to;
//! `Units::slot` keeps the place of his own grid.

use bevy::prelude::*;
use std::collections::HashMap;

use crate::formation::{FormShape, FormSpacing};
use crate::orders::{GroupData, Groups, Order};
use crate::units::Units;

/// How far from his own place a soldier takes a clear point (metres): two
/// places of the normal order and a step. Beyond it the ground is full.
const REACH: f32 = 3.0;
/// The step of the search for a clear point (metres).
const STEP: f32 = 0.1;
/// How far out a soldier whose ground is full within `REACH` looks for the
/// crowd's edge, and in what steps (metres).
const EDGE_REACH: f32 = 120.0;
const EDGE_STEP: f32 = 0.3;
/// A point with this much more than a body to every place round it is in
/// the middle of its room (metres): the middle of four soldiers in normal
/// order has 0.09.
const ROOM: f32 = 0.09;

/// FL_SHARE_GROUND=0 leaves every soldier his own grid's place, and the
/// sim as it was before the places were dealt. Only under the friction
/// contact, whose bodies do not overlap.
pub(crate) fn on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::sim::soldier::friction_contact() && crate::util::env_or("FL_SHARE_GROUND", 1u32) != 0)
}

/// What of a regiment decides where its places lie.
#[derive(Clone, Copy, PartialEq, Default)]
struct Ground {
    /// It lays places on ground it holds or marches to (`lays_places`).
    lays: bool,
    point: Vec2,
    /// The ground it holds: `point`, or for a regiment in the open order
    /// the anchor it had closed (opening moves the anchor along the
    /// facing; the regiment has not gone anywhere).
    held: Vec2,
    facing: f32,
    files: u32,
    spacing: Option<FormSpacing>,
    open: (u8, f32, bool, f32, f32),
    slots_dealt: u32,
    count: usize,
    /// Fighting: its places are left as they are.
    fights: bool,
}

/// Each regiment's ground as it was last dealt, and the tick of the
/// order that put it there.
#[derive(Resource, Default)]
pub struct SharedGround {
    seen: Vec<Ground>,
    since: Vec<u32>,
    /// The regiment's block lies on a friend's (`blocks_meet`): only such
    /// a regiment's soldiers change places (`change_places`).
    shares: Vec<bool>,
    /// The chain of overlapping blocks the regiment belongs to: the lowest
    /// regiment of it. Regiments of one chain are dealt together, and
    /// their soldiers may hold each other's points (`change_places`).
    chain: Vec<usize>,
    /// It has stood on shared ground and not every soldier of it has
    /// stood at his place since (`change_places`).
    mixed: Vec<bool>,
    /// The tick its places were last dealt.
    dealt_at: Vec<u32>,
    battle: u32,
}

/// Whether the blocks of two regiments, each about the point its places
/// are laid about, lie on each other: the rectangles of their outer
/// places overlap. Two blocks side by side, a file's pitch apart, do not.
fn blocks_meet(a: &GroupData, b: &GroupData) -> bool {
    let (ra, rb) = (
        crate::formation::block_rect_with(a, point_of(a), 0.0),
        crate::formation::block_rect_with(b, point_of(b), 0.0),
    );
    let d = rb.centre - ra.centre;
    let dist = d.length();
    dist < 1e-3 || {
        // No axis of either block parts them (two rectangles).
        let axes = [ra.fwd, Vec2::new(ra.fwd.y, -ra.fwd.x), rb.fwd, Vec2::new(rb.fwd.y, -rb.fwd.x)];
        axes.iter().all(|&u| d.dot(u).abs() < ra.reach_along(u) + rb.reach_along(u))
    }
}

/// Whether a regiment lays places on ground: a living, unbroken block in
/// ranks, off a lane, holding or marching to a point.
fn lays_places(gd: &GroupData) -> bool {
    gd.count > 0
        && !gd.state.is_broken()
        && gd.shape == FormShape::Rect
        && gd.files > 0
        && !gd.lane
        && gd.lane_fill.is_none()
        && !matches!(gd.order, Some(Order::Attack(_)))
}

/// Where a regiment's places are laid about: its order's point, else its
/// anchor.
fn point_of(gd: &GroupData) -> Vec2 {
    match gd.order {
        Some(Order::Move(p)) => p,
        _ => gd.anchor,
    }
}

fn ground_of(gd: &GroupData) -> Ground {
    Ground {
        lays: lays_places(gd),
        point: point_of(gd),
        held: if gd.spacing == FormSpacing::Open { crate::formation::hold_point(gd) } else { point_of(gd) },
        facing: gd.facing,
        files: gd.files,
        spacing: Some(gd.spacing),
        open: if gd.spacing == FormSpacing::Open {
            (gd.open.files, gd.open.pitch, gd.open.across, gd.open.front, gd.open.back)
        } else {
            (0, 0.0, false, 0.0, 0.0)
        },
        slots_dealt: gd.slots_dealt,
        count: gd.count,
        fights: gd.engaged || gd.melee_ticks > 0,
    }
}

/// Whether the change from `a` to `b` is a new order of the player's or
/// the script's (the point, the facing, the files), not the regiment's own
/// opening, closing or closing of ranks.
fn ordered_anew(a: &Ground, b: &Ground) -> bool {
    a.lays != b.lays || a.held.distance_squared(b.held) > 1e-4 || a.facing != b.facing || a.files != b.files
}

/// The places already dealt about a regiment's ground, in cells of a
/// body's width.
struct Taken {
    cell: f32,
    cells: HashMap<(i32, i32), Vec<Vec2>>,
    /// The places in the order they were added: every walk over them goes
    /// through this, never through the map, whose order changes from run
    /// to run.
    all: Vec<Vec2>,
}

impl Taken {
    fn new(cell: f32) -> Self {
        Taken { cell, cells: HashMap::new(), all: Vec::new() }
    }

    fn key(&self, p: Vec2) -> (i32, i32) {
        ((p.x / self.cell).floor() as i32, (p.y / self.cell).floor() as i32)
    }

    fn add(&mut self, p: Vec2) {
        let k = self.key(p);
        self.cells.entry(k).or_default().push(p);
        self.all.push(p);
    }

    /// The square of the distance from `p` to the nearest place within a
    /// cell of it; `f32::INFINITY` for none.
    fn nearest2(&self, p: Vec2) -> f32 {
        let (cx, cz) = self.key(p);
        let mut best = f32::INFINITY;
        for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(v) = self.cells.get(&(cx + dx, cz + dz)) {
                    for q in v {
                        best = best.min(q.distance_squared(p));
                    }
                }
            }
        }
        best
    }

    /// No place within `body` of `p`.
    fn clear(&self, p: Vec2, body: f32) -> bool {
        self.nearest2(p) >= body * body
    }
}

/// The clear point nearest `own`, within `REACH`, moved to the middle of
/// its room: searched ring by ring, `STEP` apart, then stepped away from
/// the nearest places while that gains room, `ROOM` at most. None where
/// the ground within reach is full.
fn clear_point(near2: impl Fn(Vec2) -> f32, own: Vec2, body: f32) -> Option<Vec2> {
    let rings = (REACH / STEP) as usize;
    let mut found = None;
    'search: for r in 1..=rings {
        let radius = r as f32 * STEP;
        let n = ((std::f32::consts::TAU * radius / STEP).ceil() as usize).max(8);
        for k in 0..n {
            let a = k as f32 * std::f32::consts::TAU / n as f32;
            let p = own + Vec2::new(a.cos(), a.sin()) * radius;
            if near2(p) >= body * body {
                found = Some(p);
                break 'search;
            }
        }
    }
    let mut p = found?;
    let want = (body + ROOM) * (body + ROOM);
    let mut room = near2(p);
    for _ in 0..12 {
        if room >= want {
            break;
        }
        let mut best = (room, p);
        for k in 0..8 {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            let q = p + Vec2::new(a.cos(), a.sin()) * 0.03;
            let r = near2(q);
            if r > best.0 {
                best = (r, q);
            }
        }
        if best.0 <= room {
            break;
        }
        (room, p) = best;
    }
    Some(p)
}

/// The places of regiment `b`'s soldiers `men` against the places
/// `taken` holds: each soldier's own place (`slot`) where it is clear;
/// else the place he was dealt before (`home`) while that is still clear;
/// else the nearest clear point, the soldiers with the shortest way
/// first. Writes `home` and returns how many stand off their own places
/// and how many found no room. The places it deals are added to `taken`.
fn deal(units: &mut Units, men: &[u32], point: Vec2, taken: &mut Taken, body: f32) -> (usize, usize) {
    // His own grid's places that are clear are kept, and hold their
    // ground against the points dealt after them.
    let mut contested: Vec<u32> = Vec::new();
    let mut mine = Taken::new(taken.cell);
    for &i in men {
        let own = point + units.slot[i as usize];
        if taken.clear(own, body) {
            units.home[i as usize] = units.slot[i as usize];
            mine.add(own);
        } else {
            contested.push(i);
        }
    }
    let clear = |taken: &Taken, mine: &Taken, p: Vec2| taken.clear(p, body) && mine.clear(p, body);
    // A point dealt before that is still clear is kept: a regiment dealt
    // again for a change elsewhere does not shift.
    let mut open: Vec<u32> = Vec::new();
    for &i in &contested {
        let had = point + units.home[i as usize];
        if units.home[i as usize] != units.slot[i as usize] && clear(taken, &mine, had) {
            mine.add(had);
        } else {
            open.push(i);
        }
    }
    // The rest by the length of their way to a clear point, shortest
    // first, each taking the nearest point still clear at his turn.
    let both = |taken: &Taken, mine: &Taken, own: Vec2| {
        clear_point(|p| taken.nearest2(p).min(mine.nearest2(p)), own, body)
    };
    let mut ways: Vec<(f32, u32)> = open
        .iter()
        .map(|&i| {
            let own = point + units.slot[i as usize];
            (both(taken, &mine, own).map_or(f32::INFINITY, |p| p.distance_squared(own)), i)
        })
        .collect();
    ways.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    // Where the ground within reach is full he stands at the crowd's
    // edge: the first clear point on the line from the middle of the
    // places already dealt out through his own.
    let middle = if taken.all.is_empty() { point } else { taken.all.iter().sum::<Vec2>() / taken.all.len() as f32 };
    let edge = |taken: &Taken, mine: &Taken, own: Vec2, i: u32| {
        let out = (own - middle).try_normalize().unwrap_or_else(|| {
            let a = crate::units::hash01(i.wrapping_mul(0x9E37).wrapping_add(5)) * std::f32::consts::TAU;
            Vec2::new(a.cos(), a.sin())
        });
        (1..=(EDGE_REACH / EDGE_STEP) as usize)
            .map(|k| own + out * (k as f32 * EDGE_STEP))
            .find(|&p| taken.clear(p, body) && mine.clear(p, body))
    };
    let (mut off, mut full) = (contested.len() - open.len(), 0);
    for (way, i) in ways {
        let own = point + units.slot[i as usize];
        let at = if way.is_finite() { both(taken, &mine, own) } else { None };
        let at = at.or_else(|| edge(taken, &mine, own, i));
        match at {
            Some(p) => {
                units.home[i as usize] = p - point;
                mine.add(p);
                off += 1;
            }
            None => {
                units.home[i as usize] = units.slot[i as usize];
                full += 1;
            }
        }
    }
    for &p in &mine.all {
        taken.add(p);
    }
    (off, full)
}

/// Deal the places on shared ground (the module docs). After the reforms,
/// before the regiment sums and the sim step.
pub fn deal_shared_ground(
    mut units: ResMut<Units>,
    mut groups: ResMut<Groups>,
    clock: Res<crate::game_state::BattleClock>,
    mut state: ResMut<SharedGround>,
) {
    let n = groups.list.len();
    // A soldier's own place follows every hand that writes his place but
    // this one (the reforms, a fallen comrade's place taken over).
    if units.slot.len() != units.home.len() {
        let homes: Vec<Vec2> = units.home.to_vec();
        *units.slot = homes.clone();
        *units.dealt = homes;
    }
    if !on() {
        return;
    }
    if state.battle != clock.battle || state.seen.len() != n {
        *state = SharedGround { seen: vec![Ground::default(); n], since: vec![0; n], shares: vec![false; n], chain: (0..n).collect(), mixed: vec![false; n], dealt_at: vec![0; n], battle: clock.battle };
    }
    // The regiments whose ground changed since the last deal.
    let mut changed: Vec<usize> = Vec::new();
    let mut reslotted = vec![false; n];
    for (g, gd) in groups.list.iter().enumerate() {
        let now = ground_of(gd);
        if now != state.seen[g] {
            reslotted[g] = now.slots_dealt != state.seen[g].slots_dealt;
            if ordered_anew(&state.seen[g], &now) {
                state.since[g] = clock.tick;
            }
            changed.push(g);
        }
    }
    if changed.is_empty() {
        return;
    }
    // Those and the friends whose blocks reach their old or new ground.
    let mut again = vec![false; n];
    let mut any_pair = false;
    for &c in &changed {
        again[c] = true;
        let (cd, old) = (&groups.list[c], state.seen[c]);
        for (g, gd) in groups.list.iter().enumerate() {
            if g == c || gd.team != cd.team || !(lays_places(gd) || state.seen[g].lays) {
                continue;
            }
            let near = |at: Vec2| {
                let d = at.distance(point_of(gd));
                d < crate::formation::block_bound(cd) + crate::formation::block_bound(gd) + REACH
            };
            if near(point_of(cd)) || (old.lays && near(old.point)) {
                again[g] = true;
                any_pair = true;
            }
        }
    }
    for &c in &changed {
        state.seen[c] = ground_of(&groups.list[c]);
    }
    let body = crate::sim::soldier::ready_body();
    // And every regiment whose block lies on one of those, and on one of
    // these in turn: soldiers of two such regiments may hold each other's
    // points (`change_places`), so they are dealt together or not at all.
    loop {
        let mut grew = false;
        for g in 0..n {
            let gd = &groups.list[g];
            if again[g] || !lays_places(gd) {
                continue;
            }
            let meets = (0..n).any(|a| {
                let ad = &groups.list[a];
                again[a]
                    && ad.team == gd.team
                    && lays_places(ad)
                    && point_of(ad).distance(point_of(gd)) < crate::formation::block_bound(ad) + crate::formation::block_bound(gd)
                    && blocks_meet(gd, ad)
            });
            if meets {
                again[g] = true;
                any_pair = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    for g in 0..n {
        let gd = &groups.list[g];
        let shares = lays_places(gd)
            && groups.list.iter().enumerate().any(|(f, fd)| {
                f != g
                    && fd.team == gd.team
                    && lays_places(fd)
                    && point_of(fd).distance(point_of(gd))
                        < crate::formation::block_bound(fd) + crate::formation::block_bound(gd)
                    && blocks_meet(gd, fd)
            });
        state.shares[g] = shares;
        groups.list[g].shares_ground = shares;
    }
    // The chains: each regiment takes the lowest regiment its block lies
    // on, until nothing changes.
    for g in 0..n {
        state.chain[g] = g;
    }
    loop {
        let mut grew = false;
        for g in 0..n {
            if !state.shares[g] {
                continue;
            }
            let gd = &groups.list[g];
            for f in 0..n {
                let fd = &groups.list[f];
                if f != g
                    && state.shares[f]
                    && fd.team == gd.team
                    && state.chain[f] < state.chain[g]
                    && point_of(fd).distance(point_of(gd)) < crate::formation::block_bound(fd) + crate::formation::block_bound(gd)
                    && blocks_meet(gd, fd)
                {
                    state.chain[g] = state.chain[f];
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    // The soldiers of the regiments dealt again and of every friend whose
    // block reaches one of theirs.
    let involved: Vec<bool> = (0..n)
        .map(|g| {
            again[g]
                || (lays_places(&groups.list[g])
                    && (0..n).any(|a| {
                        again[a] && groups.list[a].team == groups.list[g].team && {
                            let (ad, gd) = (&groups.list[a], &groups.list[g]);
                            point_of(ad).distance(point_of(gd))
                                < crate::formation::block_bound(ad) + crate::formation::block_bound(gd) + REACH
                        }
                    }))
        })
        .collect();
    let mut men: Vec<Vec<u32>> = vec![Vec::new(); n];
    for i in 0..units.len() {
        let g = units.group[i] as usize;
        if g < n && involved[g] && units.death_t[i] == 0 {
            men[g].push(i as u32);
        }
    }
    // A place written by another hand since the last deal is his own.
    let units = &mut *units;
    for g in 0..n {
        if !involved[g] {
            continue;
        }
        // A regiment whose places were dealt anew (`assign_slots`) has
        // every soldier at a place of its own grid, the soldier who was
        // given the very point he held before too.
        for &i in &men[g] {
            let i = i as usize;
            if reslotted[g] || units.home[i] != units.dealt[i] {
                units.slot[i] = units.home[i];
            }
        }
    }
    if any_pair {
        // By the tick of the order that laid each ground, the earlier
        // first; the lower regiment first among equals.
        let mut order: Vec<usize> = (0..n).filter(|&g| involved[g]).collect();
        order.sort_by_key(|&g| (state.since[g], g));
        for (k, &b) in order.iter().enumerate() {
            let bd = &groups.list[b];
            if !again[b] || state.seen[b].fights {
                continue;
            }
            if !lays_places(bd) {
                for &i in &men[b] {
                    units.home[i as usize] = units.slot[i as usize];
                }
                continue;
            }
            let at = point_of(bd);
            let mut taken = Taken::new(body);
            let mut seniors = 0;
            for &s in &order[..k] {
                let sd = &groups.list[s];
                if sd.team != bd.team || !lays_places(sd) {
                    continue;
                }
                let sp = point_of(sd);
                if sp.distance(at) >= crate::formation::block_bound(sd) + crate::formation::block_bound(bd) + REACH {
                    continue;
                }
                seniors += 1;
                for &j in &men[s] {
                    taken.add(sp + units.home[j as usize]);
                }
            }
            if seniors == 0 {
                for &i in &men[b] {
                    units.home[i as usize] = units.slot[i as usize];
                }
                continue;
            }
            let (off, full) = deal(units, &men[b], at, &mut taken, body);
            if off + full > 0 {
                info!(
                    "regiment {b} shares its ground: {off} of its {} soldiers take places beside their own, {full} find no room",
                    men[b].len()
                );
            }
        }
    } else {
        for g in 0..n {
            if again[g] && !state.seen[g].fights {
                for &i in &men[g] {
                    units.home[i as usize] = units.slot[i as usize];
                }
            }
        }
    }
    for g in 0..n {
        if involved[g] {
            for &i in &men[g] {
                units.dealt[i as usize] = units.home[i as usize];
            }
        }
        if again[g] {
            state.dealt_at[g] = clock.tick;
        }
    }
}

/// How often a holding regiment looks for comrades to change places
/// (ticks; staggered by regiment).
const SWAP_LOOK: u32 = 4;
/// What a change of places must gain: the squares of the two soldiers'
/// ways to their places, summed, shorter by this (square metres; half a
/// metre squared), so two soldiers do not hand a place back and forth.
const SWAP_GAIN: f32 = 0.25;
/// How far round him a stopped soldier looks for a comrade's place
/// (metres): the places next to the one he stands at.
const SWAP_SEE: f32 = 2.1;
/// How far round him he looks for a place of a comrade of his own
/// regiment at most (metres), when his own place is further than that.
const SWAP_FAR: f32 = 12.0;
/// How long after two regiments' places were dealt their soldiers leave
/// each other's points alone (ticks: three seconds).
const SWAP_WAIT: u32 = 90;

/// On shared ground a place is held by whoever stands on it. A soldier
/// of a holding regiment whose block lies on a friend's (`blocks_meet`),
/// stopped short of his place (further than STEP_STOP from it and
/// getting nearer slower than half a step's pace), changes places with the soldier whose place
/// lies near him when that shortens the two ways taken together
/// (`SWAP_GAIN`): the one nearer the far place goes on to it, and he takes
/// that one's. A comrade of his own regiment whose place is nearer to him
/// than his own; or the soldier of a friendly regiment that holds on the
/// same ground whose place lies next to him, each then holding the
/// other's point. So nobody has to pass
/// a soldier who stands between him and his place, and a place deep in a
/// crowd is filled by the soldiers next to it moving up one place, not by
/// one soldier working his way through all of them, shoving each. A
/// regiment that walked in as it stood has nothing to gain and changes
/// nothing (formation.rs `assign_slots` deals its places so that nobody
/// crosses anybody); it is the wall walk's rule (`fill_lane_slots`: a
/// place is taken on arrival) on open ground.
///
/// A regiment that has stood on shared ground goes on changing places,
/// among its own soldiers, until every one of them stands at his place
/// once (`SharedGround::mixed`): ordered away, its soldiers leave that
/// ground in the order the crowd left them in, not in their ranks, and
/// four of them locked in a ring inside their own block were seen after
/// six regiments left one spot. Any other regiment is not looked at: a
/// soldier shoved off his place by a friend walking through walks back to
/// it as before.
pub fn change_places(
    mut units: ResMut<Units>,
    groups: Res<Groups>,
    clock: Res<crate::game_state::BattleClock>,
    mut state: ResMut<SharedGround>,
) {
    let n = groups.list.len();
    if !on() || state.shares.len() != n {
        return;
    }
    for g in 0..n {
        state.mixed[g] |= state.shares[g];
    }
    let looks: Vec<bool> = (0..n)
        .map(|g| {
            let gd = &groups.list[g];
            clock.tick.wrapping_add(g as u32).is_multiple_of(SWAP_LOOK)
                && state.mixed[g]
                && lays_places(gd)
                && gd.order.is_none()
                && !gd.engaged
                && gd.melee_ticks == 0
        })
        .collect();
    if !looks.iter().any(|&l| l) {
        return;
    }
    let half_step = 0.5 * crate::sim::soldier::STEP_PACE;
    let stop = crate::sim::soldier::STEP_STOP;
    // The stopped soldiers of the regiments that look, by regiment, and
    // how many of each stand off their places.
    let mut stopped: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut off = vec![0u32; n];
    let mut any = false;
    for i in 0..units.len() {
        let g = units.group[i] as usize;
        if g >= n || !looks[g] || units.death_t[i] != 0 || units.out_form[i] {
            continue;
        }
        let p = Vec2::new(units.pos[i].x, units.pos[i].z);
        let v = Vec2::new(units.vel[i].x, units.vel[i].z);
        let place = groups.list[g].anchor + units.home[i];
        // Stopped short of it: not getting nearer at half a step's pace,
        // whether he stands against a body or paces along the crowd's edge.
        let to = place - p;
        let way = to.length();
        off[g] += u32::from(way > stop);
        if way > stop && v.dot(to) < half_step * way {
            stopped[g].push(i as u32);
            any = true;
        }
    }
    // A regiment off shared ground whose soldiers all stand at their
    // places is in its ranks again.
    for g in 0..n {
        if looks[g] && !state.shares[g] && off[g] == 0 {
            state.mixed[g] = false;
        }
    }
    if !any {
        return;
    }
    // The places of every regiment that holds, by team and cell, with who
    // holds them.
    // Only of the regiments with a stopped soldier and the friends whose
    // blocks reach theirs.
    let holds: Vec<bool> = (0..n)
        .map(|g| {
            let gd = &groups.list[g];
            lays_places(gd)
                && gd.order.is_none()
                && !gd.engaged
                && gd.melee_ticks == 0
                && (0..n).any(|s| {
                    let sd = &groups.list[s];
                    !stopped[s].is_empty()
                        && sd.team == gd.team
                        && sd.anchor.distance(gd.anchor)
                            < crate::formation::block_bound(sd) + crate::formation::block_bound(gd) + SWAP_SEE
                })
        })
        .collect();
    let key = |team: u8, p: Vec2| (team, (p.x / SWAP_SEE).floor() as i32, (p.y / SWAP_SEE).floor() as i32);
    let mut held: HashMap<(u8, i32, i32), Vec<u32>> = HashMap::new();
    for i in 0..units.len() {
        let g = units.group[i] as usize;
        if g < n && holds[g] && units.death_t[i] == 0 && !units.out_form[i] {
            held.entry(key(groups.list[g].team, groups.list[g].anchor + units.home[i])).or_default().push(i as u32);
        }
    }
    let units = &mut *units;
    for (g, men) in stopped.iter().enumerate() {
        let (at, team) = (groups.list[g].anchor, groups.list[g].team);
        for &x in men {
            let x = x as usize;
            let px = Vec2::new(units.pos[x].x, units.pos[x].z);
            let place_x = at + units.home[x];
            let way_x = px.distance_squared(place_x);
            if way_x <= stop * stop {
                continue;
            }
            let (_, cx, cz) = key(team, px);
            let mut best: Option<(f32, usize)> = None;
            // A comrade's place anywhere nearer to him than his own
            // (`SWAP_FAR` at most); a friend's only next to him.
            let see = way_x.sqrt().clamp(SWAP_SEE, SWAP_FAR);
            let span = (see / SWAP_SEE).ceil() as i32;
            for dx in -span..=span {
                for dz in -span..=span {
                    let Some(cell) = held.get(&(team, cx + dx, cz + dz)) else { continue };
                    for &y in cell {
                        let y = y as usize;
                        if y == x {
                            continue;
                        }
                        let gy = units.group[y] as usize;
                        let place_y = groups.list[gy].anchor + units.home[y];
                        // A friend's soldier only next to him, and only of
                        // a regiment of his own's chain of overlapping
                        // blocks: those are dealt together.
                        let near = if gy == g { see } else { SWAP_SEE };
                        if place_y.distance_squared(px) > near * near {
                            continue;
                        }
                        // And only once both regiments have had `SWAP_WAIT`
                        // since their places were dealt: a soldier who has
                        // just been given a new place is not stopped, he has
                        // not set off yet, and his own regiment's ranks come
                        // first.
                        if gy != g
                            && (!state.shares[g]
                                || state.chain[gy] != state.chain[g]
                                || clock.tick.saturating_sub(state.dealt_at[g].max(state.dealt_at[gy])) < SWAP_WAIT)
                        {
                            continue;
                        }
                        let py = Vec2::new(units.pos[y].x, units.pos[y].z);
                        let gain = way_x + py.distance_squared(place_y)
                            - px.distance_squared(place_y)
                            - py.distance_squared(place_x);
                        if gain > SWAP_GAIN && best.is_none_or(|(b, _)| gain > b) {
                            best = Some((gain, y));
                        }
                    }
                }
            }
            if let Some((_, y)) = best {
                let gy = units.group[y] as usize;
                let place_y = groups.list[gy].anchor + units.home[y];
                if gy == g {
                    units.home.swap(x, y);
                    units.slot.swap(x, y);
                    units.dealt.swap(x, y);
                } else {
                    // A friend's soldier: the two points change hands, each
                    // in its new holder's frame; each keeps his own grid's
                    // place for the day his regiment has its ground alone.
                    units.home[x] = place_y - at;
                    units.home[y] = place_x - groups.list[gy].anchor;
                    units.dealt[x] = units.home[x];
                    units.dealt[y] = units.home[y];
                }
                // The places change hands in the table too.
                let (kx, ky) = (key(team, place_x), key(team, place_y));
                if kx != ky {
                    if let Some(c) = held.get_mut(&kx) {
                        c.retain(|&m| m as usize != x);
                        c.push(y as u32);
                    }
                    if let Some(c) = held.get_mut(&ky) {
                        c.retain(|&m| m as usize != y);
                        c.push(x as u32);
                    }
                }
            }
        }
    }
}

/// FL_REST_LOG=1: every five seconds of battle one `[rest]` line: of the
/// living soldiers, how many covered a millimetre, 2 cm and 30 cm of
/// ground in those five seconds, the farthest any went, how many of the
/// holding regiments' stand further than STEP_STOP from their places, and
/// how many stand nearer than 0.85 m to another body. Reads the sim and
/// writes nothing it reads: the measure of whether standing regiments
/// stand (tools `sweep.py`, devlog 0454).
pub fn rest_log(
    units: Res<Units>,
    groups: Res<Groups>,
    clock: Res<crate::game_state::BattleClock>,
    mut path: Local<Vec<f32>>,
    mut last: Local<Vec<Vec2>>,
) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::util::env_or("FL_REST_LOG", 0u32) != 0) {
        return;
    }
    let n = units.len();
    if path.len() != n {
        *path = vec![0.0; n];
        *last = (0..n).map(|i| Vec2::new(units.pos[i].x, units.pos[i].z)).collect();
    }
    for i in 0..n {
        let p = Vec2::new(units.pos[i].x, units.pos[i].z);
        path[i] += p.distance(last[i]);
        last[i] = p;
    }
    if clock.tick == 0 || !clock.tick.is_multiple_of(150) {
        return;
    }
    let stop = crate::sim::soldier::STEP_STOP;
    let (mut mm, mut cm2, mut cm30, mut off, mut far) = (0, 0, 0, 0, 0.0f32);
    let mut cells: HashMap<(i32, i32), Vec<Vec2>> = HashMap::new();
    for i in 0..n {
        if units.death_t[i] != 0 {
            continue;
        }
        mm += usize::from(path[i] >= 0.001);
        cm2 += usize::from(path[i] >= 0.02);
        cm30 += usize::from(path[i] >= 0.30);
        far = far.max(path[i]);
        let gd = &groups.list[units.group[i] as usize];
        let p = Vec2::new(units.pos[i].x, units.pos[i].z);
        off += usize::from(gd.order.is_none() && p.distance(gd.anchor + units.home[i]) > stop);
        cells.entry((p.x.floor() as i32, p.y.floor() as i32)).or_default().push(p);
    }
    let mut close = 0;
    for (&(cx, cz), v) in &cells {
        for &p in v {
            let near = (-1..=1).any(|dx| {
                (-1..=1).any(|dz| {
                    cells.get(&(cx + dx, cz + dz)).is_some_and(|o| o.iter().any(|&q| q != p && q.distance_squared(p) < 0.85 * 0.85))
                })
            });
            close += usize::from(near);
        }
    }
    info!(
        "[rest] t={:.0} moved_1mm={mm} moved_2cm={cm2} moved_30cm={cm30} farthest={far:.3} off_place={off} closer_085={close}",
        clock.secs()
    );
    path.iter_mut().for_each(|p| *p = 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The places of a grid `pitch` apart, `n` by `n`, turned by `turn`
    /// about `at`.
    fn grid(at: Vec2, n: i32, pitch: f32, turn: f32) -> Vec<Vec2> {
        let (s, c) = turn.sin_cos();
        let mut out = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let p = Vec2::new((i as f32 - 0.5 * (n - 1) as f32) * pitch, (j as f32 - 0.5 * (n - 1) as f32) * pitch);
                out.push(at + Vec2::new(p.x * c - p.y * s, p.x * s + p.y * c));
            }
        }
        out
    }

    /// Between four soldiers of a grid in normal order the clear point is
    /// the middle of the four; in a grid a body apart there is none.
    #[test]
    fn the_clear_point_is_the_middle_of_four() {
        let mut taken = Taken::new(0.9);
        for p in grid(Vec2::ZERO, 8, 1.4, 0.0) {
            taken.add(p);
        }
        // Eight by eight about the origin: the four nearest stand at
        // (+-0.7, +-0.7), and the origin is the middle of them.
        let p = clear_point(|p| taken.nearest2(p), Vec2::new(0.2, 0.1), 0.9).expect("room between four");
        assert!(p.length() < 0.12, "{p}");
        assert!(taken.nearest2(p).sqrt() > 0.95);
        let mut tight = Taken::new(0.9);
        for p in grid(Vec2::ZERO, 12, 0.9, 0.0) {
            tight.add(p);
        }
        assert!(clear_point(|p| tight.nearest2(p), Vec2::new(0.2, 0.1), 0.9).is_none());
    }

    /// A regiment dealt onto another's grid at an angle: every soldier on
    /// the shared ground gets a place a body or more from every other
    /// place, nearly all within reach of their own, and a second deal
    /// moves nobody.
    #[test]
    fn a_second_grid_on_the_same_ground_takes_the_gaps() {
        let senior = grid(Vec2::ZERO, 16, 1.4, 0.0);
        let junior = grid(Vec2::new(6.0, 4.0), 12, 1.4, 0.5);
        let mut units = Units::default();
        *units.slot = junior.clone();
        *units.home = junior.clone();
        let men: Vec<u32> = (0..junior.len() as u32).collect();
        let seniors = || {
            let mut t = Taken::new(0.9);
            for &p in &senior {
                t.add(p);
            }
            t
        };
        let mut taken = seniors();
        let (off, full) = deal(&mut units, &men, Vec2::ZERO, &mut taken, 0.9);
        assert_eq!(full, 0, "nobody is left without room");
        assert!(off > 60, "{off} stand beside their own places");
        let all: Vec<Vec2> = senior.iter().chain(units.home.iter()).copied().collect();
        for (a, p) in all.iter().enumerate() {
            for q in &all[a + 1..] {
                assert!(p.distance(*q) >= 0.9 - 1e-3, "{p} and {q}");
            }
        }
        // All but the few the ground within reach has no room for, who
        // stand at the crowd's edge.
        let far = units.home.iter().zip(units.slot.iter()).filter(|(h, s)| h.distance(**s) > REACH + 0.4).count();
        assert!(far * 20 < units.home.len(), "{far} stand further than their reach from their own places");
        let first: Vec<Vec2> = units.home.to_vec();
        let mut taken = seniors();
        deal(&mut units, &men, Vec2::ZERO, &mut taken, 0.9);
        assert_eq!(first, units.home.to_vec());
    }
}
