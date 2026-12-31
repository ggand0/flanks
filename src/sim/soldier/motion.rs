//! Where he wants to go: the drive to his place or away in a rout, the
//! walk to the fight, and what the crowd's brake leaves of it.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use super::*;
use crate::unit_types::TYPES;

/// Cap on summed separation push to avoid explosive forces deep in a crowd.
const SEP_PUSH_MAX: f32 = 2.5;
/// Under the friction contact's brake a soldier out of formation with no
/// enemy in his reach walks to the fight like any walker: his wish to go
/// to the enemy he remembers, straight ahead to his regiment's fighting
/// line, or to his regiment's fight is made in `drive` (`join_goal`) in
/// place of the walk to his slot, so the scan reads the men ahead of him
/// on that way, and the still men ahead stop him there (`yield_to_crowd`)
/// as they stop every walker. He does not wait at arm's length behind a
/// comrade and move up in hops. His walk shrinks to nothing as he comes to
/// an arm's length from the comrade in his way, and he moves off any body
/// nearer than that (`keep_arm_length`). Without that brake he joins
/// through `close_in`.
#[inline]
pub(super) fn joins_as_walker() -> bool {
    still_brake()
}
/// Units slow down proportionally inside this distance to the target.
pub(super) const ARRIVE_RADIUS: f32 = 35.0;

/// The share of his pace a soldier wants at `dist` metres from where he
/// walks to, slowing over the last `arrive` metres. A soldier on a route
/// (`through`) keeps his pace, and so does a soldier whose regiment is in
/// its charge (`charge_run`): he runs on until bodies stop him.
fn arrive_share(dist: f32, arrive: f32, through: bool, charge_run: bool) -> f32 {
    if through || charge_run { 1.0 } else { (dist / arrive).min(1.0) }
}

/// How close to his slot a parked man stands without stepping (metres):
/// rigid slots sit exactly at the separation rest distance, so a dressed
/// rank is force-free and can afford a tight tolerance; with 1.5 the
/// ranks never finished dressing. At 0.7 a man brushed by a passer
/// stays wherever he lands and the next passer shoves him further.
pub(crate) const HOLD_DEADZONE: f32 = 0.3;
/// A holding soldier who leaves his mark by more than the hold deadzone
/// walks back at this pace at least, and keeps going until he is within
/// STEP_STOP of it: a real step, never a creep. M2TW's slowest
/// locomotion is its shuffle, 0.75 to 0.9 m/s.
pub(crate) const STEP_PACE: f32 = 0.8;
pub(crate) const STEP_STOP: f32 = 0.35;
/// Going to an enemy he can see: M2TW's ready-stance `advance`
/// (1.06 m/s) for the last few meters or with a comrade close ahead,
/// its `combat_jog` (2.87 m/s) from further out over open ground.
pub(crate) const ADVANCE_PACE: f32 = 1.06;
pub(super) const COMBAT_JOG_PACE: f32 = 2.87;
pub(super) const JOG_BEYOND: f32 = 3.0;

/// Routing units flee at this fraction of their speed: fleeing at
/// exactly max speed made pursuit a zero-kill treadmill.
const ROUT_FLEE_FRAC: f32 = 0.9;

/// Where he wants to go on his own account: a broken man flees for his
/// map edge, a formed man walks to his slot under his regiment's order, at
/// a pace set by slope and water, with a deadzone so a parked man does not
/// jitter and a step that finishes once begun. Under the friction
/// contact's brake a man out of formation with nobody in his reach walks
/// to the fight instead (`joins_as_walker`, `join_goal`).
#[inline]
pub(super) fn drive<const W: bool>(f: &Field, s: &mut Soldier, st: &mut Step, asks: &mut Vec<crate::sim::route::WayAsk>) {
    let Field { terrain, speed, home, orders, anchors, pos_prev, kind, .. } = *f;
    let i = s.i;
    let p = st.p;
    let gi = st.gi;
    let dying = st.dying;
    let routed = st.routed;
    // Units move ONLY under orders. A regiment order is one point rigidly
    // translated by each unit's `home` offset (the block moves; it never
    // converges). No order = hold at the anchor — a standing order: units
    // drift back to their slot at reduced gain inside the block. Enemy
    // contact is pure physics: cross-team separation blocks, crowd yield
    // stops the shove, combat thins the block. The "front line" is where that
    // collision is.
    let mut desired = Vec2::ZERO;
    if !dying && routed {
        desired = flee::<W>(f, i, p);
    } else if !dying {
        // Still running in after his regiment's crash has ended
        // (`keep_running_in`): his place is where the crash had it, in the
        // frame that chases the attack target (`run_goals`).
        let run_goal = if st.runs_on { f.run_goal[gi] } else { None };
        let holding = orders[gi].is_none() && run_goal.is_none();
        let goal = run_goal.or(orders[gi]).unwrap_or(anchors[gi]) + home[i];
        st.walk.place_dist = goal.distance(p);
        let place = goal;
        // His feet, read only on a map with the wall, where his floor and
        // a drum's nooks are read at them.
        let feet = if W { pos_prev[i].y - crate::unit_types::half_height(kind[i] as usize) } else { 0.0 };
        // An archer at a battlement's gap beside his place, or stepping to
        // it (fight.rs `archer_pick`): his walk there is a step, straight
        // along the battlement, and he stands once he stands at the gap.
        // With no wall nobody takes a gap's spot (fight.rs `bay_for` reads
        // the wall's gaps), so every man's is NaN.
        let bay = if W {
            keep_bay(f, s, st);
            *s.bay
        } else {
            Vec2::NAN
        };
        // Stepping back from it (`BACK`) he walks to his place as any man
        // does, and has it once he stands there off the gap.
        let back = bay.x == f32::INFINITY;
        if bay.x.is_finite() {
            let to = bay - p;
            st.walk.place_dist = to.length();
            st.walk.parked = at_bay(f, i, p, bay);
            if !st.walk.parked && st.walk.place_dist > 1e-3 {
                let slope = slope_under::<W>(f, p, feet);
                st.desired = to * (STEP_PACE / (1.0 + 3.0 * slope * slope) / st.walk.place_dist);
            }
            return;
        }
        // Squeezed where his body has less room than it needs (the crowd
        // or his own speed carried him into a nook of a drum's stone), he
        // is not on his way to his place yet: he steps toward more room
        // until his body fits there, then walks on as before.
        if W
            && let Some(out) = room_out(terrain, p, feet, st.body_r)
        {
            st.walk.rounding = true;
            st.walk.parked = false;
            st.desired = out * STEP_PACE;
            return;
        }
        let (goal, through) = follow_route::<W>(f, s, st, goal, asks);
        st.walk.rounding = goal != place;
        let face = f.form_face[gi];
        let to_goal = match run_on_ahead(goal - p, place - p, face, run_goal.is_some()) {
            Some(on) => {
                st.walk.ran_past = f.run_block[gi].is_some_and(|b| !b.ahead_of(p, face));
                on
            }
            None => goal - p,
        };
        let dist = to_goal.length();
        // Hold deadzone: parked units don't jitter around their slot point
        // (HOLD_DEADZONE). A soldier already stepping finishes the step
        // (STEP_STOP) instead of stalling at the deadzone's edge.
        let stepping = s.vel.xz().length_squared()
            > (0.5 * STEP_PACE) * (0.5 * STEP_PACE);
        let deadzone = if stepping { STEP_STOP } else { HOLD_DEADZONE };
        // Parked at his place, never at a point he walks through on his
        // way to it.
        st.walk.parked = holding && !through && dist < deadzone;
        if back {
            let off_gap = terrain.fine().is_none_or(|fine| fine.gap_at(p, feet).is_none());
            st.walk.parked &= off_gap;
            if st.walk.parked || (!holding && off_gap) {
                *s.bay = Vec2::NAN;
            }
        }
        if !st.walk.parked {
            // Slope penalty: steep ground is slow ground. Wading the river is
            // slow too (the bridge deck is dry: full speed).
            let slope = slope_under::<W>(f, p, feet);
            let slope_mult = 1.0 / (1.0 + 3.0 * slope * slope);
            let (gain, arrive) = if holding {
                (0.6, 10.0)
            } else {
                (1.0, ARRIVE_RADIUS)
            };
            // Running in from his regiment's charge (`keep_running_in`, as
            // `steer` gives the charge pace; dying and routed men never come
            // here), he does not slow for his place: his regiment's places
            // lie at the enemy's outline, often inside a friend that fights
            // there, and he would slow to a walk short of that friend's back
            // while the charge cry plays.
            let charge_run = st.runs_in;
            let mut desired_speed = speed[i]
                * slope_mult
                * terrain.wade_mult(p.x, p.y)
                * gain
                * arrive_share(dist, arrive, through, charge_run);
            if holding {
                desired_speed = desired_speed
                    .max(STEP_PACE * slope_mult * terrain.wade_mult(p.x, p.y));
            }
            if dist > 1e-3 {
                desired = to_goal * (desired_speed / dist);
            }
        }
    }
    st.desired = desired;
    // Out of formation, with no enemy in his reach last tick and no blow
    // under way, he walks to the fight instead of to his slot
    // (`joins_as_walker`): the scan then reads the men ahead of him on
    // that way, and the brake stops him at the still men ahead like any
    // walker. His slot wish is kept for the tick he comes back into
    // formation.
    if joins_as_walker()
        && !dying
        && !routed
        && st.fight.committed
        && *s.sight & SIGHT_FOE == 0
        && *s.swing & crate::units::SWING_STATE_MASK == crate::units::SWING_READY
    {
        st.fight.slot_wish = desired;
        st.fight.joining = true;
        // An opening ahead that fits him (`look_around`): he steps into it
        // at the step pace, and once there he stands.
        if join_open() && s.aim.x.is_finite() {
            st.fight.join_dir = join_goal(f, s, st).0;
            let to = *s.aim - p;
            let d = to.length();
            if d > 0.15 {
                st.desired = to * (STEP_PACE / d);
                st.walk.open_step = true;
            } else {
                *s.aim = Vec2::NAN;
                st.desired = Vec2::ZERO;
            }
        } else {
            // His walk to the fight. How near the comrade in his way stands
            // shrinks it after the scan (`keep_arm_length`).
            let (way, wish) = join_goal(f, s, st);
            st.fight.join_dir = way;
            st.desired = wish;
        }
    }
}

/// The slope under a man at `p` whose feet are at `feet`: on a map with
/// the wall his own floor's (`Terrain::slope_on`), elsewhere the ground's,
/// with `feet` not read.
#[inline]
fn slope_under<const W: bool>(f: &Field, p: Vec2, feet: f32) -> f32 {
    if W { f.terrain.slope_on(p.x, p.y, feet) } else { f.terrain.slope_at(p.x, p.y) }
}

/// For a man of body radius `r` at `p` whose feet are at `feet` on a
/// drum's floor with less room there than his body needs
/// (`Terrain::room_on_r`): the way his room grows on his own floor
/// (`Terrain::room_way_r`). None where his body fits, off the drums'
/// floors, or with no way to more room.
#[inline]
fn room_out(terrain: &crate::terrain::Terrain, p: Vec2, feet: f32, r: f32) -> Option<Vec2> {
    let room = terrain.room_on_r(p.x, p.y, feet, r)?;
    if room >= r - crate::terrain::ROOM_EPS {
        return None;
    }
    let up = terrain.room_way_r(p.x, p.y, feet, r);
    (up != Vec2::ZERO).then_some(up)
}

/// A soldier still running in after his regiment's crash has ended
/// (`running_on`) never turns back: with his place behind him along his
/// regiment's facing `face` he runs on along that facing, as far as his
/// way to his place is long (Some). Else he keeps his way to his place
/// (None). He runs on only while the regiment he attacks is still ahead
/// of him on his line (`RunBlock::ahead_of`, read in `drive`).
#[inline]
fn run_on_ahead(to_goal: Vec2, to_place: Vec2, face: Vec2, running_on: bool) -> Option<Vec2> {
    (running_on && face != Vec2::ZERO && to_place.dot(face) < 0.0).then(|| face * to_goal.length())
}

/// Oriented bounding box of the targeted enemy regiment (`sim/job.rs`
/// `run_blocks`), padded by one slot pitch on each axis. Non-rectangular
/// or broken targets set `face = Vec2::ZERO` and test against `centre` only.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct RunBlock {
    pub centre: Vec2,
    pub face: Vec2,
    pub half: Vec2,
}

impl RunBlock {
    /// Returns true while the ray from `p` along `face` still intersects this
    /// block (inside it or entering it ahead). Non-rectangular targets (`self.face == ZERO`)
    /// stay ahead while `centre` is not behind `p`; zero `face` always returns true.
    #[inline]
    pub(crate) fn ahead_of(self, p: Vec2, face: Vec2) -> bool {
        if face == Vec2::ZERO {
            return true;
        }
        if self.face == Vec2::ZERO {
            return (self.centre - p).dot(face) >= 0.0;
        }
        // His line in the block's own axes (across, forward): from `o`
        // along `d`, cut by the block's two pairs of edges.
        let axes = [self.face.perp(), self.face];
        let rel = p - self.centre;
        let (mut enter, mut leave) = (f32::NEG_INFINITY, f32::INFINITY);
        for (k, axis) in axes.into_iter().enumerate() {
            let o = rel.dot(axis);
            let d = face.dot(axis);
            let h = self.half[k];
            if d.abs() < 1e-6 {
                // Along this pair of edges: he is between them or never.
                if o.abs() > h {
                    return false;
                }
                continue;
            }
            let (a, b) = ((-h - o) / d, (h - o) / d);
            enter = enter.max(a.min(b));
            leave = leave.min(a.max(b));
        }
        enter <= leave && leave >= 0.0
    }
}

/// Whether he runs in this tick, from his regiment's charge flag (its
/// charge or its crash, not too tired to run) and his own bit kept from
/// last tick (`Soldier::run_in`): he runs in while either is on
/// (`Step::runs_in`), and with the flag off and his bit on he is still
/// running in after the crash has ended (`Step::runs_on`).
#[inline]
pub(super) fn running_in(f: &Field, gi: usize, kept: bool, dying: bool, routed: bool) -> (bool, bool) {
    let flag = f.charging[gi] && !f.fat_nocharge[gi];
    (flag || kept, !flag && kept && !dying && !routed)
}

/// His run in, kept from tick to tick: once his regiment charges, each
/// soldier keeps running in until he himself is stopped, even after the
/// regiment's crash has ended. It is set while his regiment's charge flag
/// is on, and kept after it drops until he is stopped, he is at his place
/// (STEP_STOP), he is out of his rank, he falls or breaks, or he runs on
/// past his place and nothing of the regiment he attacks is ahead of him
/// on his line any more: he has run past the fight (`drive` sets
/// `Walk::ran_past`). He is stopped when an enemy is in his reach this tick,
/// or when his own speed at the tick's start is under a step's pace
/// (STEP_PACE) with a body pressed into him on the side ahead of his wish
/// (`press4`). Out of his rank he walks to the fight (`decide_to_join`,
/// which lets a running soldier go only once he is stopped), so he does
/// not run in. Read after the scan, before the brake.
#[inline]
pub(super) fn keep_running_in(f: &Field, s: &mut Soldier, st: &mut Step) {
    let flag = f.charging[st.gi] && !f.fat_nocharge[st.gi];
    let stopped = st.foe.best_idx != u32::MAX
        || (s.vel.xz().length_squared() < STEP_PACE * STEP_PACE && st.scan.press4[0] > 0.0);
    let arrived = st.walk.place_dist <= STEP_STOP;
    let past = !flag && st.walk.ran_past;
    let kept = (flag || *s.run_in)
        && !stopped
        && !arrived
        && !st.fight.committed
        && !st.dying
        && !st.routed
        && !past;
    *s.run_in = kept;
    st.runs_in = flag || kept;
    st.runs_on = !flag && kept;
}

/// A step into an opening that fits him (`drive`) is not taken by the
/// crowd's brake or the press's hold; bodies still stop him through the
/// setting apart.
#[inline]
pub(super) fn step_into_opening(st: &mut Step) {
    if st.walk.open_step && st.fight.joining {
        st.desired = st.walk.wish;
        st.walk.fade = Vec2::ZERO;
        st.walk.jam = 0.0;
        st.walk.body_jam = 0.0;
    } else {
        st.walk.open_step = false;
    }
}

/// The pace at which a crowded soldier moves off the bodies inside his
/// arm's length, per unit of crowding (m/s): one comrade at the touch of
/// bodies moves him at 0.2 m/s. His legs follow a wish with a lag of a
/// third of a second (steer.rs STEER_GAIN), and a faster pace would carry
/// him past the place where the crowding ends.
const EASE_PACE: f32 = 1.5;

/// The share of his walk to the fight a soldier keeps with the comrade in
/// his way `gap` metres off: none at his arm's length `arm` or nearer, all
/// of it at SEP_RADIUS or beyond, and in between the square of the share
/// of that stretch he still has, so he slows the more the nearer he comes.
#[inline]
fn way_share(gap: f32, arm: f32) -> f32 {
    let u = ((gap - arm) / (SEP_RADIUS - arm)).clamp(0.0, 1.0);
    u * u
}

/// His move off the bodies inside his arm's length: along their sum
/// (`Scanned::crowding`), EASE_PACE for each unit of it, a step's pace at
/// most.
#[inline]
fn ease_off(crowding: Vec2) -> Vec2 {
    (crowding * EASE_PACE).clamp_length_max(STEP_PACE)
}

/// The arm's length rule: a soldier walking to the fight keeps
/// an arm's length (`arm_length`) from the bodies round him, read every
/// tick. Farther than an arm's length from the comrade in his way he walks
/// up, and his pace shrinks to nothing as he comes to arm's length. Nearer
/// than an arm's length to any body he moves away from it, the nearer the
/// faster, at a step's pace at most. He takes no step of a set length, and
/// he stands when nobody crowds him and the comrade in his way is at arm's
/// length. A step into an opening that fits him is left as it is.
#[inline]
pub(super) fn keep_arm_length(st: &mut Step) {
    if !st.fight.joining || st.walk.open_step {
        return;
    }
    // His walk to the fight, as the crowd's brake left it, by how far the
    // comrade in his way stands beyond his arm's length.
    let share = way_share(st.scan.way_gap, arm_length());
    st.desired *= share;
    st.walk.fade *= share;
    st.walk.wish *= share;
    // His move off the bodies inside his arm's length, which the brake does
    // not take: it leads away from them. The press's hold on his body is
    // for his walk into the men ahead, so a crowded soldier's is none.
    let ease = ease_off(st.scan.crowding);
    if ease != Vec2::ZERO {
        st.desired += ease;
        st.walk.wish += ease;
        st.walk.body_jam = 0.0;
    }
}

/// A broken man's flight (`drive`): his wish toward his own map edge.
#[inline(never)]
fn flee<const W: bool>(f: &Field, i: usize, p: Vec2) -> Vec2 {
    let Field { terrain, speed, team, paths, pos_prev, kind, .. } = *f;
    // Broken: flee toward the own map edge with a per-unit lateral
    // scatter — slightly SLOWER than formed pursuers (0.9x): fleeing at
    // exactly max speed made pursuit a zero-kill treadmill (gap frozen
    // forever, counts flat for 30-45 s).
    let flee_z: f32 = if team[i] == 0 { -1.0 } else { 1.0 };
    let lat = (crate::units::hash01((i as u32).wrapping_mul(17) + 3) - 0.5)
        * 0.7;
    // On a map with a grid he runs the way a man walks to his edge (nav.rs
    // `flee_dir`): straight at it over open ground, along the wall's walk,
    // down a stair and round the wall where stone stands in the way. His
    // scatter turns that way to the same side as on open ground, where
    // it is `(lat, flee_z)`.
    let feet = if W { pos_prev[i].y - crate::unit_types::half_height(kind[i] as usize) } else { 0.0 };
    // On a drum's upper floor he first comes down its stair.
    if W
        && let Some(q) = paths.nav.and_then(|nav| nav.tower_down(p, feet))
    {
        let slope = slope_under::<W>(f, p, feet);
        return (q - p).normalize_or_zero() * speed[i] * ROUT_FLEE_FRAC / (1.0 + 3.0 * slope * slope);
    }
    let ahead = paths.nav.and_then(|nav| nav.flee_dir(team[i], p)).unwrap_or(Vec2::new(0.0, flee_z));
    let side = Vec2::new(ahead.y, -ahead.x) * flee_z;
    let dir = (ahead + side * lat).normalize_or_zero();
    let slope = slope_under::<W>(f, p, feet);
    dir
        * speed[i]
        * ROUT_FLEE_FRAC
        * terrain.wade_mult(p.x, p.y)
        / (1.0 + 3.0 * slope * slope)
}

/// The goal of his walk to his place (`drive`), the route's point when
/// his regiment has a route, and whether he walks through it. Cut off
/// from the route with no way of his own in sight, he asks for one
/// (`asks`, sim/route.rs `WayAsk`). The drum towers come first: an
/// assault on one (`assault_step`), a place in one or an upper floor
/// (`tower_step`).
#[inline]
fn follow_route<const W: bool>(f: &Field, s: &mut Soldier, st: &Step, goal: Vec2, asks: &mut Vec<crate::sim::route::WayAsk>) -> (Vec2, bool) {
    let Field { paths, .. } = *f;
    if W
        && let Some(nav) = paths.nav
        && let Some(aim) = assault_step(f, s, st, nav, goal).or_else(|| tower_step(f, s, st, nav, goal))
    {
        return aim;
    }
    // On a route, a man whose straight way to his slot is blocked
    // follows the route instead (sim/route.rs); short of the last leg
    // he keeps his pace.
    match (paths.routes.get(st.gi).and_then(Option::as_ref), paths.nav) {
        (Some(route), Some(nav)) => on_route(f, s, st, goal, asks, route, nav),
        (None, Some(nav)) => off_route::<W>(f, s, st, goal, nav),
        _ => {
            *s.way = Vec2::NAN;
            (goal, false)
        }
    }
}

/// `off_route`'s mark in `Units::way` for a soldier walking straight to his
/// slot `(goal, false)`. `y` is finite (`0.0`), unlike `on_route`'s
/// `Vec2::INFINITY` / `Vec2::NEG_INFINITY`, so gaining or dropping a route
/// re-reads on the very first tick instead of reusing the other mode's mark.
const OFF_ROUTE_SLOT: Vec2 = Vec2::new(f32::INFINITY, 0.0);

/// `follow_route` for a man whose regiment has a route `route` on the
/// planner's grid `nav`. He reads the route every LOOK_TICKS, when he
/// reaches the point he chose, or when he has none, and walks on what he
/// chose between reads.
#[inline(never)]
fn on_route(
    f: &Field,
    s: &mut Soldier,
    st: &Step,
    goal: Vec2,
    asks: &mut Vec<crate::sim::route::WayAsk>,
    route: &crate::sim::route::RouteView,
    nav: &crate::nav::NavGrid,
) -> (Vec2, bool) {
    let Field { orders, anchors, .. } = *f;
    let i = s.i;
    let p = st.p;
    let gi = st.gi;
    let mut goal = goal;
    let through;
    let frame = orders[gi].unwrap_or(anchors[gi]);
    let way = *s.way;
    let kept = !way.x.is_nan() && (!way.x.is_infinite() || way.y.is_infinite());
    let at_way = kept && way.x.is_finite() && p.distance_squared(way) < 4.0;
    if !kept || at_way || (i as u32).wrapping_add(f.tick).is_multiple_of(LOOK_TICKS) {
        let feet = f.pos_prev[i].y - crate::unit_types::half_height(f.kind[i] as usize);
        let aim = crate::sim::route::man_target(nav, route, frame, p, feet, goal, i);
        if aim.ask {
            asks.push(crate::sim::route::WayAsk { g: gi as u32, p, goal: frame });
        }
        let (t, th) = (aim.at, aim.through);
        *s.way = if t == goal && !th { Vec2::INFINITY } else if t == goal { Vec2::NEG_INFINITY } else { t };
        (goal, through) = (t, th);
    } else if way.x.is_infinite() {
        through = way.x < 0.0;
    } else {
        (goal, through) = (way, true);
    }
    (goal, through)
}

/// `follow_route` for a man whose regiment has no route on a map with
/// blocked ground. His slot is his regiment's frame point moved by his
/// place in the block, read off no ground: beside a house or a wall it
/// may lie in the stone or across it. Where he walks to it straight as
/// far as he looks (`NavGrid::walk_line_on`), he goes to it. With a drum
/// between him and it he goes through the drum by its way, as a routed
/// man goes, never straight into its hall's stone. Otherwise he goes to
/// the point of the line from the frame to his slot nearest the slot, of
/// those at each quarter of it, that he walks to straight the whole way
/// and that the frame is a straight walk from: the open ground at the
/// edge of his rank. With none, through a drum toward the frame, or to
/// his slot as on a map with no grid.
///
/// Read every LOOK_TICKS, on reaching a drum's point he chose, when a
/// cached point no longer matches his rank edge or a drum, or when no
/// `off_route` choice is stored (`OFF_ROUTE_SLOT` for his slot, a finite
/// point for a rank edge or drum way).
#[inline(never)]
fn off_route<const W: bool>(f: &Field, s: &mut Soldier, st: &Step, goal: Vec2, nav: &crate::nav::NavGrid) -> (Vec2, bool) {
    let i = s.i;
    let p = st.p;
    let way = *s.way;
    let look = (i as u32).wrapping_add(f.tick).is_multiple_of(LOOK_TICKS);
    let frame = f.orders[st.gi].unwrap_or(f.anchors[st.gi]);
    if !look && !way.x.is_nan() {
        if way == OFF_ROUTE_SLOT {
            return (goal, false);
        }
        if way.x.is_finite() {
            // The edge of his rank is where he stands; a point of a drum's
            // way he walks through, and reads again on reaching it. Any
            // other finite point (a waypoint from a dropped route or an old
            // order) falls through and is read afresh.
            if RANK_EDGES.iter().any(|&t| frame.lerp(goal, t).distance_squared(way) < 0.25) {
                return (way, false);
            }
            if W
                && p.distance_squared(way) >= 1.0
                && nav.towers().iter().any(|t| way.distance_squared(t.centre) <= (t.radius + 4.0) * (t.radius + 4.0))
            {
                return (way, true);
            }
        }
    }
    let feet = f.pos_prev[i].y - crate::unit_types::half_height(f.kind[i] as usize);
    if nav.walk_line_on(p, feet, goal, None) {
        *s.way = OFF_ROUTE_SLOT;
        return (goal, false);
    }
    if W
        && let Some(q) = nav.through_drum(p, feet, goal)
    {
        *s.way = q;
        return (q, true);
    }
    if let Some(q) = rank_edge(nav, p, feet, frame, goal) {
        *s.way = q;
        return (q, false);
    }
    if W
        && let Some(q) = nav.through_drum(p, feet, frame)
    {
        *s.way = q;
        return (q, true);
    }
    *s.way = OFF_ROUTE_SLOT;
    (goal, false)
}

/// The shares of the line from a regiment's frame point to a slot that
/// `rank_edge` tries, nearest the slot first.
const RANK_EDGES: [f32; 4] = [0.75, 0.5, 0.25, 0.0];

/// For a man at `p` whose feet are at `feet` and whose slot `slot` he
/// cannot walk to: the point of the line from his regiment's frame point
/// `frame` to the slot, of those at three quarters, a half and a quarter
/// of it and the frame point itself, nearest the slot that he walks to
/// straight the whole way and, short of the frame point, that the frame
/// point is a straight walk from. None where he walks to none of them.
#[inline]
fn rank_edge(nav: &crate::nav::NavGrid, p: Vec2, feet: f32, frame: Vec2, slot: Vec2) -> Option<Vec2> {
    RANK_EDGES.into_iter().map(|t| (t, frame.lerp(slot, t))).find_map(|(t, q)| {
        let q_feet = nav.walk_line_whole_floor(p, feet, q)?;
        (t == 0.0 || nav.walk_line_whole_floors(q, q_feet, frame, None)).then_some(q)
    })
}

/// His walk in a drum tower (nav.rs `tower_target`): to the place he holds
/// there, up the stair to it, or down the stair from an upper floor when
/// his place is elsewhere. None where the towers ask nothing of him: he
/// holds no place in one and stands on none of their upper floors. Read
/// as his route is (`follow_route`): every LOOK_TICKS, on reaching the
/// point he chose, or with none, and walked between reads.
#[inline]
fn tower_step(f: &Field, s: &mut Soldier, st: &Step, nav: &crate::nav::NavGrid, slot: Vec2) -> Option<(Vec2, bool)> {
    let i = s.i;
    let p = st.p;
    let place = f.place[i];
    let feet = f.pos_prev[i].y - crate::unit_types::half_height(f.kind[i] as usize);
    if !place.x.is_finite() && !nav.on_upper(p, feet) {
        return None;
    }
    let way = *s.way;
    let kept = way.x.is_finite();
    // A spot he waits on is kept as his way while he waits there.
    let waiting = kept && nav.towers().iter().any(|t| t.wait_spots.iter().any(|q| q.xz().distance_squared(way) < 1e-4));
    let (at, through) = if kept && !waiting && p.distance_squared(way) >= 1.0 && !(i as u32).wrapping_add(f.tick).is_multiple_of(LOOK_TICKS) {
        (way, true)
    } else {
        let (at, through) = nav.tower_target(p, feet, place, slot)?;
        *s.way = if through { at } else { Vec2::INFINITY };
        (at, through)
    };
    let going = if waiting { way } else { at };
    let (q, th) = give_way(f, i, p, feet, nav, at, through, going);
    if q != at {
        *s.way = q;
    }
    Some((q, th))
}

/// A living man in a drum on its hall's floor or its roof's, as the
/// drum's attackers read him (`assault_step`): his team, where he stands,
/// his feet and whether on the roof.
#[derive(Clone, Copy)]
struct DrumMan {
    team: u8,
    at: Vec2,
    feet: f32,
    roof: bool,
}

/// The living men in a drum on its hall's floor and on its roof's
/// (`DrumMan`), in the spatial grid's order, and per team how many stand
/// on each.
#[derive(Clone, Default)]
pub(crate) struct DrumMen {
    men: Vec<DrumMan>,
    /// Per team: its men on the roof and in the hall.
    teams: Vec<(u8, u32, u32)>,
}

impl DrumMen {
    /// How many men not of `team` stand on the roof and in the hall.
    fn foes(&self, team: u8) -> (u32, u32) {
        self.teams.iter().filter(|c| c.0 != team).fold((0, 0), |a, c| (a.0 + c.1, a.1 + c.2))
    }

    /// The men not of `team` on the roof (`roof`) or in the hall, the
    /// nearest to `p` first, and of two as near the earlier in the grid's
    /// order.
    fn foes_on(&self, team: u8, roof: bool, p: Vec2) -> impl Iterator<Item = &DrumMan> {
        let near = move |j: usize| {
            let m = &self.men[j];
            (m.team != team && m.roof == roof).then(|| m.at.distance_squared(p))
        };
        crate::util::by_key(self.men.len(), near).map(|j| &self.men[j])
    }
}

/// Per drum, its living men on its hall's floor and on its roof's
/// (`DrumMen`), for every drum a regiment attacks (`assault`); the others'
/// empty. Read once a tick: every attacker of a drum reads the same men.
pub(crate) fn drum_men(
    grid: &crate::spatial::SpatialGrid,
    nav: Option<&crate::nav::NavGrid>,
    assault: &[u16],
    pos_prev: &[Vec3],
    team: &[u8],
    kind: &[u8],
) -> Vec<DrumMen> {
    use crate::town_fill::steps;
    let Some(nav) = nav else { return Vec::new() };
    let towers = nav.towers();
    let mut out: Vec<DrumMen> = vec![DrumMen::default(); towers.len()];
    for (k, t) in towers.iter().enumerate() {
        if !assault.contains(&(k as u16)) {
            continue;
        }
        grid.for_each_candidate(t.centre, t.radius + 1.0, |o| {
            let j = o.idx as usize;
            if (o.meta & crate::spatial::META_DYING) != 0 {
                return;
            }
            let q = pos_prev[j].xz();
            if !t.holds(q) {
                return;
            }
            let feet = pos_prev[j].y - crate::unit_types::half_height(kind[j] as usize);
            let roof = steps(feet, t.roof);
            if roof || steps(feet, t.walk) {
                let d = &mut out[k];
                d.men.push(DrumMan { team: team[j], at: q, feet, roof });
                match d.teams.iter_mut().find(|c| c.0 == team[j]) {
                    Some(c) => *c = (c.0, c.1 + roof as u32, c.2 + !roof as u32),
                    None => d.teams.push((team[j], roof as u32, !roof as u32)),
                }
            }
        });
    }
    out
}

/// The walk of a man whose regiment is ordered to attack a regiment that
/// holds a drum (sim/job.rs `assault`), who holds no place in a drum
/// himself. On a floor of the drum (its hall or its roof) he goes at the
/// nearest enemy on that floor he walks to straight (nav.rs
/// `walk_line_on`), else along his floor's way to the nearest one on it;
/// with nobody on his floor, to the floor that still has an enemy: up the
/// stair to its head (nav.rs `tower_target`, as a man whose place is on
/// the roof) while anyone stands on the roof, else down to the hall. Out
/// of the drum he walks straight to an enemy in its hall he walks to, or
/// with none on the roof up the stair. With no enemy in the drum, at the
/// stair's head. Farther off his regiment's route leads him to the drum's
/// door (orders.rs `Groups::goal`). None for any other man.
#[inline]
fn assault_step(f: &Field, s: &mut Soldier, st: &Step, nav: &crate::nav::NavGrid, slot: Vec2) -> Option<(Vec2, bool)> {
    use crate::town_fill::steps;
    let (i, p) = (s.i, st.p);
    if f.place[i].x.is_finite() {
        return None;
    }
    let k = *f.assault.get(st.gi)? as usize;
    let t = nav.towers().get(k)?;
    let feet = f.pos_prev[i].y - crate::unit_types::half_height(f.kind[i] as usize);
    let head = t.head();
    // The living enemies in the drum on its roof's floor and on its
    // hall's: how many, and the men themselves, the nearest first, where
    // he reads them.
    let drum = f.drum_men.get(k)?;
    let (roof, hall) = drum.foes(f.team[i]);
    let go = |at: Vec2, s: &mut Soldier| {
        *s.way = Vec2::INFINITY;
        Some((at, at.distance_squared(p) > 0.09))
    };
    // The nearest enemy on the roof's floor (`on_roof`) or the hall's he
    // walks to straight on his floor.
    let straight = |on_roof: bool| {
        drum.foes_on(f.team[i], on_roof, p).find(|m| nav.walk_line_on(p, feet, m.at, Some(m.feet))).map(|m| m.at)
    };
    let in_drum = t.holds(p);
    let mine = if in_drum && steps(feet, t.roof) {
        Some((roof, true))
    } else if in_drum && steps(feet, t.walk) {
        Some((hall, false))
    } else {
        None
    };
    if let Some((n, on_roof)) = mine
        && n > 0
    {
        if let Some(q) = straight(on_roof) {
            return go(q, s);
        }
        // Nobody on his floor in a straight line: the next step of his
        // floor's way to the nearest of them, read as his route is
        // (`follow_route`): every LOOK_TICKS or on reaching it.
        let kept = *s.way;
        if kept.x.is_finite() && p.distance_squared(kept) >= 0.04 && !(i as u32).wrapping_add(f.tick).is_multiple_of(LOOK_TICKS) {
            return Some((kept, true));
        }
        let nearest = drum.foes_on(f.team[i], on_roof, p).next()?;
        let (q, o_feet) = (nearest.at, nearest.feet);
        let r = crate::sim::soldier::ready_body() * 0.5;
        let way = f.terrain.fine().and_then(|fine| fine.way_to(Vec3::new(p.x, feet, p.y), Vec3::new(q.x, o_feet, q.y), r));
        if let Some(n) = way.and_then(|mut w| w.find(|n| n.xz().distance_squared(p) > 0.25 * r * r)) {
            *s.way = n.xz();
            return Some((n.xz(), true));
        }
        return go(q, s);
    }
    if roof == 0 && hall > 0 {
        // Down to the hall from the stair or the roof; outside the drum,
        // straight to a man in the hall he walks to.
        if nav.on_upper(p, feet) {
            let q = nav.stair_step(p, feet, false)?;
            *s.way = q;
            return Some((q, true));
        }
        if !in_drum
            && let Some(q) = straight(false)
        {
            return go(q, s);
        }
        return None;
    }
    if in_drum && roof == 0 && steps(feet, t.roof) {
        return go(head.xz(), s);
    }
    let (at, through) = nav.tower_target(p, feet, head, slot)?;
    *s.way = if through { at } else { Vec2::INFINITY };
    Some((at, through))
}

/// How far ahead along his walk a man looks for the mouth of a narrow way
/// (m): a body.
const MOUTH_LOOK: f32 = 0.9;
/// How far round him a man on or at a narrow way sees the men on it (m).
const NARROW_SEEN: f32 = 3.0;

/// One way wide enough for one body (a drum's stair, town_layout.rs
/// `mark_narrow`): a man about to step onto it waits off the way out of it
/// (`wait_spot`) while a man on it comes toward him; of two on it coming
/// toward each other, the one less far in from his own end goes back the
/// way he came, and waits at its mouth. Far in is read by height: a man going up is as far
/// in as he stands over the walk's floor, a man going down as far as he
/// stands under the roof. A man comes toward him when he stands on the way
/// ahead of him, within `NARROW_SEEN`, and goes the other way: down when he
/// goes up, as where his own place is shows (a man with no place on the
/// roof goes down). `at` and
/// `through` are his walk as he chose it, `going` the spot he waits on if
/// he waits; the walk he takes is returned.
#[inline]
#[allow(clippy::too_many_arguments)]
fn give_way(f: &Field, i: usize, p: Vec2, feet: f32, nav: &crate::nav::NavGrid, at: Vec2, through: bool, going: Vec2) -> (Vec2, bool) {
    use crate::town_fill::{over_a_step, steps};
    let Some(fine) = f.terrain.fine() else { return (at, through) };
    let Some(t) = nav.towers().iter().find(|t| t.holds(p) || t.holds(at)) else { return (at, through) };
    let dir = (at - p).normalize_or_zero();
    let me = fine.along_at(p.x, p.y, feet);
    let narrow_at = |k: f32| {
        let q = p + dir * k;
        fine.along_at(q.x, q.y, feet + 0.25).is_some_and(|a| a.1)
    };
    let on = me.is_some_and(|m| m.1);
    // Which way he goes: up toward the roof where his place is on it,
    // else down.
    let roof_place = |j: usize| f.place[j].x.is_finite() && t.holds(f.place[j].xz()) && steps(f.place[j].y, t.roof);
    let up = roof_place(i);
    // Short of the mouth: within two bodies of it ahead, or for a man
    // going up on the floor below it, within his sight of its foot.
    let foot3 = t.stairs[0].iter().find(|q| q.y > t.walk + 0.1).copied().unwrap_or(t.head());
    let foot = foot3.xz();
    // Only a stair too narrow for two somewhere along it has a mouth to
    // wait at.
    let one_man = t.stairs[0].iter().filter(|q| q.y > t.walk + 0.1).any(|q| fine.along_at(q.x, q.z, q.y).is_some_and(|a| a.1));
    let below = one_man && up && t.holds(p) && !over_a_step(feet, t.walk) && p.distance(foot) < NARROW_SEEN;
    if !on && !below && !narrow_at(MOUTH_LOOK) && !narrow_at(2.0 * MOUTH_LOOK) {
        return (at, through);
    }
    // Whether `q` stands within `near` of the leg from `a` to `b`.
    let by_leg = |q: Vec2, a: Vec3, b: Vec3, near: f32| {
        let (a, b) = (a.xz(), b.xz());
        let ab = b - a;
        let s = ((q - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        q.distance(a + ab * s) < near
    };
    // Within a body of the stair's legs over the walk's floor, its treads,
    // where a man on it stands.
    let by_treads =
        |q: Vec2| t.stairs.iter().any(|st| st.windows(2).filter(|l| l[1].y > t.walk + 0.1).any(|l| by_leg(q, l[0], l[1], MOUTH_LOOK)));
    // Within half a body of the stair's last leg on the floor below, into
    // its first tread, from either door: where a man coming down steps off
    // it.
    let by_mouth = |q: Vec2| {
        t.stairs.iter().any(|st| {
            st.iter().position(|q| q.y > t.walk + 0.1).is_some_and(|k| k > 0 && by_leg(q, st[k - 1], st[k], 0.5 * MOUTH_LOOK))
        })
    };
    let h = me.map_or(feet, |m| m.2);
    let my_in = if up { h - t.walk } else { t.roof - h };
    let mut back = false;
    let mut wait = false;
    f.grid.for_each_candidate(p, NARROW_SEEN, |o| {
        let j = o.idx as usize;
        if j == i || (o.meta & crate::spatial::META_DYING) != 0 || f.team[j] != f.team[i] {
            return;
        }
        let oy = f.pos_prev[j];
        let d = oy.xz() - p;
        if d.length_squared() > NARROW_SEEN * NARROW_SEEN || (oy.y - f.pos_prev[i].y).abs() > 2.0 {
            return;
        }
        let o_feet = oy.y - crate::unit_types::half_height(f.kind[j] as usize);
        let Some(oa) = fine.along_at(oy.x, oy.z, o_feet) else { return };
        // On the way: on the stair over the walk's floor and under the roof
        // (a body from its legs), or at its mouth (on its last leg below,
        // where a man coming down with no place in the drum steps off it).
        let at_mouth = one_man && !f.place[j].x.is_finite() && !over_a_step(o_feet, t.walk) && by_mouth(oy.xz());
        let on_stair = o_feet > t.walk + 0.1 && o_feet < t.roof - 0.1 && by_treads(oy.xz());
        if !on_stair && !at_mouth {
            return;
        }
        // On the way ahead of him: higher going up, lower going down.
        if !at_mouth && (oa.2 - h) * if up { 1.0 } else { -1.0 } <= 0.0 && d.dot(dir) <= 0.0 {
            return;
        }
        // Going the other way, as his place gives it.
        if roof_place(j) == up {
            return;
        }
        if !on {
            wait = true;
            return;
        }
        let o_in = if up { t.roof - oa.2 } else { oa.2 - t.walk };
        if my_in < o_in || (my_in == o_in && i > j) {
            back = true;
        }
    });
    if back
        && let Some(q) = nav.stair_step(p, feet, !up)
    {
        return (q, true);
    }
    if wait {
        return wait_spot(f, i, p, feet, nav, t, going);
    }
    (at, through)
}

/// Where a man who waits for a one-man stair (`give_way`) stands, off the
/// way the men coming out of it need: of the drum's spots for it
/// (town_layout.rs `DrumTower::wait_spots`, nearest the stair's mouth
/// first), the first nobody stands on that he walks to straight; with
/// none, outside the door on his side, beside its mouth on the walk; out
/// there already, where he stands.
#[inline]
fn wait_spot(f: &Field, i: usize, p: Vec2, feet: f32, nav: &crate::nav::NavGrid, t: &crate::town_layout::DrumTower, going: Vec2) -> (Vec2, bool) {
    let body = crate::sim::soldier::ready_body();
    // On the roof, two bodies from the stair's head, where the men coming
    // up step off past nobody.
    if crate::town_fill::over_a_step(feet, t.walk) {
        let head = t.head().xz();
        let off = p - head;
        return if off.length() >= 2.0 * body { (p, false) } else { (head + off.normalize_or(Vec2::X) * 2.0 * body, true) };
    }
    let taken = |q: Vec2| {
        let mut by = false;
        f.grid.for_each_candidate(q, body, |o| {
            let j = o.idx as usize;
            if j != i && f.pos_prev[j].xz().distance_squared(q) < (0.8 * body) * (0.8 * body) && (f.pos_prev[j].y - f.pos_prev[i].y).abs() < 1.0 {
                by = true;
            }
        });
        by
    };
    // The spot he is on his way to while it stays free, else the first
    // free one.
    let mine = t.wait_spots.iter().map(|q| q.xz()).find(|&q| q.distance_squared(going) < 1e-4 && !taken(q));
    if let Some(q) = mine.or_else(|| t.wait_spots.iter().map(|q| q.xz()).find(|&q| (q.distance_squared(p) < 0.04 || !taken(q)) && nav.walk_line_on(p, feet, q, Some(t.walk)))) {
        return (q, q.distance_squared(p) > 0.09);
    }
    let door = t.doors[t.door_near(p)].xz();
    let out = (door - t.centre).normalize_or_zero();
    let side = Vec2::new(-out.y, out.x);
    let side = if (p - door).dot(side) >= 0.0 { side } else { -side };
    let beside = door + out * body + side * 2.0 * body;
    if !t.holds(p) && p.distance(door) > 1.5 * body {
        return (p, false);
    }
    (beside, beside.distance_squared(p) > 0.09)
}

/// Where a soldier walking to the fight goes (`joins_as_walker`): the way
/// (a unit vector, zero for none) and his wish along it. `drive` makes his
/// wish from it and `look_around` looks along the way, so his looks and
/// his facing follow the way he walks. In this order:
/// - an enemy he remembers (`remembered_foe`) within the short look
///   (WIDE_ACQUIRE_R): toward him;
/// - his regiment facing a way and holding a fighting line, and himself
///   more than a ready body behind that line along the facing
///   (`behind_the_line`): to that line, straight ahead along the facing
///   when he stands within the block's width, to the line's nearer end
///   when he stands to the side of it (`line_point`), so a fighting
///   regiment's rear walks up as a block and not as a clump about one
///   point, and a man left far to the side does not march off beside it;
/// - the enemy he remembers within his closing range (his look,
///   `look_radius`, plus a metre; when the battle's set-up turns on
///   "Auto-engage nearby units", a man out of his rank looks as far as
///   he sees, `seek_radius`): toward him;
/// - his regiment's fight point while more than a metre off;
/// - with no melee on his regiment's clock (he left his rank on touch,
///   `join_touch`): the way his regiment faces, or for a regiment with no
///   facing the way his slot wish points;
/// - else nowhere.
///
/// Toward an enemy he goes at the jog over open ground more than
/// JOG_BEYOND from him, else at the advance, slowing over his last 0.8 m
/// and standing at his own stopping distance, between nine tenths of his
/// reach and just inside it. Straight ahead, to the fight point and on the
/// touch joiner's way he goes at the jog, or at the advance with a comrade
/// ahead. "A comrade ahead" is
/// his last look (`look_around`).
///
/// He goes that way only where he can walk it straight: on a map with
/// blocked ground, a fight behind a wall, on its walk above him or across
/// a cliff is reached by his regiment's route, so there he walks his slot
/// wish, which follows the route (`follow_route`), instead. One straight
/// line read on the planner's grid a call; none where no ground blocks.
#[inline]
pub(super) fn join_goal(f: &Field, s: &Soldier, st: &Step) -> (Vec2, Vec2) {
    let (way, wish, toward) = join_way(f, s, st);
    let feet = f.pos_prev[s.i].y - crate::unit_types::half_height(f.kind[s.i] as usize);
    match f.paths.nav {
        Some(nav) if toward != st.p && !nav.walk_line_whole_floors(st.p, feet, toward, None) => {
            (st.fight.slot_wish.normalize_or_zero(), st.fight.slot_wish)
        }
        _ => (way, wish),
    }
}

/// `join_goal`'s way, wish and the point it heads for, before the test
/// that he can walk there straight; the point is where he stands when he
/// heads nowhere.
#[inline]
fn join_way(f: &Field, s: &Soldier, st: &Step) -> (Vec2, Vec2, Vec2) {
    let Field { pos_prev, engaged, hold, form_face, fight_line, .. } = *f;
    let i = s.i;
    let p = st.p;
    let gi = st.gi;
    let ahead = *s.sight & SIGHT_AHEAD != 0;
    let memo = *s.target as usize;
    let (d2, counts) = remembered_foe(f, i, p, gi, memo);
    let dist = d2.sqrt();
    let to_foe = |max_close: f32| {
        let params = &TYPES[st.my_kind];
        let to_enemy = pos_prev[memo].xz() - p;
        let dir = to_enemy / dist.max(1e-6);
        let own = crate::units::hash01((i as u32).wrapping_mul(0x3C1B) ^ 0x51F7);
        let fight = FIGHT_SHARE * params.reach;
        let stop = fight + 0.8 * (params.reach - fight) * own;
        let at = pos_prev[memo].xz();
        if dist <= stop || dist >= max_close {
            return (dir, Vec2::ZERO, at);
        }
        let urge = ((dist - stop) / 0.8).clamp(0.0, 1.0);
        let pace = if dist > JOG_BEYOND && !ahead { COMBAT_JOG_PACE } else { ADVANCE_PACE };
        (dir, to_enemy * (pace * urge / dist), at)
    };
    let look = look_radius(f.engage_near, engaged[gi], st);
    let max_close = if hold[gi] { 2.2 } else { look + 1.0 };
    if counts && dist < WIDE_ACQUIRE_R {
        return to_foe(max_close);
    }
    let face = form_face[gi];
    let line = fight_line[gi];
    if behind_the_line(face, line, p, ready_body()) {
        let pace = if ahead { ADVANCE_PACE } else { COMBAT_JOG_PACE };
        let (at, straight) = line_point(face, line, f.fight_span[gi], p);
        // Straight ahead of him the way is the facing itself.
        let way = if straight { face } else { (at - p).normalize_or_zero() };
        return (way, way * pace, at);
    }
    if counts {
        return to_foe(max_close);
    }
    if let Some(fp) = st.fight.join_fp {
        let to_fp = fp - p;
        let d = to_fp.length();
        if d > 1.0 {
            let pace = if ahead { ADVANCE_PACE } else { COMBAT_JOG_PACE };
            return (to_fp / d, to_fp * (pace / d), fp);
        }
        return (to_fp.normalize_or_zero(), Vec2::ZERO, fp);
    }
    // With no melee on his regiment's clock a soldier walking to the fight
    // walks toward it (`join_touch`): the way his regiment faces, and the
    // way his slot wish points only for a regiment with no facing. His
    // place can lie behind him (he ran past it in the charge), so his slot
    // wish is not the way to the fight. Only a soldier walking to the
    // fight this tick has this way: one out of his rank for a blow or its
    // recovery, as every soldier is on the battle's first ticks, has none,
    // sees no comrade ahead on it and is back in his rank at once
    // (`decide_to_join`).
    let toward = if face != Vec2::ZERO { face } else { st.fight.slot_wish.normalize_or_zero() };
    if join_touch() && !st.fight.in_melee && st.fight.joining && toward != Vec2::ZERO {
        let pace = if ahead { ADVANCE_PACE } else { COMBAT_JOG_PACE };
        return (toward, toward * pace, p + toward * 2.0);
    }
    (Vec2::ZERO, Vec2::ZERO, p)
}

/// Whether a soldier at `p` stands more than `body` behind his regiment's
/// fighting line `line` along its facing `face` (`join_goal`): never with
/// no facing or no line (NaN).
#[inline]
fn behind_the_line(face: Vec2, line: f32, p: Vec2, body: f32) -> bool {
    face != Vec2::ZERO && !line.is_nan() && line - p.dot(face) > body
}

/// Target point on the fighting line (`line` along `face`, lateral center
/// `span.x`, half-width `span.y`) for a soldier behind it at `p`, and
/// whether that point lies straight ahead along `face`.
#[inline]
fn line_point(face: Vec2, line: f32, span: Vec2, p: Vec2) -> (Vec2, bool) {
    let across = face.perp();
    let side = p.dot(across);
    if (side - span.x).abs() <= span.y {
        return (p + face * (line - p.dot(face)), true);
    }
    (face * line + across * (span.x + (side - span.x).clamp(-span.y, span.y)), false)
}

/// What the crowd does to his drive: overlap corrections and pushes are
/// clamped, and in a packed crowd the drive fades out so the mass cannot
/// keep compressing itself.
#[inline]
pub(super) fn yield_to_crowd(st: &mut Step) {
    let crowd = st.scan.crowd;
    let mut corr = st.scan.corr;
    let mut push = st.scan.push;
    let mut desired = st.desired;
    let corr_len2 = corr.length_squared();
    // Every correction is applied, the sub-centimetre ones too: a threshold
    // turns a steady lean into jumps of a centimetre.
    if corr_len2 > CORR_MAX * CORR_MAX {
        corr *= CORR_MAX / corr_len2.sqrt();
    }
    let push_len = push.length();
    if push_len > SEP_PUSH_MAX {
        push *= SEP_PUSH_MAX / push_len;
    }
    // Yield in dense crowds: goal drive fades out entirely so the mass can't
    // keep compressing itself; `jam` (0 = free, 1 = packed) also damps the
    // response below.
    let (slow, stop) = st.scan.brake;
    let jam = if still_brake() {
        // The still brake: the still men ahead of him against a band half
        // as wide, for that smaller count.
        let (slow, stop) = (0.5 * slow, 0.5 * stop);
        ((st.scan.crowd_still - slow) / (stop - slow)).clamp(0.0, 1.0)
    } else {
        ((crowd - slow) / (stop - slow)).clamp(0.0, 1.0)
    };
    // A soldier of a regiment in its charge keeps his whole wish to run in:
    // the soldiers ahead of him do not fade it. Else the first soldiers to
    // reach a standing friend stand, the rank behind them stands for them,
    // and the whole regiment halts within a second of the first touch. His
    // body is slowed by the still men ahead as anyone's is (`body_jam`,
    // `steer`): he runs until he reaches them and then presses on them, so
    // two charging regiments do not run through each other's ranks.
    let pressed = jam;
    let runs_in = st.runs_in && !st.dying && !st.routed;
    let jam = if runs_in { 0.0 } else { jam };
    st.walk.wish = desired;
    st.walk.fade = desired * jam;
    desired *= 1.0 - jam;
    st.scan.corr = corr;
    st.scan.push = push;
    st.walk.jam = jam;
    st.walk.body_jam = if runs_in { pressed } else { jam };
    st.desired = desired;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A soldier walking to his place slows over the last metres; one on a
    /// route, or in his regiment's charge, keeps his whole pace up to it.
    #[test]
    fn a_charging_soldier_does_not_slow_for_his_place() {
        assert_eq!(arrive_share(70.0, ARRIVE_RADIUS, false, false), 1.0);
        assert!((arrive_share(10.0, ARRIVE_RADIUS, false, false) - 10.0 / ARRIVE_RADIUS).abs() < 1e-6);
        assert_eq!(arrive_share(10.0, ARRIVE_RADIUS, true, false), 1.0);
        assert_eq!(arrive_share(10.0, ARRIVE_RADIUS, false, true), 1.0);
        assert_eq!(arrive_share(0.5, ARRIVE_RADIUS, false, true), 1.0);
    }

    /// A joiner more than a ready body behind his regiment's fighting line
    /// along its facing walks straight ahead; within a ready body of it, past
    /// it, or with no line or no facing he does not.
    #[test]
    fn a_joiner_walks_straight_ahead_only_from_behind_the_line() {
        let face = Vec2::new(0.0, 1.0);
        let body = 0.9;
        assert!(behind_the_line(face, 10.0, Vec2::new(3.0, 5.0), body));
        assert!(behind_the_line(face, 10.0, Vec2::new(-40.0, 9.0), body));
        assert!(!behind_the_line(face, 10.0, Vec2::new(0.0, 9.1), body));
        assert!(!behind_the_line(face, 10.0, Vec2::new(0.0, 12.0), body));
        assert!(!behind_the_line(face, f32::NAN, Vec2::new(0.0, 0.0), body));
        assert!(!behind_the_line(Vec2::ZERO, 10.0, Vec2::new(0.0, 0.0), body));
        let east = Vec2::new(1.0, 0.0);
        assert!(behind_the_line(east, -20.0, Vec2::new(-25.0, 100.0), body));
        assert!(!behind_the_line(east, -20.0, Vec2::new(-20.5, 100.0), body));
    }

    /// A joiner behind his regiment's fighting line who stands within the
    /// block's width walks straight ahead to the line; one to the side of
    /// it walks to the line's nearer end; with an endless line everyone
    /// walks straight ahead.
    #[test]
    fn a_joiner_beside_the_block_walks_to_the_lines_nearer_end() {
        let face = Vec2::new(0.0, 1.0);
        let across = face.perp();
        let span = Vec2::new(5.0, 3.0);
        let at = |side: f32, along: f32| across * side + face * along;
        assert_eq!(line_point(face, 10.0, span, at(5.0, 0.0)), (at(5.0, 10.0), true));
        assert_eq!(line_point(face, 10.0, span, at(3.0, -7.0)), (at(3.0, 10.0), true));
        assert_eq!(line_point(face, 10.0, span, at(8.0, 0.0)), (at(8.0, 10.0), true));
        assert_eq!(line_point(face, 10.0, span, at(2.0, 0.0)), (at(2.0, 10.0), true));
        assert_eq!(line_point(face, 10.0, span, at(45.0, 0.0)), (at(8.0, 10.0), false));
        assert_eq!(line_point(face, 10.0, span, at(-35.0, 0.0)), (at(2.0, 10.0), false));
        let endless = Vec2::new(0.0, f32::INFINITY);
        assert_eq!(line_point(face, 10.0, endless, at(45.0, 0.0)), (at(45.0, 10.0), true));
        assert_eq!(line_point(face, 10.0, endless, at(-35.0, 0.0)), (at(-35.0, 10.0), true));
        let east = Vec2::new(1.0, 0.0);
        let side = |s: f32, along: f32| east.perp() * s + east * along;
        assert_eq!(line_point(east, -20.0, span, side(45.0, -60.0)), (side(8.0, -20.0), false));
        assert_eq!(line_point(east, -20.0, span, side(6.0, -60.0)), (side(6.0, -20.0), true));
    }

    /// A soldier running on after the crash runs on while some of the
    /// attacked block is ahead of him on his line: a block square ahead,
    /// one he stands in, and the far half of a block turned 45 degrees
    /// after he has passed its centre; not a block behind him, one ahead
    /// but beside his line, or that turned block once he is past its far
    /// half. With no facing of his own nothing is behind him; a block
    /// with no facing is its centre.
    #[test]
    fn a_run_on_ends_once_nothing_of_the_attacked_block_is_ahead() {
        let face = Vec2::new(0.0, 1.0);
        let square = |cx: f32, cz: f32| RunBlock {
            centre: Vec2::new(cx, cz),
            face: Vec2::new(0.0, -1.0),
            half: Vec2::new(30.0, 6.0),
        };
        let p = Vec2::new(0.0, 0.0);
        assert!(square(0.0, 50.0).ahead_of(p, face));
        assert!(!square(0.0, -50.0).ahead_of(p, face));
        assert!(!square(80.0, 50.0).ahead_of(p, face));
        assert!(square(0.0, 3.0).ahead_of(p, face));
        // Turned 45 degrees about (0, 60), its +x end reaching to z 84.
        let turned = RunBlock {
            centre: Vec2::new(0.0, 60.0),
            face: Vec2::new(1.0, -1.0).normalize(),
            half: Vec2::new(35.0, 7.0),
        };
        assert!(turned.ahead_of(Vec2::new(20.0, 62.0), face));
        assert!(!turned.ahead_of(Vec2::new(20.0, 90.0), face));
        assert!(square(0.0, -50.0).ahead_of(p, Vec2::ZERO));
        let bare = RunBlock { centre: Vec2::new(0.0, 5.0), face: Vec2::ZERO, half: Vec2::ZERO };
        assert!(bare.ahead_of(p, face));
        assert!(!bare.ahead_of(Vec2::new(0.0, 6.0), face));
        // His line along one pair of edges: inside them, or never.
        let east = Vec2::new(1.0, 0.0);
        let level = RunBlock { centre: Vec2::new(20.0, 0.0), face: Vec2::new(0.0, 1.0), half: Vec2::new(5.0, 2.0) };
        assert!(level.ahead_of(Vec2::new(0.0, 1.0), east));
        assert!(!level.ahead_of(Vec2::new(0.0, 3.0), east));
    }

    /// A joiner keeps none of his walk with the comrade in his way at his
    /// arm's length or nearer, all of it at SEP_RADIUS and beyond or with
    /// nobody in his way, a quarter half way, and never less as the gap grows.
    #[test]
    fn way_share_shrinks_the_walk_to_nothing_at_arms_length() {
        let arm = 1.05;
        assert_eq!(way_share(arm, arm), 0.0);
        assert_eq!(way_share(0.5, arm), 0.0);
        assert_eq!(way_share(0.0, arm), 0.0);
        assert_eq!(way_share(SEP_RADIUS, arm), 1.0);
        assert_eq!(way_share(3.0, arm), 1.0);
        assert_eq!(way_share(f32::INFINITY, arm), 1.0);
        assert!((way_share(0.5 * (arm + SEP_RADIUS), arm) - 0.25).abs() < 1e-5);
        let mut last = 0.0;
        for k in 0..=200 {
            let share = way_share(k as f32 * 0.01, arm);
            assert!(share >= last, "{k}");
            last = share;
        }
    }

    /// A soldier of a holding regiment with no route south of the obstacle
    /// map's long wall, whose slot lies at `home` from his regiment's
    /// frame point 10 m south of the wall's blocked ground: where he
    /// walks to, and what he keeps of it for the ticks between looks.
    fn sent_to(home: Vec2) -> (Vec2, Vec2, Vec2, bool, Vec2) {
        use super::super::bed::{Bed, Man, Row};
        let frame = Vec2::new(100.0, -306.0);
        let p = Vec2::new(108.0, -302.0);
        let man = Man { team: 0, kind: crate::unit_types::KIND_LIGHT, group: 0, feet: Vec3::new(p.x, 0.0, p.y) };
        let mut bed = Bed::new(crate::terrain::MapKind::Obstacles, 1, &[man]);
        bed.anchors[0] = frame;
        bed.units.home[0] = home;
        let goal = frame + home;
        let mut row = Row::of(&bed, 0);
        let (at, through) = {
            let f = bed.field();
            let mut s = row.soldier();
            let st = super::super::begin(&f, &mut s);
            off_route::<false>(&f, &mut s, &st, goal, f.paths.nav.expect("the obstacle map has a grid"))
        };
        // The next tick is no look of his: he walks on what he chose.
        bed.tick = 1;
        let f = bed.field();
        let mut s = row.soldier();
        let st = super::super::begin(&f, &mut s);
        let kept = off_route::<false>(&f, &mut s, &st, goal, f.paths.nav.expect("the obstacle map has a grid"));
        assert_eq!(kept, (at, through), "between looks he keeps his choice");
        (goal, at, p, through, row.way)
    }

    /// A slot on open ground is where he goes. A slot in the wall's stone,
    /// or across the wall from his regiment, is not: he goes to open
    /// ground on his regiment's side of the wall, on the line from its
    /// frame point to the slot, that he and the frame point both walk to
    /// straight, and stands there.
    #[test]
    fn a_slot_in_stone_or_across_it_sends_him_to_the_edge_of_his_rank() {
        let nav = crate::nav::NavGrid::build(&crate::terrain::build_terrain(crate::terrain::MapKind::Obstacles)).expect("a grid");
        let frame = Vec2::new(100.0, -306.0);
        let (goal, at, _, through, way) = sent_to(Vec2::new(10.0, 2.0));
        assert_eq!((at, through), (goal, false), "a slot on open ground");
        assert!(way.x.is_infinite());
        for (home, what) in [(Vec2::new(10.0, 14.0), "in the stone"), (Vec2::new(10.0, 26.0), "across the wall")] {
            let (goal, at, p, through, way) = sent_to(home);
            assert!(!nav.walk_line_whole(p, goal), "the slot {what} is a straight walk");
            assert!(at != goal && !through && way == at, "{what}: he goes to {at}");
            assert!(RANK_EDGES.iter().any(|&t| frame.lerp(goal, t) == at), "{what}: {at} is no point of the line to his slot");
            assert!(at.y < -296.0, "{what}: {at} is not south of the wall");
            assert!(nav.walk_line_whole(p, at) && nav.walk_line_whole(at, frame), "{what}: {at} is cut off");
        }
    }

    /// Dropping a route or moving the regiment's frame re-reads `off_route`
    /// on the very next tick instead of keeping a stale route waypoint, and
    /// `OFF_ROUTE_SLOT` is not treated as kept by `on_route`.
    #[test]
    fn off_route_drops_stale_route_waypoints_and_tags_its_slot_mark() {
        use super::super::bed::{Bed, Man, Row};
        let frame = Vec2::new(100.0, -306.0);
        let p = Vec2::new(108.0, -302.0);
        let man = Man { team: 0, kind: crate::unit_types::KIND_LIGHT, group: 0, feet: Vec3::new(p.x, 0.0, p.y) };
        let mut bed = Bed::new(crate::terrain::MapKind::Obstacles, 1, &[man]);
        bed.anchors[0] = frame;
        bed.units.home[0] = Vec2::new(10.0, 2.0);
        // Non-look tick (tick = 1, i = 0), carrying a stale route waypoint
        // far off to the west.
        bed.tick = 1;
        bed.units.way[0] = Vec2::new(-50.0, -310.0);
        let goal = frame + bed.units.home[0];
        let mut row = Row::of(&bed, 0);
        let (at, through) = {
            let f = bed.field();
            let mut s = row.soldier();
            let st = super::super::begin(&f, &mut s);
            off_route::<false>(&f, &mut s, &st, goal, f.paths.nav.expect("grid"))
        };
        assert_eq!((at, through), (goal, false), "stale route waypoint is dropped at once");
        assert_eq!(row.way, OFF_ROUTE_SLOT);
        assert!(!row.way.y.is_infinite(), "on_route distinguishes OFF_ROUTE_SLOT from its own infinite marks");
    }

    /// A soldier with no crowding does not move off; with crowding he moves
    /// along it, the faster the more of it, never past STEP_PACE.
    #[test]
    fn ease_off_leads_away_from_the_crowding_at_a_step_at_most() {
        assert_eq!(ease_off(Vec2::ZERO), Vec2::ZERO);
        let dir = Vec2::new(0.6, -0.8);
        let mut last = 0.0;
        for k in 1..=100 {
            let ease = ease_off(dir * (k as f32 * 0.05));
            assert!(ease.normalize().dot(dir) > 0.9999, "{k}");
            assert!(ease.length() >= last - 1e-6, "{k}");
            assert!(ease.length() <= STEP_PACE + 1e-6, "{k}");
            last = ease.length();
        }
        assert!(ease_off(dir * 0.1).length() < ease_off(dir * 0.2).length());
        assert!((ease_off(dir * 100.0).length() - STEP_PACE).abs() < 1e-5);
    }
}
