//! The towers' logs: where a man stands about a drum (`where_in`), and
//! under `FL_LOG_TOWER`, `FL_LOG_WALK`, `FL_DUMP_TOWER` and
//! `FL_TOWER_TRACE` the garrisons, the men squeezed on a drum's floors,
//! the men going round on the walk, and dumps and traces of men
//! (`tower_logs`).

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use crate::orders::Groups;
use crate::terrain::Terrain;
use crate::units::Units;

/// Where a man stands about a drum tower, for the logs.
pub(crate) fn where_in(t: &crate::town_layout::DrumTower, p: Vec3, feet: f32) -> &'static str {
    use crate::town_fill::STEP;
    let q = p.xz();
    if t.holds(q) {
        if crate::town_fill::steps(feet, t.roof) {
            "roof"
        } else if feet >= t.walk + STEP {
            "stair"
        } else if t.doors.iter().any(|d| d.xz().distance(q) < 2.5) {
            "door mouth"
        } else if t.stairs.iter().any(|s| s.iter().take_while(|w| w.y < t.walk + 0.1).last().is_some_and(|f| f.xz().distance(q) < 2.0)) {
            "stair foot"
        } else {
            "hall"
        }
    } else if t.doors.iter().any(|d| d.xz().distance(q) < 2.5) && crate::town_fill::steps(feet, t.walk) {
        "door mouth"
    } else if crate::town_fill::steps(feet, t.walk) {
        "walk"
    } else {
        "ground"
    }
}

/// The towers' logs, each under its own variable: the garrisons
/// (`garrison_log`), the men squeezed on a drum's floors (`squeeze_log`),
/// the men going round on the walk (`walk_loop_log`), the dumps
/// (`dump_men`) and the trace of a man (`trace_man`). They read and write
/// nothing of the battle's.
#[allow(clippy::too_many_arguments)] // bevy system params
pub(crate) fn tower_logs(
    clock: Res<crate::game_state::BattleClock>,
    pipeline: Res<crate::sim::TickPipeline>,
    groups: Res<Groups>,
    units: Res<Units>,
    terrain: Res<Terrain>,
    mut squeezed: Local<Squeezed>,
    mut circling: Local<Circling>,
    mut walks: Local<GarrisonWalks>,
) {
    trace_man(&units, pipeline.tick);
    dump_men(&groups, &units, &terrain, pipeline.tick);
    garrison_log(&groups, &units, &terrain, pipeline.tick, &mut walks);
    squeeze_log(&units, &terrain, clock.secs(), pipeline.tick, &mut squeezed);
    walk_loop_log(&units, &terrain, clock.secs(), pipeline.tick, &mut circling);
}

/// The posts of the garrisons whose man is off them (`garrison_log`), by
/// garrison and post, with the tick he was first seen off it.
#[derive(Default)]
pub(crate) struct GarrisonWalks(std::collections::HashMap<(usize, usize), u32>);

/// `FL_LOG_TOWER=1`: the towers' garrisons (garrison.rs). Each time the man
/// who holds a post, having been off it, stands on it (within the hold's
/// dead zone, `HOLD_DEADZONE`, where he stops stepping, of its place or,
/// for a gap's cover spot, of the step from it to the gap, and on its floor),
/// how long since he was first seen off it: the walk of a
/// reserve man who took the post of a dead man. Every 30 s of battle, for
/// each garrison, its gap posts and loop posts manned (their man alive and
/// on the post), its men on reserve places, and its men off their places.
/// It reads and writes nothing of the battle's.
fn garrison_log(groups: &Groups, units: &Units, terrain: &Terrain, tick: u32, walks: &mut GarrisonWalks) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("FL_LOG_TOWER").is_ok()) || groups.list.iter().all(|gd| gd.garrison.is_none()) {
        return;
    }
    let Some(fine) = terrain.fine() else { return };
    let mut men: Vec<Vec<usize>> = vec![Vec::new(); groups.list.len()];
    for i in 0..units.len() {
        let g = units.group[i] as usize;
        if units.death_t[i] == 0 && groups.list[g].garrison.is_some() {
            men[g].push(i);
        }
    }
    let feet = |i: usize| units.pos[i].y - crate::unit_types::half_height(units.kind[i] as usize);
    // On his post: on its place, or, where the post is a gap's cover spot
    // (`Gap::cover`), on the step between it and the gap.
    let on = |i: usize, p: Vec3| {
        let at = units.pos[i].xz();
        let dz = crate::sim::soldier::HOLD_DEADZONE;
        let gap = fine.towers().iter().find(|t| t.holds(p.xz())).and_then(|t| t.cover_at(p.xz()));
        let off = gap.map_or(at.distance(p.xz()), |g| at.distance(p.xz()) + at.distance(g.at.xz()) - p.xz().distance(g.at.xz()));
        off <= dz && crate::town_fill::steps(feet(i), p.y)
    };
    for (g, gd) in groups.list.iter().enumerate() {
        let Some(gar) = &gd.garrison else { continue };
        let t = &fine.towers()[gar.drum as usize];
        let (mut gaps, mut loops, mut gaps_n, mut loops_n) = (0, 0, 0, 0);
        for (k, &p) in gar.posts.iter().enumerate() {
            let at_loop = t.loop_at(p.xz()).is_some();
            if at_loop { loops_n += 1 } else { gaps_n += 1 }
            let Some(&i) = men[g].iter().find(|&&i| units.place[i].distance_squared(p) < 1e-4) else {
                walks.0.remove(&(g, k));
                continue;
            };
            if on(i, p) {
                if at_loop { loops += 1 } else { gaps += 1 }
                if let Some(from) = walks.0.remove(&(g, k)) {
                    info!("[garrison-log] tick {tick} g{g} drum {}: the {} post at ({:.2}, {:.2}, {:.2}) is manned again, his walk {:.1} s", gar.drum, if at_loop { "loop" } else { "gap" }, p.x, p.y, p.z, (tick - from) as f32 / 30.0);
                }
            } else {
                walks.0.entry((g, k)).or_insert(tick);
            }
        }
        if !tick.is_multiple_of(900) {
            continue;
        }
        let reserve = men[g].iter().filter(|&&i| gar.reserve.iter().any(|r| r.distance_squared(units.place[i]) < 1e-4)).count();
        let off = men[g].iter().filter(|&&i| !on(i, units.place[i])).count();
        info!("[garrison-log] t={:.0}s g{g} drum {}: {} men alive, gaps manned {gaps}/{gaps_n}, loops manned {loops}/{loops_n}, reserve left {reserve}, {off} off their places", tick as f32 / 30.0, gar.drum, men[g].len());
    }
}

/// How long each man has stood where his body has less room than it needs
/// (`Terrain::room_on` under the body's radius), and the longest any did.
#[derive(Default)]
pub(crate) struct Squeezed {
    ticks: Vec<u32>,
    over: std::collections::BTreeSet<usize>,
    longest: (u32, usize, Vec2),
}

/// The battle ticks a man stands squeezed before the log names him: 5 s.
const SQUEEZE_TICKS: u32 = 150;

/// With `FL_LOG_TOWER`: every tick, each living man on a
/// drum's floor whose room there is less than his body's radius; every 10 s
/// the log counts them, the men squeezed for more than 5 s on end so far,
/// and the longest. It reads and writes nothing of the battle's.
fn squeeze_log(units: &Units, terrain: &Terrain, secs: f32, tick: u32, sq: &mut Squeezed) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("FL_LOG_TOWER").is_ok()) || terrain.fine().is_none() {
        return;
    }
    sq.ticks.resize(units.len(), 0);
    let mut now = 0;
    for i in 0..units.len() {
        let p = units.pos[i];
        let feet = p.y - crate::unit_types::half_height(units.kind[i] as usize);
        let r = terrain.body_radius_of(units.kind[i]);
        let under = units.death_t[i] == 0 && terrain.room_on_r(p.x, p.z, feet, r).is_some_and(|s| s < r - crate::terrain::ROOM_EPS);
        if under {
            now += 1;
            sq.ticks[i] += 1;
            if sq.ticks[i] > SQUEEZE_TICKS {
                sq.over.insert(i);
            }
            if sq.ticks[i] > sq.longest.0 {
                sq.longest = (sq.ticks[i], i, p.xz());
            }
        } else {
            sq.ticks[i] = 0;
        }
    }
    if tick > 0 && tick.is_multiple_of(300) {
        let (n, i, at) = sq.longest;
        info!(
            "[squeeze] t={:.0}s: {now} men on a drum's floor with less room than their body now; {} squeezed over 5 s on end so far {:?}; longest {:.1} s (man {i} at ({:.2}, {:.2}))",
            secs,
            sq.over.len(),
            sq.over.iter().take(12).collect::<Vec<_>>(),
            n as f32 / 30.0,
            at.x,
            at.y
        );
    }
}

/// The ground each man on the walk has walked in each of the last three
/// windows of `WALK_WINDOW` ticks, and where he stood at each window's
/// start (NaN when he was off the walk then).
#[derive(Default)]
pub(crate) struct Circling {
    path: Vec<[f32; 3]>,
    start: Vec<[Vec2; 4]>,
    last: Vec<Vec2>,
}

/// One window of the walk's circling log: 10 s.
const WALK_WINDOW: u32 = 300;

/// `FL_LOG_WALK=1`: every 10 s, for each regiment with men on the walk, how
/// many of them have stood on it for the last 30 s and walked more than
/// three times as far as they ended from where they started and more than
/// two metres (a man going round inside his own block), and the five who
/// walked the most against how far they got, each with his group, path,
/// net move and where he stands. It reads and writes nothing of the
/// battle's.
fn walk_loop_log(units: &Units, terrain: &Terrain, secs: f32, tick: u32, c: &mut Circling) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("FL_LOG_WALK").is_ok()) || !terrain.kind.has_wall() || tick == 0 {
        return;
    }
    let lane = crate::town_layout::walk_lane(terrain.body_radius());
    let n = units.len();
    c.path.resize(n, [0.0; 3]);
    c.start.resize(n, [Vec2::NAN; 4]);
    c.last.resize(n, Vec2::NAN);
    let in_drum = |q: Vec2| terrain.fine().is_some_and(|f| f.towers().iter().any(|t| t.holds(q)));
    let on_walk = |i: usize| {
        let q = units.pos[i].xz();
        units.death_t[i] == 0 && lane.contains(q) && !in_drum(q)
    };
    // His walk read once a second, so a man standing in a crowd who only
    // sways counts no ground.
    for i in (0..n).filter(|_| tick.is_multiple_of(30)) {
        let q = units.pos[i].xz();
        if on_walk(i) {
            if c.last[i].x.is_finite() {
                c.path[i][0] += q.distance(c.last[i]);
            }
            c.last[i] = q;
        } else {
            c.last[i] = Vec2::NAN;
            c.start[i] = [Vec2::NAN; 4];
        }
    }
    if !tick.is_multiple_of(WALK_WINDOW) {
        return;
    }
    // Per regiment: men on the walk, over 2 m, over 5 m, and each man's
    // (path over net, index, path, net).
    type Tally = (usize, usize, usize, Vec<(f32, usize, f32, f32)>);
    let mut by_group: std::collections::BTreeMap<u32, Tally> = std::collections::BTreeMap::new();
    for i in 0..n {
        if !on_walk(i) {
            continue;
        }
        let q = units.pos[i].xz();
        let from = c.start[i][2];
        let e = by_group.entry(units.group[i]).or_default();
        e.0 += 1;
        if from.x.is_finite() {
            let path: f32 = c.path[i].iter().sum();
            let net = q.distance(from);
            if path > 3.0 * net && path > 2.0 {
                e.1 += 1;
            }
            if path > 3.0 * net && path > 5.0 {
                e.2 += 1;
            }
            e.3.push((path / net.max(0.1), i, path, net));
        }
    }
    for (g, (on, circling, far, mut men)) in by_group {
        men.sort_by(|a, b| b.0.total_cmp(&a.0));
        let worst: Vec<String> = men
            .iter()
            .filter(|m| m.2 > 2.0)
            .take(5)
            .map(|&(_, i, path, net)| format!("man {i} path {path:.1} net {net:.1} at ({:.1}, {:.1})", units.pos[i].x, units.pos[i].z))
            .collect();
        info!("[walk-loop] t={secs:.0}s g{g}: {on} men on the walk, {circling} of them walked over 3 times their net move and over 2 m in the last 30 s, {far} over 5 m; {}", worst.join("; "));
    }
    for i in 0..n {
        let q = units.pos[i].xz();
        let s = &mut c.start[i];
        *s = [if on_walk(i) { q } else { Vec2::NAN }, s[0], s[1], s[2]];
        let p = &mut c.path[i];
        *p = [0.0, p[0], p[1]];
    }
}

/// `FL_DUMP_TOWER=t1,t2,...`: at each of those ticks, every living man of
/// each regiment on the walk: where he stands, his home and how far off it
/// he is, and his speed; and of each regiment holding a drum: where he
/// stands about the drum, his home and how far off it he is, his drum
/// place, and his speed.
/// It reads and writes nothing of the battle's.
fn dump_men(groups: &Groups, units: &Units, terrain: &Terrain, tick: u32) {
    let Ok(ticks) = std::env::var("FL_DUMP_TOWER") else { return };
    // A tick, or a span "from-to/step".
    let at = |t: &str| match t.split_once('-') {
        Some((a, rest)) => {
            let (b, step) = rest.split_once('/').unwrap_or((rest, "1"));
            match (a.parse::<u32>(), b.parse::<u32>(), step.parse::<u32>()) {
                (Ok(a), Ok(b), Ok(s)) => tick >= a && tick <= b && (tick - a).is_multiple_of(s.max(1)),
                _ => false,
            }
        }
        None => t.parse::<u32>() == Ok(tick),
    };
    if !ticks.split(',').any(at) {
        return;
    }
    let Some(fine) = terrain.fine() else { return };
    let lane = crate::town_layout::walk_lane(terrain.body_radius());
    // A regiment whose block is the walk's: its men on the walk.
    for (g, gd) in groups.list.iter().enumerate().filter(|(_, gd)| gd.lane.active && gd.garrison.is_none()) {
        let base = match gd.order {
            Some(crate::orders::Order::Move(p)) => p,
            _ => gd.anchor,
        };
        for i in (0..units.len()).filter(|&i| units.group[i] == g as u32 && units.death_t[i] == 0) {
            let (p, h) = (units.pos[i], base + units.home[i]);
            if !lane.contains(p.xz()) {
                let feet = p.y - crate::unit_types::half_height(units.kind[i] as usize);
                info!("[dump] tick {tick} man {i} g{g} below at ({:.2}, {:.2}) feet {feet:.2} home ({:.2}, {:.2}) off {:.2} vel ({:.2}, {:.2})", p.x, p.z, h.x, h.y, h.distance(p.xz()), units.vel[i].x, units.vel[i].z);
                continue;
            }
            info!("[dump] tick {tick} man {i} g{g} lane at ({:.2}, {:.2}) home ({:.2}, {:.2}) off {:.2} vel ({:.2}, {:.2})", p.x, p.z, h.x, h.y, h.distance(p.xz()), units.vel[i].x, units.vel[i].z);
        }
    }
    for (g, gd) in groups.list.iter().enumerate() {
        let Some(hold) = &gd.garrison else { continue };
        let t = &fine.towers()[hold.drum as usize];
        for i in (0..units.len()).filter(|&i| units.group[i] == g as u32 && units.death_t[i] == 0) {
            let p = units.pos[i];
            let h = hold.at + units.home[i];
            let feet = p.y - crate::unit_types::half_height(units.kind[i] as usize);
            info!(
                "[dump] tick {tick} man {i} g{g} at ({:.2}, {:.2}) feet {feet:.2} {} home ({:.2}, {:.2}) off {:.2} place {:?} speed {:.2}",
                p.x,
                p.z,
                where_in(t, p, feet),
                h.x,
                h.y,
                h.distance(p.xz()),
                units.place[i],
                units.vel[i].xz().length()
            );
        }
    }
}

/// `FL_TOWER_TRACE=i`: man i, and the men within 1.6 m of him, every half
/// second.
fn trace_man(units: &Units, tick: u32) {
    if let Ok(i) = std::env::var("FL_TOWER_TRACE").unwrap_or_default().parse::<usize>()
        && i < units.len()
        && tick.is_multiple_of(15)
    {
        let p = units.pos[i];
        info!(
            "[tower] trace tick {tick} man {i}: ({:.2}, {:.2}, {:.2}) feet {:.2} vel ({:.2}, {:.2}) way ({:.2}, {:.2}) place {:?} home ({:.2}, {:.2})",
            p.x,
            p.y,
            p.z,
            p.y - crate::unit_types::half_height(units.kind[i] as usize),
            units.vel[i].x,
            units.vel[i].z,
            units.way[i].x,
            units.way[i].y,
            units.place[i],
            units.home[i].x,
            units.home[i].y
        );
        for j in 0..units.len() {
            let q = units.pos[j];
            if j != i && q.xz().distance(p.xz()) < 1.6 {
                info!("[tower] trace   near {j}: ({:.2}, {:.2}, {:.2}) d {:.2} dy {:.2} vel ({:.2}, {:.2})", q.x, q.y, q.z, q.xz().distance(p.xz()), q.y - p.y, units.vel[j].x, units.vel[j].z);
            }
        }
    }
}

