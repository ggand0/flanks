//! `FL_TEST_PATH=walls_battlement` on Wall Debug: archers shooting out
//! over a battlement, from a drum's roof or from the walk, at enemy
//! regiments holding below.
//!
//! `FL_BATT` sets where the archers stand: `roof` (the default) the
//! garrison of the standalone tower at x = 80 (garrison.rs), a man at each
//! gap of its roof's battlement and its reserve behind them; `walk2` and
//! `walk6` 100 archers on the curtain's walk west of the gate, its front
//! rank at the battlement, two and six ranks deep. Fire at will. Enemy
//! regiments of 40 holding with no melee straight out from the archers
//! 20, 40 and 80 m off the battlement's face and against the wall's outer
//! foot (left out with `FL_BATT_FOOT=0`); with `FL_BATT_ARCHERS=1` also
//! 200 enemy archers 80 m out shooting at the archers.
//!
//! Every ten seconds the log has the men alive and each archer's row by
//! where he stands: at a gap of the battlement (`FineGround::gap_at`),
//! against the battlement elsewhere (behind a merlon), the row behind, and
//! the others. With `FL_LOG_ARROWS=1` every arrow's loose (its man and
//! whether it was the lob) and end, and with `FL_LOG_STRIKES=1` every
//! strike with its arrow: a script reads the shares per row from these.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use crate::orders::Groups;
use crate::terrain::Terrain;
use crate::town_layout::{WALL_HALF, WALL_Z};
use crate::unit_types::{KIND_ARCHER, KIND_LIGHT};
use crate::units::Units;

/// The log's period (ticks).
const LOG_TICKS: u32 = 300;
const ARCHERS: usize = 100;
const TARGET_MEN: usize = 40;
const ENEMY_ARCHERS: usize = 200;
/// The tower and the walk's middle the archers shoot from.
const TOWER_X: f32 = 80.0;
const WALK_X: f32 = -44.0;

/// The scene asked for.
pub fn on() -> bool {
    crate::scenes::path::scene().as_deref() == Some("walls_battlement")
}

/// Where the archers stand: "roof", "walk2" or "walk6".
fn stand() -> String {
    std::env::var("FL_BATT").unwrap_or_else(|_| "roof".into())
}

/// The middle of the battlement the archers shoot over, on its outer face.
fn face() -> Vec2 {
    if stand() == "roof" { Vec2::new(TOWER_X, WALL_Z + 8.0) } else { Vec2::new(WALK_X, WALL_Z + WALL_HALF) }
}

/// The enemy target regiments: a name and the middle of its front rank,
/// all facing the wall.
fn targets() -> Vec<(&'static str, Vec2)> {
    let f = face();
    let foot = WALL_Z + WALL_HALF + 0.6;
    let mut out = vec![("out 20 m", f + Vec2::Y * 20.0), ("out 40 m", f + Vec2::Y * 40.0), ("out 80 m", f + Vec2::Y * 80.0)];
    if !std::env::var("FL_BATT_FOOT").is_ok_and(|v| v == "0") {
        out.extend([("foot east", Vec2::new(f.x + 16.0, foot)), ("foot west", Vec2::new(f.x - 16.0, foot))]);
    }
    out
}

/// Spawn the archers (regiment 0) and the enemy regiments.
pub fn spawn(units: &mut Units, terrain: &Terrain, list: &mut Vec<crate::orders::GroupData>) {
    let lane = crate::town_layout::walk_lane(0.5 * crate::sim::soldier::ready_body());
    let files = match stand().as_str() {
        "walk2" => Some(ARCHERS.div_ceil(2) as u32),
        "walk6" => Some(ARCHERS.div_ceil(6) as u32),
        _ => None,
    };
    if let Some(files) = files {
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, KIND_ARCHER);
        let ranks = ARCHERS.div_ceil(files as usize);
        // The front rank at the walk's front edge, against the battlement.
        let anchor = Vec2::new(WALK_X, lane.across.1 - (ranks - 1) as f32 * 0.5 * pitch.y);
        crate::regiments::spawn_regiment(units, terrain, list, 0, KIND_ARCHER, anchor, ARCHERS, -1.0);
        let gd = list.last_mut().expect("just spawned");
        (gd.anchor, gd.files, gd.lane) = (anchor, files, true);
        (gd.skirmish, gd.fire_at_will) = (false, true);
        gd.facing = crate::formation::facing_of(Vec2::Y);
        crate::formation::snap_to_slots(units, terrain, 0, gd);
    } else if let Some(d) = terrain.fine().and_then(|f| f.towers().iter().position(|t| (t.centre.x - TOWER_X).abs() < 1.0)) {
        crate::garrison::spawn_drum(units, terrain, list, d);
    }
    for (_, front) in targets() {
        let files = 10u32;
        let depth = TARGET_MEN.div_ceil(files as usize) as f32 * 1.1;
        let centre = front + Vec2::Y * (0.5 * depth);
        crate::regiments::spawn_regiment(units, terrain, list, 1, KIND_LIGHT, centre, TARGET_MEN, 1.0);
        let g = list.len() - 1;
        let gd = &mut list[g];
        (gd.anchor, gd.facing, gd.files) = (centre, crate::formation::facing_of(Vec2::NEG_Y), files);
        (gd.hold, gd.fire_at_will, gd.skirmish) = (true, false, false);
        crate::formation::snap_to_slots(units, terrain, g as u32, gd);
    }
    if std::env::var("FL_BATT_ARCHERS").is_ok_and(|v| v == "1") {
        let centre = face() + Vec2::Y * 82.0;
        crate::regiments::spawn_regiment(units, terrain, list, 1, KIND_ARCHER, centre, ENEMY_ARCHERS, 1.0);
        let g = list.len() - 1;
        let gd = &mut list[g];
        (gd.anchor, gd.facing, gd.files) = (centre, crate::formation::facing_of(Vec2::NEG_Y), 40);
        (gd.hold, gd.fire_at_will, gd.skirmish) = (true, true, false);
        crate::formation::snap_to_slots(units, terrain, g as u32, gd);
    }
    // A garrison keeps no battle open: our foot holding in the town.
    if files.is_none() {
        crate::scenes::loops::reserve(units, terrain, list, TOWER_X);
    }
}

#[derive(Resource, Default)]
pub(crate) struct BattlementTest {
    /// Per archer (by index, while it is an archer's): ticks on end he has
    /// stood off his place, and whether he stood at a gap's spot or stepped
    /// to one (units.rs `bay`) last tick.
    away: Vec<u32>,
    had_bay: Vec<bool>,
    /// Since the start, of the men of the rank at the battlement: man-ticks
    /// moving, man-ticks off their places, steps to a gap, the most moving
    /// at once, the longest off a place.
    moving_ticks: u64,
    away_ticks: u64,
    steps: u32,
    most_moving: usize,
    longest_away: u32,
}

/// An archer's row by where he stands: at a gap's place, else by how far in
/// from the battlement's inner edge his body is (`edge`, the distance of
/// the sill's inner face from his centre): against it, one rank in, or
/// farther.
fn row_of(fine: &crate::town_layout::FineGround, units: &Units, i: usize, edge: f32) -> &'static str {
    let p = units.pos[i];
    let feet = p.y - crate::unit_types::half_height(units.kind[i] as usize);
    if fine.gap_at(p.xz(), feet).is_some() {
        return "gap";
    }
    let r = 0.5 * crate::sim::soldier::ready_body();
    let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, KIND_ARCHER);
    match ((edge - r) / pitch.y).round() as i32 {
        i32::MIN..=0 => "edge",
        1 => "second",
        _ => "others",
    }
}

/// The log every `LOG_TICKS`.
pub(crate) fn battlement_script(
    pipeline: Res<crate::sim::TickPipeline>,
    groups: Res<Groups>,
    units: Res<Units>,
    terrain: Res<Terrain>,
    mut test: ResMut<BattlementTest>,
) {
    if !on() {
        return;
    }
    let tick = pipeline.tick;
    let Some(fine) = terrain.fine() else { return };
    let roof = stand() == "roof";
    let Some(d) = fine.towers().iter().position(|t| (t.centre.x - TOWER_X).abs() < 1.0) else { return };
    let t = &fine.towers()[d];
    if tick == 1 {
        for (g, (name, front)) in targets().iter().enumerate() {
            info!("[batt] target g{} {name}: front at ({:.1}, {:.1})", g + 1, front.x, front.y);
        }
        let gaps = if roof { &t.gaps[..] } else { fine.walk_gaps() };
        for g in gaps.iter().filter(|g| roof || (g.at.x - WALK_X).abs() < 40.0) {
            info!(
                "[batt] gap place ({:.2}, {:.2}, {:.2}) mouth ({:.2}, {:.2}) faces ({:.2}, {:.2}) sill {:.2}",
                g.at.x, g.at.y, g.at.z, g.mouth.x, g.mouth.y, g.face.x, g.face.y, g.sill
            );
        }
    }
    // The men of the rank at the battlement: their places against it, as
    // the gaps' places stand (sim/soldier/fight.rs `bay_for`); how many move,
    // stand off their places, and step to a gap.
    let body = crate::sim::soldier::ready_body();
    let n = units.len();
    test.away.resize(n, 0);
    test.had_bay.resize(n, false);
    let gd0 = &groups.list[0];
    let at0 = match gd0.order {
        Some(crate::orders::Order::Move(q)) => q,
        _ => gd0.anchor,
    };
    let (mut rank, mut moving, mut at_spot) = (0usize, 0usize, 0usize);
    for i in 0..n {
        if units.group[i] != 0 || units.death_t[i] != 0 {
            test.away[i] = 0;
            test.had_bay[i] = false;
            continue;
        }
        let place = at0 + units.home[i];
        let feet = units.pos[i].y - crate::unit_types::half_height(units.kind[i] as usize);
        let front = fine.gap_near(place, feet).is_some_and(|g| (place - g.at.xz()).dot(g.face).abs() <= 0.5 * body);
        let bay = units.bay[i].x.is_finite();
        if bay && !test.had_bay[i] {
            test.steps += 1;
        }
        test.had_bay[i] = bay;
        if !front {
            continue;
        }
        rank += 1;
        at_spot += bay as usize;
        if units.vel[i].xz().length() > 0.1 {
            moving += 1;
            test.moving_ticks += 1;
        }
        if units.pos[i].xz().distance(place) > crate::sim::soldier::STEP_STOP {
            test.away[i] += 1;
            test.away_ticks += 1;
            test.longest_away = test.longest_away.max(test.away[i]);
        } else {
            test.away[i] = 0;
        }
    }
    test.most_moving = test.most_moving.max(moving);
    // `FL_BATT_TRACE=k`: archer k's spot, place, bay and swing every tick.
    if let Some(k) = std::env::var("FL_BATT_TRACE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&k| k < n && units.group[k] == 0) {
        let place = at0 + units.home[k];
        info!(
            "[batt-trace] tick {tick} man {k} at ({:.2}, {:.2}) place ({:.2}, {:.2}) bay ({:.2}, {:.2}) swing {} {}",
            units.pos[k].x, units.pos[k].z, place.x, place.y, units.bay[k].x, units.bay[k].y, units.swing[k], units.swing_t[k]
        );
    }
    if !tick.is_multiple_of(LOG_TICKS) {
        return;
    }
    info!(
        "[batt] tick {tick} battlement rank {rank}: at a gap's spot now {at_spot}, moving now {moving} (most at once {}), man-ticks moving {}, off their places {}, steps to a gap {}, longest off a place {} ticks",
        test.most_moving, test.moving_ticks, test.away_ticks, test.steps, test.longest_away
    );
    // The battlement's inner edge: on the roof how far from the drum's
    // centre the gaps' sills begin, on the walk where the walk's do.
    let edge_r = t.gaps.iter().map(|g| g.mouth.distance(t.centre)).sum::<f32>() / t.gaps.len().max(1) as f32;
    let edge_z = fine.walk_gaps().first().map_or(WALL_Z + 3.0, |g| g.mouth.y);
    let mut rows: std::collections::BTreeMap<&str, Vec<usize>> = Default::default();
    for i in (0..units.len()).filter(|&i| units.group[i] == 0 && units.death_t[i] == 0) {
        let q = units.pos[i].xz();
        let edge = if t.holds(q) { edge_r - q.distance(t.centre) } else { edge_z - q.y };
        rows.entry(row_of(fine, &units, i, edge)).or_default().push(i);
    }
    let alive = |g: usize| (0..units.len()).filter(|&i| units.group[i] == g as u32 && units.death_t[i] == 0 && units.hp[i] > 0.0).count();
    let regs: Vec<String> = (0..groups.list.len()).map(|g| format!("g{g} {}", alive(g))).collect();
    info!("[batt] t={:.0}s alive: {}", tick as f32 / 30.0, regs.join(", "));
    for (row, men) in &rows {
        let list: Vec<String> = men.iter().map(|i| i.to_string()).collect();
        info!("[batt] tick {tick} row {row} {}: {}", men.len(), list.join(","));
    }
}
