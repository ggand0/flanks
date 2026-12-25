//! `FL_TEST_PATH=tower_fight` on Wall Debug: an assault on a drum tower's
//! garrison, the drum named by `FL_TOWER` (its centre's x, 80 by default).
//! The drum's garrison (garrison.rs) holds it; 80 enemy heavy foot on the
//! walk west of the drum are ordered to attack it, and go in by its door
//! and up its stair. Our 100 light foot stand on the walk east of the drum,
//! out of the fight.
//!
//! Every 30 s the log has, for the garrison and the attackers, where its
//! living men stand about the drum (roof, stair, hall, door mouth, walk,
//! ground), its dead, its state, the men with a melee target, those whose
//! target stands on another floor (more than `FLOOR_APART` above or below
//! him), and the men standing still off their places who fight nobody.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use crate::orders::{Groups, Order, RegState};
use crate::terrain::Terrain;
use crate::town_layout::WALL_Z;
use crate::unit_types::{KIND_ARCHER, KIND_HEAVY, KIND_LIGHT};
use crate::units::Units;

/// The tick of the first orders, and the log's period (ticks).
const ORDER_TICK: u32 = 90;
const LOG_TICKS: u32 = 900;
/// Two men whose heights differ by more than this stand on different
/// floors (m): a drum's floors are three metres and more apart, a stair's
/// tread a fifth of a metre.
const FLOOR_APART: f32 = 1.5;
/// A man slower than this, more than `OFF_M` off his place and fighting
/// nobody, stands still.
const STILL_SPEED: f32 = 0.1;
const OFF_M: f32 = 1.0;
/// The scene asked for.
pub fn on() -> bool {
    crate::scenes::path::scene().as_deref() == Some("tower_fight")
}

fn drum_x() -> f32 {
    crate::util::env_or("FL_TOWER", 80.0)
}

fn drum_r() -> f32 {
    if drum_x().abs() < 40.0 { 6.0 } else { 8.0 }
}

/// One regiment on the walk, a lane block six ranks deep about `x`.
#[allow(clippy::too_many_arguments)]
fn on_walk(units: &mut Units, terrain: &Terrain, list: &mut Vec<crate::orders::GroupData>, team: u8, kind: u8, x: f32, n: usize, face: Vec2) {
    crate::regiments::spawn_regiment(units, terrain, list, team, kind, Vec2::new(x, WALL_Z), n, -1.0);
    let g = list.len() - 1;
    let gd = &mut list[g];
    gd.files = n.div_ceil(6).max(1) as u32;
    gd.lane.active = true;
    (gd.skirmish.mode, gd.fire_at_will) = (false, kind == KIND_ARCHER);
    gd.facing = crate::formation::facing_of(face);
    crate::formation::snap_to_slots(units, terrain, g as u32, gd);
}

/// Spawn the drum's garrison (regiment 0), the attackers west of the drum
/// on the walk (regiment 1) and our foot east of it (regiment 2).
pub fn spawn(units: &mut Units, terrain: &Terrain, list: &mut Vec<crate::orders::GroupData>) {
    let Some(d) = terrain.fine().and_then(|f| f.towers().iter().position(|t| (t.centre.x - drum_x()).abs() < 1.0)) else { return };
    crate::garrison::spawn_drum(units, terrain, list, d);
    on_walk(units, terrain, list, 1, KIND_HEAVY, drum_x() - drum_r() - 40.0, 80, Vec2::X);
    on_walk(units, terrain, list, 0, KIND_LIGHT, drum_x() + drum_r() + 32.0, 100, Vec2::Y);
}

/// The scene's state: whether it started, and the tick of the attack order.
#[derive(Resource, Default)]
pub(crate) struct FightTest {
    started: bool,
    ordered: Option<u32>,
}

/// The orders and the log.
pub(crate) fn fight_script(
    pipeline: Res<crate::sim::TickPipeline>,
    mut groups: ResMut<Groups>,
    units: Res<Units>,
    terrain: Res<Terrain>,
    mut test: ResMut<FightTest>,
) {
    if !on() {
        return;
    }
    let tick = pipeline.tick;
    let Some(fine) = terrain.fine() else { return };
    let Some(d) = fine.towers().iter().position(|t| (t.centre.x - drum_x()).abs() < 1.0) else { return };
    let t = fine.towers()[d].clone();
    if !test.started {
        test.started = true;
        info!("[fight] the garrison of drum {d} ({:.0}, {:.0})", t.centre.x, t.centre.y);
        return;
    }
    if tick < ORDER_TICK || groups.list.len() < 2 {
        return;
    }
    let Some(ordered) = test.ordered else {
        test.ordered = Some(tick);
        groups.list[1].order = Some(Order::Attack(0));
        info!("[fight] t={:.1}s g1 ordered to attack g0 in the drum", tick as f32 / 30.0);
        return;
    };
    // A melee target: a living enemy. The index a man keeps of an enemy who
    // has died and been taken off the field names whoever took his row.
    let melee = |i: usize| {
        let t = units.target[i] as usize;
        t < units.len() && units.team[t] != units.team[i] && units.death_t[t] == 0
    };
    if !(tick - ordered).is_multiple_of(LOG_TICKS) {
        return;
    }
    let feet = |i: usize| units.pos[i].y - crate::unit_types::half_height(units.kind[i] as usize);
    for g in 0..2usize {
        let gd = &groups.list[g];
        let at = match gd.order {
            Some(Order::Move(p)) => p,
            _ => gd.anchor,
        };
        let men: Vec<usize> = (0..units.len()).filter(|&i| units.group[i] == g as u32).collect();
        let alive: Vec<usize> = men.iter().copied().filter(|&i| units.death_t[i] == 0).collect();
        let mut census = std::collections::BTreeMap::<&str, usize>::new();
        for &i in &alive {
            *census.entry(super::tower::where_in(&t, units.pos[i], feet(i))).or_default() += 1;
        }
        let fighting = alive.iter().filter(|&&i| melee(i)).count();
        let across: Vec<usize> =
            alive.iter().copied().filter(|&i| melee(i) && (units.pos[units.target[i] as usize].y - units.pos[i].y).abs() > FLOOR_APART).collect();
        let place = |i: usize| if units.place[i].x.is_finite() { units.place[i].xz() } else { at + units.home[i] };
        let still = alive.iter().filter(|&&i| !melee(i) && units.vel[i].xz().length() < STILL_SPEED && place(i).distance(units.pos[i].xz()) > OFF_M).count();
        let state = match gd.state {
            RegState::Steady => "steady",
            RegState::Routing { .. } => "routing",
            RegState::Shattered => "shattered",
        };
        info!(
            "[fight] t={:.0}s g{g} ({}, {state}, order {}): {} alive, {} dead, {census:?}; {fighting} with a melee target, {} of them on another floor (man, target, his height over the target) {:?}; {still} standing still off their places fighting nobody",
            (tick - ordered) as f32 / 30.0,
            crate::unit_types::kind_name(gd.kind),
            match (gd.garrison.is_some(), gd.order) {
                (true, _) => "tower".to_string(),
                (_, Some(Order::Attack(e))) => format!("attack g{e}"),
                (_, Some(Order::Move(p))) => format!("move ({:.0}, {:.0})", p.x, p.y),
                (_, None) => "none".to_string(),
            },
            alive.len(),
            men.len() - alive.len(),
            across.len(),
            across.iter().take(6).map(|&i| (i, units.target[i], units.pos[i].y - units.pos[units.target[i] as usize].y)).collect::<Vec<_>>()
        );
    }
}
