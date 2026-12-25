//! `FL_TEST_PATH=tower_loops` on Wall Debug: a drum's garrison at its
//! arrow loops and on its roof against enemy regiments set about the drum.
//!
//! The drum named by `FL_TOWER` (its centre's x: 80, -80, 10, -10, 152,
//! -152) holds its garrison (garrison.rs): a man at each loop and at each
//! gap of the roof's battlement, its reserve on the roof. Enemy regiments
//! of 40 holding with no melee: straight out from the drum 40 m and 90 m
//! off its face, 60 m out 30 degrees off to one side and 60 degrees off to
//! the other, pressed against the curtain's outer foot 10 m and 25 m
//! beside the drum on either side, and one inside the town 30 m behind it.
//! With `FL_LOOPS_ARCHERS=1` also 200 enemy archers 80 m straight out,
//! shooting at will. Last, our foot holding in the town (`reserve`).
//!
//! Every ten seconds the log has, per archer at a loop (by the loop), on
//! the roof and elsewhere, the arrows loosed and per enemy regiment the
//! tries for an arc and the arcs found (`FL_LOG_ARROWS=1` counts them; it
//! also logs every arrow's loose and end). `FL_LOG_STRIKES=1` logs who
//! struck whom from where.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use crate::orders::Groups;
use crate::terrain::Terrain;
use crate::town_layout::{WALL_HALF, WALL_Z};
use crate::unit_types::{KIND_ARCHER, KIND_LIGHT};
use crate::units::Units;

/// The log's period (ticks).
const LOG_TICKS: u32 = 300;
/// Men of each enemy target regiment and of the enemy archers.
const TARGET_MEN: usize = 40;
const ENEMY_ARCHERS: usize = 200;

/// The scene asked for.
pub fn on() -> bool {
    crate::scenes::path::scene().as_deref() == Some("tower_loops")
}

fn drum_x() -> f32 {
    crate::util::env_or("FL_TOWER", 80.0)
}

/// The drum's radius on the ground: a gatehouse drum's 6 m, a tower's 8.
fn drum_r() -> f32 {
    if drum_x().abs() < 40.0 { 6.0 } else { 8.0 }
}

/// The enemy target regiments: a name and the middle of its front rank,
/// with the way it faces.
fn targets() -> Vec<(&'static str, Vec2, Vec2)> {
    let (x, r) = (drum_x(), drum_r());
    let c = Vec2::new(x, WALL_Z);
    let out = |deg: f32, d: f32| {
        let a = deg.to_radians();
        c + Vec2::new(a.sin(), a.cos()) * (r + d)
    };
    let foot = WALL_Z + WALL_HALF + 0.6;
    vec![
        ("out 40 m", out(0.0, 40.0), Vec2::NEG_Y),
        ("out 90 m", out(0.0, 90.0), Vec2::NEG_Y),
        ("30 deg east 60 m", out(30.0, 60.0), (c - out(30.0, 60.0)).normalize()),
        ("60 deg west 60 m", out(-60.0, 60.0), (c - out(-60.0, 60.0)).normalize()),
        ("foot 10 m east", Vec2::new(x + r + 10.0, foot), Vec2::NEG_Y),
        ("foot 25 m east", Vec2::new(x + r + 25.0, foot), Vec2::NEG_Y),
        ("foot 10 m west", Vec2::new(x - r - 10.0, foot), Vec2::NEG_Y),
        ("foot 25 m west", Vec2::new(x - r - 25.0, foot), Vec2::NEG_Y),
        ("town 30 m", Vec2::new(x, WALL_Z - WALL_HALF - r - 26.0), Vec2::Y),
    ]
}

/// Spawn the drum's garrison (regiment 0) and the enemy regiments.
pub fn spawn(units: &mut Units, terrain: &Terrain, list: &mut Vec<crate::orders::GroupData>) {
    let (x, r) = (drum_x(), drum_r());
    let Some(d) = terrain.fine().and_then(|f| f.towers().iter().position(|t| (t.centre.x - x).abs() < 1.0)) else { return };
    crate::garrison::spawn_drum(units, terrain, list, d);
    for (_, front, face) in targets() {
        let files = 10u32;
        let depth = TARGET_MEN.div_ceil(files as usize) as f32 * 1.1;
        let centre = front - face * (0.5 * depth);
        crate::regiments::spawn_regiment(units, terrain, list, 1, KIND_LIGHT, centre, TARGET_MEN, 1.0);
        let g = list.len() - 1;
        let gd = &mut list[g];
        (gd.anchor, gd.facing, gd.files) = (centre, crate::formation::facing_of(face), files);
        (gd.hold, gd.fire_at_will, gd.skirmish.mode) = (true, false, false);
        crate::formation::snap_to_slots(units, terrain, g as u32, gd);
    }
    if std::env::var("FL_LOOPS_ARCHERS").is_ok_and(|v| v == "1") {
        let centre = Vec2::new(x, WALL_Z + r + 80.0);
        crate::regiments::spawn_regiment(units, terrain, list, 1, KIND_ARCHER, centre, ENEMY_ARCHERS, 1.0);
        let g = list.len() - 1;
        let gd = &mut list[g];
        (gd.anchor, gd.facing, gd.files) = (centre, crate::formation::facing_of(Vec2::NEG_Y), 40);
        (gd.hold, gd.fire_at_will, gd.skirmish.mode) = (true, true, false);
        crate::formation::snap_to_slots(units, terrain, g as u32, gd);
    }
    reserve(units, terrain, list, x);
}

/// Our foot holding in the town 100 m behind the drum at `x`, out of the
/// fight: a garrison keeps no battle open (ai.rs `check_victory`), so the
/// battle goes on while only the garrison shoots.
pub(crate) fn reserve(units: &mut Units, terrain: &Terrain, list: &mut Vec<crate::orders::GroupData>, x: f32) {
    crate::regiments::spawn_regiment(units, terrain, list, 0, KIND_LIGHT, Vec2::new(x, WALL_Z - 100.0), 20, -1.0);
    let gd = list.last_mut().expect("just spawned");
    (gd.hold, gd.skirmish.mode) = (true, false);
}

/// The scene's counts, per class of archer (`class_of`): the arrows loosed
/// (ammo spent from one tick to the next), and per enemy regiment the
/// tries for an arc and the arcs found.
#[derive(Resource, Default)]
pub(crate) struct LoopsTest {
    ammo: Vec<u8>,
    loosed: std::collections::BTreeMap<String, u32>,
    tries: std::collections::BTreeMap<(String, u32), (u32, u32)>,
}

/// What an archer of the regiment is to the log: at loop k (holding its
/// place and standing on it), on the roof, or elsewhere.
fn class_of(units: &Units, t: &crate::town_layout::DrumTower, i: usize) -> String {
    let p = units.pos[i];
    let feet = p.y - crate::unit_types::half_height(units.kind[i] as usize);
    let place = units.place[i];
    if place.x.is_finite()
        && let Some(k) = t.loop_at(place.xz())
        && place.xz().distance(p.xz()) <= 0.5 * crate::sim::soldier::ready_body()
    {
        return format!("loop {k}");
    }
    if t.holds(p.xz()) && crate::town_fill::steps(feet, t.roof) {
        return "roof".into();
    }
    "walk".into()
}

/// The log every `LOG_TICKS`.
pub(crate) fn loops_script(
    pipeline: Res<crate::sim::TickPipeline>,
    groups: Res<Groups>,
    units: Res<Units>,
    terrain: Res<Terrain>,
    mut test: ResMut<LoopsTest>,
) {
    if !on() {
        return;
    }
    let tick = pipeline.tick;
    let Some(fine) = terrain.fine() else { return };
    let Some(d) = fine.towers().iter().position(|t| (t.centre.x - drum_x()).abs() < 1.0) else { return };
    let t = &fine.towers()[d];
    // This tick's tries and looses, each under the archer's class now.
    for ((i, g), (n, ok)) in crate::sim::soldier::take_tries() {
        let i = i as usize;
        if i < units.len() && units.group[i] == 0 {
            let e = test.tries.entry((class_of(&units, t, i), g)).or_default();
            e.0 += n;
            e.1 += ok;
        }
    }
    if test.ammo.len() == units.len() {
        let spent: Vec<(usize, u32)> = (0..units.len())
            .filter(|&i| units.group[i] == 0 && units.ammo[i] < test.ammo[i])
            .map(|i| (i, (test.ammo[i] - units.ammo[i]) as u32))
            .collect();
        for (i, n) in spent {
            *test.loosed.entry(class_of(&units, t, i)).or_default() += n;
        }
    }
    test.ammo = (0..units.len()).map(|i| units.ammo[i]).collect();
    if tick == 1 {
        info!("[loops] drum {d} at ({:.2}, {:.2}) radius {:.2} walk {:.2} roof {:.2}", t.centre.x, t.centre.y, t.radius, t.walk, t.roof);
        for (g, (name, front, _)) in targets().iter().enumerate() {
            info!("[loops] target g{} {name}: front at ({:.1}, {:.1})", g + 1, front.x, front.y);
        }
        for (k, (q, sl)) in t.loops.iter().zip(&t.loop_slit).enumerate() {
            let f = t.loop_face[k];
            info!(
                "[loops] loop {k} place ({:.2}, {:.2}) faces ({:.2}, {:.2}), {:.0} deg from the wall's outward normal; slit's inner end ({:.2}, {:.2}) sill {:.2} head {:.2}",
                q.x,
                q.z,
                f.x,
                f.y,
                f.x.atan2(f.y).to_degrees(),
                sl.pivot.x,
                sl.pivot.y,
                sl.sill,
                sl.head
            );
        }
    }
    if !tick.is_multiple_of(LOG_TICKS) {
        return;
    }
    // Per class of archer: men now, arrows loosed, and per enemy regiment
    // arcs found of the tries.
    let mut men: std::collections::BTreeMap<String, usize> = Default::default();
    for i in (0..units.len()).filter(|&i| units.group[i] == 0 && units.death_t[i] == 0) {
        *men.entry(class_of(&units, t, i)).or_default() += 1;
    }
    let alive = |g: usize| (0..units.len()).filter(|&i| units.group[i] == g as u32 && units.death_t[i] == 0 && units.hp[i] > 0.0).count();
    let regs: Vec<String> = (1..groups.list.len()).map(|g| format!("g{g} {}", alive(g))).collect();
    info!("[loops] t={:.0}s alive: g0 {}, {}", tick as f32 / 30.0, alive(0), regs.join(", "));
    let mut classes: Vec<String> = men.keys().chain(test.loosed.keys()).cloned().collect();
    classes.sort();
    classes.dedup();
    for c in classes {
        let tries: Vec<String> = test.tries.iter().filter(|((k, _), _)| *k == c).map(|((_, g), (a, b))| format!("g{g} {b}/{a}")).collect();
        info!(
            "[loops] t={:.0}s {c}: {} men, {} loosed; arcs found/tries by target {}",
            tick as f32 / 30.0,
            men.get(&c).copied().unwrap_or(0),
            test.loosed.get(&c).copied().unwrap_or(0),
            tries.join(" ")
        );
    }
}
