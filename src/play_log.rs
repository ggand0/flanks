//! A record of a played battle for finding a defect seen in play, so one
//! play is enough. It is written in every game with a window started
//! with no test scene, and in no other launch (`--headless`, with or
//! without `--shots`, a test scene's and the tests); `FL_PLAY_LOG=0` turns
//! it off and `FL_PLAY_LOG=1` turns it on in any launch. Files go to `tmp/runs/play-logs/<start time>/`, one folder per
//! launch:
//!
//! - `regs.log`: every five seconds of battle (on the sim tick, by the
//!   battle clock), one line per regiment: its team, kind, men, state,
//!   where its men are and where it is sent (its centroid, anchor, order
//!   and the goal its men's places are laid about), its fight (engaged,
//!   contact frame, melee clock, charge), archers' stand-off,
//!   skirmish, firing mark (`GroupData::firing`) and arrows left, its
//!   spacing and files, how far its men spread, and how many stand off
//!   their places and how far.
//! - `orders.log`: every `[order]` line (orders.rs `log_order`) as it is
//!   given, every order the wall had too few free spots for with its
//!   men and free spots (`log_no_room`), and a line `[battle] <n> started t=<game clock>` on each
//!   battle's first tick, so the orders read by battle and against its
//!   start, with a `[physics]` line after it for the contact in force
//!   (sim/soldier/ `physics_line`).
//! - `setup-<n>.yaml`, written on the first tick of the launch's battle
//!   number n: its setup as Begin Battle saves it to `last_setup.yaml`,
//!   under a comment with the spawn seed, so `FL_SETUP` with that seed
//!   starts the same battle.
//! - `snap-<n>.txt`, written when the player presses F9: every living
//!   soldier at that moment (regiment, position and height, his place,
//!   his velocity, his target, out of formation or not), every regiment's
//!   line as in `regs.log`, and where the camera looks, so the regiment
//!   on screen can be found in it.
//! - `cam-<n>.log`, in a launch with a camera (the window, or the
//!   headless renderer of `--shots` and `--video`): the camera's path in
//!   battle number n, in `FL_CAM_REC`'s lines (camera.rs `CamPath`), one
//!   every quarter second, `t` counted from that battle's first tick, so
//!   `FL_SETUP=setup-<n>.yaml FL_DEPLOY=0 FL_CAM_PLAY=cam-<n>.log` with
//!   its seed shows the battle as the player saw it.
//!
//! A file that cannot be written costs a warning and the game goes on.

use bevy::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::game_state::{BattleClock, BattleConfig, ScriptSet};
use crate::orders::{Groups, Order};
use crate::units::Units;

/// `regs.log`, `orders.log`'s battle lines and the setups, written on the
/// sim tick. Registered in every launch, so the tick's order is one
/// schedule whatever the switches, and run only with the log on.
pub struct PlayLogPlugin;

impl Plugin for PlayLogPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PlayLog>().add_systems(
            FixedUpdate,
            (
                log_battle_start
                    .run_if(on)
                    .in_set(ScriptSet::Setup)
                    .before(crate::battle_setup::run_setup_script),
                log_regiments.run_if(on).in_set(ScriptSet::Logs),
            ),
        );
    }
}

/// The F9 snapshot, taken from the window.
pub struct PlayLogViewPlugin;

impl Plugin for PlayLogViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, snapshot.run_if(on));
    }
}

/// Set by main.rs before the app runs when the game opens a window.
static WINDOW: AtomicBool = AtomicBool::new(false);

/// This launch opens a window: the play log is on unless `FL_PLAY_LOG=0`
/// or a test scene is set.
pub fn in_window() {
    WINDOW.store(true, Ordering::Relaxed);
}

/// Whether this launch writes the play log (the module docs).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_for(std::env::var("FL_PLAY_LOG").ok().as_deref(), WINDOW.load(Ordering::Relaxed) && !test_scene()))
}

/// A test scene is set: a scenario (game_state.rs `Scenario`) or any
/// `FL_TEST_*` variable.
fn test_scene() -> bool {
    crate::game_state::Scenario::from_env() != crate::game_state::Scenario::Normal
        || std::env::vars_os().any(|(k, _)| k.to_string_lossy().starts_with("FL_TEST_"))
}

/// The rule from `FL_PLAY_LOG`'s value (`None` when unset) and whether
/// the launch is a game with a window and no test scene.
fn on_for(value: Option<&str>, played: bool) -> bool {
    match value {
        Some(v) => v != "0",
        None => played,
    }
}

/// The play's folder, made on first use; `None` when it cannot be made.
/// The one folder of the launch for every file of the play.
fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let dir = PathBuf::from(format!("tmp/runs/play-logs/{stamp}"));
        match std::fs::create_dir_all(&dir) {
            Ok(()) => {
                info!("[play-log] writing to {}", dir.display());
                Some(dir)
            }
            Err(e) => {
                warn!("[play-log] cannot make {}: {e}", dir.display());
                None
            }
        }
    })
    .as_deref()
}

/// The number of this launch's battle whose first tick has run (the n
/// of `setup-<n>.yaml`), 0 before the first.
static BATTLE: AtomicU32 = AtomicU32::new(0);

/// The battle number of the files the play log writes now, 0 before the
/// first battle's first tick (`BATTLE`).
pub fn battle() -> u32 {
    BATTLE.load(Ordering::Relaxed)
}

/// A new file `name` in the play's folder, with the log on; `None` after
/// a warning when it cannot be made.
pub fn create(name: &str) -> Option<std::fs::File> {
    if !on() {
        return None;
    }
    let path = dir()?.join(name);
    std::fs::File::create(&path).map_err(|e| warn!("[play-log] {}: {e}", path.display())).ok()
}

/// Append one line to `orders.log`, with the log on. The file is opened
/// on the first line; when it cannot be, the lines are dropped after one
/// warning.
pub fn order_line(line: &str) {
    if !on() {
        return;
    }
    static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    let file = FILE.get_or_init(|| {
        let path = dir()?.join("orders.log");
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| warn!("[play-log] {}: {e}", path.display()))
            .ok()
            .map(Mutex::new)
    });
    let Some(file) = file else { return };
    let Ok(mut file) = file.lock() else { return };
    if let Err(e) = writeln!(file, "{line}") {
        warn!("[play-log] orders.log: {e}");
    }
}

/// How often `regs.log` gets its lines (ticks of battle: five seconds).
const EVERY_TICKS: u32 = 150;

#[derive(Resource, Default)]
struct PlayLog {
    regs: Option<std::fs::File>,
    snaps: u32,
    /// Battles of this launch that have begun.
    battles: u32,
    /// The battle clock's battle whose start is written.
    started: Option<u32>,
}

/// On a battle's first tick, before its setup's scripted orders: its
/// setup to `setup-<n>.yaml` and its `[battle]` line to `orders.log`.
fn log_battle_start(
    mut log: ResMut<PlayLog>,
    clock: Res<BattleClock>,
    config: Res<BattleConfig>,
    groups: Res<Groups>,
    time: Res<Time<Virtual>>,
) {
    if clock.tick != 0 || log.started == Some(clock.battle) || groups.list.is_empty() {
        return;
    }
    log.started = Some(clock.battle);
    log.battles += 1;
    let n = log.battles;
    BATTLE.store(n, Ordering::Relaxed);
    // The orders' clock (orders.rs, the player's orders), so their times
    // read against this line.
    order_line(&format!("[battle] {n} started t={:.1}s", time.elapsed_secs()));
    order_line(&format!("[physics] {}", crate::sim::soldier::physics_line()));
    let Some(dir) = dir() else { return };
    let path = dir.join(format!("setup-{n}.yaml"));
    let seed = crate::cli::args().seed.unwrap_or_else(|| crate::util::env_or("FL_SEED", 0u32));
    let setup = crate::battle_setup::BattleSetup::capture(&config, &groups);
    let written = serde_yaml_ng::to_string(&setup).map_err(|e| e.to_string()).and_then(|text| {
        let head = format!("# spawn seed {seed}: FL_SETUP=<this file> FL_SEED={seed} starts this battle\n");
        std::fs::write(&path, head + &text).map_err(|e| e.to_string())
    });
    if let Err(e) = written {
        warn!("[play-log] {}: {e}", path.display());
    }
}

/// What a regiment's living soldiers add to its line: how many are out of
/// formation, how many stand off their places and how far.
#[derive(Clone, Copy, Default)]
struct Spread {
    out_form: usize,
    off_1: usize,
    off_5: usize,
    sum: f32,
    max: f32,
    n: usize,
}

/// Every regiment's `Spread`, from one pass over the soldiers.
fn spreads(groups: &Groups, units: &Units) -> Vec<Spread> {
    let at: Vec<Vec2> = (0..groups.list.len()).map(|g| groups.goal(g).unwrap_or(groups.list[g].anchor)).collect();
    let mut all = vec![Spread::default(); at.len()];
    for i in 0..units.len() {
        if units.death_t[i] != 0 {
            continue;
        }
        let g = units.group[i] as usize;
        let Some(s) = all.get_mut(g) else { continue };
        let p = Vec2::new(units.pos[i].x, units.pos[i].z);
        let d = p.distance(at[g] + units.home[i]);
        s.out_form += usize::from(units.out_form[i]);
        s.off_1 += usize::from(d > 1.0);
        s.off_5 += usize::from(d > 5.0);
        s.sum += d;
        s.max = s.max.max(d);
        s.n += 1;
    }
    all
}

/// Every regiment's line (the module docs), each with its line end.
fn regiment_lines(groups: &Groups, units: &Units, t: f32) -> String {
    let mut text = String::new();
    for (g, spread) in spreads(groups, units).iter().enumerate() {
        text.push_str(&regiment_line(groups, g, t, spread));
        text.push('\n');
    }
    text
}

/// One regiment's line (the module docs).
fn regiment_line(groups: &Groups, g: usize, t: f32, spread: &Spread) -> String {
    let gd = &groups.list[g];
    let goal = groups.goal(g);
    let Spread { out_form, off_1, off_5, sum, max, n } = *spread;
    let order = match gd.order {
        Some(Order::Move(p)) => format!("move ({:.0}, {:.0})", p.x, p.y),
        Some(Order::Attack(e)) => {
            let ed = &groups.list[e as usize];
            format!(
                "attack g{e} ({} men{}, at ({:.0}, {:.0}))",
                ed.count,
                if ed.state.is_broken() { ", broken" } else { "" },
                ed.centroid.x,
                ed.centroid.y
            )
        }
        None => "none".into(),
    };
    let goal = goal.map_or("none".to_string(), |p| format!("({:.0}, {:.0})", p.x, p.y));
    format!(
        "t {t:.0} g{g} team {} {} men {} broken {} | centroid ({:.0}, {:.0}) anchor ({:.0}, {:.0}) facing {:.2} | order {order} goal {goal} | \
         engaged {} contact {} melee {} charging {} crashing {} retarget {} | standoff {} skirmish {} skirmish_hold {} hold {} firing {} ammo {} | \
         spacing {:?} shape {:?} files {} lane {} | reach {:.1} lead {:.1} | out of formation {out_form}, off place >1 m {off_1}, >5 m {off_5}, mean {:.1} m, most {max:.1} m",
        gd.team,
        crate::unit_types::kind_name(gd.kind),
        gd.count,
        gd.state.is_broken(),
        gd.centroid.x,
        gd.centroid.y,
        gd.anchor.x,
        gd.anchor.y,
        gd.facing,
        gd.engaged,
        gd.contact.active,
        gd.melee_ticks,
        gd.charge.active,
        gd.charge.crashing,
        gd.retarget,
        gd.standoff.active,
        gd.skirmish.mode,
        gd.skirmish.hold.is_some(),
        gd.hold,
        gd.firing,
        gd.ammo_left,
        gd.spacing,
        gd.shape,
        gd.files,
        gd.lane.active,
        gd.reach,
        gd.lead,
        if n > 0 { sum / n as f32 } else { 0.0 },
    )
}

/// `regs.log`, every `EVERY_TICKS` ticks of battle from its first tick.
fn log_regiments(
    mut log: ResMut<PlayLog>,
    groups: Res<Groups>,
    units: Res<Units>,
    clock: Res<BattleClock>,
) {
    if groups.list.is_empty() || units.len() == 0 || !clock.tick.is_multiple_of(EVERY_TICKS) {
        return;
    }
    let t = clock.secs();
    if log.regs.is_none() {
        let Some(dir) = dir() else { return };
        let path = dir.join("regs.log");
        log.regs = std::fs::File::create(&path).map_err(|e| warn!("[play-log] {}: {e}", path.display())).ok();
    }
    let Some(file) = log.regs.as_mut() else { return };
    let _ = file.write_all(regiment_lines(&groups, &units, t).as_bytes());
}

/// F9: `snap-<n>.txt` (the module docs).
fn snapshot(
    keys: Res<ButtonInput<KeyCode>>,
    mut log: ResMut<PlayLog>,
    groups: Res<Groups>,
    units: Res<Units>,
    clock: Res<BattleClock>,
    camera: Query<&GlobalTransform, With<Camera3d>>,
) {
    if !keys.just_pressed(KeyCode::F9) || groups.list.is_empty() {
        return;
    }
    let Some(dir) = dir() else { return };
    log.snaps += 1;
    let path = dir.join(format!("snap-{}.txt", log.snaps));
    let Ok(mut file) = std::fs::File::create(&path) else {
        warn!("[play-log] cannot write {}", path.display());
        return;
    };
    let t = clock.secs();
    if let Some(cam) = camera.iter().next() {
        let (p, f) = (cam.translation(), cam.forward());
        // Where the camera's middle line meets the plane y = 0: the spot
        // it looks at, near enough.
        let ahead = if f.y < -1e-3 { p + *f * (p.y / -f.y) } else { p };
        let _ = writeln!(
            file,
            "camera at ({:.0}, {:.0}, {:.0}) looking at about ({:.0}, {:.0})",
            p.x, p.y, p.z, ahead.x, ahead.z
        );
    }
    let _ = writeln!(file, "battle time {t:.1} s\n\n# regiments");
    let _ = file.write_all(regiment_lines(&groups, &units, t).as_bytes());
    let _ = writeln!(file, "\n# soldiers: g i x height z place_x place_z vx vz target out_of_formation hp");
    for i in 0..units.len() {
        if units.death_t[i] != 0 {
            continue;
        }
        let g = units.group[i] as usize;
        let at = groups.goal(g).unwrap_or(groups.list[g].anchor) + units.home[i];
        let (p, v) = (units.pos[i], units.vel[i]);
        let target = if (units.target[i] as usize) < units.len() { units.target[i] as i64 } else { -1 };
        let _ = writeln!(
            file,
            "{g} {i} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {:.2} {target} {} {:.0}",
            p.x, p.y, p.z, at.x, at.y, v.x, v.z, units.out_form[i], units.hp[i]
        );
    }
    info!("[play-log] F9: snapshot {} at {t:.1} s in {}", log.snaps, path.display());
}

#[cfg(test)]
mod tests {
    use super::on_for;

    /// Unset, the log is on in a game with a window and no test scene
    /// only; `FL_PLAY_LOG` decides in any launch.
    #[test]
    fn on_rule() {
        assert!(on_for(None, true));
        assert!(!on_for(None, false));
        assert!(!on_for(Some("0"), true));
        assert!(!on_for(Some("0"), false));
        assert!(on_for(Some("1"), false));
        assert!(on_for(Some("yes"), true));
    }

    /// No launch has a window until main.rs calls `in_window`, so the
    /// tests write no play log.
    #[test]
    fn no_window_in_tests() {
        assert!(!super::WINDOW.load(super::Ordering::Relaxed));
    }
}
