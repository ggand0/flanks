//! A battle's starting setup as a file: the map, the army and unit sizes,
//! and where every unit stands. Begin Battle writes the setup it releases
//! to `last_setup.yaml` in the config folder. `FL_SETUP=<file>` starts
//! battles from one: the map and armies come from the file, the unit
//! picker is skipped, and every unit stands as saved while the deployment
//! waits for Begin Battle. The Demo scenario (`FL_DEMO=1`) does the same
//! with a built-in setup (`demo_setup`) for the player's side only. A unit
//! may carry one scripted order, and the setup a list of timed orders
//! (`orders`, the player's orders of a play as the order log recorded
//! them), which `run_setup_script` gives once the battle has begun and
//! their cues come.

use std::path::PathBuf;
use std::sync::OnceLock;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::formation::{FormShape, FormSpacing};
use crate::game_state::{BattleClock, BattleConfig, EnemyComp, Scenario, ScriptSet};
use crate::orders::{Groups, PLAYER_TEAM};
use crate::terrain::{MapKind, Terrain};
use crate::unit_types::NUM_KINDS;
use crate::units::Units;

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct BattleSetup {
    pub map: MapKind,
    /// Soldiers per side.
    pub units_per_team: usize,
    /// Soldiers per unit.
    pub reg_size: usize,
    pub ai_enabled: bool,
    /// Idle units attack a near enemy on their own (ai.rs
    /// `auto_engage`); off when the file does not say.
    #[serde(default)]
    pub at_ease_attack: bool,
    /// A soldier standing at his place goes for an enemy he sees within his
    /// look, and his comrades follow him (game_state.rs
    /// `BattleConfig::engage_near`); off when the file does not say.
    #[serde(default)]
    pub engage_near: bool,
    /// Archers shoot at enemies they do not see (game_state.rs
    /// `BattleConfig::blind_fire`); on when the file leaves it out.
    #[serde(default = "default_true")]
    pub blind_fire: bool,
    /// The player's deployment zone reaches the map's sides instead of
    /// stopping at the side margins.
    #[serde(default)]
    pub open_sides: bool,
    pub units: Vec<Placement>,
    /// Orders given at their times after the battle begins, to units by
    /// their index in `units`: a play's orders, written from its order
    /// log, so the play reruns itself.
    #[serde(default)]
    pub orders: Vec<TimedOrder>,
}

/// The value of an option that is on when the file leaves it out.
fn default_true() -> bool {
    true
}

/// One timed order of a setup: `after` seconds into the battle, the
/// unit at index `unit` of the setup's list is told `then`.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
pub struct TimedOrder {
    pub after: f32,
    pub unit: usize,
    pub then: Then,
}

/// Metres between the map's side and the deployment zone of a setup with
/// open sides: the soldiers at the end of a line stand just inside the
/// map, with no corridor past them.
pub const OPEN_SIDE_MARGIN: f32 = 2.0;

/// One unit as it stood when the battle began.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct Placement {
    pub team: u8,
    /// Index into `unit_types::TYPES`.
    pub kind: u8,
    /// The formation's anchor on the ground, metres.
    pub x: f32,
    pub z: f32,
    /// Radians, the unit yaw convention (0 faces +Z).
    pub facing: f32,
    /// Soldiers per rank.
    pub files: u32,
    pub shape: FormShape,
    pub spacing: FormSpacing,
    pub hold: bool,
    pub fire_at_will: bool,
    pub skirmish: bool,
    /// An order the unit gives itself once the battle has begun; none for
    /// a unit that waits for the player's orders.
    #[serde(default)]
    pub script: Option<Scripted>,
    /// Its spots on the wall's walk, for a unit standing there: it comes
    /// back to the same spots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub walk: Option<SavedWalk>,
}

/// A unit's spots on the walk in a setup file (formation.rs `WalkSpots`):
/// each spot's point, in the order taken, and the lane's measure of the
/// middle of the spots' file 0.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct SavedWalk {
    pub file_u0: f32,
    pub spots: Vec<[f32; 2]>,
}

/// A scripted order: when it is given, and what it is.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
pub struct Scripted {
    pub when: When,
    pub then: Then,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum When {
    /// Seconds after the battle begins, on the game clock.
    After(f32),
    /// When the nearest enemy unit's centre comes within this many metres
    /// of the middle of the unit's front rank.
    EnemyWithin(f32),
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Then {
    /// Attack the nearest steady enemy unit.
    Charge,
    /// March straight ahead this many metres.
    Advance(f32),
    /// March to this point (the block's centre), turning to face the way
    /// there, as a right-click does.
    Move { x: f32, z: f32 },
    /// A drawn line: the block re-dressed `files` wide facing `facing`
    /// (radians), its centre marching to (x, z).
    Line { x: f32, z: f32, facing: f32, files: u32 },
    /// Attack the unit at this index in the setup's list.
    Attack { unit: usize },
    /// Drop the order and hold where the block stands.
    Halt,
    /// A right-click at (x, z), as the mouse gives it (orders.rs
    /// `click_order`): on the wall, the walk's free spots about the click.
    Click { x: f32, z: f32 },
    /// A right-drag from (x, z) to (to_x, to_z), as the mouse gives it
    /// (orders.rs `line_order`): on the wall, the walk's places over it.
    Drag { x: f32, z: f32, to_x: f32, to_z: f32 },
}

impl BattleSetup {
    pub fn capture(config: &BattleConfig, groups: &Groups) -> Self {
        Self {
            map: config.map,
            units_per_team: config.units_per_team,
            reg_size: config.reg_size,
            ai_enabled: config.ai_enabled,
            at_ease_attack: config.at_ease_attack,
            engage_near: config.engage_near,
            blind_fire: config.blind_fire,
            open_sides: for_battle(config.scenario).is_some_and(|s| s.open_sides),
            // The field units: a tower's garrison is the battle's own.
            units: groups
                .list
                .iter()
                .filter(|g| g.garrison.is_none())
                .map(|g| Placement {
                    team: g.team,
                    kind: g.kind,
                    x: g.anchor.x,
                    z: g.anchor.y,
                    facing: g.facing,
                    files: g.files,
                    shape: g.shape,
                    spacing: g.chosen_spacing(),
                    hold: g.hold,
                    fire_at_will: g.fire_at_will,
                    skirmish: g.skirmish.mode,
                    script: None,
                    walk: crate::formation::walk_of(g)
                        .filter(|w| w.at == g.anchor)
                        .map(|w| SavedWalk { file_u0: w.file_u0, spots: w.points().map(|p| [p.x, p.y]).collect() }),
                })
                .collect(),
            orders: Vec::new(),
        }
    }

    /// Units of `team` per kind.
    fn counts(&self, team: u8) -> [usize; NUM_KINDS] {
        let mut counts = [0; NUM_KINDS];
        for p in self.units.iter().filter(|p| p.team == team) {
            counts[p.kind as usize] += 1;
        }
        counts
    }

    fn lists_team(&self, team: u8) -> bool {
        self.units.iter().any(|p| p.team == team)
    }

    /// The battle options this setup was saved with. A listed enemy army
    /// becomes hand-picked counts, so the spawner builds exactly the saved
    /// units instead of rolling a style; an unlisted one keeps the menu's.
    /// `FL_AT_EASE=1` keeps the automatic attack on over the file's off and
    /// `FL_ENGAGE_NEAR=1` the soldiers' going for a nearby enemy;
    /// `FL_BLIND_FIRE=0` or `1` sets the archers' shots at enemies they do
    /// not see over the file's either way.
    pub fn apply_config(&self, config: &mut BattleConfig) {
        config.map = self.map;
        config.units_per_team = self.units_per_team;
        config.reg_size = self.reg_size;
        config.ai_enabled = self.ai_enabled;
        config.at_ease_attack = self.at_ease_attack || crate::game_state::at_ease_env();
        config.engage_near = self.engage_near || crate::game_state::engage_near_env();
        config.blind_fire = crate::game_state::blind_fire_env().unwrap_or(self.blind_fire);
        config.player_regs = self.counts(PLAYER_TEAM);
        if self.lists_team(1 - PLAYER_TEAM) {
            config.enemy = EnemyComp::Manual(self.counts(1 - PLAYER_TEAM));
        }
    }

    /// Stand every spawned unit of the listed teams where the setup has
    /// it: the k-th spawned unit of a team and kind takes the k-th saved
    /// unit of that team and kind. A team the setup does not list stays as
    /// spawned. A unit whose formation already matches (never moved in
    /// deployment) keeps its spawn positions, scatter included, so the
    /// battle starts exactly as saved. Returns, for each saved unit, the
    /// spawned unit it went to; places nothing and returns none when the
    /// spawned armies are not the saved ones (the army was changed in the
    /// menu after loading).
    pub fn place(&self, groups: &mut Groups, units: &mut Units, terrain: &Terrain) -> Option<Vec<usize>> {
        let listed = |team: u8| self.lists_team(team);
        if groups.list.iter().filter(|g| listed(g.team)).count() != self.units.len() {
            return None;
        }
        let mut taken = vec![false; self.units.len()];
        let mut pairs = Vec::with_capacity(self.units.len());
        for (g, gd) in groups.list.iter().enumerate().filter(|(_, gd)| listed(gd.team)) {
            let s = (0..self.units.len())
                .find(|&s| !taken[s] && self.units[s].team == gd.team && self.units[s].kind == gd.kind)?;
            taken[s] = true;
            pairs.push((g, s));
        }
        let mut placed = vec![0; self.units.len()];
        for (g, s) in pairs {
            placed[s] = g;
            let p = &self.units[s];
            let gd = &mut groups.list[g];
            gd.hold = p.hold;
            gd.fire_at_will = p.fire_at_will;
            gd.skirmish.mode = p.skirmish;
            let anchor = Vec2::new(p.x, p.z);
            gd.lane.walk = p.walk.as_ref().map(|w| {
                let offs = w.spots.iter().map(|q| Vec2::new(q[0], q[1]) - anchor).collect();
                crate::formation::WalkSpots::new(anchor, offs, w.file_u0, p.spacing, gd.kind)
            });
            if gd.lane.walk.is_some()
                || (gd.anchor, gd.facing, gd.files, gd.shape, gd.spacing)
                    != (anchor, p.facing, p.files, p.shape, p.spacing)
            {
                gd.anchor = anchor;
                gd.facing = p.facing;
                gd.files = p.files;
                gd.shape = p.shape;
                gd.spacing = p.spacing;
                gd.order = None;
                gd.auto_order = false;
                crate::formation::snap_to_slots(units, terrain, g as u32, gd);
            }
        }
        Some(placed)
    }
}

/// The setup a battle of `scenario` starts from: a normal battle's is the
/// `FL_SETUP` file, if any; the Demo scenario's is the demo setup.
pub fn for_battle(scenario: Scenario) -> Option<&'static BattleSetup> {
    match scenario {
        Scenario::Normal => file_setup(),
        Scenario::Demo => Some(demo()),
        _ => None,
    }
}

/// The setup the launch environment asks for (`FL_SETUP` or `FL_DEMO`):
/// the map built at launch and the menu's first options come from it.
pub fn from_env() -> Option<&'static BattleSetup> {
    for_battle(Scenario::from_env())
}

fn demo() -> &'static BattleSetup {
    static DEMO: OnceLock<BattleSetup> = OnceLock::new();
    DEMO.get_or_init(demo_setup)
}

/// The setup `FL_SETUP` names, read once. A file that cannot be read or
/// parsed is logged and counts as none.
fn file_setup() -> Option<&'static BattleSetup> {
    static SETUP: OnceLock<Option<BattleSetup>> = OnceLock::new();
    SETUP
        .get_or_init(|| {
            let path = std::env::var("FL_SETUP").ok()?;
            let read = std::fs::read_to_string(&path).map_err(|e| e.to_string());
            match read.and_then(|text| serde_yaml_ng::from_str(&text).map_err(|e| e.to_string())) {
                Ok(setup) => {
                    info!("FL_SETUP: battles start from {path}");
                    Some(setup)
                }
                Err(e) => {
                    error!("FL_SETUP={path}: {e}");
                    None
                }
            }
        })
        .as_ref()
}

/// Soldiers per unit in the demo battle.
const DEMO_UNIT: usize = 1000;
/// Seconds after the demo battle begins when line 2 charges and the reserve
/// moves up.
const DEMO_ORDERS_AFTER: f32 = 20.0;
/// Line 1 counter-charges when an enemy unit's centre comes this close to
/// its front: the enemy's front rank is then about 25 m off, the last
/// seconds before contact.
const DEMO_COUNTER_WITHIN: f32 = 40.0;
/// The same for the Knight line out in front of the centre, which meets
/// the enemy first and waits until it is closer.
const DEMO_LINE_COUNTER_WITHIN: f32 = 30.0;

/// The demo battle: 200k on the grassland with the AI on, the enemy as the
/// spawner deploys it, and the player's 100 units in a defence after the
/// Flemish at Courtrai (1302), whose second line was there to plug breaks
/// in the first. Units are 21 files wide and 48 ranks deep, except the
/// archer columns, which keep a shallow block so the archers behind them
/// stay in bow range:
///
/// - Line 1: 26 touching units on hold, the front rank on the deployment
///   zone's front edge and the end files at the map's sides (the demo
///   opens the zone's sides), so the front has no gap to push through and
///   no corridor round its ends. From each end: 2 shallow Knights (an
///   archer column), 2 Knights, 8 Spearmen; in the centre 2 shallow
///   Spearmen (the centre archer column). Each counter-charges the
///   nearest enemy in the last seconds before contact; the centre
///   Spearmen go with the Knight line in front of them.
/// - A Knight line as wide as the centre column, just in front of it and
///   out past the zone's edge, so the centre's Spearmen hold. It
///   counter-charges a little later than line 1, as the enemy is closer.
/// - Archers: 2 behind each of the three archer columns, 5 m back, which
///   take the enemy's first blows for them. Their front rank stands within
///   bow range of the enemy's starting line, and they loft over line 1.
///   The centre pair shoots the volleys a camera following the front from
///   the right flank sees in the middle of the field.
/// - Line 2: 33 units 10 m behind line 1: 11 Knights on each outer side,
///   11 Men-at-Arms in the centre. They charge the nearest enemy 20 s after
///   the battle begins.
/// - Line 3, the reserve: 34 units across the map, 11 Men-at-Arms at each
///   end and 12 Spearmen in the centre. As line 2 charges it marches up
///   to 10 m behind line 1's back rank, where line 2 stood.
///
/// Normal spacing throughout.
fn demo_setup() -> BattleSetup {
    use crate::formation::BASE_SPACING as P;
    use crate::regiments::{EDGE_MARGIN, army_gap};
    use crate::unit_types::{KIND_ARCHER, KIND_HEAVY, KIND_LIGHT, KIND_SPEAR};

    /// Files of every deep unit: 48 ranks at 1000 men, 70% of the 67 the
    /// first demo layout used.
    const DEEP_FILES: u32 = 21;
    /// Deep units in line 1 on each side of the centre column.
    const DEEP_PER_SIDE: usize = 10;
    /// Line 2's units.
    const LINE2: usize = 33;
    /// Metres between one row's back rank and the next row's front rank.
    const GAP: f32 = 10.0;
    /// Line 3's units.
    const LINE3: usize = 34;

    let half = MapKind::Grassland.half_extents();
    let x_max = half.x - OPEN_SIDE_MARGIN;
    let front = -army_gap() * 0.5 - 1.0;
    // Depth of a unit's block, front rank to back rank. Units `files * P`
    // apart touch with no gap.
    let depth = |files: u32| (DEMO_UNIT.div_ceil(files as usize) - 1) as f32 * P;
    let w = DEEP_FILES as f32 * P;
    let d = depth(DEEP_FILES);
    // The six archer-column units (two per wing, two in the centre) share
    // the width the deep units leave.
    let col_files = ((2.0 * x_max - 2.0 * DEEP_PER_SIDE as f32 * w) / (6.0 * P)).floor() as u32;
    let cw = col_files as f32 * P;
    let cd = depth(col_files);

    let mut units = Vec::with_capacity(100);
    let mut push = |kind: u8, x: f32, z: f32, files: u32, hold: bool, script: Option<Scripted>| {
        units.push(Placement {
            team: PLAYER_TEAM,
            kind,
            x,
            z,
            facing: 0.0,
            files,
            shape: FormShape::Rect,
            spacing: FormSpacing::Normal,
            hold,
            fire_at_will: true,
            skirmish: false,
            script,
            walk: None,
        });
    };
    let counter = Some(Scripted { when: When::EnemyWithin(DEMO_COUNTER_WITHIN), then: Then::Charge });
    // The Knight line in front of the centre column: as wide as it, and
    // thin, its back rank one pitch ahead of line 1's front rank. The
    // centre column's own cue reaches that much further, so it charges
    // with the line instead of waiting behind it for an enemy that never
    // gets close.
    let line_files = (2.0 * cw / P).floor() as u32;
    let line_ahead = P + depth(line_files);
    let line_counter = Some(Scripted { when: When::EnemyWithin(DEMO_LINE_COUNTER_WITHIN), then: Then::Charge });
    let centre_counter = Some(Scripted {
        when: When::EnemyWithin(DEMO_LINE_COUNTER_WITHIN + line_ahead),
        then: Then::Charge,
    });

    // Line 1, from the centre out on each side: a centre-column unit, the
    // deep units, two wing-column units. The front rank is 1 m inside the
    // zone's front edge.
    let deep_x = |i: usize| cw + (i as f32 + 0.5) * w;
    let wing_x = |k: usize| cw + DEEP_PER_SIDE as f32 * w + (k as f32 + 0.5) * cw;
    let columns = [0.5 * cw, wing_x(0), wing_x(1)];
    for side in [-1.0_f32, 1.0] {
        let kinds = [KIND_SPEAR, KIND_HEAVY, KIND_HEAVY];
        let cues = [centre_counter, counter, counter];
        for ((&x, kind), cue) in columns.iter().zip(kinds).zip(cues) {
            push(kind, side * x, front - cd * 0.5, col_files, true, cue);
        }
        for i in 0..DEEP_PER_SIDE {
            let kind = if i >= DEEP_PER_SIDE - 2 { KIND_HEAVY } else { KIND_SPEAR };
            push(kind, side * deep_x(i), front - d * 0.5, DEEP_FILES, true, counter);
        }
    }
    push(KIND_HEAVY, 0.0, front + line_ahead - depth(line_files) * 0.5, line_files, true, line_counter);
    // Archers behind the three archer columns.
    for side in [-1.0_f32, 1.0] {
        for &x in &columns {
            push(KIND_ARCHER, side * x, front - cd * 1.5 - 5.0, col_files, false, None);
        }
    }
    // Line 2, clear of the archers: it starts deeper than their back rank.
    let z2 = front - d - GAP - d * 0.5;
    let x_of = |i: usize, n: usize| (i as f32 - (n - 1) as f32 * 0.5) * w;
    let charge = Some(Scripted { when: When::After(DEMO_ORDERS_AFTER), then: Then::Charge });
    for j in 0..LINE2 {
        let kind = if j.min(LINE2 - 1 - j) < 11 { KIND_HEAVY } else { KIND_LIGHT };
        push(kind, x_of(j, LINE2), z2, DEEP_FILES, false, charge);
    }
    // Line 3, which moves up into line 2's place as line 2 charges.
    let z3 = z2 - d - GAP;
    let advance = z2 - z3;
    let move_up = Some(Scripted { when: When::After(DEMO_ORDERS_AFTER), then: Then::Advance(advance) });
    for i in 0..LINE3 {
        let kind = if i.min(LINE3 - 1 - i) < 11 { KIND_LIGHT } else { KIND_SPEAR };
        push(kind, x_of(i, LINE3), z3, DEEP_FILES, false, move_up);
    }
    debug_assert!(z3 - d * 0.5 >= -half.y + EDGE_MARGIN, "the demo lines overrun the zone's depth");

    BattleSetup {
        map: MapKind::Grassland,
        units_per_team: 100 * DEMO_UNIT,
        reg_size: DEMO_UNIT,
        ai_enabled: true,
        at_ease_attack: true,
        engage_near: false,
        blind_fire: true,
        open_sides: true,
        units,
        orders: Vec::new(),
    }
}

/// The scripted orders of the battle's setup still to give, by regiment
/// index, and the regiment each saved unit went to (for an attack's
/// target).
#[derive(Resource, Default)]
pub struct SetupScript {
    pending: Vec<(usize, Scripted)>,
    placed: Vec<usize>,
}

impl SetupScript {
    /// The scripted orders of `setup`'s units and its timed orders, the
    /// units placed as `place` returned; a timed order to a unit the
    /// setup does not list is dropped.
    pub fn new(setup: &BattleSetup, placed: &[usize]) -> Self {
        let mut pending: Vec<(usize, Scripted)> =
            setup.units.iter().zip(placed).filter_map(|(p, &g)| Some((g, p.script?))).collect();
        pending.extend(setup.orders.iter().filter_map(|o| {
            let g = *placed.get(o.unit)?;
            Some((g, Scripted { when: When::After(o.after), then: o.then }))
        }));
        Self { pending, placed: placed.to_vec() }
    }
}

/// Give each scripted order once its cue comes, on the battle clock: it
/// starts when the deployment ends and stops while the game is paused. A
/// unit that has died or broken drops its order.
pub(crate) fn run_setup_script(clock: Res<BattleClock>, mut script: ResMut<SetupScript>, mut groups: ResMut<Groups>, terrain: Option<Res<crate::terrain::Terrain>>) {
    if script.pending.is_empty() {
        return;
    }
    let now = clock.secs();
    let mut due = Vec::new();
    {
        let groups = &*groups;
        script.pending.retain(|&(g, order)| {
            let gd = &groups.list[g];
            if gd.count == 0 || gd.state.is_broken() {
                return false;
            }
            let ready = match order.when {
                When::After(t) => now >= t,
                When::EnemyWithin(r) => {
                    nearest_enemy(groups, gd.team, front_of(gd)).is_some_and(|(_, d2)| d2 <= r * r)
                }
            };
            if ready {
                due.push((g, order.then));
            }
            !ready
        });
    }
    for (g, then) in due {
        let gd = &groups.list[g];
        match then {
            Then::Charge => {
                if let Some((target, _)) = nearest_enemy(&groups, gd.team, front_of(gd)) {
                    crate::orders::attack_regiments(&mut groups, &[g], target);
                }
            }
            Then::Advance(metres) => {
                let dest = gd.centroid + crate::formation::facing_dir(gd.facing) * metres;
                crate::orders::order_regiments(&mut groups, &[g], dest);
            }
            Then::Move { x, z } => {
                crate::orders::order_regiments(&mut groups, &[g], Vec2::new(x, z));
                let gd = &groups.list[g];
                crate::orders::log_order(now, g, gd, &format!("move to ({x:.1}, {z:.1}) facing {:.3}", gd.facing));
            }
            Then::Line { x, z, facing, files } => {
                let gd = &mut groups.list[g];
                if gd.state.is_broken() {
                    continue;
                }
                crate::orders::line_place(gd, Vec2::new(x, z), facing, files);
                crate::orders::log_order(now, g, gd, &format!("line to ({x:.1}, {z:.1}) facing {facing:.3} files {files}"));
            }
            Then::Attack { unit } => {
                let Some(&target) = script.placed.get(unit) else { continue };
                if groups.list[target].count == 0 {
                    continue;
                }
                crate::orders::attack_regiments(&mut groups, &[g], target as u32);
                crate::orders::log_order(now, g, &groups.list[g], &format!("attack g{target}"));
            }
            Then::Click { x, z } => {
                let Some(terrain) = terrain.as_deref() else { continue };
                if crate::orders::click_order(&mut groups, terrain, &[g], Vec2::new(x, z)) {
                    crate::orders::log_order(now, g, &groups.list[g], &format!("click at ({x:.1}, {z:.1})"));
                } else {
                    let why = crate::orders::no_room_why(&groups, terrain, &[g], Vec2::new(x, z), Vec2::new(x, z));
                    crate::orders::log_no_room(now, &[g], &format!("click at ({x:.1}, {z:.1})"), &why);
                }
            }
            Then::Drag { x, z, to_x, to_z } => {
                let Some(terrain) = terrain.as_deref() else { continue };
                if crate::orders::line_order(&mut groups, terrain, &[g], Vec2::new(x, z), Vec2::new(to_x, to_z)) {
                    let gd = &groups.list[g];
                    crate::orders::log_order(now, g, gd, &format!("drag from ({x:.1}, {z:.1}) to ({to_x:.1}, {to_z:.1}) files {}", gd.files));
                } else {
                    let why = crate::orders::no_room_why(&groups, terrain, &[g], Vec2::new(x, z), Vec2::new(to_x, to_z));
                    crate::orders::log_no_room(now, &[g], &format!("drag from ({x:.1}, {z:.1}) to ({to_x:.1}, {to_z:.1})"), &why);
                }
            }
            Then::Halt => {
                let gd = &mut groups.list[g];
                crate::orders::halt_regiment(gd);
                crate::orders::log_order(now, g, gd, &format!("halt at ({:.1}, {:.1})", gd.anchor.x, gd.anchor.y));
            }
        }
    }
}

/// The middle of a unit's front rank.
fn front_of(gd: &crate::orders::GroupData) -> Vec2 {
    let (_, ranks, pitch) = crate::formation::grid(gd);
    let half_depth = (ranks - 1) as f32 * pitch.y * 0.5;
    gd.centroid + crate::formation::facing_dir(gd.facing) * half_depth
}

/// The steady enemy unit of `team`'s foes whose centre is nearest `at`,
/// with its squared distance.
fn nearest_enemy(groups: &Groups, team: u8, at: Vec2) -> Option<(u32, f32)> {
    groups
        .list
        .iter()
        .enumerate()
        .filter(|(_, e)| e.team != team && e.count > 0 && !e.state.is_broken())
        .map(|(i, e)| (i as u32, e.centroid.distance_squared(at)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

pub struct BattleSetupPlugin;

impl Plugin for BattleSetupPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SetupScript>()
            .add_systems(FixedUpdate, run_setup_script.after(crate::terrain::auto_test_craters).in_set(ScriptSet::Setup));
    }
}

/// Where Begin Battle writes the setup it releases, next to the settings.
fn last_path() -> Option<PathBuf> {
    Some(dirs::config_dir()?.join("flanks").join("last_setup.yaml"))
}

pub fn save_last(setup: &BattleSetup) {
    let Some(path) = last_path() else {
        return;
    };
    let written = serde_yaml_ng::to_string(setup).map_err(|e| e.to_string()).and_then(|text| {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, text).map_err(|e| e.to_string())
    });
    match written {
        Ok(()) => info!("setup saved to {}", path.display()),
        Err(e) => warn!("setup not saved to {}: {e}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game_state::Scenario;
    use crate::terrain::build_terrain;

    /// A normal 10k battle on the grassland, freshly spawned.
    fn spawn(config: &BattleConfig, terrain: &Terrain) -> (Units, Groups) {
        let (mut units, mut groups) = (Units::default(), Groups::default());
        crate::regiments::do_spawn_battle(&mut units, terrain, &mut groups, config, None);
        (units, groups)
    }

    /// Rearrange a spawned army, save it through YAML, spawn a fresh
    /// battle from the file's options and place it: every soldier must
    /// stand exactly where he stood when the setup was saved.
    #[test]
    fn saved_setup_reloads_to_the_same_positions() {
        let terrain = build_terrain(MapKind::Grassland);
        let mut config = BattleConfig {
            units_per_team: 5_000,
            reg_size: 200,
            map: MapKind::Grassland,
            scenario: Scenario::Normal,
            enemy: EnemyComp::Style(1),
            at_ease_attack: true,
            engage_near: true,
            blind_fire: false,
            ..default()
        };
        config.player_regs = crate::regiments::frac_comp(config.n_slots());
        let (mut units, mut groups) = spawn(&config, &terrain);

        // A deployment: shift, turn, widen and re-dress some units.
        for (g, gd) in groups.list.iter_mut().enumerate().filter(|(g, _)| g % 3 == 0) {
            gd.anchor += Vec2::new(12.0, -7.5);
            gd.facing += 0.3;
            gd.files = 30;
            gd.spacing = FormSpacing::Wall;
            gd.hold = true;
            crate::formation::snap_to_slots(&mut units, &terrain, g as u32, gd);
        }
        let saved = BattleSetup::capture(&config, &groups);
        let text = serde_yaml_ng::to_string(&saved).unwrap();
        let loaded: BattleSetup = serde_yaml_ng::from_str(&text).unwrap();
        assert_eq!(loaded, saved);

        let mut fresh = BattleConfig { enemy: EnemyComp::Random, ..default() };
        loaded.apply_config(&mut fresh);
        assert!(fresh.at_ease_attack, "the automatic attack comes back on");
        assert!(fresh.engage_near, "the going for a nearby enemy comes back on");
        assert!(!fresh.blind_fire, "the blind fire comes back off");
        let (mut units2, mut groups2) = spawn(&fresh, &terrain);
        assert!(loaded.place(&mut groups2, &mut units2, &terrain).is_some());

        assert_eq!(units2.len(), units.len());
        for i in 0..units.len() {
            assert_eq!(units2.group[i], units.group[i], "soldier {i} unit");
            assert_eq!(units2.pos[i], units.pos[i], "soldier {i} position");
            assert_eq!(units2.yaw[i], units.yaw[i], "soldier {i} facing");
        }
        for (a, b) in groups.list.iter().zip(&groups2.list) {
            assert_eq!((a.anchor, a.facing, a.files), (b.anchor, b.facing, b.files));
            assert_eq!((a.spacing, a.hold), (b.spacing, b.hold));
        }
    }

    /// A setup for other armies places nothing.
    #[test]
    fn a_setup_for_other_armies_places_nothing() {
        let terrain = build_terrain(MapKind::Grassland);
        let mut config = BattleConfig { units_per_team: 5_000, reg_size: 200, ..default() };
        config.player_regs = crate::regiments::frac_comp(config.n_slots());
        config.enemy = EnemyComp::Style(1);
        let (_, groups) = spawn(&config, &terrain);
        let saved = BattleSetup::capture(&config, &groups);

        let mut other = BattleConfig { units_per_team: 10_000, reg_size: 500, ..default() };
        other.player_regs = crate::regiments::frac_comp(other.n_slots());
        let (mut units2, mut groups2) = spawn(&other, &terrain);
        let before = units2.pos.to_vec();
        assert!(saved.place(&mut groups2, &mut units2, &terrain).is_none());
        assert_eq!(units2.pos.to_vec(), before);
    }

    /// The demo army: 100 units of the planned kinds, every block inside the
    /// player's deployment zone with its sides opened to the map's, and no
    /// two blocks overlapping.
    #[test]
    fn demo_setup_fits_the_deployment_zone() {
        use crate::unit_types::{KIND_ARCHER, KIND_HEAVY, KIND_LIGHT, KIND_SPEAR};
        let setup = demo_setup();
        assert_eq!(setup.units.len(), 100);
        let cued = |when: When, then: fn(Then) -> bool| {
            setup.units.iter().filter(|u| u.script.is_some_and(|s| s.when == when && then(s.then))).count()
        };
        assert_eq!(cued(When::After(DEMO_ORDERS_AFTER), |t| t == Then::Charge), 33, "line 2 charges");
        assert_eq!(cued(When::After(DEMO_ORDERS_AFTER), |t| matches!(t, Then::Advance(_))), 34, "the reserve moves up");
        assert_eq!(cued(When::EnemyWithin(DEMO_COUNTER_WITHIN), |t| t == Then::Charge), 24, "line 1 counter-charges");
        assert_eq!(cued(When::EnemyWithin(DEMO_LINE_COUNTER_WITHIN), |t| t == Then::Charge), 1, "the Knight line");
        let centre = setup.units.iter().filter(|u| {
            u.script.is_some_and(|s| matches!(s.when, When::EnemyWithin(r) if r > DEMO_LINE_COUNTER_WITHIN + 10.0))
        });
        assert_eq!(centre.count(), 2, "the centre Spearmen charge with the Knight line");
        let mut kinds = [0; NUM_KINDS];
        for p in &setup.units {
            kinds[p.kind as usize] += 1;
        }
        assert_eq!((kinds[KIND_HEAVY as usize], kinds[KIND_LIGHT as usize]), (31, 33));
        assert_eq!((kinds[KIND_SPEAR as usize], kinds[KIND_ARCHER as usize]), (30, 6));

        // Soldier-centre footprint of each block: files across, ranks deep,
        // turned a quarter for the outward-facing flanks.
        let p = crate::formation::BASE_SPACING;
        let boxes: Vec<(Vec2, Vec2)> = setup
            .units
            .iter()
            .map(|u| {
                let ranks = DEMO_UNIT.div_ceil(u.files as usize);
                let mut half = Vec2::new((u.files - 1) as f32, (ranks - 1) as f32) * p * 0.5;
                if u.facing.abs() > 1.0 {
                    half = Vec2::new(half.y, half.x);
                }
                let c = Vec2::new(u.x, u.z);
                (c - half, c + half)
            })
            .collect();
        assert!(setup.open_sides);
        let mut zone = crate::orders::deploy_zone_for(&build_terrain(MapKind::Grassland), crate::regiments::army_gap());
        zone.0.x = -MapKind::Grassland.half_extents().x + OPEN_SIDE_MARGIN;
        zone.1.x = MapKind::Grassland.half_extents().x - OPEN_SIDE_MARGIN;
        // Only the Knight line in front of the centre may stand out past the
        // zone's front edge, and only a little.
        let mut past_front = 0;
        for (i, (lo, hi)) in boxes.iter().enumerate() {
            if hi.y > zone.1.y {
                past_front += 1;
                assert!(hi.y - zone.1.y < 15.0, "unit {i} stands {} m past the front edge", hi.y - zone.1.y);
            }
            let hi = Vec2::new(hi.x, hi.y.min(zone.1.y));
            assert!(lo.cmpge(zone.0).all() && hi.cmple(zone.1).all(), "unit {i} leaves the zone: {lo} {hi}");
        }
        assert_eq!(past_front, 1);
        for (i, a) in boxes.iter().enumerate() {
            for (j, b) in boxes.iter().enumerate().skip(i + 1) {
                let apart = a.1.x < b.0.x || b.1.x < a.0.x || a.1.y < b.0.y || b.1.y < a.0.y;
                assert!(apart, "units {i} and {j} overlap");
            }
        }
    }

    /// The demo setup lands on a spawned 200k battle: the player's side is
    /// placed, the enemy stays exactly as spawned.
    #[test]
    fn demo_setup_places_the_player_side_only() {
        let terrain = build_terrain(MapKind::Grassland);
        let setup = demo_setup();
        let mut config = BattleConfig { enemy: EnemyComp::Style(0), scenario: Scenario::Normal, ..default() };
        setup.apply_config(&mut config);
        assert!(matches!(config.enemy, EnemyComp::Style(0)));
        let (mut units, mut groups) = spawn(&config, &terrain);
        let enemy = |units: &Units| -> Vec<Vec3> {
            (0..units.len()).filter(|&i| units.team[i] != PLAYER_TEAM).map(|i| units.pos[i]).collect()
        };
        let before = enemy(&units);
        assert!(setup.place(&mut groups, &mut units, &terrain).is_some());
        assert_eq!(enemy(&units), before);
        // Placement pairs units by kind, not by list order: compare the
        // player's units and the setup's as sorted (kind, anchor) lists.
        let sorted = |mut v: Vec<(u8, f32, f32)>| {
            v.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)));
            v
        };
        let placed = groups.list.iter().filter(|g| g.team == PLAYER_TEAM).map(|g| (g.kind, g.anchor.x, g.anchor.y));
        let saved = setup.units.iter().map(|p| (p.kind, p.x, p.z));
        assert_eq!(sorted(placed.collect()), sorted(saved.collect()));
    }

    /// A world with the script system: one unit of ours at (0, -50) facing
    /// +Z, enemies at the given points, and `order` scripted for our unit.
    fn scripted_world(enemies: &[Vec2], order: Scripted) -> (World, impl FnMut(&mut World, f32) + use<>) {
        use crate::orders::GroupData;
        let mut world = World::new();
        let mut groups = Groups::default();
        let unit = |team, at: Vec2| GroupData::new(team, crate::unit_types::KIND_HEAVY, at, 100);
        groups.list.push(unit(0, Vec2::new(0.0, -50.0)));
        for &e in enemies {
            groups.list.push(unit(1, e));
        }
        world.insert_resource(groups);
        let placed = (0..=enemies.len()).collect();
        world.insert_resource(SetupScript { pending: vec![(0, order)], placed });
        world.insert_resource(BattleClock::default());
        let mut system = IntoSystem::into_system(run_setup_script);
        system.initialize(&mut world);
        // The battle clock moves on by `secs` of ticks, then the script runs.
        let run = move |world: &mut World, secs: f32| {
            world.resource_mut::<BattleClock>().tick += (secs as f64 * crate::game_state::SIM_HZ).round() as u32;
            system.run((), world).unwrap();
        };
        (world, run)
    }

    fn order_of(world: &World) -> Option<crate::orders::Order> {
        world.resource::<Groups>().list[0].order
    }

    /// A timed charge waits out its time on the battle clock, then attacks
    /// the nearest steady enemy unit.
    #[test]
    fn a_timed_charge_attacks_the_nearest_enemy_on_time() {
        use crate::orders::Order;
        let charge = Scripted { when: When::After(20.0), then: Then::Charge };
        let (mut world, mut run) = scripted_world(&[Vec2::new(300.0, 50.0), Vec2::new(20.0, 40.0)], charge);
        run(&mut world, 0.0);
        assert!(order_of(&world).is_none(), "the battle's first tick");
        run(&mut world, 19.0);
        assert!(order_of(&world).is_none(), "19 s into the battle");
        run(&mut world, 1.5);
        assert!(matches!(order_of(&world), Some(Order::Attack(2))), "the nearer enemy, 20.5 s in");
    }

    /// A counter-charge waits until an enemy unit's centre comes within its
    /// distance of the unit's front rank.
    #[test]
    fn a_counter_charge_waits_for_the_enemy_to_close() {
        use crate::orders::Order;
        let counter = Scripted { when: When::EnemyWithin(40.0), then: Then::Charge };
        let (mut world, mut run) = scripted_world(&[Vec2::new(0.0, 100.0)], counter);
        run(&mut world, 1.0);
        assert!(order_of(&world).is_none(), "the enemy is far off");
        let front = front_of(&world.resource::<Groups>().list[0]);
        world.resource_mut::<Groups>().list[1].centroid = front + Vec2::new(0.0, 39.0);
        run(&mut world, 0.1);
        assert!(matches!(order_of(&world), Some(Order::Attack(1))), "the enemy is 39 m off");
    }

    /// An advance marches the unit straight ahead by its distance.
    #[test]
    fn an_advance_marches_straight_ahead() {
        use crate::orders::Order;
        let advance = Scripted { when: When::After(0.0), then: Then::Advance(55.0) };
        let (mut world, mut run) = scripted_world(&[Vec2::new(0.0, 300.0)], advance);
        run(&mut world, 0.1);
        let Some(Order::Move(dest)) = order_of(&world) else { panic!("no move order") };
        assert!(dest.distance(Vec2::new(0.0, 5.0)) < 1e-3, "moved to {dest}");
    }

    /// A setup's timed orders reach the unit in turn at their times: a
    /// move to a point, a drawn line that re-dresses the block, a halt
    /// where it stands, an attack on a listed unit.
    #[test]
    fn timed_orders_fire_in_turn() {
        use crate::orders::Order;
        let setup = BattleSetup {
            map: MapKind::Grassland,
            units_per_team: 200,
            reg_size: 100,
            ai_enabled: false,
            at_ease_attack: false,
            engage_near: false,
            blind_fire: false,
            open_sides: false,
            units: Vec::new(),
            orders: vec![
                TimedOrder { after: 1.0, unit: 0, then: Then::Move { x: 30.0, z: -50.0 } },
                TimedOrder { after: 2.0, unit: 0, then: Then::Line { x: 10.0, z: -40.0, facing: 1.5, files: 7 } },
                TimedOrder { after: 3.0, unit: 0, then: Then::Halt },
                TimedOrder { after: 4.0, unit: 0, then: Then::Attack { unit: 1 } },
                TimedOrder { after: 5.0, unit: 9, then: Then::Halt },
            ],
        };
        let script = SetupScript::new(&setup, &[0, 1]);
        assert_eq!(script.pending.len(), 4, "the order to an unlisted unit is dropped");
        let never = Scripted { when: When::After(1e9), then: Then::Charge };
        let (mut world, mut run) = scripted_world(&[Vec2::new(0.0, 300.0)], never);
        world.insert_resource(script);
        world.resource_mut::<Groups>().list[0].shape = FormShape::Rect;
        run(&mut world, 0.0);
        assert!(order_of(&world).is_none(), "the clock starts");
        run(&mut world, 1.1);
        let Some(Order::Move(dest)) = order_of(&world) else { panic!("no move order") };
        assert!(dest.distance(Vec2::new(30.0, -50.0)) < 1e-3, "moved to {dest}");
        let facing = world.resource::<Groups>().list[0].facing;
        assert!((facing - crate::formation::facing_of(Vec2::new(30.0, 0.0))).abs() < 1e-3, "faces the way there");
        run(&mut world, 1.0);
        let Some(Order::Move(dest)) = order_of(&world) else { panic!("no line order") };
        assert!(dest.distance(Vec2::new(10.0, -40.0)) < 1e-3, "the line's centre, {dest}");
        let gd = &world.resource::<Groups>().list[0];
        assert_eq!((gd.files, gd.facing), (7, 1.5), "re-dressed as drawn");
        run(&mut world, 1.0);
        assert!(order_of(&world).is_none(), "halted");
        run(&mut world, 1.0);
        assert!(matches!(order_of(&world), Some(Order::Attack(1))), "attacks the listed unit");
    }

    /// Timed orders survive the file.
    #[test]
    fn timed_orders_reload_from_yaml() {
        let orders = vec![
            TimedOrder { after: 0.9, unit: 6, then: Then::Move { x: -80.0, z: -284.0 } },
            TimedOrder { after: 4.1, unit: 6, then: Then::Line { x: -95.0, z: -267.0, facing: 0.0, files: 30 } },
            TimedOrder { after: 5.0, unit: 6, then: Then::Attack { unit: 23 } },
            TimedOrder { after: 6.0, unit: 6, then: Then::Halt },
        ];
        let setup = BattleSetup {
            map: MapKind::Grassland,
            units_per_team: 200,
            reg_size: 100,
            ai_enabled: false,
            at_ease_attack: false,
            engage_near: false,
            blind_fire: false,
            open_sides: false,
            units: Vec::new(),
            orders,
        };
        let text = serde_yaml_ng::to_string(&setup).unwrap();
        println!("{text}");
        let loaded: BattleSetup = serde_yaml_ng::from_str(&text).unwrap();
        assert_eq!(loaded, setup);
        let old: BattleSetup = serde_yaml_ng::from_str("map: Grassland\nunits_per_team: 1\nreg_size: 1\nai_enabled: false\nunits: []\n").unwrap();
        assert!(old.orders.is_empty(), "a file without orders reads");
        assert!(!old.at_ease_attack, "a file without the automatic attack has it off");
        assert!(!old.engage_near, "a file without the going for a nearby enemy has it off");
        assert!(old.blind_fire, "a file without the blind fire has it on");
    }

    /// The blind fire a file gives: on when the file leaves it out, as the
    /// file has it otherwise; `FL_BLIND_FIRE=0` turns it off and `1` on
    /// over either, and any other value or none leaves the file's.
    #[test]
    fn blind_fire_comes_from_the_file_and_the_variable_sets_it_either_way() {
        use crate::game_state::blind_fire_of;
        let head = "map: Grassland\nunits_per_team: 1\nreg_size: 1\nai_enabled: false\nunits: []\n";
        let file = |line: &str| serde_yaml_ng::from_str::<BattleSetup>(&format!("{head}{line}")).expect("the file reads").blind_fire;
        let files = [("", true), ("blind_fire: true\n", true), ("blind_fire: false\n", false)];
        for (line, want) in files {
            assert_eq!(file(line), want, "{line:?}");
        }
        assert_eq!([None, Some("0"), Some("1"), Some(""), Some("2"), Some("on")].map(blind_fire_of), [None, Some(false), Some(true), None, None, None]);
        for (line, saved) in files {
            for (value, want) in [(None, saved), (Some("0"), false), (Some("1"), true), (Some("yes"), saved)] {
                assert_eq!(blind_fire_of(value).unwrap_or(file(line)), want, "{line:?} with {value:?}");
            }
        }
        // With the variable unset, the battle takes the file's.
        if std::env::var_os("FL_BLIND_FIRE").is_none() {
            for (line, saved) in files {
                let mut config = BattleConfig { blind_fire: !saved, ..default() };
                serde_yaml_ng::from_str::<BattleSetup>(&format!("{head}{line}")).expect("the file reads").apply_config(&mut config);
                assert_eq!(config.blind_fire, saved, "{line:?}");
            }
            assert!(BattleConfig::default().blind_fire, "a battle with no set-up has it on");
        }
    }
}
