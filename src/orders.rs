//! Regiments (groups) and player orders. Selection/hover/control groups
//! live in selection.rs (re-exported here — consumers keep their paths).
//!
//! A group IS a regiment: a permanent block of units sharing an order,
//! kind, formation, and morale. Right-click CLICK: attack-move — each
//! selected regiment's ORDER is the target translated by its offset from
//! the selection centroid, so a group move preserves the army's
//! arrangement. Right-click DRAG (M2TW): paint the new front line on the
//! ground — regiments divide the drawn width, set their files to fill it,
//! and face perpendicular to it, toward the enemy army's side; soft slot
//! markers preview the placement until release. Units translate the
//! regiment order by their own `home` offset (block moves, never
//! converges).
//!
//! A click or a drag on a lane (the stone wall's walk,
//! town_layout.rs `Lane`) takes the walk's free spots instead
//! (`lane_layout`): the rows as deep as the walk holds, the files along it
//! from the drag's start as far as the drag or the men need, facing out,
//! in the spots the team's other regiments there leave free; nobody
//! else's spots change. A regiment coming onto the lane from off it fills
//! its spots from the far end as its men arrive (formation.rs
//! `fill_lane_slots`), so nobody passes anybody on it.

use bevy::prelude::*;
use bevy::window::PrimaryWindow;

use crate::formation::{FormShape, LaneFill, facing_dir, facing_of, slot_offsets};
use crate::selection::cursor_ground_point;
pub use crate::selection::{Hover, Selection, select_along_line};
use crate::terrain::Terrain;
use crate::town_layout::Lane;
use crate::units::Units;

pub const PLAYER_TEAM: u8 = 0;
/// Groups whose centroid gets this close to their order target go idle.
pub(crate) const ARRIVE_CLEAR: f32 = 18.0;
/// Right-clicking within this range of an enemy regiment's centroid is an
/// attack order on that regiment (else it's a move order to the point).
pub const ATTACK_PICK_RADIUS: f32 = 20.0;
/// RMB travel on the ground beyond this is a formation drag, not a click.
const ORDER_DRAG_MIN: f32 = 5.0;
/// Gap left between regiments sharing a drawn line.
const LINE_REG_GAP: f32 = 3.0;
/// Per-soldier preview circles are drawn up to this many total units;
/// bigger selections preview as block outlines (gizmo budget).
const PREVIEW_CIRCLE_CAP: usize = 3000;

/// A regiment order, TW-style: move orders target ground and end on
/// arrival; attack orders hunt a specific enemy regiment (the destination
/// re-resolves to its centroid every tick) and end when it's wiped.
#[derive(Clone, Copy, PartialEq)]
pub enum Order {
    Move(Vec2),
    /// Index into `Groups::list`.
    Attack(u32),
}

/// Regiment morale state.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RegState {
    Steady,
    /// Broken: uncontrollable, flees toward its own map edge. `since` is
    /// the morale-system tick the break happened on (rally timing).
    Routing { since: u32 },
    /// Too depleted to ever rally; flees until despawn.
    Shattered,
}

impl RegState {
    #[inline]
    pub fn is_broken(&self) -> bool {
        !matches!(self, RegState::Steady)
    }
}

/// A regiment's contact frame (frontline.rs).
#[derive(Clone, Default)]
pub struct ContactState {
    /// Holding a contact frame (`frontline.rs`): an attacking regiment in
    /// melee stops chasing its target's center and holds its slots with the
    /// front rank on the fight line. A charging regiment locks once its
    /// crash ends; a walking regiment attacking over open ground waits until
    /// its forward advance stops.
    pub active: bool,
    /// The contact frame's lateral position along the regiment's right
    /// vector, fixed when contact begins so the block cannot slide
    /// sideways while it fights.
    pub lateral: f32,
    /// When its contact frame was laid, its target's centre was a straight
    /// walk from its block on its floor. Its men running in after
    /// the crash go on at the target only then (sim/job.rs `run_goals`):
    /// with stone between, they take their places in the frame.
    pub reach: bool,
}

impl ContactState {
    /// Drops the frame; `lateral` is written afresh when one is laid.
    pub fn clear(&mut self) {
        self.active = false;
        self.reach = false;
    }
}

/// A regiment's charge and the crash that ends it (frontline.rs).
#[derive(Clone, Default)]
pub struct ChargeState {
    /// In the charge phase: attack order, inside charge range of the
    /// target, not yet in contact, and running at it (frontline.rs).
    /// Drives the charge pace, the sprint pose and the charge cries.
    pub active: bool,
    /// The crash of a charge (frontline.rs): from the moment a charging
    /// regiment engages until the enemy has stopped its block. The frame
    /// keeps moving, the charge pace stays, the melee clock waits.
    pub crashing: bool,
    pub crash_ticks: u16,
    /// Ticks the crash may last at most: the block's depth over the
    /// charge pace, the time its rear needs to arrive.
    pub crash_cap: u16,
    /// The centroid's forward speed, smoothed (m/s): the crash ends when
    /// it dies (the enemy has stopped the block).
    pub adv_speed: f32,
    /// The centroid's speed toward its attack target, smoothed (m/s): a
    /// charge runs only while the regiment closes on its target.
    pub approach_speed: f32,
    /// The attack target the regiment's last charge ended on: it starts no
    /// new charge at it while a friend stands between (frontline.rs
    /// `no_second_charge`). None once its order names another target or none.
    pub spent_on: Option<u32>,
    /// Log only: a charge start was refused last tick by the no second
    /// charge rule alone, so its log line is written once a refusal.
    pub refused: bool,
}

/// An archer regiment's skirmish mode and its run from an enemy
/// (sim/job.rs `skirmish_reactions`).
#[derive(Clone, Default)]
pub struct SkirmishState {
    /// Skirmish mode (on by default for missile troops): the regiment
    /// runs from an enemy block on it or coming for it, a bow's range
    /// away, and shoots again (sim/job.rs `skirmish_reactions`).
    pub mode: bool,
    /// Running from an enemy (the skirmish reaction, sim/job.rs
    /// `skirmish_reactions`): the regiment's Move order is the run's,
    /// and its own order waits in `saved`.
    pub active: bool,
    /// The order the run parked, handed back when the run ends.
    pub saved: Option<Order>,
    /// The enemy block in the regiment's path that it stands and shoots
    /// at instead of walking into (the skirmish trigger's third case;
    /// with skirmish off, the attack order's close-in march alone).
    pub hold: Option<u32>,
}

impl SkirmishState {
    /// Ends the run and the hold with nothing handed back; `mode` stays as
    /// the player set it.
    pub fn clear(&mut self) {
        self.active = false;
        self.saved = None;
        self.hold = None;
    }
}

/// An archer regiment's stand-off under an attack order (sim/job.rs).
#[derive(Clone, Default)]
pub struct StandoffState {
    /// An archer regiment under an attack order standing off its target:
    /// in range, halted, volleying. Kept by sim/job.rs: entered where the
    /// order found the target in range or where the march arrived at the
    /// firing place, left when the target is out of range.
    pub active: bool,
    /// The attack target the stand-off was judged for; a new target is
    /// judged afresh.
    pub target: Option<u32>,
    /// Where an archer regiment's attack order marches it: the frame
    /// centre from which its front rank stands the close-in distance
    /// short of the target's near edge (sim/job.rs `firing_place`). The
    /// march's goal in place of the target's centre, so no man's slot
    /// lies in the enemy. None without a bows-out attack order.
    pub fire_place: Option<Vec2>,
}

impl StandoffState {
    pub fn clear(&mut self) {
        self.active = false;
        self.target = None;
        self.fire_place = None;
    }
}

/// A regiment's places on a lane, the wall's walk (formation.rs
/// `fill_lane_slots`).
#[derive(Clone, Default)]
pub struct LaneState {
    /// Its block stands, or is ordered to stand, in a lane's rows (the
    /// wall's walk): in normal order its places are then the lane's pitch
    /// apart (`formation::pitch_of`). Set by a lane order and kept in
    /// step with its order and anchor by `formation::fill_lane_slots`.
    pub active: bool,
    /// The regiment is coming onto a lane and its men take their places
    /// there as they arrive (formation.rs `fill_lane_slots`).
    pub fill: Option<LaneFill>,
    /// Its order's point, living men and files when every living man of
    /// its block on a lane last stood on his place: while they stay the
    /// same, each man keeps his place (formation.rs `fill_lane_slots`).
    pub settled: Option<(Vec2, usize, u32)>,
    /// Its spots on the wall's walk, laid by its order there (orders.rs
    /// `take_spots`): the places its men stand in while its block is the
    /// lane's and faces out (`formation::walk_of`). None off the walk.
    pub walk: Option<crate::formation::WalkSpots>,
}

impl LaneState {
    /// Drops its places on the lane when it leaves the walk or breaks.
    pub fn clear(&mut self) {
        self.active = false;
        self.fill = None;
        self.settled = None;
        self.walk = None;
    }
}

pub struct GroupData {
    pub team: u8,
    /// Regiments are homogeneous; index into `unit_types::TYPES`.
    pub kind: u8,
    /// Current order; None = hold at anchor.
    pub order: Option<Order>,
    /// Set when the current order was issued by the automatic attack
    /// (ai.rs `auto_engage`) or a script, not the player: UI click
    /// feedback stays silent.
    pub auto_order: bool,
    /// Regiment reference point: units hold at `anchor + home`. Updated to
    /// the order target on arrival.
    pub anchor: Vec2,
    pub count: usize,
    /// Strength at spawn (casualty fraction for morale).
    pub initial_count: usize,
    // --- formation (formation.rs consumes; slots land in `units.home`) ---
    pub shape: crate::formation::FormShape,
    pub spacing: crate::formation::FormSpacing,
    /// The spacing an open regiment (FormSpacing::Open) closes back to.
    pub close_to: crate::formation::FormSpacing,
    /// How an open regiment stands (formation.rs `choose_open`).
    pub open: crate::formation::OpenOrder,
    /// Walking through a friendly regiment that opened for it: its block
    /// within OPEN_KEEP of an open friend's, or any of its men still
    /// inside one (sim/job.rs `open_for_passers`). The friend's
    /// bookkeeping: it counts this regiment's men inside it.
    pub passing: bool,
    /// Its living men inside each open friend's block within its reach,
    /// as (friend, men) (frontline.rs), what the friend reads to know
    /// when the last man is out. Empty with no open friend in reach.
    pub inside: Vec<(u32, u32)>,
    /// How far its farthest living man stands from its centroid (metres,
    /// frontline.rs): the stragglers' reach, so an open friend counts this
    /// regiment's men only when one could be inside it.
    pub reach: f32,
    /// Formation facing (unit yaw convention, 0 = +Z). Baked into the slot
    /// offsets on reform; meaningless for Blob.
    pub facing: f32,
    /// Grid width in files (soldiers per rank). 0 = auto on first reform.
    pub files: u32,
    /// Hold position (defend mode): never auto-engage, never chase. Out
    /// of it (false, default), an idle regiment attacks an enemy that comes
    /// near when the battle's automatic attack is on (ai.rs `auto_engage`).
    pub hold: bool,
    /// A regiment that never breaks, whatever its morale: the line a test
    /// scene presses against, and a tower's garrison (garrison.rs).
    pub steadfast: bool,
    /// Request: rewrite this regiment's slots before the next sim tick.
    pub reform: bool,
    /// Living strength when slots were last written (close-ranks trigger).
    pub count_at_reform: usize,
    /// Mean distance of living units to their slot (m), smoothed ~2 s
    /// (update_groups). A formation fighting in disarray bleeds morale;
    /// zero for Blob (a mob makes no discipline claim).
    pub disorder: f32,
    /// Mean `home` of living units last tick (update_groups): casualties
    /// skew the living slots' center away from the anchor, and disorder
    /// must not count that skew as chaos.
    pub home_bias: Vec2,
    /// Footprint radius estimate (m): 1.5x the RMS distance of living
    /// units to the centroid, smoothed ~2 s. The morale flank ring
    /// probes OUTSIDE this — a probe inside our own mass measures
    /// nothing (a 1000-man block swallows any fixed ring).
    pub radius: f32,
    // --- refreshed every fixed tick by the frontline pass ---
    pub centroid: Vec2,
    /// The mean height of its men's feet: the floor its block stands on,
    /// a drum's roof or room included.
    pub floor: f32,
    /// On a map with the wall, how far its floor stands over the drawn
    /// ground under its centroid (m): about nothing on the ground, the
    /// walk's height on the walk. Zero on every other map, where the
    /// ground has one level. Two regiments' levels are compared by it, so
    /// that a slope under them makes no difference.
    pub over: f32,
    /// TW rule: one soldier of the regiment fighting = the whole regiment
    /// is engaged (ground truth from per-unit melee state, with a short
    /// hold to bridge swing-cycle gaps).
    pub engaged: bool,
    /// Ticks of `engaged` left since the last soldier fought.
    pub engage_hold: u8,
    /// Its contact frame (frontline.rs).
    pub contact: ContactState,
    /// Ticks this regiment has been in a real melee (engaged, with at
    /// least the count gate's share of its men fighting once); 0 when
    /// not. Men out of sight of an enemy join the fight after their own
    /// delay counted from here (sim/soldier/).
    pub melee_ticks: u32,
    /// Where the enemy unit this regiment fights stands: its ordered
    /// target if alive and unbroken, else the nearest unbroken enemy
    /// regiment. None when not in melee or in hold (guard) mode.
    pub fight_point: Option<Vec2>,
    /// Where its men fighting an enemy ahead stand along its forward
    /// (frontline.rs; the axis is `formation::facing_dir(facing)`, the
    /// soldiers' `form_face`): set while the regiment's melee runs, moved a
    /// tenth of the way to the live mean each tick, kept when nobody fights
    /// for a tick, NaN otherwise. Under the friction contact a joiner behind
    /// it walks straight ahead up to it (sim/soldier/motion.rs `join_goal`).
    pub fight_line: f32,
    /// Its charge and crash (frontline.rs).
    pub charge: ChargeState,
    /// The attack target the frontline pass saw last tick, to notice a
    /// new one.
    pub seen_target: Option<u32>,
    /// Breaking off for a new target: the attack order named another
    /// regiment while this one fought. Until enough of its men fight the
    /// new target, or it disengages, it has no fight and no contact frame
    /// and its men go after no enemy, as under a Move order: the block
    /// marches on the new target and its men strike only whoever stands
    /// in front of them.
    pub retarget: bool,
    /// An enemy regiment's centroid is within combat-watch range: units
    /// of this regiment scan wider for adjacent enemies (sparse-fight
    /// acquisition, sim/soldier/fight.rs) and brace when standing.
    pub enemy_near: bool,
    /// Normalized direction to the nearest enemy regiment (ZERO when
    /// none in watch range): standing units face it (brace facing).
    pub threat_dir: Vec2,
    /// An UNBROKEN enemy regiment is within watch range. The falling
    /// edge (last nearby foe routed or wiped) triggers the cheer.
    pub hostile_near: bool,
    /// Victory-cheer ticks remaining (render-only celebration).
    pub celebrate: u16,
    /// The army's command regiment (the captain/general rides here).
    /// M2TW: every army has a leader; his presence is an army-wide
    /// morale term and his fall a shock. Assigned once by morale.rs.
    pub leader: bool,
    // --- morale (morale.rs updates per tick) ---
    /// Effective morale LEVEL (M2TW model): base stat + the signed sum of
    /// situational modifiers, recomputed every tick — NOT an accumulator.
    /// Rout threshold is at -11 (morale.rs); typical range ~-20..+20.
    pub morale: f32,
    /// Ticks the effective level has sat at/below the rout line
    /// (hysteresis: one spiked tick must not break a regiment).
    pub break_ticks: u8,
    // --- fatigue (fatigue.rs updates per tick) ---
    /// 0 (fresh) .. 100 (exhausted cap). Fighting > charging > running
    /// accumulate; standing recovers. Banded into the six M2TW states.
    pub fatigue: f32,
    pub state: RegState,
    /// Deaths since the last morale tick (tallied by the damage apply pass).
    pub recent_deaths: u32,
    /// Kills MADE by this regiment since the last morale tick (damage
    /// apply pass): recent_kills vs recent_deaths is the winning/losing-
    /// melee morale factor.
    pub recent_kills: u32,
    /// How many times this regiment's slots have been dealt, by
    /// `formation::assign_slots` or by `formation::fill_lane_slots` when
    /// places on a lane change hands, which is every write of its men's
    /// `home` after the kick: the tick job's regiment sums (frontline.rs)
    /// hold only while it is the count they were taken with.
    pub slots_dealt: u32,
    // --- ranged (archer regiments only; dead flags for melee kinds) ---
    /// Fire-at-will (M2TW default ON): with no explicit target order,
    /// the regiment's bows engage the nearest enemy block in range.
    pub fire_at_will: bool,
    /// Swords out (archers; the F key, shared with the wall): the
    /// regiment fights with its sidearm and shoots nothing, an attack
    /// order is a charge like any infantry's, the skirmish run is off,
    /// and it engages at ease as infantry does.
    pub melee: bool,
    /// Its skirmish mode and run (archers; sim/job.rs).
    pub skirmish: SkirmishState,
    /// Arrows left across the regiment (summed per tick, HUD ammo bar).
    pub ammo_left: u32,
    /// The regiment's archers are shooting: a living man of it is drawing
    /// his bow, or one loosed an arrow within the last bow cycle, while it
    /// has a fire solution, arrows and men and is not broken (sim/job.rs
    /// `mark_firing`). The unit card's firing indicator reads it.
    pub firing: bool,
    /// Ticks left of the bow cycle after its last arrow, through which
    /// `firing` holds (sim/job.rs `mark_firing`).
    pub(crate) firing_hold: u16,
    /// Its stand-off under an attack order (archers; sim/job.rs).
    pub standoff: StandoffState,
    /// How far the regiment's foremost living man stands ahead of its
    /// centre along its facing (metres; frontline.rs). A column strung
    /// out on the march is seen by its head, not its middle.
    pub lead: f32,
    /// The mean velocity of its living men (m/s; frontline.rs): how the
    /// regiment moves. The centroid's own motion is not that: it jumps
    /// whenever men fall, and a shrinking block's jumps read as speed.
    pub vel: Vec2,
    /// Its places on a lane (formation.rs).
    pub lane: LaneState,
    /// The living men past the waypoint its route's frame waits at, as
    /// (waypoint, men past, living men), counted from the tick's start
    /// positions (frontline.rs). The frame moves on once their share
    /// reaches `route::frame_share` (sim/route.rs `update_routes`). None
    /// with no frame short of its route's end.
    pub frame_past: Option<(u32, u32, u32)>,
    /// It is a drum tower's garrison (garrison.rs): it holds the tower and
    /// the places there for the whole battle, its homes are its places and
    /// no reform deals them, nobody commands it, and its reserve takes the
    /// posts of its dead.
    pub garrison: Option<crate::garrison::Garrison>,
}

impl GroupData {
    /// The spacing the player or the AI chose: an open regiment's is the
    /// one it closes back to.
    pub fn chosen_spacing(&self) -> crate::formation::FormSpacing {
        if self.spacing == crate::formation::FormSpacing::Open { self.close_to } else { self.spacing }
    }

    /// The player commands it: it is his team's and no tower's garrison.
    pub fn commanded(&self) -> bool {
        self.team == PLAYER_TEAM && self.garrison.is_none()
    }

    /// It stands where it is though it has an order: an archer regiment
    /// standing off its target or holding at a block in its path, or a
    /// regiment holding its contact frame.
    #[inline]
    pub fn stands_with_order(&self) -> bool {
        self.standoff.active || self.skirmish.hold.is_some() || self.contact.active
    }

    /// The order it marches on: none while it stands with its order.
    #[inline]
    pub fn march_order(&self) -> Option<Order> {
        if self.stands_with_order() { None } else { self.order }
    }

    /// It breaks on morale tick `tick`: it has no order and no mode of a
    /// steady regiment, and nothing parked that could hand it an order
    /// while it runs.
    pub fn on_break(&mut self, tick: u32) {
        self.state = RegState::Routing { since: tick };
        self.break_ticks = 0;
        self.order = None;
        self.auto_order = false;
        self.retarget = false;
        self.skirmish.clear();
        self.standoff.clear();
        self.contact.clear();
        self.charge.active = false;
        self.charge.crashing = false;
        self.charge.crash_ticks = 0;
        self.charge.spent_on = None;
        self.charge.refused = false;
        self.lane.clear();
        self.firing = false;
        self.firing_hold = 0;
    }

    /// It rallies where its rout ended: no order, its ranks dressed there
    /// facing back the way it fled from.
    pub fn on_rally(&mut self) {
        self.state = RegState::Steady;
        self.order = None;
        self.auto_order = false;
        self.anchor = self.centroid;
        self.facing = if self.team == 0 { 0.0 } else { std::f32::consts::PI };
        self.reform = true;
    }

    /// It halts where its block stands: its order dropped, and with it
    /// the stand-off, the skirmish run and the order the run parked.
    pub fn halt(&mut self) {
        self.anchor = self.centroid;
        self.order = None;
        self.auto_order = false;
        self.retarget = false;
        self.contact.clear();
        self.charge.active = false;
        self.charge.refused = false;
        self.lane.fill = None;
        self.standoff.clear();
        self.skirmish.clear();
    }

    /// Nobody in the regiment lives: every live combat, march and lane
    /// state goes down so logs, snapshots and routes hold nothing stale.
    pub fn on_wipeout(&mut self) {
        self.engaged = false;
        self.engage_hold = 0;
        self.melee_ticks = 0;
        self.fight_point = None;
        self.fight_line = f32::NAN;
        self.order = None;
        self.auto_order = false;
        self.retarget = false;
        self.firing = false;
        self.firing_hold = 0;
        self.contact.clear();
        self.charge = ChargeState::default();
        self.skirmish.clear();
        self.standoff.clear();
        self.lane.clear();
    }

    pub fn new(team: u8, kind: u8, anchor: Vec2, count: usize) -> Self {
        Self {
            team,
            kind,
            order: None,
            auto_order: false,
            anchor,
            count,
            initial_count: count,
            // Blob preserves hand-built spawn geometry (tests); the battle
            // spawn switches to Rect and forms slots explicitly.
            shape: crate::formation::FormShape::Blob,
            spacing: crate::formation::FormSpacing::Normal,
            close_to: crate::formation::FormSpacing::Normal,
            open: crate::formation::OpenOrder::default(),
            passing: false,
            inside: Vec::new(),
            reach: 0.0,
            facing: if team == 0 { 0.0 } else { std::f32::consts::PI },
            files: 0,
            hold: false,
            steadfast: false,
            reform: false,
            count_at_reform: count,
            disorder: 0.0,
            home_bias: Vec2::ZERO,
            radius: 0.0,
            centroid: anchor,
            floor: 0.0,
            over: 0.0,
            engaged: false,
            engage_hold: 0,
            contact: ContactState::default(),
            melee_ticks: 0,
            fight_point: None,
            fight_line: f32::NAN,
            charge: ChargeState::default(),
            seen_target: None,
            retarget: false,
            enemy_near: false,
            threat_dir: Vec2::ZERO,
            hostile_near: false,
            celebrate: 0,
            leader: false,
            // Overwritten by the first morale tick (base + calm bonuses).
            morale: crate::unit_types::TYPES[kind as usize].base_morale,
            break_ticks: 0,
            fatigue: 0.0,
            state: RegState::Steady,
            recent_deaths: 0,
            recent_kills: 0,
            slots_dealt: 0,
            fire_at_will: true,
            melee: false,
            skirmish: SkirmishState {
                mode: crate::unit_types::missile_of(kind).is_some_and(|m| m.skirmish_default),
                ..Default::default()
            },
            ammo_left: crate::unit_types::missile_of(kind).map_or(0, |m| count as u32 * m.ammo as u32),
            firing: false,
            firing_hold: 0,
            standoff: StandoffState::default(),
            lead: 0.0,
            vel: Vec2::ZERO,
            lane: LaneState::default(),
            frame_past: None,
            garrison: None,
        }
    }
}

/// The attack front: an attacker with a living friend between it and its
/// target lays its front rank on the nearest enemy outline its front meets
/// on the line to the target (`Groups::front_on_outline`), so it stands behind the
/// friend instead of walking into the friend's ranks toward the target's
/// centre. On by default; FL_ATTACK_FRONT set to anything but 3 turns it
/// off, and every attacker then goes for the target's centre.
pub(crate) fn attack_front() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FL_ATTACK_FRONT") {
        Ok(v) => v == "3",
        Err(_) => true,
    })
}

#[derive(Resource, Default)]
pub struct Groups {
    pub list: Vec<GroupData>,
}

impl Groups {
    /// A group's order destination this tick: Move goes to the point,
    /// Attack chases the target regiment's current centroid, or for an
    /// archer regiment shooting its target, the firing place short of it
    /// (sim/job.rs `archer_fire_solutions`), so that no man's slot lies
    /// in the enemy and the march ends where the bows reach.
    pub fn goal(&self, g: usize) -> Option<Vec2> {
        let gd = &self.list[g];
        match gd.order? {
            Order::Move(p) => Some(p),
            Order::Attack(t) => {
                let td = &self.list[t as usize];
                if td.count == 0 {
                    return None;
                }
                // A regiment holding a drum is reached by its door: the
                // mouth nearer the attackers, from where its men go in
                // and up its stair (sim/soldier/motion.rs `assault_step`).
                if let Some(hold) = &td.garrison {
                    let [a, b] = hold.mouths;
                    return Some(if a.distance_squared(gd.centroid) <= b.distance_squared(gd.centroid) { a } else { b });
                }
                match gd.standoff.fire_place {
                    Some(p) if gd.standoff.target == Some(t) => Some(p),
                    // With a friend between, on the enemy's outline where
                    // the line to the target crosses it. A regiment in its
                    // charge or its crash goes for the target itself, as a
                    // direct attack does, so every one of its soldiers runs
                    // in and the whole regiment piles up on what stops it.
                    // Its places come back to the outline when the charge is
                    // over, and under the friction contact its soldiers do
                    // not step back to them (sim/soldier/passing.rs `hold_the_frame`).
                    _ if attack_front() => {
                        if gd.charge.active || gd.charge.crashing {
                            Some(td.centroid)
                        } else {
                            Some(self.front_on_outline(g, t as usize).map_or(td.centroid, |(goal, _)| goal))
                        }
                    }
                    _ => Some(td.centroid),
                }
            }
        }
    }

    /// The floor the men at `goal(g)` stand on, where it is the target's
    /// own ground: an attack order's goal on the target's centroid or its
    /// outline is a point of the target, whose men's feet stand at its
    /// floor (`GroupData::floor`), and that point may lie in a drum it
    /// stands on both sides of or out over the ground at the foot of the
    /// walk it stands on. None for a move order, a drum's door mouth (on
    /// the ground) and an archer regiment's firing place (its own ground).
    pub fn goal_floor(&self, g: usize) -> Option<f32> {
        let gd = &self.list[g];
        let Some(Order::Attack(t)) = gd.order else { return None };
        let td = &self.list[t as usize];
        if td.count == 0 || td.garrison.is_some() || (gd.standoff.fire_place.is_some() && gd.standoff.target == Some(t)) {
            return None;
        }
        Some(td.floor)
    }

    /// The attack front: for regiment `g` attacking `t`, None when no
    /// living friend stands between them (`outline_contact`), else (the
    /// goal, the contact point).
    pub(crate) fn front_on_outline(&self, g: usize, t: usize) -> Option<(Vec2, Vec2)> {
        self.outline_contact(g, t)
            .and_then(|(goal, point, friend)| friend.then_some((goal, point)))
    }

    /// The attack front: for regiment `g` attacking `t`, (the goal on the
    /// outline, the contact point, whether a living friend stands between
    /// them), whatever the friend test finds; None only when the two
    /// centroids coincide. Only `front_on_outline` sends a regiment to this
    /// goal, and only with a friend between; the F3 view draws it either
    /// way. The corridor runs from `g`'s centroid along the line to `t`'s,
    /// no further to the side of the line than half `g`'s block width
    /// across it (`sim::route::half_width`), on `g`'s level
    /// (`GroupData::over`): a regiment on the wall's walk is not between
    /// two on the ground below it, nor an enemy up there in the corridor of
    /// an attack on the ground. "Between": the friend's centroid lies in
    /// the corridor ahead of `g`'s centroid and short of where `g`'s front
    /// rank first meets `t`'s outline (`frontage_entry`), so a friend
    /// fighting `t` on its far side or its flank, or standing in it, is
    /// not in the way. The contact point
    /// is on the line, where `g`'s front rank first meets the nearest enemy
    /// on the way: `t`'s outline where the line crosses it, or a living
    /// enemy whose centroid lies in the corridor short of `t`'s, where the
    /// part of its outline within `g`'s frontage comes nearest along the
    /// line (`frontage_entry`); an enemy whose outline stays outside the
    /// frontage is passed by. The goal is on the line, `g`'s own half
    /// depth (`formation::front_offset`) short of the contact point, so
    /// `g`'s front rank stands on it. An outline that lies at `g`'s front
    /// rank or behind it along the line (an enemy beside a wide block whose
    /// near end reaches level with the block or behind it, or a target the
    /// block stands in) is one the front rank has reached: the contact
    /// point is the middle of the front rank and the goal `g`'s centroid,
    /// so an attack never sends its regiment back from its target.
    pub(crate) fn outline_contact(&self, g: usize, t: usize) -> Option<(Vec2, Vec2, bool)> {
        let gd = &self.list[g];
        let td = &self.list[t];
        let a = gd.centroid;
        let len = (td.centroid - a).length();
        if len < 1e-3 {
            return None;
        }
        let d = (td.centroid - a) / len;
        let across = Vec2::new(-d.y, d.x);
        let half = crate::sim::route::half_width(gd, d);
        let half_g = crate::unit_types::half_height(gd.kind as usize);
        let in_corridor = |hd: &GroupData, end: f32| {
            let c = hd.centroid;
            let s = (c - a).dot(d);
            s > 0.0
                && s < end
                && (c - a).dot(across).abs() < half
                && !crate::sim::soldier::levels_apart(hd.over - gd.over, half_g, crate::unit_types::half_height(hd.kind as usize))
        };
        let near = frontage_entry(td, a, d, half);
        let friend = self
            .list
            .iter()
            .enumerate()
            .any(|(f, fd)| f != g && fd.team == gd.team && fd.count > 0 && in_corridor(fd, near));
        let mut edge = outline_entry(td, a, d);
        for (h, hd) in self.list.iter().enumerate() {
            if h != t && hd.team != gd.team && hd.count > 0 && in_corridor(hd, len) {
                edge = edge.min(frontage_entry(hd, a, d, half));
            }
        }
        let front = crate::formation::front_offset(gd);
        let edge = edge.max(front);
        Some((a + d * (edge - front), a + d * edge, friend))
    }
}

/// The attack front: how far along the line from `a` in the unit
/// direction `d` the front rank of a regiment walking down it, `half`
/// metres to each side of the line, first meets regiment `hd`'s outline
/// (the same outline as `outline_entry`). It is the nearest point along
/// the line of the part of the outline that lies within `half` of the
/// line; infinite when no part of it does, so a regiment that stands off
/// to the side is passed by. Negative when that part reaches behind `a`.
pub(crate) fn frontage_entry(hd: &GroupData, a: Vec2, d: Vec2, half: f32) -> f32 {
    let r = crate::formation::block_rect(hd);
    let across = Vec2::new(-d.y, d.x);
    let c = r.centre - a;
    let (c_along, c_across) = (c.dot(d), c.dot(across));
    if r.fwd == Vec2::ZERO {
        let rad = r.half_w;
        if c_across.abs() - rad >= half {
            return f32::INFINITY;
        }
        let gap = (c_across.abs() - half).max(0.0);
        return c_along - (rad * rad - gap * gap).max(0.0).sqrt();
    }
    let half_w = (r.half_w - 1.0).max(0.0);
    let half_d = (r.half_d - 1.0).max(0.0);
    let right = Vec2::new(r.fwd.y, -r.fwd.x);
    // Corners in (along, across) coordinates around the rectangle.
    let corner = |sw: f32, sd: f32| {
        let p = c + right * (sw * half_w) + r.fwd * (sd * half_d);
        (p.dot(d), p.dot(across))
    };
    let corners = [corner(-1.0, 1.0), corner(1.0, 1.0), corner(1.0, -1.0), corner(-1.0, -1.0)];
    // The nearest point of the outline cut to the strip is one of its
    // corners inside the strip or where an edge crosses a side of it.
    let mut near = f32::INFINITY;
    for (i, &(s, w)) in corners.iter().enumerate() {
        if w.abs() <= half {
            near = near.min(s);
        }
        let (s2, w2) = corners[(i + 1) % 4];
        for side in [-half, half] {
            if (w - side) * (w2 - side) < 0.0 {
                near = near.min(s + (s2 - s) * (side - w) / (w2 - w));
            }
        }
    }
    near
}

/// The attack front: how far along the line from `a` in the unit
/// direction `d` it first meets regiment `hd`'s outline. The outline is
/// the formation code's own block (`formation::block_rect`: about the
/// centroid, turned to the facing, files and ranks at the spacing as the
/// block stands, open order included; a blob or a block with no files a
/// disc of its footprint radius) without its metre of margin, so its
/// front edge is the front rank (`formation::front_offset`), its sides
/// the flank files and its back the rear rank. The attack front cuts only
/// its target's outline with it, which the line runs to; a line that
/// misses an outline meets it where the outline's nearest corner stands
/// along the line. Negative when `a` stands inside the outline.
pub(crate) fn outline_entry(hd: &GroupData, a: Vec2, d: Vec2) -> f32 {
    let r = crate::formation::block_rect(hd);
    let p = a - r.centre;
    if r.fwd == Vec2::ZERO {
        let b = p.dot(d);
        let disc = b * b - (p.length_squared() - r.half_w * r.half_w);
        if disc >= 0.0 {
            return -b - disc.sqrt();
        }
        return -b - r.half_w;
    }
    let half_w = (r.half_w - 1.0).max(0.0);
    let half_d = (r.half_d - 1.0).max(0.0);
    let right = Vec2::new(r.fwd.y, -r.fwd.x);
    let (px, pz, dx, dz) = (p.dot(right), p.dot(r.fwd), d.dot(right), d.dot(r.fwd));
    let mut lo = f32::NEG_INFINITY;
    let mut hi = f32::INFINITY;
    for (q, v, h) in [(px, dx, half_w), (pz, dz, half_d)] {
        if v.abs() < 1e-6 {
            if q.abs() > h {
                lo = f32::INFINITY;
            }
            continue;
        }
        let (s1, s2) = ((-h - q) / v, (h - q) / v);
        lo = lo.max(s1.min(s2));
        hi = hi.min(s1.max(s2));
    }
    if lo <= hi && hi >= 0.0 {
        return lo;
    }
    -p.dot(d) - (dx.abs() * half_w + dz.abs() * half_d)
}

/// One regiment's placement on a drawn order line.
struct LinePlacement {
    g: usize,
    /// Block CENTER (the Move target; the front rank sits on the line).
    anchor: Vec2,
    facing: f32,
    files: u32,
    /// The placement is a run on a lane.
    lane: bool,
    /// Its spots on the walk, for a run on a lane.
    walk: Option<crate::formation::WalkSpots>,
}

/// RMB press/drag state for order issuing.
#[derive(Resource, Default)]
struct OrderDrag {
    /// The point of the RMB press in plan (None = no press in flight):
    /// where the cursor's ray met the map, stone included.
    start: Option<Vec2>,
    /// That point with its height (`selection::cursor_hit`), None where
    /// the ray met no map: what tells a press on the walk from one on the
    /// ground at the wall's foot.
    start_hit: Option<Vec3>,
    cur: Vec2,
    /// Travel exceeded ORDER_DRAG_MIN: this is a formation drag.
    active: bool,
    layout: Vec<LinePlacement>,
}

pub struct OrdersPlugin;

impl Plugin for OrdersPlugin {
    fn build(&self, app: &mut App) {
        // Groups start empty; the regiment spawn (regiments.rs) fills the
        // list once at startup and it stays FIXED for the whole battle —
        // stable indices are what make `units.group` a permanent regiment id.
        // The selection is plain data the scripts and the battle setup
        // touch too, so it lives with the regiments.
        app.init_resource::<Groups>()
            .init_resource::<crate::selection::Selection>()
            .add_systems(
                FixedUpdate,
                clear_arrived_orders
                    .after(crate::sim::step_sim)
                    .in_set(crate::game_state::SimSet),
            );
    }
}

/// The player's orders: the mouse and the keys, and their drawing.
pub struct OrdersViewPlugin;

impl Plugin for OrdersViewPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<OrderDrag>()
            .add_systems(
                Update,
                (
                    (issue_order, draw_order_preview)
                        .chain()
                        .in_set(crate::game_state::BattleInputSet),
                    halt_key.in_set(crate::game_state::BattleInputSet),
                    draw_deploy_zone.run_if(
                        in_state(crate::game_state::GameState::Battle)
                            .and_then(crate::game_state::deploying),
                    ),
                    draw_order_gizmos,
                ),
            );
    }
}

/// Attack-move `selected` regiments so the formation ARRANGEMENT is
/// preserved: each regiment's order is the target translated by its offset
/// from the selection centroid. Shared by the RMB click handler, test
/// scripts, and (later) the AI.
pub fn order_regiments(groups: &mut Groups, selected: &[usize], target: Vec2) {
    // Broken regiments are uncontrollable.
    let selected: Vec<usize> = selected
        .iter()
        .copied()
        .filter(|&g| !groups.list[g].state.is_broken())
        .collect();
    if selected.is_empty() {
        return;
    }
    let centroid: Vec2 =
        selected.iter().map(|&g| groups.list[g].centroid).sum::<Vec2>() / selected.len() as f32;
    for &g in &selected {
        let group = &mut groups.list[g];
        let dest = target + (group.centroid - centroid);
        group.order = Some(Order::Move(dest));
        group.auto_order = false;
        group.lane.clear();
        // March facing the way we're going: the front rank leads.
        let dir = dest - group.centroid;
        if group.shape == FormShape::Rect && dir.length() > 1.0 {
            group.facing = facing_of(dir);
            group.reform = true;
        }
    }
}

/// A click order on the map: on a lane, the walk's free spots about the
/// click (`lane_layout` with a line of no length); anywhere else
/// `order_regiments`. Returns whether any regiment was ordered: a click
/// on a lane with too few free spots for any of them orders nobody, and is
/// never a march to the point on the wall itself.
pub fn click_order(groups: &mut Groups, terrain: &Terrain, selected: &[usize], target: Vec2) -> bool {
    if lane_at(terrain, target).is_some() {
        let layout = line_layout(groups, terrain, selected, target, target, Vec2::ZERO, false);
        if layout.is_empty() {
            return false;
        }
        apply_line_order(groups, layout, target, target);
        return true;
    }
    order_regiments(groups, selected, target);
    true
}

/// The drum tower whose roof a ray that hit at `hit` (terrain.rs
/// `raycast_stone`) means: the hit is on its disc no lower than a step
/// under its roof's floor, on the roof or its parapet.
fn roof_at(terrain: &Terrain, hit: Vec3) -> Option<usize> {
    let fine = terrain.fine()?;
    fine.towers().iter().position(|t| t.holds(hit.xz()) && hit.y >= t.roof - crate::town_fill::STEP)
}

/// The drum tower whose outer face a ray that hit at `hit` means: the hit
/// is on the face's ring (its rim, a little in for the slits' splay or out
/// for the ray's step) below the roof and above the walk-level floor's
/// foot.
fn face_at(terrain: &Terrain, hit: Vec3) -> Option<usize> {
    let fine = terrain.fine()?;
    fine.towers().iter().position(|t| {
        let d = hit.xz().distance(t.centre);
        d > t.radius - 0.6 && d < t.radius + 0.3 && hit.y < t.roof - crate::town_fill::STEP && hit.y > t.walk - crate::town_layout::WALK
    })
}

/// The drum a press on the map means: its roof (`roof_at`) or its face
/// (`face_at`).
pub fn tower_pick(terrain: &Terrain, hit: Vec3) -> Option<usize> {
    roof_at(terrain, hit).or_else(|| face_at(terrain, hit))
}

/// The map's lane an order at `p` is meant for, if any: the stone wall's
/// walk, for `p` anywhere on the wall (`Lane::catches`).
fn lane_at(terrain: &Terrain, p: Vec2) -> Option<Lane> {
    if !terrain.kind.has_wall() {
        return None;
    }
    let lane = crate::town_layout::walk_lane(terrain.body_radius());
    lane.catches(p).then_some(lane)
}

/// Attack-order `selected` regiments at one enemy regiment: everyone hunts
/// the same target (TW behavior — no arrangement translation).
pub fn attack_regiments(groups: &mut Groups, selected: &[usize], target: u32) {
    let target_c = groups.list[target as usize].centroid;
    for &g in selected {
        let group = &mut groups.list[g];
        if group.state.is_broken() {
            continue;
        }
        group.order = Some(Order::Attack(target));
        group.auto_order = false;
        group.lane.fill = None;
        // An archer regiment with its bows turns and dresses only when it
        // has to march (sim/job.rs): in range it shoots where it stands.
        // With swords out its order is a charge like any other.
        if crate::unit_types::has_missile(group.kind) && !group.melee {
            continue;
        }
        let dir = target_c - group.centroid;
        if group.shape == FormShape::Rect && dir.length() > 1.0 {
            group.facing = facing_of(dir);
            group.reform = true;
        }
    }
}

/// The enemy regiment a press that met the map at `hit` means
/// (`selection::regiment_at_hit`).
fn enemy_regiment_at(groups: &Groups, terrain: &Terrain, hit: Vec3) -> Option<u32> {
    crate::selection::regiment_at_hit(groups, terrain, hit, true)
}

/// Lay `selected` regiments out along the ground line a -> b: the drawn
/// width is divided by strength, files fill each share, and every block
/// faces perpendicular to the line. Which side the blocks face is the
/// M2TW drag-hand rule when `face_hint` is non-zero (the caller derives
/// it from the camera: a left-to-right drag on screen faces away from
/// the camera, right-to-left toward it — the player picks the facing
/// with the hand that draws). A zero hint (script callers with no
/// camera) falls back to the enemy side of the line, then to facing
/// away from where the selection stands. Regiments keep their
/// left-to-right order along the line to minimize crossing. With `tight`
/// the blocks stand side by side with no gap between them, as one
/// continuous line (the player holds Ctrl); a drag on a lane ignores it.
fn line_layout(
    groups: &Groups,
    terrain: &Terrain,
    selected: &[usize],
    a: Vec2,
    b: Vec2,
    face_hint: Vec2,
    tight: bool,
) -> Vec<LinePlacement> {
    let picked: Vec<usize> = selected
        .iter()
        .copied()
        .filter(|&g| {
            let gd = &groups.list[g];
            gd.count > 0 && !gd.state.is_broken()
        })
        .collect();
    if picked.is_empty() {
        return Vec::new();
    }
    // A drag with either end on the wall is a drag along it.
    if let Some(lane) = lane_at(terrain, a).or_else(|| lane_at(terrain, b)) {
        return lane_layout(groups, &lane, &picked, a, b);
    }
    let len = a.distance(b);
    let dir = (b - a) / len.max(1e-3);
    let mean: Vec2 =
        picked.iter().map(|&g| groups.list[g].centroid).sum::<Vec2>() / picked.len() as f32;
    let perp = Vec2::new(-dir.y, dir.x);
    let mid = (a + b) * 0.5;
    let side = if face_hint != Vec2::ZERO {
        perp.dot(face_hint)
    } else {
        // No camera signal: which side of the line does the enemy stand
        // on? Strength-weighted enemy centroid so a routed straggler
        // can't flip the line; the last fallback faces away from where
        // the selection stands.
        let team = groups.list[picked[0]].team;
        let mut enemy_sum = Vec2::ZERO;
        let mut enemy_weight = 0.0f32;
        for gd in &groups.list {
            if gd.team != team && gd.count > 0 && !gd.state.is_broken() {
                enemy_sum += gd.centroid * gd.count as f32;
                enemy_weight += gd.count as f32;
            }
        }
        let enemy_side = if enemy_weight > 0.0 {
            perp.dot(enemy_sum / enemy_weight - mid)
        } else {
            0.0
        };
        if enemy_side.abs() > 1.0 {
            enemy_side
        } else {
            perp.dot(mid - mean)
        }
    };
    let fwd = if side >= 0.0 { perp } else { -perp };
    let facing = facing_of(fwd);

    // Keep current left-to-right order along the line.
    let mut segs: Vec<(usize, f32)> = picked
        .iter()
        .map(|&g| (g, (groups.list[g].centroid - a).dot(dir)))
        .collect();
    segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));

    let total: usize = picked.iter().map(|&g| groups.list[g].count).sum();
    // Each regiment's files and the distance of its centre along the line
    // from `a`.
    let mut blocks: Vec<(usize, u32, f32)> = Vec::with_capacity(segs.len());
    if tight {
        // No gaps: each block is `files` pitches wide and starts where the
        // one before it ends, so the outer files of two neighbours stand
        // half of each one's pitch from their shared edge. The whole run
        // is centred on the drag's midpoint.
        let mut run = 0.0;
        for &(g, _) in &segs {
            let gd = &groups.list[g];
            let share = len * gd.count as f32 / total as f32;
            let pitch = gd.chosen_spacing().pitch(gd.kind);
            let files = ((share / pitch.x).round() as u32).clamp(1, gd.count as u32);
            let width = files as f32 * pitch.x;
            blocks.push((g, files, run + width * 0.5));
            run += width;
        }
        let shift = (len - run) * 0.5;
        for block in &mut blocks {
            block.2 += shift;
        }
    } else {
        // Each block is centred in its share, LINE_REG_GAP and the
        // rounding's leftover between it and the next.
        let mut off = 0.0;
        for &(g, _) in &segs {
            let gd = &groups.list[g];
            let share = len * gd.count as f32 / total as f32;
            let pitch = gd.chosen_spacing().pitch(gd.kind);
            let files = (((share - LINE_REG_GAP) / pitch.x).floor() as u32)
                .clamp(1, gd.count as u32);
            blocks.push((g, files, off + share * 0.5));
            off += share;
        }
    }
    let mut placements = Vec::with_capacity(blocks.len());
    for (g, files, centre) in blocks {
        let gd = &groups.list[g];
        let pitch = gd.chosen_spacing().pitch(gd.kind);
        let ranks = (gd.count as u32).div_ceil(files);
        // Front rank ON the drawn line; the block center sits behind it.
        let line_pos = a + dir * centre;
        let anchor = line_pos - fwd * ((ranks - 1) as f32 * 0.5 * pitch.y);
        placements.push(LinePlacement { g, anchor, facing, files, lane: false, walk: None });
    }
    placements
}

/// One regiment of a line order: the block re-dressed `files` wide
/// facing `facing`, its centre marching to `anchor`. Shared by the drag
/// order and a setup file's `line` order (battle_setup.rs).
pub fn line_place(gd: &mut GroupData, anchor: Vec2, facing: f32, files: u32) {
    gd.facing = facing;
    gd.files = files;
    gd.shape = FormShape::Rect;
    gd.order = Some(Order::Move(anchor));
    gd.auto_order = false;
    gd.reform = true;
    // A plain line order leaves the walk; a lane order sets its own lane
    // fields right after this (`apply_line_order`).
    gd.lane.clear();
}

/// One line of the order log: every order the player gives, with the
/// game clock, the regiment and what it was told, in a form that
/// turns back into a setup file's timed orders, so a play can be rerun
/// from its log. The play log keeps it in `orders.log` (play_log.rs).
pub fn log_order(t: f32, g: usize, gd: &GroupData, what: &str) {
    let line = format!("[order] t={t:.1}s g{g} ({}, {} men): {what}", crate::unit_types::kind_name(gd.kind), gd.count);
    info!("{line}");
    crate::play_log::order_line(&line);
}

/// An order onto the wall that got none, for want of free spots: the
/// clock, the regiments, where the order was and the men and free spots
/// (`no_room_why`), in the output and in the play log.
pub fn log_no_room(t: f32, selected: &[usize], what: &str, why: &str) {
    let gs: Vec<String> = selected.iter().map(|g| format!("g{g}")).collect();
    let line = format!("no room on the lane: t={t:.1}s {} got no order: {what}: {why}", gs.join(" "));
    info!("{line}");
    crate::play_log::order_line(&line);
}

/// Lay `picked` regiments on a lane from `a` toward `b` (a click is
/// `a == b`), each in the walk's free spots (`take_spots`): the first from
/// the order's point, along the drag or about the click, each one after it
/// from where the one before it ends along the drag. A spot is free where
/// none of the team's other regiments on the walk (`walk_taken`) nor one
/// laid before it in the same order has a spot nearer than two men's
/// bodies. Nobody else's spots change. A regiment the walk has too few
/// free spots for gets no placement and keeps the order it had.
fn lane_layout(groups: &Groups, lane: &Lane, picked: &[usize], a: Vec2, b: Vec2) -> Vec<LinePlacement> {
    let from = if a == b { LaneFrom::Click } else { LaneFrom::Drag };
    lane_layout_noted(groups, lane, picked, a, b, from, &mut Vec::new())
}

/// Regiment `g` ordered onto the walk at `from` as a drag that starts
/// there and runs straight across the walk gives it: no length along the
/// walk, so the block's fewest files from `from` on eastward
/// (`lane_layout`). The scenes' orders onto the walk lay their blocks so.
/// Off the walk, a click at `from` (`click_order`). Returns whether the
/// regiment was ordered.
pub(crate) fn walk_order_from(groups: &mut Groups, terrain: &Terrain, g: usize, from: Vec2) -> bool {
    let Some(lane) = lane_at(terrain, from) else {
        return click_order(groups, terrain, &[g], from);
    };
    if groups.list[g].count == 0 || groups.list[g].state.is_broken() {
        return false;
    }
    let layout = lane_layout_noted(groups, &lane, &[g], from, from, LaneFrom::Drag, &mut Vec::new());
    if layout.is_empty() {
        return false;
    }
    apply_line_order(groups, layout, from, from);
    true
}

/// How an order onto the lane lays its first regiment.
#[derive(Clone, Copy, PartialEq)]
enum LaneFrom {
    /// From the order's point along the drag.
    Drag,
    /// About the order's point.
    Click,
}

/// Why an order onto the walk at `a` (to `b`; a click is `a == b`) gives
/// `selected` no placement: for each regiment left without one, its men
/// and the free spots the walk has for it. Empty off the walk.
pub fn no_room_why(groups: &Groups, terrain: &Terrain, selected: &[usize], a: Vec2, b: Vec2) -> String {
    let Some(lane) = lane_at(terrain, a).or_else(|| lane_at(terrain, b)) else { return String::new() };
    let picked: Vec<usize> = selected.iter().copied().filter(|&g| groups.list[g].count > 0 && !groups.list[g].state.is_broken()).collect();
    if picked.is_empty() {
        return String::new();
    }
    let mut notes = Vec::new();
    let from = if a == b { LaneFrom::Click } else { LaneFrom::Drag };
    lane_layout_noted(groups, &lane, &picked, a, b, from, &mut notes);
    notes.join("; ")
}

/// `lane_layout`, its first regiment laid as `from` gives, with the reason
/// each regiment it leaves without a placement got none in `notes`.
fn lane_layout_noted(groups: &Groups, lane: &Lane, picked: &[usize], a: Vec2, b: Vec2, from: LaneFrom, notes: &mut Vec<String>) -> Vec<LinePlacement> {
    use crate::town_layout::lane_u;
    let mut taken = SpotsTaken::new(walk_taken(groups, lane, groups.list[picked[0]].team, picked));
    let dir = if b.x >= a.x { 1.0 } else { -1.0 };
    let mut segs: Vec<(usize, f32)> = picked.iter().map(|&g| (g, groups.list[g].centroid.x * dir)).collect();
    segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));
    let len = (lane_u(b.x) - lane_u(a.x)).abs();
    let total: usize = picked.iter().map(|&g| groups.list[g].count).sum();
    let mut cursor = lane_u(a.x);
    let mut placements: Vec<LinePlacement> = Vec::with_capacity(segs.len());
    for (g, _) in segs {
        let gd = &groups.list[g];
        let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
        let share = len * gd.count as f32 / total as f32;
        // The drag widens the block from its deepest at once: each file's
        // pitch of drag adds a file to the fewest the walk's rows allow.
        let extra = (share / pitch.x).floor() as u32;
        let placed = if from == LaneFrom::Click && placements.is_empty() {
            kept_spots(gd, &taken, cursor).map_or_else(|| take_spots(lane, gd, &taken, Take::About(cursor)), Ok)
        } else {
            take_spots(lane, gd, &taken, Take::Drag { from: cursor, dir, extra })
        };
        match placed {
            Ok(Placed { walk, run }) => {
                cursor = if dir > 0.0 { run.1 + LINE_REG_GAP } else { run.0 - LINE_REG_GAP };
                taken.add(&walk);
                placements.push(LinePlacement { g, anchor: walk.at, facing: lane.facing(), files: walk.files, lane: true, walk: Some(walk) });
            }
            Err((free, men)) => notes.push(format!("g{g} has {men} men and the walk {free} free spots for them")),
        }
    }
    placements
}

/// The placement of regiment `g` standing or going to `at` on the lane
/// with no placement of its own (its order ended in a halt there, it was
/// sent there by a march, not a click, or its spacing changed): a click's
/// at `at` (`lane_layout`), so a regiment whose spots hold `at` keeps
/// them. Its anchor, files and spots; None where the walk has too few
/// free spots for it.
pub(crate) fn lane_fit(groups: &Groups, lane: &Lane, g: usize, at: Vec2) -> Option<(Vec2, u32, crate::formation::WalkSpots)> {
    let p = lane_layout_noted(groups, lane, &[g], at, at, LaneFrom::Click, &mut Vec::new()).pop()?;
    Some((p.anchor, p.files, p.walk?))
}

/// One regiment's spots laid on the walk by `take_spots`, and its run:
/// the stretch along the lane (`lane_u`) of its outer spots less and plus
/// half a body.
struct Placed {
    walk: crate::formation::WalkSpots,
    run: (f32, f32),
}

/// How an order lays one regiment's spots on the walk (`take_spots`).
#[derive(Clone, Copy)]
enum Take {
    /// A drag from `from` (the lane's measure, `lane_u`) along `dir`, its
    /// block `extra` files wider than the walk's full depth needs.
    Drag { from: f32, dir: f32, extra: u32 },
    /// A click: about the point (the lane's measure) at the walk's full
    /// depth.
    About(f32),
}

/// The spots regiment `gd` holds on the walk, where a click at `c` (the
/// lane's measure) falls on its own stretch and every one of them is
/// still free (`SpotsTaken`): a regiment clicked again on itself keeps
/// them. None for a regiment with no spots or spots laid at another
/// spacing.
fn kept_spots(gd: &GroupData, taken: &SpotsTaken, c: f32) -> Option<Placed> {
    if !gd.lane.active {
        return None;
    }
    let w = gd.lane.walk.as_ref()?;
    if w.spacing != gd.chosen_spacing() || w.offs.is_empty() {
        return None;
    }
    let half = 0.5 * crate::sim::soldier::body_distance();
    let (lo, hi) = w.stretch();
    if c < lo - half || c > hi + half || !w.offs.iter().all(|&o| taken.free(w.at + o)) {
        return None;
    }
    Some(Placed { walk: w.clone(), run: (lo - half, hi + half) })
}

/// The spots of `gd`'s men on the walk for an order `how`. The block an
/// empty walk gives the order comes first: a drag's from its point along
/// the drag at the walk's full depth of rows and `extra` files more, a
/// click's about its point at full depth, kept inside the walk's ends
/// (`block_run`), its last rank as `slot_offsets` lays it. Where all its
/// spots are free (no other regiment's spot nearer than two men's bodies,
/// `SpotsTaken`), it takes them. Otherwise it takes the free spots of
/// that block's grid (its files' pitch, its rows from the walk's front,
/// every other row shifted half a file) over the block's stretch, the front
/// row first, then the next row back, and each row's from the middle of
/// the stretch outward. With fewer free spots there than men, the stretch
/// widens outward from both its ends, a file at a time on each side whose
/// next file has a free spot, so the spots join up; where neither side's
/// has one, to the nearest file with a free spot on either side, past
/// another regiment's full block. Returns its spots, laid about the
/// middle of their stretch and rows, in the order taken; or, where the
/// whole walk has fewer free spots than men, the free spots and the men.
fn take_spots(lane: &Lane, gd: &GroupData, taken: &SpotsTaken, how: Take) -> Result<Placed, (usize, usize)> {
    use crate::formation::{WalkSpots, lane_home};
    use crate::town_layout::{lane_u, lane_x};
    let ul = Lane { along: (lane_u(lane.along.0), lane_u(lane.along.1)), ..*lane };
    let spacing = gd.chosen_spacing();
    let pitch = crate::formation::lane_pitch(spacing, gd.kind);
    let stagger = crate::formation::lane_stagger(spacing, gd.kind);
    let body = crate::sim::soldier::body_distance();
    let n = gd.count as u32;
    let rows = rows_between(ul.across.1, ul.across.0, pitch.y);
    if n == 0 || rows == 0 {
        return Err((0, n as usize));
    }
    let width = |files: u32| (files - 1) as f32 * pitch.x + if n > files { stagger } else { 0.0 } + body;
    let shape = RunShape { n, pitch: pitch.y, width: &width };
    let block = match how {
        Take::Drag { from, dir, extra } => [extra, 0].into_iter().find_map(|e| block_run(&ul, from, false, dir, e, &shape)),
        Take::About(c) => block_run(&ul, c, true, 1.0, 0, &shape),
    };
    // A regiment longer than the walk at its full depth has the grid of the
    // longest block the walk holds, for the count of its free spots.
    let (files, run, front) = match block {
        Some(b) => b,
        None => {
            let most = ((ul.along.1 - ul.along.0 - body - stagger) / pitch.x).floor().max(0.0) as u32 + 1;
            (most, (ul.along.0, ul.along.0 + width(most)), ul.across.1)
        }
    };
    let ranks = n.div_ceil(files);
    let anchor = Vec2::new(lane_x((run.0 + run.1) * 0.5), front - (ranks - 1) as f32 * 0.5 * pitch.y);
    let fwd = facing_dir(lane.facing());
    let right = Vec2::new(fwd.y, -fwd.x);
    let ua = lane_u(anchor.x);
    let full = (files - 1) as f32 / 2.0;
    let half_depth = (ranks - 1) as f32 / 2.0;
    // Each row's shift along the walk, as `slot_offsets` lays the block:
    // every other rank half a file over, none in a block of one rank, whose
    // grid has its next row back half a file over from it.
    let staggered = ranks > 1;
    let shift = |r: u32| match (staggered, r % 2 == 1) {
        (true, true) => 0.5 * stagger,
        (true, false) => -0.5 * stagger,
        (false, true) => stagger,
        (false, false) => 0.0,
    };
    // The lane's measure of file 0's middle: every row's spots a quarter of
    // a file either side of their file's middle.
    let file_u0 = ua - full * pitch.x + if staggered { 0.0 } else { 0.5 * stagger };
    if block.is_some() {
        let slots = slot_offsets(n as usize, files as usize, pitch, stagger);
        let offs: Vec<Vec2> = slots.iter().map(|s| lane_home(anchor, right, fwd, *s)).collect();
        if offs.iter().all(|&o| taken.free(anchor + o)) {
            // In the order taken: rank by rank, each from its middle out.
            let mut order: Vec<usize> = Vec::with_capacity(offs.len());
            for r in 0..ranks {
                let mut idx: Vec<usize> = ((r * files) as usize..((r + 1) * files).min(n) as usize).collect();
                let row_shift = if staggered { shift(r) } else { 0.0 };
                let mid = |k: usize| (slots[k].x - row_shift).abs();
                idx.sort_by(|&a, &b| mid(a).total_cmp(&mid(b)).then(slots[a].x.total_cmp(&slots[b].x)));
                order.extend(idx);
            }
            let offs = order.into_iter().map(|k| offs[k]).collect();
            return Ok(Placed { walk: WalkSpots::new(anchor, offs, file_u0, spacing, gd.kind), run });
        }
    }
    // The grid: file c of row r, the block's first file 0.
    let slot = |c: i32, r: u32| Vec2::new((c as f32 - full) * pitch.x + shift(r), (half_depth - r as f32) * pitch.y);
    let u_of = |c: i32, r: u32| ua + slot(c, r).x;
    let (lo_ok, hi_ok) = (ul.along.0 + 0.5 * body - 0.01, ul.along.1 - 0.5 * body + 0.01);
    let cmin = ((lo_ok - ua) / pitch.x + full).floor() as i32 - 2;
    let cmax = ((hi_ok - ua) / pitch.x + full).ceil() as i32 + 2;
    let cols = (cmax - cmin + 1) as usize;
    let col = |c: i32| (c - cmin) as usize;
    let nr = rows as usize;
    // Which of each file's rows is free.
    let mut free = vec![false; cols * nr];
    let mut col_free = vec![0u32; cols];
    for c in cmin..=cmax {
        for r in 0..rows {
            let u = u_of(c, r);
            if u >= lo_ok && u <= hi_ok && taken.free(anchor + lane_home(anchor, right, fwd, slot(c, r))) {
                free[col(c) * nr + r as usize] = true;
                col_free[col(c)] += 1;
            }
        }
    }
    let all: u32 = col_free.iter().sum();
    if all < n {
        return Err((all as usize, n as usize));
    }
    let (mut lo, mut hi) = (0i32.clamp(cmin, cmax), (files as i32 - 1).clamp(cmin, cmax));
    let mut count: u32 = (lo..=hi).map(|c| col_free[col(c)]).sum();
    while count < n {
        let west = lo > cmin && col_free[col(lo - 1)] > 0;
        let east = hi < cmax && col_free[col(hi + 1)] > 0;
        if west {
            lo -= 1;
            count += col_free[col(lo)];
        }
        if east {
            hi += 1;
            count += col_free[col(hi)];
        }
        if west || east {
            continue;
        }
        // Neither next file has a free spot: on to the nearest that has,
        // past the files between.
        let w = (cmin..lo).rev().find(|&c| col_free[col(c)] > 0);
        let e = (hi + 1..=cmax).find(|&c| col_free[col(c)] > 0);
        match (w, e) {
            (Some(w), Some(e)) if lo - w <= e - hi => lo = w,
            (Some(w), None) => lo = w,
            (_, Some(e)) => hi = e,
            (None, None) => break,
        }
        count = (lo..=hi).map(|c| col_free[col(c)]).sum();
    }
    // The front row first, each row's spots from the stretch's middle out.
    let mid = 0.5 * (lo + hi) as f32;
    let mut picked: Vec<(i32, u32)> = Vec::with_capacity(n as usize);
    for r in 0..rows {
        let mut row: Vec<i32> = (lo..=hi).filter(|&c| free[col(c) * nr + r as usize]).collect();
        row.sort_by(|&a, &b| (a as f32 - mid).abs().total_cmp(&(b as f32 - mid).abs()).then(a.cmp(&b)));
        let left = (n as usize).saturating_sub(picked.len());
        picked.extend(row.into_iter().take(left).map(|c| (c, r)));
    }
    // Laid about the middle of their stretch along the walk and their rows.
    let world: Vec<Vec2> = picked.iter().map(|&(c, r)| anchor + lane_home(anchor, right, fwd, slot(c, r))).collect();
    let (umin, umax) = picked.iter().map(|&(c, r)| u_of(c, r)).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), u| (a.min(u), b.max(u)));
    let (zmin, zmax) = world.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| (a.min(p.y), b.max(p.y)));
    let at = Vec2::new(lane_x(0.5 * (umin + umax)), 0.5 * (zmin + zmax));
    let offs = world.into_iter().map(|p| p - at).collect();
    Ok(Placed { walk: WalkSpots::new(at, offs, file_u0, spacing, gd.kind), run: (umin - 0.5 * body, umax + 0.5 * body) })
}

/// The block an empty lane gives `shape`'s men at the lane's full depth of
/// rows and `extra` files more (never more files than men): its run from
/// `start` along `dir`, or with `centred` about `start` as its middle,
/// moved back inside the lane where it would pass an end. None where the
/// lane has no row or the block is longer than the lane. Returns the
/// files, the run (its outer places less and plus half a body) and the
/// front rank's centre across the lane.
fn block_run(lane: &Lane, start: f32, centred: bool, dir: f32, extra: u32, shape: &RunShape) -> Option<(u32, (f32, f32), f32)> {
    let rows = rows_between(lane.across.1, lane.across.0, shape.pitch);
    if rows == 0 {
        return None;
    }
    let files = (shape.n.div_ceil(rows) + extra).min(shape.n).max(1);
    let w = (shape.width)(files);
    if w > lane.along.1 - lane.along.0 + 0.01 {
        return None;
    }
    let mut run = if centred {
        (start - 0.5 * w, start + 0.5 * w)
    } else if dir > 0.0 {
        (start, start + w)
    } else {
        (start - w, start)
    };
    if run.1 > lane.along.1 {
        run = (lane.along.1 - w, lane.along.1);
    }
    if run.0 < lane.along.0 {
        run = (lane.along.0, lane.along.0 + w);
    }
    Some((files, run, lane.across.1))
}

/// The block a lane run is laid for: `n` men, ranks `pitch` deep, and
/// the run's width at a number of files.
struct RunShape<'a> {
    n: u32,
    pitch: f32,
    width: &'a dyn Fn(u32) -> f32,
}

/// How many ranks `pitch` apart stand with the front rank's centre at
/// `front` and none behind `rear`. The margins, a tenth of a millimetre
/// and a ten-thousandth of a rank, keep a rank whose centre falls on the
/// rear edge from being rounded away: at FL_BODY=1.4 the walk gives a
/// man's centre 4.6 m, which a shieldwall's five ranks 1.15 m apart fill
/// exactly. At the default body every spacing's depth is a hundredth of a
/// rank or more from a whole number of ranks, and the margins change
/// nothing.
fn rows_between(front: f32, rear: f32, pitch: f32) -> u32 {
    if front < rear - 1e-4 { 0 } else { ((front - rear) / pitch + 1e-4).floor() as u32 + 1 }
}

/// The spots on the walk the team's regiments hold (world points, by x),
/// for the free test: a spot is free where none of them is nearer than
/// two men's bodies, half a body each (`ready_body`).
struct SpotsTaken {
    at: Vec<Vec2>,
    need: f32,
}

impl SpotsTaken {
    fn new(mut at: Vec<Vec2>) -> Self {
        at.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        Self { at, need: crate::sim::soldier::ready_body() }
    }

    fn free(&self, p: Vec2) -> bool {
        let from = self.at.partition_point(|q| q.x < p.x - self.need);
        self.at[from..].iter().take_while(|q| q.x <= p.x + self.need).all(|q| q.distance(p) >= self.need - 1e-4)
    }

    fn add(&mut self, w: &crate::formation::WalkSpots) {
        self.at.extend(w.offs.iter().map(|&o| w.at + o));
        self.at.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    }
}

/// The spots on the lane (world points) the team's regiments other than
/// `skip` hold or are going to: each one's whose order's point, or its
/// anchor without an order, is on the lane, and a regiment of the lane's
/// that was told to attack, for as long as its men are still on it
/// (archers shooting from the wall keep their spots). A regiment's spots
/// are its own (`GroupData::walk`) where it has them at its spacing,
/// else its block's places as its slots lay them about that point.
fn walk_taken(groups: &Groups, lane: &Lane, team: u8, skip: &[usize]) -> Vec<Vec2> {
    let mut out = Vec::new();
    for (g, gd) in groups.list.iter().enumerate() {
        if gd.team != team
            || gd.count == 0
            || gd.state.is_broken()
            || skip.contains(&g)
            || gd.shape != FormShape::Rect
            || gd.garrison.is_some()
        {
            continue;
        }
        let at = match gd.order {
            Some(Order::Move(p)) => p,
            Some(Order::Attack(_)) if gd.lane.active && lane.contains(gd.centroid) => gd.anchor,
            Some(Order::Attack(_)) => continue,
            None => gd.anchor,
        };
        if !lane.contains(at) {
            continue;
        }
        if let Some(w) = gd.lane.walk.as_ref().filter(|w| w.spacing == gd.chosen_spacing()) {
            out.extend(w.offs.iter().map(|&o| w.at + o));
            continue;
        }
        let files = if gd.files == 0 { crate::formation::default_files(gd.count) } else { gd.files };
        let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
        let stagger = crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind);
        let fwd = facing_dir(gd.facing);
        let right = Vec2::new(fwd.y, -fwd.x);
        out.extend(slot_offsets(gd.count, files as usize, pitch, stagger).into_iter().map(|s| at + crate::formation::lane_home(at, right, fwd, s)));
    }
    out
}

fn apply_line_order(groups: &mut Groups, layout: Vec<LinePlacement>, a: Vec2, b: Vec2) {
    let n = layout.len();
    let facing = layout.first().map(|p| p.facing).unwrap_or(0.0);
    let lane = layout.first().is_some_and(|p| p.lane);
    for p in layout {
        let gd = &mut groups.list[p.g];
        line_place(gd, p.anchor, p.facing, p.files);
        gd.lane.active = p.lane;
        gd.lane.walk = p.walk;
        // Coming onto the lane from off it: the men take their places as
        // they arrive. Already on it, they keep their order as any
        // reform does.
        gd.lane.fill = (p.lane && (gd.centroid.y - p.anchor.y).abs() > 3.0).then_some(LaneFill::Fresh);
    }
    info!(
        "{} order: {n} regiments across {:.0} m, facing {facing:.2} rad",
        if lane { "lane" } else { "line" },
        a.distance(b),
    );
}

/// Drive the full drag-order path programmatically (the FL_TEST_FORM
/// script uses this — one code path for the mouse and the test). No
/// camera here: facing falls back to the enemy-side rule.
/// Returns whether any regiment was ordered.
pub fn line_order(groups: &mut Groups, terrain: &Terrain, selected: &[usize], a: Vec2, b: Vec2) -> bool {
    let layout = line_layout(groups, terrain, selected, a, b, Vec2::ZERO, false);
    let given = !layout.is_empty();
    if given {
        apply_line_order(groups, layout, a, b);
    }
    given
}

// ── Deployment placement ──
//
// Same RMB press/drag/release gestures as battle orders, but while the
// Deployment flag is up the release TELEPORTS regiments instead of
// issuing movement orders (TW deployment is instant placement), and
// everything is clamped into the player's deployment zone.

/// The player's (team 0) deployment strip: their side of the no-man's
/// land, inside the same margins the spawner keeps. Returned as
/// (min, max) corners in ground coordinates.
fn deploy_zone(terrain: &Terrain, open_sides: bool) -> (Vec2, Vec2) {
    let (centre, gap) = crate::regiments::army_lines(terrain.kind);
    let (mut lo, mut hi) = deploy_zone_for(terrain, gap);
    hi.y += centre;
    // The defender of a wall deploys on it: the zone runs to the wall's
    // outer face, so its walk is in it.
    if terrain.kind.has_wall() {
        hi.y = hi.y.max(crate::town_layout::WALL_Z + crate::town_layout::WALL_HALF);
    }
    // A setup with open sides (the demo battle) deploys out to the map's
    // sides, so a line can close the corridors past its ends.
    if open_sides {
        lo.x = terrain.min().x + crate::battle_setup::OPEN_SIDE_MARGIN;
        hi.x = terrain.max().x - crate::battle_setup::OPEN_SIDE_MARGIN;
    }
    (lo, hi)
}

/// `deploy_zone` with the army gap given. The enemy deploys in its
/// mirror across z = 0; the grassland plants keep clear of both.
pub(crate) fn deploy_zone_for(terrain: &Terrain, army_gap: f32) -> (Vec2, Vec2) {
    use crate::regiments::{EDGE_MARGIN, SIDE_MARGIN};
    (
        Vec2::new(terrain.min().x + SIDE_MARGIN, terrain.min().y + EDGE_MARGIN),
        Vec2::new(terrain.max().x - SIDE_MARGIN, -army_gap * 0.5),
    )
}

/// Clamp an anchor so the block stays inside the zone; a block deeper or
/// wider than the zone itself sits centered on the tight axis.
/// The anchor a block of half extents `he` may be deployed at nearest
/// `anchor`: inside the deployment zone, and on a map with blocked
/// ground, wholly on open ground (the nearest such spot within 300 m,
/// else the zone clamp alone).
fn clamp_anchor(anchor: Vec2, he: Vec2, terrain: &Terrain, nav: Option<&crate::nav::NavGrid>, open_sides: bool) -> Vec2 {
    let (lo, hi) = deploy_zone(terrain, open_sides);
    let axis = |v: f32, lo: f32, hi: f32| {
        if lo > hi { (lo + hi) * 0.5 } else { v.clamp(lo, hi) }
    };
    let in_zone = |a: Vec2| {
        Vec2::new(
            axis(a.x, lo.x + he.x, hi.x - he.x),
            axis(a.y, lo.y + he.y, hi.y - he.y),
        )
    };
    let a = in_zone(anchor);
    match nav {
        Some(nav) if !nav.footprint_clear(a, he) => nav
            .nearest_footprint(a, he, 300.0, |p| in_zone(p) == p)
            .unwrap_or(a),
        _ => a,
    }
}

/// Clamp a drag layout into the zone IN THE PREVIEW, so the green slots
/// always show exactly where the men will stand (TW behavior: a drag
/// outside the zone slides along its edge).
fn clamp_layout_to_zone(
    groups: &Groups,
    layout: &mut [LinePlacement],
    terrain: &Terrain,
    nav: Option<&crate::nav::NavGrid>,
    open_sides: bool,
) {
    for p in layout {
        let gd = &groups.list[p.g];
        if p.lane {
            // A lane's run is on the walk's own spots already
            // (`lane_layout`), which the route grid's coarse cells do not
            // see: only the zone can move it, and moved it is a block on
            // the ground.
            let (lo, hi) = deploy_zone(terrain, open_sides);
            if p.walk.as_ref().is_none_or(|w| w.offs.iter().all(|&o| {
                let q = w.at + o;
                q.x >= lo.x && q.x <= hi.x && q.y >= lo.y && q.y <= hi.y
            })) {
                continue;
            }
            p.lane = false;
            p.walk = None;
        }
        let he = crate::formation::block_half_extents(gd, p.files, p.facing, false);
        p.anchor = clamp_anchor(p.anchor, he, terrain, nav, open_sides);
    }
}

/// Deployment drag release, or a click on a lane: place the line by
/// teleport.
fn deploy_place_line(
    groups: &mut Groups,
    units: &mut Units,
    terrain: &Terrain,
    layout: Vec<LinePlacement>,
) {
    let n = layout.len();
    for p in layout {
        let gd = &mut groups.list[p.g];
        gd.anchor = p.anchor;
        gd.facing = p.facing;
        gd.files = p.files;
        gd.shape = FormShape::Rect;
        gd.order = None;
        gd.auto_order = false;
        gd.lane.active = p.lane;
        gd.lane.walk = p.walk;
        crate::formation::snap_to_slots(units, terrain, p.g as u32, gd);
    }
    info!("deployment: placed {n} regiments");
}

/// Deployment click: arrangement-preserving group teleport (the deploy
/// twin of `order_regiments` — same centroid translation, no marching,
/// facing kept). `picked` is the controllable selection
/// (`Selection::picked_controllable`).
fn deploy_move(
    groups: &mut Groups,
    units: &mut Units,
    terrain: &Terrain,
    nav: Option<&crate::nav::NavGrid>,
    picked: &[usize],
    target: Vec2,
    open_sides: bool,
) {
    if picked.is_empty() {
        return;
    }
    let centroid: Vec2 =
        picked.iter().map(|&g| groups.list[g].centroid).sum::<Vec2>() / picked.len() as f32;
    for &g in picked {
        let gd = &mut groups.list[g];
        let he = crate::formation::block_half_extents(gd, gd.files, gd.facing, false);
        gd.anchor = clamp_anchor(target + (gd.centroid - centroid), he, terrain, nav, open_sides);
        gd.order = None;
        gd.auto_order = false;
        gd.lane.clear();
        crate::formation::snap_to_slots(units, terrain, g as u32, gd);
    }
    info!("deployment: moved {} regiments", picked.len());
}

/// The deployment zone, drawn as terrain-following gizmo lines: gold
/// boundary toward the enemy, dimmer side and back edges.
fn draw_deploy_zone(terrain: Res<Terrain>, deploy: Res<crate::game_state::Deployment>, mut gizmos: Gizmos) {
    let (lo, hi) = deploy_zone(&terrain, deploy.open_sides);
    let gold = Color::srgba(0.95, 0.80, 0.30, 0.9);
    let dim = Color::srgba(0.95, 0.80, 0.30, 0.35);
    let lift = |q: Vec2| Vec3::new(q.x, terrain.height_at(q.x, q.y) + 0.5, q.y);
    let mut ground_line = |a: Vec2, b: Vec2, col: Color| {
        let steps = (a.distance(b) / 8.0).ceil().max(1.0) as usize;
        let mut prev = lift(a);
        for s in 1..=steps {
            let p = lift(a.lerp(b, s as f32 / steps as f32));
            gizmos.line(prev, p, col);
            prev = p;
        }
    };
    // Front (facing the enemy), then sides and back.
    ground_line(Vec2::new(lo.x, hi.y), Vec2::new(hi.x, hi.y), gold);
    ground_line(Vec2::new(lo.x, lo.y), Vec2::new(lo.x, hi.y), dim);
    ground_line(Vec2::new(hi.x, lo.y), Vec2::new(hi.x, hi.y), dim);
    ground_line(Vec2::new(lo.x, lo.y), Vec2::new(hi.x, lo.y), dim);
}

/// RMB order issuing: press -> (optional drag with live preview) ->
/// release. A short click keeps the classic behavior (attack the regiment
/// under the cursor, else arrangement-preserving group move); a drag
/// beyond ORDER_DRAG_MIN paints the new front line.
#[allow(clippy::too_many_arguments)] // bevy system params
fn issue_order(
    buttons: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform)>,
    terrain: Res<Terrain>,
    mut groups: ResMut<Groups>,
    mut units: ResMut<Units>,
    selection: Res<Selection>,
    mut drag: ResMut<OrderDrag>,
    deploy: Res<crate::game_state::Deployment>,
    mut cues: MessageWriter<crate::audio::UiCue>,
    ui: Query<&Interaction>,
    routes: Res<crate::sim::route::Routes>,
    time: Res<Time>,
) {
    if selection.count_units == 0 {
        drag.start = None;
        drag.start_hit = None;
        drag.active = false;
        drag.layout.clear();
        return;
    }
    let Ok(window) = window.single() else { return };
    let Ok((camera, cam_tf)) = camera.single() else {
        return;
    };
    let ground = cursor_ground_point(window, camera, cam_tf, &terrain);
    let selected: Vec<usize> = selection
        .regiments
        .iter()
        .enumerate()
        .filter(|(_, s)| **s)
        .map(|(g, _)| g)
        .collect();

    // An order press must start on the map: a right-click on the HUD
    // (card bar, control panel) never falls through to the terrain
    // behind it. A drag that STARTED on the map may pass over the HUD.
    if buttons.just_pressed(MouseButton::Right)
        && !crate::unit_cards::pointer_over_ui(ui.iter())
    {
        // The press is where the ray meets the map, the models' stone
        // included: a press on the walk seen from the side is on the walk,
        // not on the ground behind the wall. A press on a tower's roof or
        // face gives no order, the towers being their garrisons'
        // (garrison.rs), unless an enemy garrison holds it: that one is
        // attacked.
        let hit = crate::selection::cursor_hit(window, camera, cam_tf, &terrain);
        let on_tower = hit.is_some_and(|h| tower_pick(&terrain, h).is_some());
        let enemy = if deploy.active { None } else { hit.and_then(|h| enemy_regiment_at(&groups, &terrain, h)) };
        (drag.start, drag.start_hit) = if on_tower && enemy.is_none() { (None, None) } else { (hit.map(|h| h.xz()).or(ground), hit) };
        drag.active = false;
        drag.layout.clear();
    }
    // A drag that began on the walk follows the walk's stone; any other
    // follows the ground, so a line drawn on the ground does not jump
    // onto a roof the cursor passes over.
    let cur = if drag.start.is_some_and(|start| lane_at(&terrain, start).is_some()) {
        crate::selection::cursor_hit(window, camera, cam_tf, &terrain).map(|h| h.xz()).or(ground)
    } else {
        ground
    };
    if buttons.pressed(MouseButton::Right)
        && let (Some(start), Some(cur)) = (drag.start, cur)
    {
        drag.cur = cur;
        // A press on a tower is its garrison's: no line is drawn from it.
        let on_tower = drag.start_hit.is_some_and(|h| tower_pick(&terrain, h).is_some());
        if !drag.active && !on_tower && start.distance(cur) >= ORDER_DRAG_MIN {
            drag.active = true;
        }
        if drag.active {
            // M2TW drag-hand facing: project the drag onto the camera's
            // ground axes; a rightward drag on screen faces the camera's
            // forward side (away from the viewer), leftward faces back.
            let cam_fwd = cam_tf.forward();
            let cam_right = cam_tf.right();
            let fwd_g = Vec2::new(cam_fwd.x, cam_fwd.z).normalize_or_zero();
            let right_g = Vec2::new(cam_right.x, cam_right.z).normalize_or_zero();
            let hand = (cur - start).dot(right_g);
            let face_hint = fwd_g * if hand >= 0.0 { 1.0 } else { -1.0 };
            // Ctrl held: the blocks stand with no gap between them. Read
            // every frame, so the preview follows the key and the release
            // applies the layout last shown.
            let tight = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
            drag.layout = line_layout(&groups, &terrain, &selected, start, cur, face_hint, tight);
            if deploy.active {
                clamp_layout_to_zone(&groups, &mut drag.layout, &terrain, routes.grid(), deploy.open_sides);
            }
        }
    }
    if !buttons.just_released(MouseButton::Right) {
        return;
    }
    let Some(start) = drag.start.take() else { return };
    // The press with its height: the map's own where the ray gave none.
    let start_hit = drag.start_hit.take().unwrap_or_else(|| Vec3::new(start.x, terrain.height_at(start.x, start.y), start.y));
    let t = time.elapsed_secs();

    if drag.active {
        drag_release(&mut groups, &mut units, &terrain, &mut drag, &selected, deploy.active, start, &mut cues, t);
    } else {
        click_release(&mut groups, &mut units, &terrain, &routes, &selection, &selected, &deploy, start_hit, &mut cues, t);
    }
    drag.active = false;
    drag.layout.clear();
}

/// A drag let go: its line laid out as the preview showed it.
#[allow(clippy::too_many_arguments)]
#[inline]
fn drag_release(
    groups: &mut Groups,
    units: &mut Units,
    terrain: &Terrain,
    drag: &mut OrderDrag,
    selected: &[usize],
    deploy_active: bool,
    start: Vec2,
    cues: &mut MessageWriter<crate::audio::UiCue>,
    t: f32,
) {
    let layout = std::mem::take(&mut drag.layout);
    // The regiments of the selection the drag placed nowhere: a lane
    // with no room for them. They keep the orders they had.
    let unplaced = selected
        .iter()
        .filter(|&&g| {
            let gd = &groups.list[g];
            gd.count > 0 && !gd.state.is_broken() && !layout.iter().any(|p| p.g == g)
        })
        .count();
    if unplaced > 0 {
        let gs: Vec<usize> = selected.iter().copied().filter(|&g| !layout.iter().any(|p| p.g == g)).collect();
        let why = no_room_why(groups, terrain, selected, start, drag.cur);
        log_no_room(t, &gs, &format!("drag from ({:.1}, {:.1}) to ({:.1}, {:.1}), {unplaced} of {} regiments", start.x, start.y, drag.cur.x, drag.cur.y, selected.len()), &why);
    }
    if layout.is_empty() {
        // Nobody placed: no order, and never a click's order instead.
    } else if deploy_active {
        deploy_place_line(groups, units, terrain, layout);
        cues.write(crate::audio::UiCue::Deploy);
    } else {
        for p in &layout {
            let what = format!(
                "line to ({:.1}, {:.1}) facing {:.3} files {}",
                p.anchor.x, p.anchor.y, p.facing, p.files
            );
            log_order(t, p.g, &groups.list[p.g], &what);
        }
        apply_line_order(groups, layout, start, drag.cur);
        cues.write(crate::audio::UiCue::Move);
    }
}

/// A click let go at `hit`, where the press met the map: a placement
/// while deploying, an attack on the enemy regiment there on the hit's
/// level (`enemy_regiment_at`), or a move.
#[allow(clippy::too_many_arguments)]
#[inline]
fn click_release(
    groups: &mut Groups,
    units: &mut Units,
    terrain: &Terrain,
    routes: &crate::sim::route::Routes,
    selection: &Selection,
    selected: &[usize],
    deploy: &crate::game_state::Deployment,
    hit: Vec3,
    cues: &mut MessageWriter<crate::audio::UiCue>,
    t: f32,
) {
    let start = hit.xz();
    if deploy.active {
        // No attack targets while deploying: every click is a placement,
        // on a lane the lane's places about the click, as in battle
        // (`click_order`).
        let picked: Vec<usize> = selection.picked_controllable(groups).collect();
        if lane_at(terrain, start).is_some() {
            let mut layout = line_layout(groups, terrain, &picked, start, start, Vec2::ZERO, false);
            clamp_layout_to_zone(groups, &mut layout, terrain, routes.grid(), deploy.open_sides);
            if layout.is_empty() {
                let why = no_room_why(groups, terrain, &picked, start, start);
                log_no_room(t, &picked, &format!("deployment click at ({:.1}, {:.1})", start.x, start.y), &why);
                return;
            }
            deploy_place_line(groups, units, terrain, layout);
        } else {
            deploy_move(groups, units, terrain, routes.grid(), &picked, start, deploy.open_sides);
        }
        cues.write(crate::audio::UiCue::Deploy);
    } else if let Some(e) = enemy_regiment_at(groups, terrain, hit) {
        attack_regiments(groups, selected, e);
        cues.write(crate::audio::UiCue::Attack);
        info!(
            "{} regiments ({} units) ATTACK regiment {e}",
            selected.len(),
            selection.count_units,
        );
        for &g in selected {
            let gd = &groups.list[g];
            if gd.order == Some(Order::Attack(e)) && !gd.state.is_broken() {
                log_order(t, g, gd, &format!("attack g{e}"));
            }
        }
    } else if !click_order(groups, terrain, selected, start) {
        let why = no_room_why(groups, terrain, selected, start, start);
        log_no_room(t, selected, &format!("click at ({:.1}, {:.1})", start.x, start.y), &why);
    } else {
        cues.write(crate::audio::UiCue::Move);
        info!(
            "{} regiments ({} units) move to ({:.0}, {:.0})",
            selected.len(),
            selection.count_units,
            start.x,
            start.y
        );
        // Each regiment's own destination (the click translated by its
        // offset from the selection's centre) and the facing it took.
        for &g in selected {
            let gd = &groups.list[g];
            if let Some(Order::Move(d)) = gd.order
                && !gd.state.is_broken()
            {
                log_order(t, g, gd, &format!("move to ({:.1}, {:.1}) facing {:.3}", d.x, d.y, gd.facing));
            }
        }
    }
}

/// Placement preview while a formation drag is in flight: the drawn line
/// plus a soft green marker per soldier slot (block outlines above the
/// gizmo budget), so the player can tune width and facing before letting
/// go. Player-facing UI, drawn with the debug-viz toggle on or off. On a lane
/// (`lane_layout`) the drawn line is left out: the runs are laid in the
/// lane's rows, not along the drag, and only the places show.
fn draw_order_preview(
    drag: Res<OrderDrag>,
    groups: Res<Groups>,
    terrain: Res<Terrain>,
    mut gizmos: Gizmos,
) {
    if !drag.active || drag.layout.is_empty() {
        return;
    }
    let start = drag.start.unwrap_or(drag.cur);
    let lift = |p: Vec2, up: f32| Vec3::new(p.x, terrain.height_at(p.x, p.y) + up, p.y);
    // The pleasant kind of green.
    let line_col = Color::srgba(0.75, 0.95, 0.6, 0.9);
    let slot_col = Color::srgba(0.55, 0.92, 0.62, 0.75);

    if !drag.layout.iter().any(|p| p.lane) {
        gizmos.line(lift(start, 0.4), lift(drag.cur, 0.4), line_col);
    }

    let total: usize = drag.layout.iter().map(|p| groups.list[p.g].count).sum();
    for p in &drag.layout {
        let gd = &groups.list[p.g];
        let fwd = facing_dir(p.facing);
        let right = Vec2::new(fwd.y, -fwd.x);
        let (pitch, stagger) = if p.lane {
            (
                crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind),
                crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind),
            )
        } else {
            (gd.chosen_spacing().pitch(gd.kind), 0.0)
        };
        let world = |off: Vec2| {
            if p.lane { p.anchor + crate::formation::lane_home(p.anchor, right, fwd, off) } else { p.anchor + right * off.x + fwd * off.y }
        };

        if let Some(w) = &p.walk {
            // The spots the release gives.
            for off in &w.offs {
                gizmos.circle(
                    Isometry3d::new(lift(w.at + *off, 0.25), Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                    crate::selection_rings::RADIUS,
                    slot_col,
                );
            }
        } else if total <= PREVIEW_CIRCLE_CAP {
            for off in slot_offsets(gd.count, p.files as usize, pitch, stagger) {
                gizmos.circle(
                    Isometry3d::new(
                        lift(world(off), 0.25),
                        Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                    ),
                    crate::selection_rings::RADIUS,
                    slot_col,
                );
            }
        } else {
            // Block outline: cheap stand-in when the selection is huge.
            let ranks = (gd.count as u32).div_ceil(p.files) as f32;
            let hw = p.files as f32 * pitch.x * 0.5;
            let hd = ranks * pitch.y * 0.5;
            let c = [
                world(Vec2::new(-hw, hd)),
                world(Vec2::new(hw, hd)),
                world(Vec2::new(hw, -hd)),
                world(Vec2::new(-hw, -hd)),
            ];
            for k in 0..4 {
                gizmos.line(lift(c[k], 0.3), lift(c[(k + 1) % 4], 0.3), slot_col);
            }
        }
        // Facing arrow off the front rank.
        let ranks = (gd.count as u32).div_ceil(p.files) as f32;
        let front = p.anchor + fwd * ((ranks - 1.0) * 0.5 * pitch.y + 1.2);
        gizmos.arrow(lift(front, 0.6), lift(front + fwd * 3.5, 0.6), line_col);
    }
}

/// Backspace = HALT the selection (TW keybind): drop orders and hold in
/// place (the anchor moves to the current centroid so the block stands
/// where it is). S stays camera pan.
fn halt_key(
    keys: Res<ButtonInput<KeyCode>>,
    selection: Res<Selection>,
    mut groups: ResMut<Groups>,
    time: Res<Time>,
) {
    if !keys.just_pressed(KeyCode::Backspace) {
        return;
    }
    halt_selected(&selection, &mut groups, time.elapsed_secs());
}

/// Halt one regiment: its order dropped, its anchor where its block
/// stands. Shared by `halt_selected` and a setup file's `halt` order.
pub fn halt_regiment(gd: &mut GroupData) {
    gd.halt();
}

/// Shared by the Backspace hotkey and the Halt button (unit_cards.rs);
/// `t` is the game clock for the order log.
pub fn halt_selected(selection: &Selection, groups: &mut Groups, t: f32) {
    if selection.count_units == 0 {
        return;
    }
    let mut halted = 0;
    for (g, sel) in selection.regiments.iter().enumerate() {
        let group = &mut groups.list[g];
        if *sel && group.count > 0 && !group.state.is_broken() {
            halt_regiment(group);
            log_order(t, g, group, &format!("halt at ({:.1}, {:.1})", group.anchor.x, group.anchor.y));
            halted += 1;
        }
    }
    if halted > 0 {
        info!("HALT: {halted} regiments hold");
    }
}

/// Order lifecycle. Move: ends on arrival — the order point becomes the
/// new anchor (holding is a standing order). Attack: never "arrives", it
/// ends when the target regiment is wiped (hold in place there). Uses the
/// centroid refreshed by the frontline pass each tick.
pub fn clear_arrived_orders(mut groups: ResMut<Groups>) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::ClearOrders);
    let counts: Vec<usize> = groups.list.iter().map(|g| g.count).collect();
    for (g, group) in groups.list.iter_mut().enumerate() {
        match group.order {
            Some(Order::Move(t)) => {
                if group.count > 0
                    && !group.engaged
                    && group.centroid.distance(t) < ARRIVE_CLEAR
                {
                    group.anchor = t;
                    group.order = None;
                    info!("regiment {g} arrived, holding");
                }
            }
            Some(Order::Attack(t)) if counts[t as usize] == 0 => {
                group.anchor = group.centroid;
                group.order = None;
                info!("regiment {g} attack target {t} destroyed, holding");
            }
            _ => {}
        }
    }
}

fn draw_order_gizmos(
    viz: Res<crate::sim::DebugViz>,
    groups: Res<Groups>,
    selection: Res<Selection>,
    terrain: Res<Terrain>,
    mut gizmos: Gizmos,
) {
    // Attack indicators are player-facing UI (not debug viz): a red marker
    // hangs over every regiment the selected regiments are attacking.
    let mut marked = vec![false; groups.list.len()];
    for (g, group) in groups.list.iter().enumerate() {
        if group.team == PLAYER_TEAM
            && selection.regiments.get(g).copied().unwrap_or(false)
            && let Some(Order::Attack(t)) = group.order
        {
            marked[t as usize] = true;
        }
    }
    for (t, m) in marked.iter().enumerate() {
        if !*m || groups.list[t].count == 0 {
            continue;
        }
        let c = groups.list[t].centroid;
        // Over its men's floor (`GroupData::floor`) on a map with the wall.
        let floor = if terrain.fine().is_some() { groups.list[t].floor } else { terrain.height_at(c.x, c.y) };
        let top = Vec3::new(c.x, floor + 15.0, c.y);
        gizmos.arrow(top, top - Vec3::Y * 4.5, Color::srgb(1.0, 0.25, 0.2));
    }

    if !viz.0 {
        return;
    }
    // Move-order targets of the selected regiments (attack orders have
    // the marker above). Every regiment's would pile up on the map.
    for (g, group) in groups.list.iter().enumerate() {
        if !selection.regiments.get(g).copied().unwrap_or(false) {
            continue;
        }
        if let Some(Order::Move(t)) = group.order {
            let base = Vec3::new(t.x, terrain.height_at(t.x, t.y) + 0.5, t.y);
            let color = Color::srgb(0.4, 0.8, 1.0);
            gizmos.circle(
                Isometry3d::new(base, Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                3.0,
                color,
            );
            gizmos.line(base, base + Vec3::Y * 10.0, color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wall's walk as the game lays it, and a regiment of archers
    /// behind the wall.
    fn walk() -> Lane {
        crate::town_layout::walk_lane(0.5 * crate::sim::soldier::ready_body())
    }

    fn archers(men: usize, at: Vec2) -> GroupData {
        let mut gd = GroupData::new(0, crate::unit_types::KIND_ARCHER, at, men);
        gd.shape = FormShape::Rect;
        gd.files = crate::formation::default_files(men);
        gd.centroid = at;
        gd
    }

    /// The lane order as the drag gives it: the placements, applied.
    fn lane_order(groups: &mut Groups, lane: &Lane, g: usize, a: f32, b: f32) -> bool {
        let z = crate::town_layout::WALL_Z;
        let layout = lane_layout(groups, lane, &[g], Vec2::new(a, z), Vec2::new(b, z));
        let placed = !layout.is_empty();
        apply_line_order(groups, layout, Vec2::new(a, z), Vec2::new(b, z));
        placed
    }

    /// A regiment's run on the lane: its outer centres, the ranks' shift
    /// included, less and plus half a body, in the lane's measure along
    /// the walk, the drums its places skip left out (town_layout.rs
    /// `lane_u`).
    fn run_of(gd: &GroupData) -> (f32, f32) {
        let Some(Order::Move(at)) = gd.order else { panic!("no order") };
        run_at(gd, at)
    }

    /// `run_of` with the block's centre at `at`.
    fn run_at(gd: &GroupData, at: Vec2) -> (f32, f32) {
        let shift = if gd.count > gd.files as usize { crate::formation::stagger_of(gd) } else { 0.0 };
        let half = (gd.files - 1) as f32 * 0.5 * crate::formation::pitch_of(gd).x + 0.5 * shift + 0.5 * crate::sim::soldier::body_distance();
        let u = crate::town_layout::lane_u(at.x);
        (u - half, u + half)
    }

    /// The walk's lane in its own measure along the walk (`lane_u`).
    fn lane_measure(lane: &Lane) -> Lane {
        Lane { along: (crate::town_layout::lane_u(lane.along.0), crate::town_layout::lane_u(lane.along.1)), ..*lane }
    }

    /// Three regiments of 400 sent onto the walk one after the other: the
    /// first two fit, each whole on the lane and clear of the other; the
    /// third has no room, gets no order and stays what it was.
    #[test]
    fn a_regiment_the_lane_has_no_room_for_gets_no_order() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let mut groups = Groups { list: (0..3).map(|_| archers(400, behind)).collect() };
        assert!(lane_order(&mut groups, &lane, 0, 100.0, 108.0));
        assert!(lane_order(&mut groups, &lane, 1, -39.3, -77.3));
        // The runs are in the lane's measure: the drums their places skip
        // are left out of the walk's length too.
        let ul = lane_measure(&lane);
        let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
        for run in [a, b] {
            assert!(run.0 >= ul.along.0 - 0.01 && run.1 <= ul.along.1 + 0.01, "the run {run:?} is on the lane");
        }
        assert!(b.1 + LINE_REG_GAP <= a.0 + 0.01, "the runs {b:?} and {a:?} are clear of each other");
        // The fewest files at the lane's pitch, 80 in five ranks (the
        // floor behind them empty; 400 men, as 500 in five ranks do not
        // fit west of the gate), and one more for each pitch of drag: 7 for
        // the 8 m drag. The second's 38 m drag crosses the tower at
        // x = -80, whose stretch its places skip, and the walk west of it
        // has room for the drag's files too.
        for (g, grid) in [(0, (87, 5)), (1, (109, 4))] {
            let gd = &groups.list[g];
            assert!(gd.lane.active, "regiment {g} is a lane's");
            assert_eq!((gd.files, crate::formation::grid(gd).1), grid, "regiment {g}");
        }
        assert!(!lane_order(&mut groups, &lane, 2, 0.0, 8.0));
        let third = &groups.list[2];
        assert!(third.order.is_none() && !third.lane.active && third.lane.fill.is_none());
        // A click does the same, and is no march to the point on the wall.
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        assert!(!click_order(&mut groups, &terrain, &[2], Vec2::new(0.0, crate::town_layout::WALL_Z)));
        assert!(groups.list[2].order.is_none());
    }

    /// A regiment in block order standing at `at`.
    fn regiment(kind: u8, men: usize, at: Vec2, spacing: crate::formation::FormSpacing) -> GroupData {
        let mut gd = GroupData::new(0, kind, at, men);
        gd.shape = FormShape::Rect;
        gd.files = crate::formation::default_files(men);
        gd.centroid = at;
        gd.spacing = spacing;
        gd
    }

    /// A drag along x from -half to half on open ground, with the
    /// regiments' places as (distance along the line from its start,
    /// width of `files` pitches, files).
    fn drag_x(groups: &Groups, half: f32, tight: bool) -> Vec<(f32, f32, u32)> {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::Grassland);
        let picked: Vec<usize> = (0..groups.list.len()).collect();
        let (a, b) = (Vec2::new(-half, 0.0), Vec2::new(half, 0.0));
        let layout = line_layout(groups, &terrain, &picked, a, b, Vec2::ZERO, tight);
        assert_eq!(layout.len(), groups.list.len());
        layout
            .iter()
            .map(|p| {
                let gd = &groups.list[p.g];
                let pitch = gd.chosen_spacing().pitch(gd.kind);
                // The front rank stands on the drawn line.
                let ranks = (gd.count as u32).div_ceil(p.files);
                assert!((p.anchor.y.abs() - (ranks - 1) as f32 * 0.5 * pitch.y).abs() < 1e-3);
                (p.anchor.x + half, p.files as f32 * pitch.x, p.files)
            })
            .collect()
    }

    /// Neighbouring blocks touch: their centres are half the sum of their
    /// widths apart, and the run is centred on the drag's midpoint.
    fn assert_tight(places: &[(f32, f32, u32)], len: f32) {
        for w in places.windows(2) {
            let (gap, need) = (w[1].0 - w[0].0, 0.5 * (w[0].1 + w[1].1));
            assert!((gap - need).abs() < 1e-3, "centres {gap} apart, widths need {need}");
        }
        let first = places.first().unwrap();
        let last = places.last().unwrap();
        let mid = 0.5 * ((first.0 - 0.5 * first.1) + (last.0 + 0.5 * last.1));
        assert!((mid - 0.5 * len).abs() < 1e-3, "the run's middle {mid} is off the drag's {}", 0.5 * len);
    }

    fn three_heavies() -> Groups {
        let normal = crate::formation::FormSpacing::Normal;
        Groups {
            list: [-40.0, 0.0, 40.0]
                .map(|x| regiment(crate::unit_types::KIND_HEAVY, 120, Vec2::new(x, -20.0), normal))
                .into(),
        }
    }

    /// Without Ctrl each regiment's block is centred in its share of the
    /// drag, with LINE_REG_GAP taken off its files.
    #[test]
    fn a_line_without_ctrl_keeps_its_gaps() {
        let groups = three_heavies();
        let pitch = crate::formation::FormSpacing::Normal.pitch(crate::unit_types::KIND_HEAVY).x;
        let files = ((40.0 - LINE_REG_GAP) / pitch).floor() as u32;
        let places = drag_x(&groups, 60.0, false);
        for (place, centre) in places.iter().zip([20.0, 60.0, 100.0]) {
            assert_eq!(place.2, files);
            assert!((place.0 - centre).abs() < 1e-4, "centre {} for {centre}", place.0);
        }
    }

    #[test]
    fn a_line_with_ctrl_has_no_gaps() {
        let groups = three_heavies();
        let places = drag_x(&groups, 60.0, true);
        let pitch = crate::formation::FormSpacing::Normal.pitch(crate::unit_types::KIND_HEAVY).x;
        for place in &places {
            assert_eq!(place.2, (40.0 / pitch).round() as u32);
        }
        assert_tight(&places, 120.0);
    }

    /// Regiments of different pitches: each block is its own files times
    /// its own pitch wide, and still none has a gap to the next.
    #[test]
    fn a_line_with_ctrl_has_no_gaps_across_pitches() {
        use crate::formation::FormSpacing;
        let groups = Groups {
            list: vec![
                regiment(crate::unit_types::KIND_HEAVY, 120, Vec2::new(-40.0, -20.0), FormSpacing::Normal),
                regiment(crate::unit_types::KIND_HEAVY, 80, Vec2::new(0.0, -20.0), FormSpacing::Loose),
                regiment(crate::unit_types::KIND_ARCHER, 100, Vec2::new(40.0, -20.0), FormSpacing::Normal),
            ],
        };
        let pitch = |g: usize| groups.list[g].chosen_spacing().pitch(groups.list[g].kind).x;
        assert!((pitch(0) - pitch(1)).abs() > 0.5, "the two spacings differ in pitch");
        let places = drag_x(&groups, 75.0, true);
        assert_tight(&places, 150.0);
    }

    /// A drag far shorter than the men need: one file each, side by side.
    #[test]
    fn a_short_line_with_ctrl_has_no_gaps() {
        let groups = three_heavies();
        let places = drag_x(&groups, 3.0, true);
        assert!(places.iter().all(|p| p.2 >= 1));
        assert_tight(&places, 6.0);
    }

    /// While deploying, a 500-man regiment dragged along the walk, or
    /// clicked onto it, stands on the walk: every man in the walk's band at
    /// its height, five ranks deep for a short drag, fewer for a long one.
    #[test]
    fn a_regiment_deploys_onto_the_walk() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let nav = crate::nav::NavGrid::build(&terrain);
        let z = crate::town_layout::WALL_Z;
        let behind = Vec2::new(0.0, z - 40.0);
        // Five ranks at most: the floor at the back of the walk holds no
        // place.
        for (len, ranks) in [(0.0, 5), (30.0, 4), (150.0, 3)] {
            let mut groups = Groups { list: vec![archers(500, behind)] };
            let mut units = Units::default();
            for k in 0..500 {
                let p = behind + Vec2::new((k % 50) as f32 * 1.4 - 35.0, (k / 50) as f32 * 1.4);
                crate::units::push_unit(&mut units, &terrain, k, 0, crate::unit_types::KIND_ARCHER, 0, p.x, p.y, behind);
            }
            let (a, b) = (Vec2::new(-60.0, z + 1.0), Vec2::new(-60.0 + len, z - 1.0));
            let mut layout = line_layout(&groups, &terrain, &[0], a, b, Vec2::ZERO, false);
            clamp_layout_to_zone(&groups, &mut layout, &terrain, nav.as_ref(), false);
            assert!(layout.len() == 1 && layout[0].lane, "a {len} m drag is a lane's");
            deploy_place_line(&mut groups, &mut units, &terrain, layout);
            let gd = &groups.list[0];
            assert!(gd.lane.active);
            assert_eq!(crate::formation::grid(gd).1, ranks, "ranks for a {len} m drag");
            for i in 0..units.len() {
                let p = units.pos[i];
                assert!((p.z - z).abs() <= 3.0, "man {i} at {p} is on the walk's band");
                let walk = crate::town_layout::WALK + terrain.ground_at(p.x, p.z);
                assert!(p.y > walk, "man {i} at {p} stands up on the walk ({walk} m)");
            }
        }
    }

    /// The drag widens a block on the walk from its deepest at once: a
    /// click gives five ranks, every pitch of drag a file more.
    #[test]
    fn a_short_drag_on_the_walk_already_widens_the_block() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
        // On the curtain east of the gatehouse, which no drum interrupts
        // for 55 m: the drag's whole length is walk.
        // Five ranks, the floor behind them empty: 40 files for 200 men.
        for (len, files) in [(0.0, 40), (pitch * 3.0 + 0.01, 43), (20.0, 40 + (20.0 / pitch) as u32)] {
            let mut groups = Groups { list: vec![archers(200, behind)] };
            assert!(lane_order(&mut groups, &lane, 0, 20.0, 20.0 + len));
            assert_eq!(groups.list[0].files, files, "a {len} m drag");
        }
    }

    /// The lane order at the points `a` and `b`, as the drag or the click
    /// gives it in battle, or as the deployment places it: the layout
    /// clamped to the deployment zone, the regiment standing at its
    /// anchor with no order.
    fn lane_order_at(groups: &mut Groups, terrain: &Terrain, g: usize, a: Vec2, b: Vec2, deploy: bool) -> bool {
        let mut layout = line_layout(groups, terrain, &[g], a, b, Vec2::ZERO, false);
        if !deploy {
            let placed = !layout.is_empty();
            apply_line_order(groups, layout, a, b);
            return placed;
        }
        clamp_layout_to_zone(groups, &mut layout, terrain, None, false);
        let placed = !layout.is_empty();
        for p in layout {
            let gd = &mut groups.list[p.g];
            (gd.anchor, gd.centroid, gd.facing, gd.files, gd.order, gd.lane.active) = (p.anchor, p.anchor, p.facing, p.files, None, p.lane);
            gd.lane.walk = p.walk;
        }
        placed
    }

    /// Ctrl changes nothing on the wall's walk.
    #[test]
    fn a_lane_drag_ignores_ctrl() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let groups = Groups { list: vec![archers(200, behind), archers(200, behind + Vec2::X)] };
        let (a, b) = (Vec2::new(0.0, crate::town_layout::WALL_Z), Vec2::new(60.0, crate::town_layout::WALL_Z));
        let key = |p: &LinePlacement| (p.g, p.anchor.to_array(), p.facing, p.files, p.lane);
        let loose: Vec<_> = line_layout(&groups, &terrain, &[0, 1], a, b, Vec2::ZERO, false).iter().map(key).collect();
        let tight: Vec<_> = line_layout(&groups, &terrain, &[0, 1], a, b, Vec2::ZERO, true).iter().map(key).collect();
        assert!(!loose.is_empty() && loose.iter().all(|p| p.4), "the drag is a lane's");
        assert_eq!(loose, tight);
    }

    /// Regiment `gd`'s spots on the walk, as world points.
    fn spots_of(gd: &GroupData) -> Vec<Vec2> {
        gd.lane.walk.as_ref().expect("spots on the walk").points().collect()
    }

    /// Whether no two of `spots` stand nearer than two men's bodies.
    fn apart(spots: &[Vec2]) -> bool {
        let need = crate::sim::soldier::ready_body() - 1e-3;
        let mut s = spots.to_vec();
        s.sort_by(|a, b| a.x.total_cmp(&b.x));
        (0..s.len()).all(|i| s[i + 1..].iter().take_while(|q| q.x - s[i].x < need).all(|q| q.distance(s[i]) >= need))
    }

    /// `p` is on the walk's rows and in no drum's stretch.
    fn on_walk(lane: &Lane, p: Vec2) -> bool {
        lane.contains(p) && crate::town_layout::drum_stretches().iter().all(|&(a, b)| p.x <= a + 1e-3 || p.x >= b - 1e-3)
    }

    /// The lane's measure of `x`, and the world's x of a measure.
    fn u(x: f32) -> f32 {
        crate::town_layout::lane_u(x)
    }
    fn x(u: f32) -> f32 {
        crate::town_layout::lane_x(u)
    }

    /// `men` archers for each of `sizes`, standing behind the wall.
    fn units(sizes: &[usize]) -> Groups {
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        Groups { list: sizes.iter().map(|&n| archers(n, behind)).collect() }
    }

    /// The first unit: 500 archers dragged 184 files wide from the
    /// walk's west end, three ranks of 184, 184 and 132; and its stretch.
    fn thin_first(groups: &mut Groups, lane: &Lane) -> (f32, f32) {
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
        let a = u(lane.along.0);
        assert!(lane_order(groups, lane, 0, x(a), x(a + 84.0 * pitch + 0.01)));
        let gd = &groups.list[0];
        assert_eq!((gd.files, crate::formation::grid(gd).1), (184, 3));
        gd.lane.walk.as_ref().expect("spots").stretch()
    }

    /// The drags (from, to) and clicks (from == to) a test gives a second
    /// unit along the walk, in the lane's measure: over the first's
    /// stretch `on`, at its ends and past them.
    fn second_orders(lane: &Lane, on: (f32, f32)) -> Vec<(f32, f32)> {
        let ul = lane_measure(lane);
        let mut out = Vec::new();
        for p in [on.0 + 1.0, on.0 + 0.3 * (on.1 - on.0), 0.5 * (on.0 + on.1), on.0 + 0.8 * (on.1 - on.0), on.1 - 1.0, on.1 + 4.0, ul.along.1 - 2.0] {
            for len in [0.0, 10.0, -10.0, 50.0, -50.0, 150.0, -150.0] {
                out.push((p, (p + len).clamp(ul.along.0, ul.along.1)));
            }
        }
        out
    }

    /// A thin 500, three ranks 184 files wide, leaves the
    /// walk 530 free spots; a second 500 dragged or clicked anywhere over
    /// it or past it takes 500 of them. Not one spot of the first changes,
    /// and no two spots of the two stand nearer than two bodies. The same
    /// with the second set down in deployment.
    #[test]
    fn a_second_unit_stands_behind_a_thin_one_and_moves_nobody() {
        let lane = walk();
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let on = {
            let mut groups = units(&[500, 500]);
            thin_first(&mut groups, &lane)
        };
        for (a, b) in second_orders(&lane, on) {
            let mut groups = units(&[500, 500]);
            thin_first(&mut groups, &lane);
            let (first, order) = (spots_of(&groups.list[0]), groups.list[0].order);
            assert!(lane_order(&mut groups, &lane, 1, x(a), x(b)), "the second from {a} to {b} is given");
            assert!(spots_of(&groups.list[0]) == first && groups.list[0].order == order, "from {a} to {b}: the first unchanged");
            let second = spots_of(&groups.list[1]);
            assert_eq!(second.len(), 500);
            let all: Vec<Vec2> = first.iter().chain(&second).copied().collect();
            assert!(apart(&all), "from {a} to {b}: no two spots too near");
            assert!(second.iter().all(|&p| on_walk(&lane, p)), "from {a} to {b}: on the walk");
        }
        let z = crate::town_layout::WALL_Z;
        for p in [on.0 + 20.0, 0.5 * (on.0 + on.1)] {
            let mut groups = units(&[500, 500]);
            thin_first(&mut groups, &lane);
            let first = spots_of(&groups.list[0]);
            assert!(lane_order_at(&mut groups, &terrain, 1, Vec2::new(x(p), z), Vec2::new(x(p), z), true));
            assert!(spots_of(&groups.list[0]) == first && spots_of(&groups.list[1]).len() == 500, "deployed at {p}");
        }
    }

    /// 200 men clicked or dragged onto the middle of a thin 500 stand in
    /// the rows behind it and the holes its short last rank leaves, within
    /// its stretch, and the 500 keeps every spot.
    #[test]
    fn a_small_unit_stands_behind_a_thin_one() {
        let lane = walk();
        let on = {
            let mut groups = units(&[500, 200]);
            thin_first(&mut groups, &lane)
        };
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        // Orders whose stretch, widened to the 200's, stays over the 500.
        let orders: Vec<(f32, f32)> = second_orders(&lane, on).into_iter().filter(|o| o.0.min(o.1) > on.0 + 60.0 && o.0.max(o.1) < on.1 - 60.0).collect();
        assert!(orders.len() >= 5);
        for (a, b) in orders {
            let mut groups = units(&[500, 200]);
            thin_first(&mut groups, &lane);
            let first = spots_of(&groups.list[0]);
            assert!(lane_order(&mut groups, &lane, 1, x(a), x(b)));
            assert_eq!(spots_of(&groups.list[0]), first);
            let second = spots_of(&groups.list[1]);
            let back = first.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            let off: Vec<(Vec2, f32)> = second.iter().filter(|p| !(p.y < back + 0.5 * pitch.y && u(p.x) >= on.0 - 0.01 && u(p.x) <= on.1 + 0.01)).map(|p| (*p, u(p.x))).collect();
            assert!(off.is_empty(), "from {a} to {b}: behind it, not {off:?} (back {back}, {on:?})");
            assert!(apart(&first.iter().chain(&second).copied().collect::<Vec<_>>()));
        }
    }

    /// With the thin 500 and a second 500 on the walk, a third 500 gets no
    /// order, and the reason names its men and the free spots left.
    #[test]
    fn a_third_unit_is_refused_with_the_numbers() {
        let lane = walk();
        let mut groups = units(&[500, 500, 500]);
        let on = thin_first(&mut groups, &lane);
        assert!(lane_order(&mut groups, &lane, 1, x(on.1 + 4.0), x(on.1 + 4.0)));
        let z = crate::town_layout::WALL_Z;
        let mut notes = Vec::new();
        let p = Vec2::new(x(0.5 * (on.0 + on.1)), z);
        assert!(lane_layout_noted(&groups, &lane, &[2], p, p, LaneFrom::Click, &mut notes).is_empty());
        assert_eq!(notes.len(), 1);
        let free: usize = notes[0].split(" men and the walk ").nth(1).and_then(|r| r.split(' ').next()).and_then(|v| v.parse().ok()).expect(&notes[0]);
        assert!(notes[0].starts_with("g2 has 500 men") && free < 500, "{}", notes[0]);
        assert!(!lane_order(&mut groups, &lane, 2, p.x, p.x + 30.0));
        assert!(groups.list[2].order.is_none() && groups.list[2].lane.walk.is_none());
    }

    /// The drags of 500 archers onto an empty walk this test gives, and
    /// the files and a hash of the spots each lays: the same block to the
    /// spot.
    #[test]
    fn drags_onto_an_empty_walk_lay_the_block_they_laid_before() {
        const BEFORE: [(u32, u64); 20] = [
            (100, 5746882207619289984), (100, 5746882207619289984), (117, 12669851615693083544), (111, 13960522743489796230),
            (135, 3574480909348144366), (129, 11530793120923049101), (139, 8583544057815485085), (146, 1081397107685651485),
            (155, 16198884173842687088), (164, 10191843679056217098), (173, 4606214740189500455), (181, 4595655581387271150),
            (178, 3915267143878657196), (199, 12497896460929478449), (184, 16809897811705545431), (100, 5746882207619289984),
            (202, 16069589258490931301), (100, 5746882207619289984), (100, 6777647781685154807), (100, 5746882207619289984),
        ];
        let lane = walk();
        for (k, &(files, hash)) in BEFORE.iter().enumerate() {
            let len = k as f32 * 9.7 + if k % 3 == 0 { 0.0 } else { 0.37 };
            let a = -150.0 + k as f32 * 3.0;
            let b = a + if k % 2 == 0 { len } else { -len };
            let mut groups = units(&[500]);
            let z = crate::town_layout::WALL_Z;
            let layout = lane_layout(&groups, &lane, &[0], Vec2::new(a, z), Vec2::new(b, z));
            apply_line_order(&mut groups, layout, Vec2::new(a, z), Vec2::new(b, z));
            let mut spots = spots_of(&groups.list[0]);
            spots.sort_by(|p, q| q.y.total_cmp(&p.y).then(p.x.total_cmp(&q.x)));
            let mut h: u64 = 0xcbf29ce484222325;
            let bytes = std::iter::once(groups.list[0].files).chain(spots.iter().flat_map(|p| [p.x.to_bits(), p.y.to_bits()])).flat_map(u32::to_le_bytes);
            for byte in bytes {
                h = (h ^ byte as u64).wrapping_mul(0x100000001b3);
            }
            assert_eq!((groups.list[0].files, h), (files, hash), "drag {k} from {a} to {b}");
        }
    }

    /// A unit clicked again on itself keeps its spots: a full block laid
    /// by a click, and the second 500 standing behind the thin first.
    #[test]
    fn a_unit_clicked_at_its_own_middle_keeps_its_spots() {
        let lane = walk();
        let mut groups = units(&[500, 500]);
        let on = thin_first(&mut groups, &lane);
        assert!(lane_order(&mut groups, &lane, 1, x(0.5 * (on.0 + on.1)), x(0.5 * (on.0 + on.1))));
        for g in [0, 1] {
            let (spots, at) = (spots_of(&groups.list[g]), groups.list[g].lane.walk.as_ref().expect("spots").at);
            let (lo, hi) = groups.list[g].lane.walk.as_ref().expect("spots").stretch();
            for c in [at.x, x(lo + 1.0), x(hi - 1.0)] {
                assert!(lane_order(&mut groups, &lane, g, c, c));
                assert_eq!(spots_of(&groups.list[g]), spots, "unit {g} clicked at {c}");
            }
        }
    }

    /// Two to four units of 150 to 500 ordered onto the walk in a seeded
    /// random order of drags and clicks, 200 sequences: every order is
    /// given while the walk's free spots hold the unit, and is refused only
    /// with fewer free spots than men; no other unit's spot ever changes,
    /// and no two spots on the walk stand nearer than two bodies.
    #[test]
    fn random_orders_onto_the_walk_take_free_spots_only() {
        let lane = walk();
        let ul = lane_measure(&lane);
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move |m: u32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) % m
        };
        let z = crate::town_layout::WALL_Z;
        let (mut given, mut refused) = (0, 0);
        for _ in 0..200 {
            let sizes: Vec<usize> = (0..2 + next(3)).map(|_| [150, 200, 300, 400, 500][next(5) as usize]).collect();
            let mut groups = units(&sizes);
            for _ in 0..sizes.len() + 2 {
                let g = next(sizes.len() as u32) as usize;
                let a = ul.along.0 + (ul.along.1 - ul.along.0) * next(1000) as f32 / 1000.0;
                let b = if next(2) == 0 { a } else { (a + next(160) as f32 - 80.0).clamp(ul.along.0, ul.along.1) };
                let others: Vec<(usize, Vec<Vec2>)> = (0..sizes.len()).filter(|&h| h != g && groups.list[h].lane.walk.is_some()).map(|h| (h, spots_of(&groups.list[h]))).collect();
                let held: usize = others.iter().map(|o| o.1.len()).sum();
                let mut notes = Vec::new();
                let from = if a == b { LaneFrom::Click } else { LaneFrom::Drag };
                let layout = lane_layout_noted(&groups, &lane, &[g], Vec2::new(x(a), z), Vec2::new(x(b), z), from, &mut notes);
                if layout.is_empty() {
                    refused += 1;
                    let free: usize = notes[0].split(" men and the walk ").nth(1).and_then(|r| r.split(' ').next()).and_then(|v| v.parse().ok()).expect(&notes[0]);
                    assert!(free < sizes[g], "{}", notes[0]);
                    assert!(held + sizes[g] > 800, "refused with {held} spots held and {} men: {}", sizes[g], notes[0]);
                    continue;
                }
                given += 1;
                apply_line_order(&mut groups, layout, Vec2::new(x(a), z), Vec2::new(x(b), z));
                for (h, spots) in &others {
                    assert_eq!(&spots_of(&groups.list[*h]), spots, "unit {h} unchanged by unit {g}'s order");
                }
                let mine = spots_of(&groups.list[g]);
                assert_eq!(mine.len(), sizes[g]);
                let all: Vec<Vec2> = others.iter().flat_map(|o| o.1.iter().copied()).chain(mine.iter().copied()).collect();
                assert!(apart(&all), "unit {g} from {a} to {b}");
                assert!(mine.iter().all(|&p| on_walk(&lane, p)));
            }
        }
        assert!(given > 300 && refused > 0, "{given} given, {refused} refused");
    }

    /// Bowmen told to shoot from the walk keep their spots: nobody else is
    /// placed on them while they still stand there.
    #[test]
    fn a_regiment_shooting_from_the_lane_keeps_its_spots() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let mut groups = units(&[200, 200]);
        assert!(lane_order(&mut groups, &lane, 0, 0.0, 8.0));
        let held = spots_of(&groups.list[0]);
        let gd = &mut groups.list[0];
        let Some(Order::Move(at)) = gd.order else { panic!("no order") };
        (gd.anchor, gd.centroid) = (at, at);
        gd.order = Some(Order::Attack(1));
        assert_eq!(walk_taken(&groups, &lane, 0, &[1]), held);
        // Once its men have left the walk its spots are free.
        groups.list[0].centroid = behind;
        assert!(walk_taken(&groups, &lane, 0, &[1]).is_empty());
    }

    /// A regiment holding on the walk turned to face along it, with no
    /// spots of its own, holds its block's places as its slots lay them,
    /// and the next regiment clicked beside it takes none near them.
    #[test]
    fn a_block_facing_along_the_walk_holds_its_places() {
        let lane = walk();
        let at = Vec2::new(0.0, crate::town_layout::WALL_Z);
        let mut held = archers(100, at);
        held.files = 50;
        held.anchor = at;
        held.facing = crate::formation::facing_of(Vec2::X);
        let mut groups = Groups { list: vec![held, archers(100, at - Vec2::new(0.0, 50.0))] };
        let taken = walk_taken(&groups, &lane, 0, &[1]);
        assert_eq!(taken.len(), 100);
        assert!(lane_order(&mut groups, &lane, 1, 1.0, 1.0));
        let next = spots_of(&groups.list[1]);
        assert!(apart(&taken.iter().chain(&next).copied().collect::<Vec<_>>()));
    }

    /// A wide line ordered to attack along the front, a friend between it
    /// and its target and an enemy block beside the line whose outline
    /// reaches back past the line's front rank: the front rank has reached
    /// that outline, so the goal is the line's own centroid, never a point
    /// behind it. With that enemy gone the goal is the target's outline.
    #[test]
    fn an_attack_never_sends_its_regiment_back_from_its_target() {
        let normal = crate::formation::FormSpacing::Normal;
        let mut line = regiment(crate::unit_types::KIND_SPEAR, 500, Vec2::ZERO, normal);
        line.files = 71;
        line.facing = crate::formation::facing_of(Vec2::X);
        let friend = regiment(crate::unit_types::KIND_SPEAR, 500, Vec2::new(15.0, -5.0), normal);
        let mut target = regiment(crate::unit_types::KIND_SPEAR, 500, Vec2::new(30.0, 0.0), normal);
        target.team = 1;
        target.facing = crate::formation::facing_of(-Vec2::X);
        // Its files run along the line to the target, its nearest corner
        // about 14 m behind the line's centroid.
        let mut beside = regiment(crate::unit_types::KIND_SPEAR, 500, Vec2::new(3.0, 30.0), normal);
        beside.team = 1;
        beside.files = 34;
        beside.facing = crate::formation::facing_of(Vec2::Y);
        let mut groups = Groups { list: vec![line, friend, target, beside] };
        let (goal, point, between) = groups.outline_contact(0, 2).expect("the centroids differ");
        assert!(between, "the friend stands between");
        let half = crate::sim::route::half_width(&groups.list[0], Vec2::X);
        assert!(crate::orders::frontage_entry(&groups.list[3], Vec2::ZERO, Vec2::X, half) < 0.0, "the enemy beside reaches back past the line");
        assert!(goal.distance(Vec2::ZERO) < 1e-4, "the goal {goal} is the line's own centroid");
        let front = crate::formation::front_offset(&groups.list[0]);
        assert!((point.x - front).abs() < 1e-4, "the contact point {point} is the middle of the front rank");
        groups.list[3].count = 0;
        let (goal, point, _) = groups.outline_contact(0, 2).expect("the centroids differ");
        let entry = crate::orders::outline_entry(&groups.list[2], Vec2::ZERO, Vec2::X);
        assert!((point.x - entry).abs() < 1e-4 && (goal.x - (entry - front)).abs() < 1e-4, "the goal {goal} lies on the target's outline");
    }

    /// A friend whose centre lies between a regiment and its target stands
    /// between them on the regiment's level, and not on the wall's walk
    /// 8 m over the ground they stand on.
    #[test]
    fn a_friend_on_the_walk_above_is_not_between_two_on_the_ground() {
        let normal = crate::formation::FormSpacing::Normal;
        let line = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::ZERO, normal);
        let friend = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(30.0, 0.0), normal);
        let mut target = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(60.0, 0.0), normal);
        target.team = 1;
        let mut groups = Groups { list: vec![line, friend, target] };
        assert!(groups.front_on_outline(0, 2).is_some(), "the friend on the ground stands between");
        groups.list[1].over = crate::town_layout::WALK;
        assert!(groups.front_on_outline(0, 2).is_none(), "the friend on the walk stands between");
    }

    /// A friend stands between a regiment and its target only short of
    /// where the regiment's front rank first meets the target: one in the
    /// target's ranks, past them or beside its flank, fighting it, is not
    /// in the way.
    #[test]
    fn a_friend_past_the_targets_near_edge_is_not_between() {
        let normal = crate::formation::FormSpacing::Normal;
        let mut line = regiment(crate::unit_types::KIND_HEAVY, 200, Vec2::ZERO, normal);
        line.facing = crate::formation::facing_of(Vec2::X);
        let mut target = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(60.0, 0.0), normal);
        target.team = 1;
        target.facing = crate::formation::facing_of(-Vec2::X);
        let friend = regiment(crate::unit_types::KIND_ARCHER, 100, Vec2::ZERO, normal);
        let mut groups = Groups { list: vec![line, target, friend] };
        let entry = crate::orders::outline_entry(&groups.list[1], Vec2::ZERO, Vec2::X);
        assert!(entry > 50.0 && entry < 59.0, "the target's near edge {entry}");
        for (x, between) in [(30.0, true), (entry - 0.5, true), (entry + 0.5, false), ((entry + 60.0) * 0.5, false), (59.0, false)] {
            groups.list[2].centroid = Vec2::new(x, 3.0);
            let (_, _, friend) = groups.outline_contact(0, 1).expect("the centroids differ");
            assert_eq!(friend, between, "a friend at {x}, the near edge at {entry}");
            assert_eq!(groups.front_on_outline(0, 1).is_some(), between);
        }
        // The target turned aslant: the front rank meets its near corner
        // well short of where the centre line enters it. A friend fighting
        // its flank past that corner is not between.
        groups.list[1].facing = crate::formation::facing_of(Vec2::new(-1.0, -1.0));
        let half = crate::sim::route::half_width(&groups.list[0], Vec2::X);
        let near = crate::orders::frontage_entry(&groups.list[1], Vec2::ZERO, Vec2::X, half);
        let entry = crate::orders::outline_entry(&groups.list[1], Vec2::ZERO, Vec2::X);
        assert!(near + 5.0 < entry, "the corner at {near}, the line's entry at {entry}");
        for (x, between) in [(near - 0.5, true), (near + 0.5, false), ((near + entry) * 0.5, false)] {
            groups.list[2].centroid = Vec2::new(x, 3.0);
            assert_eq!(groups.front_on_outline(0, 1).is_some(), between, "a friend at {x}, the corner at {near}");
        }
    }

    /// The nearest point along the line from `a` in the direction `d` of
    /// `hd`'s outline within `half` of the line, found by laying a fine
    /// grid over the outline: the answer `frontage_entry` must give.
    fn frontage_by_grid(hd: &GroupData, a: Vec2, d: Vec2, half: f32) -> f32 {
        let r = crate::formation::block_rect(hd);
        let across = Vec2::new(-d.y, d.x);
        let (fwd, hw, hd_) = if r.fwd == Vec2::ZERO {
            (Vec2::X, r.half_w, r.half_w)
        } else {
            (r.fwd, (r.half_w - 1.0).max(0.0), (r.half_d - 1.0).max(0.0))
        };
        let right = Vec2::new(fwd.y, -fwd.x);
        let n = 400;
        let mut near = f32::INFINITY;
        for i in 0..=n {
            for j in 0..=n {
                let (u, v) = (i as f32 / n as f32 * 2.0 - 1.0, j as f32 / n as f32 * 2.0 - 1.0);
                if r.fwd == Vec2::ZERO && u * u + v * v > 1.0 {
                    continue;
                }
                let p = r.centre + right * (u * hw) + fwd * (v * hd_) - a;
                if p.dot(across).abs() <= half {
                    near = near.min(p.dot(d));
                }
            }
        }
        near
    }

    /// An enemy other than the target stops a regiment where its front
    /// rank first meets that enemy's outline: the nearest point of the
    /// part of the outline within the frontage, never a corner off to the
    /// side of it. An enemy whose outline stays outside the frontage is no
    /// stop at all, and one the centre line runs square into stops it
    /// where the line meets it, as the target's outline does.
    #[test]
    fn an_enemy_in_the_way_stops_the_front_where_its_front_rank_meets_it() {
        let normal = crate::formation::FormSpacing::Normal;
        let mut line = regiment(crate::unit_types::KIND_HEAVY, 200, Vec2::ZERO, normal);
        line.facing = crate::formation::facing_of(Vec2::X);
        let half = crate::sim::route::half_width(&line, Vec2::X);
        let friend = regiment(crate::unit_types::KIND_SPEAR, 100, Vec2::new(10.0, 0.0), normal);
        let mut target = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(80.0, 0.0), normal);
        target.team = 1;
        target.facing = crate::formation::facing_of(-Vec2::X);
        // Turned aslant, its centre inside the corridor near its side, so
        // the corner nearest along the line lies outside the frontage.
        let mut aslant = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(40.0, half - 2.0), normal);
        aslant.team = 1;
        aslant.facing = crate::formation::facing_of(Vec2::new(-1.7, -1.0));
        let mut groups = Groups { list: vec![line, friend, target, aslant] };
        let (a, d) = (Vec2::ZERO, Vec2::X);
        let across = Vec2::new(-d.y, d.x);
        let enemy = &groups.list[3];
        let at = crate::orders::frontage_entry(enemy, a, d, half);
        assert!((at - frontage_by_grid(enemy, a, d, half)).abs() < 0.2, "{at} against the grid");
        let r = crate::formation::block_rect(enemy);
        let right = Vec2::new(r.fwd.y, -r.fwd.x);
        let nearest = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
            .map(|(sw, sd)| r.centre + right * (sw * (r.half_w - 1.0)) + r.fwd * (sd * (r.half_d - 1.0)))
            .into_iter()
            .min_by(|p, q| p.dot(d).total_cmp(&q.dot(d)))
            .unwrap();
        assert!(nearest.dot(across).abs() > half, "the nearest corner {nearest} stands outside the frontage {half}");
        assert!(at > nearest.dot(d) + 1.0, "the front meets the outline {at} past its nearest corner {}", nearest.dot(d));
        let (goal, point, between) = groups.outline_contact(0, 2).expect("the centroids differ");
        let front = crate::formation::front_offset(&groups.list[0]);
        assert!(between, "the friend stands between");
        assert!((point.x - at).abs() < 1e-4 && (goal.x - (at - front)).abs() < 1e-4, "the goal {goal} puts the front rank on the enemy in the way at {at}");
        // Off to the side, clear of the frontage: no stop.
        let mut clear = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(40.0, half + 60.0), normal);
        clear.team = 1;
        clear.facing = groups.list[3].facing;
        assert_eq!(crate::orders::frontage_entry(&clear, a, d, half), f32::INFINITY);
        let mut disc = regiment(crate::unit_types::KIND_SPEAR, 200, clear.centroid, normal);
        disc.team = 1;
        disc.shape = FormShape::Blob;
        assert_eq!(crate::orders::frontage_entry(&disc, a, d, half), f32::INFINITY);
        disc.centroid = Vec2::new(40.0, half + 2.0);
        let at = crate::orders::frontage_entry(&disc, a, d, half);
        assert!((at - frontage_by_grid(&disc, a, d, half)).abs() < 0.2, "the disc's {at} against the grid");
        // Square ahead on the centre line: where the line meets it.
        let mut ahead = regiment(crate::unit_types::KIND_SPEAR, 200, Vec2::new(40.0, 0.0), normal);
        ahead.team = 1;
        ahead.facing = crate::formation::facing_of(-Vec2::X);
        let at = crate::orders::frontage_entry(&ahead, a, d, half);
        assert!((at - crate::orders::outline_entry(&ahead, a, d)).abs() < 1e-4, "{at} where the line meets it");
        groups.list[3] = ahead;
        let (_, point, _) = groups.outline_contact(0, 2).expect("the centroids differ");
        assert!((point.x - at).abs() < 1e-4, "the contact point {point} on the enemy ahead");
        // That enemy gone, the target's outline where the line crosses it.
        groups.list[3].count = 0;
        let (_, point, _) = groups.outline_contact(0, 2).expect("the centroids differ");
        let entry = crate::orders::outline_entry(&groups.list[2], a, d);
        assert!((point.x - entry).abs() < 1e-4, "the contact point {point} on the target's outline {entry}");
    }

    /// A regiment that breaks on the walk gives up its spots: a steady
    /// friendly regiment ordered to that stretch of the walk takes them.
    #[test]
    fn a_broken_regiment_leaves_its_spots_on_the_walk_free() {
        let lane = walk();
        let at = Vec2::new(1.0, crate::town_layout::WALL_Z);
        let mut groups = Groups { list: vec![archers(100, at), archers(100, at - Vec2::new(0.0, 50.0))] };
        assert!(lane_order(&mut groups, &lane, 0, 1.0, 1.0));
        let first_spots = spots_of(&groups.list[0]);
        assert_eq!(walk_taken(&groups, &lane, 0, &[1]).len(), 100);
        groups.list[0].on_break(12);
        assert!(!groups.list[0].lane.active && groups.list[0].lane.walk.is_none());
        assert!(walk_taken(&groups, &lane, 0, &[1]).is_empty(), "a broken regiment holds no spots on the walk");
        assert!(lane_order(&mut groups, &lane, 1, 1.0, 1.0));
        assert_eq!(spots_of(&groups.list[1]), first_spots, "the fresh regiment takes the freed spots");
    }

    /// Moving a regiment deployed in spots on the walk onto the grass and
    /// then onto another stretch of the walk drops the old spots, so its
    /// men stand about the new anchor instead of the old stretch.
    #[test]
    fn deploy_move_off_the_walk_forgets_the_old_spots() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let mut units = Units::default();
        let mut groups = Groups::default();
        let west = Vec2::new(-60.0, crate::town_layout::WALL_Z);
        let grass = Vec2::new(-60.0, crate::town_layout::WALL_Z - 60.0);
        let east = Vec2::new(60.0, crate::town_layout::WALL_Z);
        crate::regiments::spawn_regiment(&mut units, &terrain, &mut groups.list, 0, crate::unit_types::KIND_ARCHER, grass, 40, -1.0);
        let layout = line_layout(&groups, &terrain, &[0], west, west, Vec2::ZERO, false);
        assert!(layout.len() == 1 && layout[0].lane);
        deploy_place_line(&mut groups, &mut units, &terrain, layout);
        assert!(groups.list[0].lane.walk.is_some());

        groups.list[0].centroid = groups.list[0].anchor;
        deploy_move(&mut groups, &mut units, &terrain, None, &[0], grass, false);
        assert!(!groups.list[0].lane.active && groups.list[0].lane.walk.is_none());

        groups.list[0].centroid = groups.list[0].anchor;
        deploy_move(&mut groups, &mut units, &terrain, None, &[0], east, false);
        let anchor = groups.list[0].anchor;
        assert!((anchor.x - east.x).abs() < 20.0, "anchor moved east to {anchor}");
        for i in 0..units.len() {
            assert!((units.pos[i].x - anchor.x).abs() < 30.0, "soldier {i} at {} stayed near {anchor}", units.pos[i]);
        }
    }
}
