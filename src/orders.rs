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
//! town_layout.rs `Lane`) takes the lane's own places instead
//! (`lane_layout`): the ranks are as deep as the lane holds, the files
//! run along it from the drag's start as far as the drag or the men need,
//! the block faces out, and the run slides along the lane past the runs
//! the team's other regiments hold there. A regiment coming onto the lane
//! from off it fills its run from the far end as its men arrive
//! (formation.rs `fill_lane_slots`), so nobody passes anybody on it.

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
    /// TW rule: one soldier of the regiment fighting = the whole regiment
    /// is engaged (ground truth from per-unit melee state, with a short
    /// hold to bridge swing-cycle gaps).
    pub engaged: bool,
    /// Ticks of `engaged` left since the last soldier fought.
    pub engage_hold: u8,
    /// Holding a contact frame (frontline.rs): an attacking regiment in
    /// melee stops chasing its target's center and holds its slots with
    /// the front rank on the fight line, the way M2TW stops updating a
    /// formation near the end of its path.
    pub contact: bool,
    /// The contact frame's lateral position along the regiment's right
    /// vector, fixed when contact begins so the block cannot slide
    /// sideways while it fights.
    pub contact_lateral: f32,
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
    /// In the charge phase: attack order, inside charge range of the
    /// target, not yet in contact, and running at it (frontline.rs).
    /// Drives the charge pace, the sprint pose and the charge cries.
    pub charging: bool,
    /// The crash of a charge (frontline.rs): from the moment a charging
    /// regiment engages until the enemy has stopped its block. The frame
    /// keeps moving, the charge pace stays, the melee clock waits.
    pub crashing: bool,
    pub crash_ticks: u16,
    /// The centroid's forward speed, smoothed (m/s): the crash ends when
    /// it dies (the enemy has stopped the block).
    pub adv_speed: f32,
    /// The centroid's speed toward its attack target, smoothed (m/s): a
    /// charge runs only while the regiment closes on its target.
    pub approach_speed: f32,
    /// The attack target the regiment's last charge ended on: it starts no
    /// new charge at it while a friend stands between (frontline.rs
    /// `no_second_charge`). None once its order names another target or none.
    pub charge_spent_on: Option<u32>,
    /// Log only: a charge start was refused last tick by the no second
    /// charge rule alone, so its log line is written once a refusal.
    pub charge_refused: bool,
    /// Ticks the crash may last at most: the block's depth over the
    /// charge pace, the time its rear needs to arrive.
    pub crash_cap: u16,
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
    /// Skirmish mode (on by default for missile troops): the regiment
    /// runs from an enemy block on it or coming for it, a bow's range
    /// away, and shoots again (sim/job.rs `skirmish_reactions`).
    pub skirmish: bool,
    /// Running from an enemy (the skirmish reaction, sim/job.rs
    /// `skirmish_reactions`): the regiment's Move order is the run's,
    /// and its own order waits in `skirmish_saved`.
    pub skirmishing: bool,
    /// The run's own Move order, so an order anyone else writes during
    /// the run is noticed and parked.
    pub skirmish_to: Option<Vec2>,
    /// The order the run parked, handed back when the run ends.
    pub skirmish_saved: Option<Order>,
    /// The enemy block in the regiment's path that it stands and shoots
    /// at instead of walking into (the skirmish trigger's third case;
    /// with skirmish off, the attack order's close-in march alone).
    pub skirmish_hold: Option<u32>,
    /// Arrows left across the regiment (summed per tick, HUD ammo bar).
    pub ammo_left: u32,
    /// The regiment has a live fire solution this tick (archers:
    /// target in range, not marching, not in melee, arrows left) —
    /// drives the unit card's firing indicator, M2TW-style.
    pub firing: bool,
    /// An archer regiment under an attack order standing off its target:
    /// in range, halted, volleying. Kept by sim/job.rs: entered where the
    /// order found the target in range or where the march arrived at the
    /// firing place, left when the target is out of range.
    pub standoff: bool,
    /// The attack target the stand-off was judged for; a new target is
    /// judged afresh.
    pub standoff_target: Option<u32>,
    /// Where an archer regiment's attack order marches it: the frame
    /// centre from which its front rank stands the close-in distance
    /// short of the target's near edge (sim/job.rs `firing_place`). The
    /// march's goal in place of the target's centre, so no man's slot
    /// lies in the enemy. None without a bows-out attack order.
    pub fire_place: Option<Vec2>,
    /// How far the regiment's foremost living man stands ahead of its
    /// centre along its facing (metres; frontline.rs). A column strung
    /// out on the march is seen by its head, not its middle.
    pub lead: f32,
    /// The mean velocity of its living men (m/s; frontline.rs): how the
    /// regiment moves. The centroid's own motion is not that: it jumps
    /// whenever men fall, and a shrinking block's jumps read as speed.
    pub vel: Vec2,
    /// The regiment is coming onto a lane and its men take their places
    /// there as they arrive (formation.rs `fill_lane_slots`).
    pub lane_fill: Option<LaneFill>,
    /// Its order's point, living men and files when every living man of
    /// its block on a lane last stood on his place: while they stay the
    /// same, each man keeps his place (formation.rs `fill_lane_slots`).
    pub lane_settled: Option<(Vec2, usize, u32)>,
    /// Its block stands, or is ordered to stand, in a lane's rows (the
    /// wall's walk): in normal order its places are then the lane's pitch
    /// apart (`formation::pitch_of`). Set by a lane order and kept in
    /// step with its order and anchor by `formation::fill_lane_slots`.
    pub lane: bool,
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
            engaged: false,
            engage_hold: 0,
            contact: false,
            contact_lateral: 0.0,
            melee_ticks: 0,
            fight_point: None,
            fight_line: f32::NAN,
            charging: false,
            crashing: false,
            crash_ticks: 0,
            adv_speed: 0.0,
            approach_speed: 0.0,
            charge_spent_on: None,
            charge_refused: false,
            crash_cap: 0,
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
            skirmish: kind == crate::unit_types::KIND_ARCHER,
            skirmishing: false,
            skirmish_to: None,
            skirmish_saved: None,
            skirmish_hold: None,
            ammo_left: if kind == crate::unit_types::KIND_ARCHER {
                count as u32 * crate::unit_types::missile::AMMO as u32
            } else {
                0
            },
            firing: false,
            standoff: false,
            standoff_target: None,
            fire_place: None,
            lead: 0.0,
            vel: Vec2::ZERO,
            lane_fill: None,
            lane_settled: None,
            lane: false,
            frame_past: None,
            garrison: None,
        }
    }
}

/// The attack front: an attacker with a living friend between it and its
/// target lays its front rank on the enemy's outline where the line to the
/// target crosses it (`Groups::front_on_outline`), so it stands behind the
/// friend instead of walking into the friend's ranks toward the target's
/// centre. On by default under the friction contact and off without it
/// (sim/soldier/body.rs `friction_contact`); FL_ATTACK_FRONT=3 turns it on and
/// any other value turns it off under either contact. Off, every attacker
/// goes for the target's centre.
pub(crate) fn attack_front() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("FL_ATTACK_FRONT") {
        Ok(v) => v == "3",
        Err(_) => crate::sim::soldier::friction_contact(),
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
                match gd.fire_place {
                    Some(p) if gd.standoff_target == Some(t) => Some(p),
                    // With a friend between, on the enemy's outline where
                    // the line to the target crosses it. A regiment in its
                    // charge or its crash goes for the target itself, as a
                    // direct attack does, so every one of its soldiers runs
                    // in and the whole regiment piles up on what stops it.
                    // Its places come back to the outline when the charge is
                    // over, and under the friction contact its soldiers do
                    // not step back to them (sim/soldier/passing.rs `hold_the_frame`).
                    _ if attack_front() => {
                        if gd.charging || gd.crashing {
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
        if td.count == 0 || td.garrison.is_some() || (gd.fire_place.is_some() && gd.standoff_target == Some(t)) {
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
    /// way. "Between": the friend's centroid lies in the corridor from
    /// `g`'s centroid to `t`'s, ahead of `g`'s centroid and short of `t`'s,
    /// no further to the side of the line than half `g`'s block width
    /// across it (`sim::route::half_width`). The contact point is where the
    /// line from `g`'s centroid to `t`'s centroid first crosses the outline
    /// of the nearest enemy regiment on the way (`t`, or a living enemy
    /// whose centroid lies in the same corridor; nearest = the smallest
    /// distance along the line to its outline, `outline_entry`). The goal
    /// is on the line, `g`'s own half depth (`formation::front_offset`)
    /// short of the contact point, so `g`'s front rank stands on it.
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
        let in_corridor = |c: Vec2| {
            let s = (c - a).dot(d);
            s > 0.0 && s < len && (c - a).dot(across).abs() < half
        };
        let friend = self
            .list
            .iter()
            .enumerate()
            .any(|(f, fd)| f != g && fd.team == gd.team && fd.count > 0 && in_corridor(fd.centroid));
        let mut edge = outline_entry(td, a, d);
        for (h, hd) in self.list.iter().enumerate() {
            if h != t && hd.team != gd.team && hd.count > 0 && in_corridor(hd.centroid) {
                edge = edge.min(outline_entry(hd, a, d));
            }
        }
        Some((a + d * (edge - crate::formation::front_offset(gd)), a + d * edge, friend))
    }
}

/// The attack front: how far along the line from `a` in the unit
/// direction `d` it first meets regiment `hd`'s outline. The outline is
/// the formation code's own block (`formation::block_rect`: about the
/// centroid, turned to the facing, files and ranks at the spacing as the
/// block stands, open order included; a blob or a block with no files a
/// disc of its footprint radius) without its metre of margin, so its
/// front edge is the front rank (`formation::front_offset`), its sides
/// the flank files and its back the rear rank. A line that misses the
/// outline (only for an enemy beside the line, never the target, which
/// the line runs to) meets it where the outline's nearest corner stands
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
}

/// RMB press/drag state for order issuing.
#[derive(Resource, Default)]
struct OrderDrag {
    /// Ground point at RMB press (None = no press in flight).
    start: Option<Vec2>,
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
        group.lane_fill = None;
        group.lane = false;
        // March facing the way we're going: the front rank leads.
        let dir = dest - group.centroid;
        if group.shape == FormShape::Rect && dir.length() > 1.0 {
            group.facing = facing_of(dir);
            group.reform = true;
        }
    }
}

/// A click order on the map: on a lane, the lane's places from the end
/// of the free stretch nearer the click (`lane_layout` with a line of no
/// length); anywhere else
/// `order_regiments`. Returns whether any regiment was ordered: a click
/// on a lane with no room for any of them orders nobody, and is never a
/// march to the point on the wall itself.
/// `click_order`, with the `[order]` lines of the regiments it narrowed
/// to make room (`log_made_room`).
pub fn click_order_logged(groups: &mut Groups, terrain: &Terrain, selected: &[usize], target: Vec2, t: f32) -> bool {
    let before = orders_now(groups);
    let given = click_order(groups, terrain, selected, target);
    log_made_room(t, groups, selected, &before);
    given
}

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
        group.lane_fill = None;
        // An archer regiment with its bows turns and dresses only when it
        // has to march (sim/job.rs): in range it shoots where it stands.
        // With swords out its order is a charge like any other.
        if group.kind == crate::unit_types::KIND_ARCHER && !group.melee {
            continue;
        }
        let dir = target_c - group.centroid;
        if group.shape == FormShape::Rect && dir.length() > 1.0 {
            group.facing = facing_of(dir);
            group.reform = true;
        }
    }
}

fn enemy_regiment_at(groups: &Groups, p: Vec2) -> Option<u32> {
    crate::selection::regiment_at(groups, p, true)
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
        placements.push(LinePlacement { g, anchor, facing, files, lane: false });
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
    // A new order ends a fill of the lane; the lane order starts its own
    // after this.
    gd.lane_fill = None;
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

/// An order onto the wall that got none, for want of room: the clock, the
/// regiments, where the order was and why there was no room
/// (`no_room_why`), in the output and in the play log.
pub fn log_no_room(t: f32, selected: &[usize], what: &str, why: &str) {
    let gs: Vec<String> = selected.iter().map(|g| format!("g{g}")).collect();
    let line = format!("no room on the lane: t={t:.1}s {} got no order: {what}: {why}", gs.join(" "));
    info!("{line}");
    crate::play_log::order_line(&line);
}

/// The `[order]` lines of the regiments an order narrowed, slid or
/// unstacked to make room on the walk (`make_room`): every regiment outside
/// `selected` whose order or files differ from `before`; "unstacked" for
/// one that stood behind or before another of the walk's regiments and
/// now stands beside them.
pub fn log_made_room(t: f32, groups: &Groups, selected: &[usize], before: &[(Option<Order>, u32)]) {
    // Each regiment of the lane's stretch along it before the order and
    // after it, the ordered ones left out.
    let on_lane = |g: usize| groups.list[g].lane && !selected.contains(&g) && groups.list[g].count > 0;
    let at = |g: usize, o: Option<Order>| match o {
        Some(Order::Move(q)) => q,
        _ => groups.list[g].anchor,
    };
    let stretch = |g: usize, (o, files): (Option<Order>, u32)| lane_stretch(&groups.list[g], at(g, o), files);
    let was_runs: Vec<Option<(f32, f32)>> = (0..groups.list.len()).map(|g| on_lane(g).then(|| stretch(g, before[g]))).collect();
    let now_runs: Vec<Option<(f32, f32)>> = (0..groups.list.len()).map(|g| on_lane(g).then(|| stretch(g, (groups.list[g].order, groups.list[g].files)))).collect();
    let team = |g: usize, h: usize| groups.list[g].team == groups.list[h].team;
    let over = |runs: &[Option<(f32, f32)>], g: usize| {
        let Some(r) = runs[g] else { return false };
        runs.iter().enumerate().any(|(h, s)| h != g && team(g, h) && s.is_some_and(|s| near_run(r, s)))
    };
    for (g, (gd, was)) in groups.list.iter().zip(before).enumerate() {
        if selected.contains(&g) || (gd.order, gd.files) == *was {
            continue;
        }
        if let Some(Order::Move(p)) = gd.order {
            let from = at(g, was.0);
            // Stood behind or before another regiment, and now beside them.
            let how = if over(&was_runs, g) && !over(&now_runs, g) { "unstacked" } else { made_room_how(gd, (from, was.1), (p, gd.files)) };
            log_order(t, g, gd, &format!("line to ({:.1}, {:.1}) facing {:.3} files {}, {how} to make room", p.x, p.y, gd.facing, gd.files));
        }
    }
}

/// How an order changed regiment `gd`'s block on the walk to make room,
/// from `was` to `now` (its point and files): "slid" when it keeps its
/// files, "narrowed" when it keeps an end of its block, else "narrowed and
/// slid".
fn made_room_how(gd: &GroupData, was: (Vec2, u32), now: (Vec2, u32)) -> &'static str {
    let (a, b) = (lane_stretch(gd, was.0, was.1), lane_stretch(gd, now.0, now.1));
    if was.1 == now.1 {
        "slid"
    } else if (a.0 - b.0).abs() < 0.01 || (a.1 - b.1).abs() < 0.01 {
        "narrowed"
    } else {
        "narrowed and slid"
    }
}

/// The stretch along the lane (`lane_u`) of regiment `gd`'s outer files'
/// centres, the ranks' shift included, with its block's centre at `at`
/// and `files` wide.
fn lane_stretch(gd: &GroupData, at: Vec2, files: u32) -> (f32, f32) {
    let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind).x;
    let stagger = crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind);
    let n = (gd.count as u32).max(1);
    let files = files.clamp(1, n);
    let half = (files - 1) as f32 * 0.5 * pitch + if n > files { 0.5 * stagger } else { 0.0 };
    let u = crate::town_layout::lane_u(at.x);
    (u - half, u + half)
}

/// Every regiment's order and files, for `log_made_room`.
pub fn orders_now(groups: &Groups) -> Vec<(Option<Order>, u32)> {
    groups.list.iter().map(|gd| (gd.order, gd.files)).collect()
}

/// Lay `picked` regiments along a lane from `a` toward `b` (a click is
/// `a == b`): each block faces out, its places are the lane's pitch apart
/// with every other rank shifted half a file (`formation::lane_pitch`,
/// `lane_stagger`), its files are the fewest its men need in the rows it
/// stands in and one more for each file's pitch of its share of the drag,
/// and its run starts at the order's point and goes along the drag; for a
/// click it starts at the nearer end of the free stretch the click lands
/// in and goes toward its other end (`click_start`); each regiment after
/// the first goes on from the one before (`lane_run`). Over its stretch
/// it takes the rows the team's other regiments there leave free (`lane_runs`):
/// behind a regiment whose stretch its own meets, at the front where
/// nobody stands, in front of or behind one that leaves rows free on both
/// sides as the order's point across the lane is nearer. Where its stretch leaves it no row it
/// slides along the lane past the regiment that fills them. The regiments
/// keep their order along the drag, each run after the one before it.
///
/// A regiment gets a placement only where its whole run is on the lane
/// in rows nobody else holds: where the drawn width has no such place it
/// takes the least width the free rows allow, and where that has none
/// either it gets no placement and keeps the order it had. Places are
/// never laid past the lane's ends or over another regiment's.
fn lane_layout(groups: &Groups, lane: &Lane, picked: &[usize], a: Vec2, b: Vec2) -> Vec<LinePlacement> {
    let from = if a == b { LaneFrom::Click } else { LaneFrom::Point };
    lane_layout_from(groups, lane, picked, a, b, from)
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
    let layout = lane_layout_from(groups, &lane, &[g], from, from, LaneFrom::Point);
    if layout.is_empty() {
        return false;
    }
    apply_line_order(groups, layout, from, from);
    true
}

/// Where the first run of a lane order is laid.
#[derive(Clone, Copy, PartialEq)]
enum LaneFrom {
    /// From the order's point along the drag.
    Point,
    /// From the nearer end of the free stretch the click lands in
    /// (`click_start`).
    Click,
    /// About the order's point as its middle: a regiment standing there
    /// keeps its stretch (`lane_fit`).
    About,
}

/// `lane_layout`, its first run laid as `from` says.
fn lane_layout_from(groups: &Groups, lane: &Lane, picked: &[usize], a: Vec2, b: Vec2, from: LaneFrom) -> Vec<LinePlacement> {
    lane_layout_noted(groups, lane, picked, a, b, from, &mut Vec::new())
}

/// Why an order onto the walk at `a` (to `b`; a click is `a == b`) gives
/// `selected` no room: for each regiment left without a placement, the
/// room `make_room` measured and what the walk's regiments need of it.
/// Empty off the walk.
pub fn no_room_why(groups: &Groups, terrain: &Terrain, selected: &[usize], a: Vec2, b: Vec2) -> String {
    let Some(lane) = lane_at(terrain, a).or_else(|| lane_at(terrain, b)) else { return String::new() };
    let picked: Vec<usize> = selected.iter().copied().filter(|&g| groups.list[g].count > 0 && !groups.list[g].state.is_broken()).collect();
    if picked.is_empty() {
        return String::new();
    }
    let mut notes = Vec::new();
    let from = if a == b { LaneFrom::Click } else { LaneFrom::Point };
    lane_layout_noted(groups, &lane, &picked, a, b, from, &mut notes);
    notes.join("; ")
}

/// `lane_layout_from`, with the reason each regiment it leaves without a
/// placement got none in `notes`.
fn lane_layout_noted(groups: &Groups, lane: &Lane, picked: &[usize], a: Vec2, b: Vec2, from: LaneFrom, notes: &mut Vec<String>) -> Vec<LinePlacement> {
    use crate::town_layout::{lane_u, lane_x};
    // Along the walk everything is measured with the drums left out
    // (town_layout.rs `lane_u`): a run's stretch is its files' stretch, and
    // its places skip the drums it is laid across.
    let world_lane = lane;
    let lane = &Lane { along: (lane_u(lane.along.0), lane_u(lane.along.1)), ..*lane };
    let mut held = lane_runs(groups, world_lane, groups.list[picked[0]].team, picked);
    let (mut cursor, dir) = if from == LaneFrom::Click {
        let gd = &groups.list[picked[0]];
        click_start(lane, &held, lane_u(a.x), crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind).y)
    } else {
        (lane_u(a.x), if b.x >= a.x { 1.0 } else { -1.0 })
    };
    let facing = lane.facing();
    let body = crate::sim::soldier::body_distance();
    let mut segs: Vec<(usize, f32)> =
        picked.iter().map(|&g| (g, groups.list[g].centroid.x * dir)).collect();
    segs.sort_unstable_by(|x, y| x.1.total_cmp(&y.1));
    let len = (lane_u(b.x) - lane_u(a.x)).abs();
    let total: usize = picked.iter().map(|&g| groups.list[g].count).sum();
    let mut placements = Vec::with_capacity(segs.len());
    // The standing regiments narrowed or slid to make room (`make_room`),
    // and where along the lane the next regiment's order lands.
    let mut narrowed: Vec<LinePlacement> = Vec::new();
    let mut at = lane_u(a.x);
    for (g, _) in segs {
        let gd = &groups.list[g];
        let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
        let stagger = crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind);
        let share = len * gd.count as f32 / total as f32;
        let n = gd.count as u32;
        let width = |files: u32| (files - 1) as f32 * pitch.x + if n > files { stagger } else { 0.0 } + body;
        // The drag widens the block from its deepest at once: each file's
        // pitch of drag adds a file to the fewest the free rows allow.
        let extra = (share / pitch.x).floor() as u32;
        let shape = RunShape { n, pitch: pitch.y, width: &width };
        let centred = from == LaneFrom::About && placements.is_empty();
        let placed = [extra, 0].into_iter().find_map(|extra| lane_run(lane, &held, cursor, centred, a.y, dir, extra, &shape));
        // No room where the order lands: the regiments along the walk make
        // room (`make_room`). A regiment that only keeps its stretch
        // (`About`) moves nobody.
        let placed = placed.or_else(|| {
            if from == LaneFrom::About {
                return None;
            }
            let order = MadeRoomFor { g, at, click: from == LaneFrom::Click && placements.is_empty(), dir, across: a.y };
            make_room(groups, lane, &mut held, &mut narrowed, &order, &shape).map_err(|why| notes.push(why)).ok()
        });
        let Some((files, run, front)) = placed else { continue };
        let ranks = n.div_ceil(files);
        let anchor = Vec2::new(lane_x((run.0 + run.1) * 0.5), front - (ranks - 1) as f32 * 0.5 * pitch.y);
        cursor = if dir > 0.0 { run.1 + LINE_REG_GAP } else { run.0 - LINE_REG_GAP };
        at = cursor;
        held.push(Held { run, back: front - (ranks - 1) as f32 * pitch.y, front, g: None });
        placements.push(LinePlacement { g, anchor, facing, files, lane: true });
    }
    placements.extend(narrowed);
    placements
}

/// Where an order onto the lane lands, for `make_room`: the regiment
/// ordered, the point along the lane (`lane_u`), whether it is a click
/// (laid from the nearer end of its stretch) or a drag (laid from the
/// point along `dir`), and the point across the lane.
struct MadeRoomFor {
    g: usize,
    at: f32,
    click: bool,
    dir: f32,
    across: f32,
}

/// One block of the row along the lane (`make_room`): runs of `held`
/// closer than `LINE_REG_GAP` to each other taken as one (a regiment
/// standing behind or before another in its free rows), their stretch,
/// their indices into `held`, and whether every one of them may be moved
/// (`may_make_room`).
struct RowBlock {
    lo: f32,
    hi: f32,
    members: Vec<usize>,
    movable: bool,
}

/// Whether regiment `gd` may be narrowed or slid along the lane to make
/// room for another's order (`make_room`): one of the team's regiments
/// laid on the lane (`GroupData::lane`) as a block facing out, not told to
/// attack, not fighting, not broken and holding no tower.
fn may_make_room(gd: &GroupData, lane: &Lane) -> bool {
    gd.lane
        && gd.shape == FormShape::Rect
        && gd.garrison.is_none()
        && !gd.engaged
        && !gd.state.is_broken()
        && !matches!(gd.order, Some(Order::Attack(_)))
        && (gd.facing - lane.facing()).abs() < 1e-3
}

/// A regiment the lane has no room for where its order lands, given room
/// by the team's regiments along the lane. The row is the blocks of
/// `held` from one end of the lane to the other (`RowBlock`); the order
/// lands in the free stretch between two of them, or a block and the
/// lane's end, that `order.at` is in; an order on a block lands beside it,
/// on the side whose room changes the fewest regiments by the least, the
/// side nearer the point where both change the same. When that
/// stretch is shorter than the regiment at its fewest files (the lane's
/// full depth of ranks), it is widened by the blocks on each side of it up
/// to the nearest one that may not move (`may_make_room`) or the lane's
/// end, which bound it (`room_at`). None of them is changed, and the
/// reason is returned for the log, when no stretch the order lands in can
/// be made long enough. Each regiment changed gets a placement in
/// `narrowed` and its new run in `held`.
fn make_room(groups: &Groups, lane: &Lane, held: &mut Vec<Held>, narrowed: &mut Vec<LinePlacement>, order: &MadeRoomFor, shape: &RunShape) -> Result<(u32, (f32, f32), f32), String> {
    let deepest = rows_between(lane.across.1, lane.across.0, shape.pitch);
    if deepest == 0 {
        return Err(format!("g{} has no rank on the walk", order.g));
    }
    let need = (shape.width)(shape.n.div_ceil(deepest));
    // Every regiment's files, those this order already changed as it
    // changed them.
    let files: Vec<u32> = (0..groups.list.len())
        .map(|g| narrowed.iter().find(|q| q.g == g).map_or_else(|| groups.list[g].files.min(groups.list[g].count as u32), |q| q.files))
        .collect();
    let mut by_start: Vec<usize> = (0..held.len()).collect();
    by_start.sort_unstable_by(|&i, &j| held[i].run.0.total_cmp(&held[j].run.0));
    let mut row: Vec<RowBlock> = Vec::new();
    for i in by_start {
        let h = held[i];
        let movable = h.g.is_some_and(|g| may_make_room(&groups.list[g], lane));
        match row.last_mut() {
            Some(b) if near_run(h.run, (b.lo, b.hi)) => {
                b.hi = b.hi.max(h.run.1);
                b.members.push(i);
                b.movable &= movable;
            }
            _ => row.push(RowBlock { lo: h.run.0, hi: h.run.1, members: vec![i], movable }),
        }
    }
    let p = order.at;
    let slots: Vec<usize> = match row.iter().position(|b| p > b.lo - LINE_REG_GAP && p < b.hi + LINE_REG_GAP) {
        None => vec![row.iter().take_while(|b| b.hi + LINE_REG_GAP <= p).count()],
        Some(k) if p - row[k].lo <= row[k].hi - p => vec![k, k + 1],
        Some(k) => vec![k + 1, k],
    };
    // Of the stretches the order lands in that can be made long enough,
    // the one that changes the fewest regiments, then moves their blocks'
    // ends the least, then the one nearer the point.
    let mut why = Vec::new();
    let mut best: Option<(usize, f32, Room)> = None;
    for k in slots {
        match room_at(groups, lane, held, &row, &files, k, need, order, shape) {
            Ok(made) => {
                let moved: f32 = held.iter().zip(&made.0).map(|(a, b)| (a.run.0 - b.run.0).abs().max((a.run.1 - b.run.1).abs())).sum();
                let changed = made.1.len();
                if best.as_ref().is_none_or(|b| changed < b.0 || (changed == b.0 && moved < b.1 - 1e-3)) {
                    best = Some((changed, moved, made));
                }
            }
            Err(e) => why.push(e),
        }
    }
    let Some((_, _, (trial, made, placed))) = best else { return Err(why.join(", or ")) };
    *held = trial;
    for place in made {
        narrowed.retain(|q| q.g != place.g);
        narrowed.push(place);
    }
    Ok(placed)
}

/// One block that may move for `room_at`: its index in the row, the way
/// the stretch is from it (+1: east of it), how far its near end is from
/// the order's point, the free walk beyond it (to the next block outward
/// less `LINE_REG_GAP`, or to the bound), and its regiment narrowed to its
/// fewest files with the walk that frees, for a lone regiment wider than
/// that. For a stack (a block of several regiments): the walk freed at its
/// end nearer the stretch by narrowing the one regiment whose block alone
/// reaches that end in the rows it has (`narrow`), that regiment, and the
/// walk freed by laying its regiments side by side at their fewest files
/// (`unstack`).
struct Giver {
    j: usize,
    toward: f32,
    dist: f32,
    beyond: f32,
    narrows: f32,
    inrow: f32,
    inrow_m: Option<usize>,
    unstacks: f32,
}

/// The width along the lane of regiment `gd`'s block `files` wide, as
/// `lane_layout` measures a run: its outer files' centres, the ranks'
/// shift and a body.
fn lane_width(gd: &GroupData, files: u32) -> f32 {
    let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind).x;
    let stagger = crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind);
    let n = gd.count as u32;
    (files.max(1) - 1) as f32 * pitch + if n > files { stagger } else { 0.0 } + crate::sim::soldier::body_distance()
}

/// Regiment `gd`'s fewest files on the lane: its men in the lane's full
/// depth of ranks.
fn lane_fewest(gd: &GroupData, lane: &Lane) -> u32 {
    let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind).y;
    (gd.count as u32).div_ceil(rows_between(lane.across.1, lane.across.0, pitch).max(1))
}

/// The regiments of a stack (`members`, indices into `held`: regiments
/// standing behind or before each other in their free rows) laid side by
/// side along the lane, each alone across the lane's full depth, in the
/// order their middles stand along it, from the stack's end away from the
/// room to be made (`toward`: +1, the room is east of the stack),
/// `LINE_REG_GAP` apart, no longer than `most` in all: each at its files,
/// the one nearest the room narrowed first, only as far as needed and
/// down to its fewest files (`lane_fewest`), then the next. Each block is
/// laid as a drag from its end gives it (`lane_run`). Equal middles keep
/// the stack's order. Returns each regiment's index in `held`, its run and
/// its placement; None where they are longer than `most` at their fewest
/// files, a regiment may not move (`may_make_room`) or a block is not laid
/// where it goes.
#[allow(clippy::type_complexity)]
fn unstack(groups: &Groups, lane: &Lane, held: &[Held], members: &[usize], toward: f32, most: f32, files: &[u32]) -> Option<Vec<(usize, Held, LinePlacement)>> {
    let mid = |m: usize| 0.5 * (held[m].run.0 + held[m].run.1) * toward;
    let mut order = members.to_vec();
    order.sort_by(|&a, &b| mid(a).total_cmp(&mid(b)));
    // Each regiment's index in `held`, its number, its fewest files and
    // the files it is laid at.
    let mut parts: Vec<(usize, usize, u32, u32)> = Vec::with_capacity(order.len());
    for &m in &order {
        let g = held[m].g?;
        let gd = &groups.list[g];
        if !may_make_room(gd, lane) {
            return None;
        }
        let fewest = lane_fewest(gd, lane);
        parts.push((m, g, fewest, files[g].max(fewest)));
    }
    let width = |g: usize, f: u32| lane_width(&groups.list[g], f);
    let total = |parts: &[(usize, usize, u32, u32)]| parts.iter().map(|p| width(p.1, p.3)).sum::<f32>() + (parts.len() - 1) as f32 * LINE_REG_GAP;
    for i in (0..parts.len()).rev() {
        let over = total(&parts) - most;
        if over <= 0.0 {
            break;
        }
        let (_, g, fewest, f) = parts[i];
        let now = width(g, f);
        parts[i].3 = (fewest..f).rev().find(|&k| now - width(g, k) >= over).unwrap_or(fewest);
    }
    if total(&parts) > most + 1e-3 {
        return None;
    }
    let mut laid: Vec<Held> = held.iter().enumerate().filter(|(i, _)| !members.contains(i)).map(|(_, h)| *h).collect();
    let lo = members.iter().map(|&m| held[m].run.0).fold(f32::INFINITY, f32::min);
    let hi = members.iter().map(|&m| held[m].run.1).fold(f32::NEG_INFINITY, f32::max);
    let mut cursor = if toward > 0.0 { lo } else { hi };
    let mut out = Vec::with_capacity(parts.len());
    for &(m, g, fewest, f) in &parts {
        let gd = &groups.list[g];
        let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
        let w = |files: u32| lane_width(gd, files);
        let shape = RunShape { n: gd.count as u32, pitch: pitch.y, width: &w };
        let (got, run, front) = lane_run(lane, &laid, cursor, false, held[m].front, toward, f - fewest, &shape)?;
        let start = if toward > 0.0 { run.0 } else { run.1 };
        if got != f || (start - cursor).abs() > 0.01 {
            return None;
        }
        let ranks = (gd.count as u32).div_ceil(got);
        let h = Held { run, back: front - (ranks - 1) as f32 * pitch.y, front, g: Some(g) };
        let anchor = Vec2::new(crate::town_layout::lane_x((run.0 + run.1) * 0.5), front - (ranks - 1) as f32 * 0.5 * pitch.y);
        laid.push(h);
        out.push((m, h, LinePlacement { g, anchor, facing: lane.facing(), files: got, lane: true }));
        cursor = if toward > 0.0 { run.1 + LINE_REG_GAP } else { run.0 - LINE_REG_GAP };
    }
    Some(out)
}

/// Room made on the lane (`room_at`): every run, the placements of the
/// regiments changed, and the ordered regiment's files, run and front.
type Room = (Vec<Held>, Vec<LinePlacement>, (u32, (f32, f32), f32));

/// `make_room` in the free stretch between row blocks `k - 1` and `k`
/// (`k == 0`: from the lane's start; `k == row.len()`: to its end). The
/// blocks that may move on each side of it, outward to the first that may
/// not or to the lane's end, are taken nearest the order's point first
/// until what they can give covers the stretch's shortfall: each lone
/// regiment wider than its fewest files can be narrowed to them, and each
/// block slid over the free walk beyond it. Of those taken, the regiments
/// wider than their fewest files are narrowed first, nearest first and
/// only as far as needed, keeping the end of the block away from the
/// stretch (`narrow`); then the blocks are slid away from the stretch,
/// nearest first and only as far as needed, keeping their order along the
/// lane, their files and their rows. A block nearer the stretch than a
/// narrowed regiment slides into the walk it frees. The regiment then
/// stands in the stretch at its fewest files: a click's from the
/// stretch's end nearer the click, a drag's from its point along the drag,
/// moved inside the stretch. Returns the new runs, the placements of the
/// regiments changed and the ordered regiment's run; or the room between
/// the bounds and what the blocks between them and the ordered regiment
/// need of it at their fewest files.
///
/// Where every block taken so gives too little, the stacks (blocks of
/// several regiments standing behind or before each other in their free
/// rows) give the rest, nearest first, each only as far as needed and
/// keeping its end away from the stretch: where narrowing in its rows the
/// one regiment whose block alone reaches its end nearer the stretch is
/// enough (`narrow`), that one is narrowed; else its regiments are laid
/// side by side (`unstack`). The arithmetic counts each stack at the
/// least of the two.
#[allow(clippy::too_many_arguments)]
fn room_at(groups: &Groups, lane: &Lane, held: &[Held], row: &[RowBlock], files: &[u32], k: usize, need: f32, order: &MadeRoomFor, shape: &RunShape) -> Result<Room, String> {
    let gap = LINE_REG_GAP;
    let west_fixed = (0..k).rev().find(|&j| !row[j].movable);
    let east_fixed = (k..row.len()).find(|&j| !row[j].movable);
    // The blocks that may move, outward from the stretch, and the bound
    // beyond them on each side.
    let west: Vec<usize> = (west_fixed.map_or(0, |j| j + 1)..k).rev().collect();
    let east: Vec<usize> = (k..east_fixed.unwrap_or(row.len())).collect();
    let west_bound = west_fixed.map_or(lane.along.0, |j| row[j].hi + gap);
    let east_bound = east_fixed.map_or(lane.along.1, |j| row[j].lo - gap);
    let lo = west.first().map_or(west_bound, |&j| row[j].hi + gap);
    let hi = east.first().map_or(east_bound, |&j| row[j].lo - gap);
    let p = order.at;
    let narrowest = |j: usize, toward: f32| {
        let [m] = row[j].members[..] else { return None };
        let g = held[m].g?;
        narrow(groups, lane, held, m, toward, f32::INFINITY, files[g]).map(|(h, _)| (held[m].run.1 - held[m].run.0) - (h.run.1 - h.run.0))
    };
    // What a stack can give at its end nearer the stretch (`toward`: +1,
    // the stretch is east of it): the walk freed by narrowing in its rows
    // the one regiment whose block alone reaches that end until it stands
    // within the stretch of the others behind or before it, as a run laid
    // in their free rows stands (`lane_run`), and that regiment; and the
    // walk freed by laying its regiments side by side at their fewest
    // files (`unstack`).
    let stack_gives = |j: usize, toward: f32| -> (f32, Option<usize>, f32) {
        let members = &row[j].members;
        if members.len() < 2 {
            return (0.0, None, 0.0);
        }
        let near = |run: (f32, f32)| if toward > 0.0 { run.1 } else { -run.0 };
        let m = members.iter().copied().max_by(|&a, &b| near(held[a].run).total_cmp(&near(held[b].run))).unwrap_or(members[0]);
        let next = members.iter().filter(|&&o| o != m).map(|&o| near(held[o].run)).fold(f32::NEG_INFINITY, f32::max);
        let inrow = held[m]
            .g
            .and_then(|g| narrow(groups, lane, held, m, toward, f32::INFINITY, files[g]))
            .map_or(0.0, |(h, _)| near(held[m].run) - near(h.run).max(next));
        let side_by_side: f32 = members.iter().filter_map(|&o| held[o].g).map(|g| lane_width(&groups.list[g], lane_fewest(&groups.list[g], lane))).sum::<f32>() + (members.len() - 1) as f32 * gap;
        (inrow.max(0.0), Some(m), (row[j].hi - row[j].lo - side_by_side).max(0.0))
    };
    let mut givers: Vec<Giver> = Vec::new();
    for (t, &j) in west.iter().enumerate() {
        let beyond = west.get(t + 1).map_or(row[j].lo - west_bound, |&n| row[j].lo - gap - row[n].hi);
        let (inrow, inrow_m, unstacks) = stack_gives(j, 1.0);
        givers.push(Giver { j, toward: 1.0, dist: p - row[j].hi, beyond: beyond.max(0.0), narrows: narrowest(j, 1.0).unwrap_or(0.0), inrow, inrow_m, unstacks });
    }
    for (t, &j) in east.iter().enumerate() {
        let beyond = east.get(t + 1).map_or(east_bound - row[j].hi, |&n| row[n].lo - gap - row[j].hi);
        let (inrow, inrow_m, unstacks) = stack_gives(j, -1.0);
        givers.push(Giver { j, toward: -1.0, dist: row[j].lo - p, beyond: beyond.max(0.0), narrows: narrowest(j, -1.0).unwrap_or(0.0), inrow, inrow_m, unstacks });
    }
    givers.sort_by(|x, y| x.dist.total_cmp(&y.dist));
    // The arithmetic: the room between the bounds and the blocks in it,
    // the ordered regiment among them, at their fewest files with a gap
    // between each two; a stack that gives more laid side by side than in
    // its rows, as its regiments side by side.
    let name = |j: usize| {
        let gs: Vec<String> = row[j].members.iter().map(|&m| held[m].g.map_or("the order's run".to_string(), |g| format!("g{g}"))).collect();
        if gs.len() > 1 { format!("{} stacked", gs.join("+")) } else { gs.join("+") }
    };
    let giver = |j: usize| givers.iter().find(|x| x.j == j);
    let side_by_side = |j: usize| giver(j).is_some_and(|x| x.unstacks > x.inrow);
    let fewest_of = |j: usize| {
        let w = row[j].hi - row[j].lo;
        w - giver(j).map_or(0.0, |x| x.narrows + x.inrow.max(x.unstacks))
    };
    let term = |j: usize| {
        if !side_by_side(j) {
            return format!("{} {:.2}", name(j), fewest_of(j));
        }
        let mut ms = row[j].members.clone();
        ms.sort_by(|&a, &b| (held[a].run.0 + held[a].run.1).total_cmp(&(held[b].run.0 + held[b].run.1)));
        let gs: Vec<String> = ms.iter().filter_map(|&m| held[m].g).map(|g| format!("g{g} {:.2}", lane_width(&groups.list[g], lane_fewest(&groups.list[g], lane)))).collect();
        gs.join(" + ")
    };
    let bound = |fixed: Option<usize>, end: &str| fixed.map_or(end.to_string(), |j| format!("{} (may not move)", name(j)));
    let mut terms: Vec<String> = west.iter().rev().map(|&j| term(j)).collect();
    terms.push(format!("g{} {:.2}", order.g, need));
    terms.extend(east.iter().map(|&j| term(j)));
    let gaps = west.len() + east.len() + west.iter().chain(&east).filter(|&&j| side_by_side(j)).map(|&j| row[j].members.len() - 1).sum::<usize>();
    let sum: f32 = west.iter().chain(&east).map(|&j| fewest_of(j)).sum::<f32>() + need + (west.len() + east.len()) as f32 * gap;
    let room = east_bound - west_bound;
    let arithmetic = format!(
        "between {} and {}, {room:.2} m: {} + {gaps} {} of {gap:.0} = {sum:.2} m {} {room:.2}",
        bound(west_fixed, "the walk's west end"),
        bound(east_fixed, "the walk's east end"),
        terms.join(" + "),
        if gaps == 1 { "gap" } else { "gaps" },
        if sum <= room { "<=" } else { ">" },
    );
    let mut trial = held.to_vec();
    let mut made: Vec<LinePlacement> = Vec::new();
    let (mut lo2, mut hi2) = (lo, hi);
    let short = need - (hi - lo);
    if short > 0.0 {
        // A thousandth of a metre over: the stretch then holds the run with
        // the gap on both sides whole.
        let short = short + 1e-3;
        let mut taken = 0;
        let mut can = 0.0;
        while can < short && taken < givers.len() {
            can += givers[taken].narrows + givers[taken].beyond;
            taken += 1;
        }
        // Still short with every regiment narrowed and every block slid:
        // the stacks give the rest.
        let stacked: f32 = if can < short - 2e-3 { givers.iter().map(|x| x.inrow.max(x.unstacks)).sum() } else { 0.0 };
        if can + stacked < short - 2e-3 {
            return Err(format!("{arithmetic}, {:.2} of {short:.2} m to be made", can + stacked));
        }
        let mut left = short;
        let (mut west_d, mut east_d) = (0.0f32, 0.0f32);
        for x in givers[..taken].iter().filter(|x| x.narrows > 0.0) {
            if left <= 0.0 {
                break;
            }
            let m = row[x.j].members[0];
            let Some(g) = trial[m].g else { continue };
            let Some((h, place)) = narrow(groups, lane, &trial, m, x.toward, left, files[g]) else { continue };
            let gave = (trial[m].run.1 - trial[m].run.0) - (h.run.1 - h.run.0);
            trial[m] = h;
            made.push(place);
            left -= gave;
            *(if x.toward > 0.0 { &mut west_d } else { &mut east_d }) += gave;
        }
        for x in &givers[..taken] {
            if left <= 0.0 {
                break;
            }
            let slide = left.min(x.beyond);
            left -= slide;
            *(if x.toward > 0.0 { &mut west_d } else { &mut east_d }) += slide;
        }
        let span = |trial: &[Held], j: usize| {
            row[j].members.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |s, &m| (s.0.min(trial[m].run.0), s.1.max(trial[m].run.1)))
        };
        // The stacks, nearest first, each as far as needed, keeping its
        // end away from the stretch: the one regiment reaching its near end
        // narrowed in its rows where that is enough, as far as it must to
        // stand within the others' stretch, else its regiments laid side by
        // side (`unstack`).
        if stacked > 0.0 {
            for x in givers.iter().filter(|x| x.inrow.max(x.unstacks) > 0.0) {
                if left <= 0.0 {
                    break;
                }
                let near = |s: (f32, f32)| if x.toward > 0.0 { s.1 } else { -s.0 };
                let was = span(&trial, x.j);
                let in_rows = x.inrow >= left || x.inrow >= x.unstacks;
                if let (true, Some(m)) = (in_rows, x.inrow_m) {
                    let Some(g) = trial[m].g else { continue };
                    let Some((h, place)) = narrow(groups, lane, &trial, m, x.toward, left.max(x.inrow), files[g]) else { continue };
                    trial[m] = h;
                    made.push(place);
                } else {
                    let most = (was.1 - was.0 - left).max(was.1 - was.0 - x.unstacks);
                    let Some(laid) = unstack(groups, lane, &trial, &row[x.j].members, x.toward, most, files) else {
                        return Err(format!("{arithmetic}, {} not laid side by side", name(x.j)));
                    };
                    for (m, h, place) in laid {
                        trial[m] = h;
                        made.push(place);
                    }
                }
                let gave = near(was) - near(span(&trial, x.j));
                left -= gave;
                *(if x.toward > 0.0 { &mut west_d } else { &mut east_d }) += gave;
            }
        }
        // Each block pushed only as far as the one nearer the stretch
        // needs, so a block beyond free walk stays.
        let mut shifted: Vec<(usize, f32)> = Vec::new();
        let mut edge = lo - west_d;
        for &j in &west {
            let (blo, bhi) = span(&trial, j);
            let to = bhi.min(edge - gap);
            if to >= bhi - 1e-6 {
                break;
            }
            shifted.extend(row[j].members.iter().map(|&m| (m, to - bhi)));
            edge = blo + (to - bhi);
        }
        let mut edge = hi + east_d;
        for &j in &east {
            let (blo, bhi) = span(&trial, j);
            let to = blo.max(edge + gap);
            if to <= blo + 1e-6 {
                break;
            }
            shifted.extend(row[j].members.iter().map(|&m| (m, to - blo)));
            edge = bhi + (to - blo);
        }
        for &(m, d) in &shifted {
            trial[m].run = (trial[m].run.0 + d, trial[m].run.1 + d);
            let Some(g) = trial[m].g else { continue };
            let h = trial[m];
            let anchor = Vec2::new(crate::town_layout::lane_x((h.run.0 + h.run.1) * 0.5), (h.back + h.front) * 0.5);
            match made.iter_mut().find(|q| q.g == g) {
                Some(q) => q.anchor = anchor,
                None => made.push(LinePlacement { g, anchor, facing: lane.facing(), files: files[g], lane: true }),
            }
        }
        let past = |m: usize| trial[m].run.0 < lane.along.0 - 1e-3 || trial[m].run.1 > lane.along.1 + 1e-3;
        if shifted.iter().any(|&(m, _)| past(m)) {
            return Err(format!("{arithmetic}, a block slid past the walk's end"));
        }
        lo2 = west.first().map_or(west_bound, |&j| span(&trial, j).1 + gap);
        hi2 = east.first().map_or(east_bound, |&j| span(&trial, j).0 - gap);
        if hi2 - lo2 < need - 1e-3 {
            return Err(format!("{arithmetic}, {:.2} m made of {need:.2}", hi2 - lo2));
        }
    }
    let (start, dir) = if order.click {
        if (p - lo2).abs() <= (hi2 - p).abs() { (lo2, 1.0) } else { (hi2, -1.0) }
    } else if order.dir > 0.0 {
        (p.clamp(lo2, (hi2 - need).max(lo2)), 1.0)
    } else {
        (p.clamp((lo2 + need).min(hi2), hi2), -1.0)
    };
    let placed = lane_run(lane, &trial, start, false, order.across, dir, 0, shape).filter(|placed| placed.1 .0 >= lo2 - 1e-3 && placed.1 .1 <= hi2 + 1e-3);
    let Some(placed) = placed else {
        return Err(format!("{arithmetic}, no run laid in the {:.2} m made", hi2 - lo2));
    };
    Ok((trial, made, placed))
}

/// The regiment of `held[i]`, `files` wide, narrowed so the free walk on
/// its side `toward` (+1: east of it) grows by `short`, or as far as its
/// fewest files allow: its block from its far end toward that side as a
/// drag from there gives it (`lane_run`), at the most files that still
/// free `short`. None where it may not be narrowed (`may_make_room`),
/// stands at its fewest files already, or would not keep its far end.
fn narrow(groups: &Groups, lane: &Lane, held: &[Held], i: usize, toward: f32, short: f32, files: u32) -> Option<(Held, LinePlacement)> {
    let h = held[i];
    let g = h.g?;
    let gd = &groups.list[g];
    if !may_make_room(gd, lane) {
        return None;
    }
    let others: Vec<Held> = held.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, h)| *h).collect();
    let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
    let stagger = crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind);
    let body = crate::sim::soldier::body_distance();
    let n = gd.count as u32;
    let width = |files: u32| (files - 1) as f32 * pitch.x + if n > files { stagger } else { 0.0 } + body;
    let shape = RunShape { n, pitch: pitch.y, width: &width };
    let far = if toward > 0.0 { h.run.0 } else { h.run.1 };
    let keeps = |run: (f32, f32)| (if toward > 0.0 { run.0 } else { run.1 } - far).abs() < 0.01;
    let (fewest, run, _) = lane_run(lane, &others, far, false, h.front, toward, 0, &shape)?;
    if files <= fewest || !keeps(run) {
        return None;
    }
    let now = h.run.1 - h.run.0;
    let to = (fewest..files).rev().find(|&f| now - width(f) >= short).unwrap_or(fewest);
    let (files, run, front) = lane_run(lane, &others, far, false, h.front, toward, to - fewest, &shape)?;
    if files != to || !keeps(run) {
        return None;
    }
    let ranks = n.div_ceil(files);
    let anchor = Vec2::new(crate::town_layout::lane_x((run.0 + run.1) * 0.5), front - (ranks - 1) as f32 * 0.5 * pitch.y);
    let held = Held { run, back: front - (ranks - 1) as f32 * pitch.y, front, g: Some(g) };
    Some((held, LinePlacement { g, anchor, facing: lane.facing(), files, lane: true }))
}

/// The lane placement of regiment `g` standing or going to `at` on the
/// lane with no placement of its own (its order ended in a halt there, or
/// it was sent there by a march, not a click): a click's block
/// (`lane_layout`) laid about `at` as its middle, so a regiment standing
/// there keeps its stretch; its anchor and files, so its ranks stand in
/// the walk's free rows. None where the lane has no room for it.
pub(crate) fn lane_fit(groups: &Groups, lane: &Lane, g: usize, at: Vec2) -> Option<(Vec2, u32)> {
    lane_layout_from(groups, lane, &[g], at, at, LaneFrom::About).first().map(|p| (p.anchor, p.files))
}

/// Where a click at `c` along the lane lays its first run, and which way
/// the runs go from there (+1 or -1 along the lane): from the end nearer
/// `c` of the free stretch `c` lands in, toward its other end. A free
/// stretch is the lane between its ends and the regiments of `held` whose
/// stretch leaves no row free at the rank pitch `pitch` (`free_rows`),
/// `LINE_REG_GAP` clear of them. Over regiments that leave rows free the
/// stretch is the one they cover, so the run stands in their free rows
/// (`lane_run`). A click on a regiment that leaves no row free starts at
/// the click, and the run slides past that regiment (`lane_run`).
fn click_start(lane: &Lane, held: &[Held], c: f32, pitch: f32) -> (f32, f32) {
    let full = |h: &Held| free_rows(lane, std::slice::from_ref(h), h.run, pitch).is_empty();
    let (mut lo, mut hi) = lane.along;
    let mut over: Option<(f32, f32)> = None;
    for h in held {
        if !full(h) {
            if (h.run.0..=h.run.1).contains(&c) {
                over = Some(over.map_or(h.run, |s| (s.0.min(h.run.0), s.1.max(h.run.1))));
            }
            continue;
        }
        let (west, east) = (h.run.0 - LINE_REG_GAP, h.run.1 + LINE_REG_GAP);
        if c > west && c < east {
            return (c, 1.0);
        }
        if east <= c {
            lo = lo.max(east);
        } else {
            hi = hi.min(west);
        }
    }
    if let Some((a, b)) = over {
        (lo, hi) = (lo.max(a), hi.min(b));
    }
    if c - lo <= hi - c { (lo, 1.0) } else { (hi, -1.0) }
}

/// Whether two stretches along the lane come closer than `LINE_REG_GAP`
/// to each other: the regiments on them stand behind or before each other,
/// not beside each other. Two laid the gap apart are beside each other;
/// the hundredth of a metre keeps the rounding of a run measured again from
/// its block's centre from putting them closer.
fn near_run(a: (f32, f32), b: (f32, f32)) -> bool {
    a.0 < b.1 + LINE_REG_GAP - 0.01 && a.1 > b.0 - LINE_REG_GAP + 0.01
}

/// A regiment's stretch of the lane (x, its outer places less and plus
/// half a body) and the centres of its places nearest the lane's back
/// and front edges, across the lane.
#[derive(Clone, Copy, Debug)]
struct Held {
    run: (f32, f32),
    back: f32,
    front: f32,
    /// The regiment standing there, for one of the team's regiments
    /// (`lane_runs`); none for a run of the order being laid.
    g: Option<usize>,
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
/// exactly, and a shieldwall behind one four ranks deep has its front rank
/// on the back edge. At the default body every spacing's depth is a
/// hundredth of a rank or more from a whole number of ranks, and the
/// margins change nothing.
fn rows_between(front: f32, rear: f32, pitch: f32) -> u32 {
    if front < rear - 1e-4 { 0 } else { ((front - rear) / pitch + 1e-4).floor() as u32 + 1 }
}

/// The rows across the lane a run of the stretch `run` may stand in: the
/// stretches between the regiments of `held` whose runs come within
/// `LINE_REG_GAP` of it, a rank `pitch` clear of each, as (rear, front)
/// centres, back to front.
fn free_rows(lane: &Lane, held: &[Held], run: (f32, f32), pitch: f32) -> Vec<(f32, f32)> {
    let mut blocked: Vec<(f32, f32)> = held
        .iter()
        .filter(|h| near_run(run, h.run))
        .map(|h| (h.back - pitch, h.front + pitch))
        .collect();
    blocked.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
    let mut gaps = Vec::new();
    let mut rear = lane.across.0;
    for (lo, hi) in blocked {
        if lo >= rear - 1e-4 {
            gaps.push((rear, lo.min(lane.across.1)));
        }
        rear = rear.max(hi);
    }
    gaps.push((rear, lane.across.1));
    gaps.retain(|&(r, f)| rows_between(f, r, pitch) > 0);
    // A rear a hair in front of the front (`rows_between`'s margin) is the
    // one row at the front.
    gaps.iter().map(|&(r, f)| (r.min(f), f)).collect()
}

/// A run on the lane for `shape` from `start` along `dir`, or with
/// `centred` about `start` as its middle, and the rows it stands in: of
/// the rows its stretch leaves free (`free_rows`), those nearest `across`,
/// the order's point across the lane; its front rank at their front. Its
/// files are the fewest those rows allow and `extra` more, and the run is
/// widened until its men fit the rows its whole width leaves free, a
/// centred run about its middle. Where its stretch
/// leaves no row free it slides past the regiment there along `dir`, from
/// that regiment's end on, and failing that the other way; a run
/// that would pass the lane's end is moved back inside it. It stands in
/// the rows left free behind or before other regiments only where it fits
/// within the stretch they cover, moved inside it; wider, it slides past
/// them as if no row were free.
/// None where the lane has no room. Returns the files, the run and the front rank's
/// centre across the lane.
#[allow(clippy::too_many_arguments)]
fn lane_run(
    lane: &Lane,
    held: &[Held],
    start: f32,
    centred: bool,
    across: f32,
    dir: f32,
    extra: u32,
    shape: &RunShape,
) -> Option<(u32, (f32, f32), f32)> {
    let n = shape.n;
    let along = |dir: f32| {
        let mut from = start;
        let mut centred = centred;
        // Each pass widens the run or slides it past a regiment, and the
        // files never pass `n` nor a slide the lane's end: the loop ends.
        let mut files = 1;
        loop {
            let w = (shape.width)(files);
            if w > lane.along.1 - lane.along.0 + 0.01 {
                return None;
            }
            let mut run = if centred {
                (from - 0.5 * w, from + 0.5 * w)
            } else if dir > 0.0 {
                (from, from + w)
            } else {
                (from - w, from)
            };
            if run.1 > lane.along.1 {
                run = (lane.along.1 - w, lane.along.1);
            }
            if run.0 < lane.along.0 {
                run = (lane.along.0, lane.along.0 + w);
            }
            // The rows left free behind or before other regiments are its
            // only where it fits behind them: no wider than the stretch
            // they cover, and moved within it, no farther than their ends.
            // A run wider than that is not stretched thinner over them; it
            // goes beside them on the open walk, as where no row is free.
            let over = |run: (f32, f32)| {
                held.iter().filter(|h| near_run(run, h.run)).fold(None, |s: Option<(f32, f32)>, h| Some(s.map_or(h.run, |s| (s.0.min(h.run.0), s.1.max(h.run.1)))))
            };
            let mut fits = true;
            let stretch = over(run);
            if let Some((lo, hi)) = stretch {
                if w <= hi - lo + 0.01 {
                    let from = run.0.min(hi - w).max(lo);
                    run = (from, from + w);
                    fits = over(run).is_some_and(|(lo2, hi2)| run.0 >= lo2 - 0.01 && run.1 <= hi2 + 0.01);
                } else {
                    fits = false;
                }
            }
            let gaps = if fits { free_rows(lane, held, run, shape.pitch) } else { Vec::new() };
            let off = |g: &(f32, f32)| (across.clamp(g.0, g.1) - across).abs();
            let Some(&(rear, front)) = gaps.iter().min_by(|x, y| off(x).total_cmp(&off(y))) else {
                // No row free over this stretch: past the regiment it meets
                // first along the way.
                let hit = held
                    .iter()
                    .filter(|h| near_run(run, h.run))
                    .map(|h| if dir > 0.0 { h.run.1 + LINE_REG_GAP } else { h.run.0 - LINE_REG_GAP })
                    .reduce(|p, q| if dir > 0.0 { p.min(q) } else { p.max(q) })?;
                // A run from `from` on must get farther along; a centred
                // run reaches both ways from its middle, so the regiment's
                // far end is farther along for it wherever its middle is.
                let reached = if !centred {
                    from
                } else if dir > 0.0 {
                    run.0
                } else {
                    run.1
                };
                if (hit - reached) * dir <= 1e-4 || !(lane.along.0..=lane.along.1).contains(&hit) {
                    return None;
                }
                from = hit;
                centred = false;
                files = 1;
                continue;
            };
            // Behind other regiments a drag widens it only up to their
            // ends.
            let fewest = n.div_ceil(rows_between(front, rear, shape.pitch));
            let mut need = (fewest + extra).min(n);
            if let Some((lo, hi)) = stretch {
                let most = (fewest..=need).take_while(|&f| (shape.width)(f) <= hi - lo + 0.01).last().unwrap_or(fewest);
                need = need.min(most);
            }
            if need <= files {
                return Some((files, run, front));
            }
            files = need;
        }
    };
    along(dir).or_else(|| along(-dir))
}

/// The stretches of the lane (x ranges) the team's regiments other than
/// `skip` stand on or are going to, each with the centres of its places
/// nearest the lane's back and front edges, across the lane, its block taken at its
/// facing (a block facing out has its rear rank there, one facing along
/// the lane its outer file on that side): each one whose order's point,
/// or its anchor without an order, is on the lane; and a regiment of the
/// lane that was told to attack, for as long as its men are still on it
/// (archers shooting from the wall keep their places).
fn lane_runs(groups: &Groups, lane: &Lane, team: u8, skip: &[usize]) -> Vec<Held> {
    let body = crate::sim::soldier::body_distance();
    groups
        .list
        .iter()
        .enumerate()
        .filter(|(g, gd)| gd.team == team && gd.count > 0 && !skip.contains(g) && gd.shape == FormShape::Rect && gd.garrison.is_none())
        .filter_map(|(g, gd)| {
            let at = match gd.order {
                Some(Order::Move(p)) => p,
                Some(Order::Attack(_)) if gd.lane && lane.contains(gd.centroid) => gd.anchor,
                Some(Order::Attack(_)) => return None,
                None => gd.anchor,
            };
            if !lane.contains(at) {
                return None;
            }
            let files = if gd.files == 0 { crate::formation::default_files(gd.count) } else { gd.files };
            let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
            let files = files.min(gd.count as u32);
            let shift = if (gd.count as u32) > files { crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind) } else { 0.0 };
            let half_w = (files - 1) as f32 * 0.5 * pitch.x + 0.5 * shift;
            let half_d = (gd.count as u32).div_ceil(files).saturating_sub(1) as f32 * 0.5 * pitch.y;
            // The block as its slots lay it, at its facing (formation.rs
            // `assign_slots`), on the lane's axes.
            let reach = crate::formation::turned_half_extents(half_w, half_d, gd.facing);
            let half = reach.x + body * 0.5;
            let u = crate::town_layout::lane_u(at.x);
            Some(Held { run: (u - half, u + half), back: at.y - reach.y, front: at.y + reach.y, g: Some(g) })
        })
        .collect()
}

fn apply_line_order(groups: &mut Groups, layout: Vec<LinePlacement>, a: Vec2, b: Vec2) {
    let n = layout.len();
    let facing = layout.first().map(|p| p.facing).unwrap_or(0.0);
    let lane = layout.first().is_some_and(|p| p.lane);
    for p in layout {
        let gd = &mut groups.list[p.g];
        line_place(gd, p.anchor, p.facing, p.files);
        gd.lane = p.lane;
        // Coming onto the lane from off it: the men take their places as
        // they arrive. Already on it, they keep their order as any
        // reform does.
        gd.lane_fill = (p.lane && (gd.centroid.y - p.anchor.y).abs() > 3.0).then_some(LaneFill::Fresh);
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
fn deploy_zone(terrain: &Terrain) -> (Vec2, Vec2) {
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
    if crate::battle_setup::from_env().is_some_and(|s| s.open_sides) {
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
fn clamp_anchor(anchor: Vec2, he: Vec2, terrain: &Terrain, nav: Option<&crate::nav::NavGrid>) -> Vec2 {
    let (lo, hi) = deploy_zone(terrain);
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
) {
    for p in layout {
        let gd = &groups.list[p.g];
        if p.lane {
            // A lane's run is on the lane's own places already
            // (`lane_layout`), which the route grid's coarse cells do not
            // see: only the zone can move it, and moved it is a block on
            // the ground.
            let he = crate::formation::block_half_extents(gd, p.files, p.facing, true);
            if clamp_anchor(p.anchor, he, terrain, None) == p.anchor {
                continue;
            }
            p.lane = false;
        }
        let he = crate::formation::block_half_extents(gd, p.files, p.facing, false);
        p.anchor = clamp_anchor(p.anchor, he, terrain, nav);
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
        gd.lane = p.lane;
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
) {
    if picked.is_empty() {
        return;
    }
    let centroid: Vec2 =
        picked.iter().map(|&g| groups.list[g].centroid).sum::<Vec2>() / picked.len() as f32;
    for &g in picked {
        let gd = &mut groups.list[g];
        let he = crate::formation::block_half_extents(gd, gd.files, gd.facing, false);
        gd.anchor = clamp_anchor(target + (gd.centroid - centroid), he, terrain, nav);
        gd.order = None;
        gd.auto_order = false;
        gd.lane = false;
        crate::formation::snap_to_slots(units, terrain, g as u32, gd);
    }
    info!("deployment: moved {} regiments", picked.len());
}

/// The deployment zone, drawn as terrain-following gizmo lines: gold
/// boundary toward the enemy, dimmer side and back edges.
fn draw_deploy_zone(terrain: Res<Terrain>, mut gizmos: Gizmos) {
    let (lo, hi) = deploy_zone(&terrain);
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
        // A press on a tower's roof or face, read from the models' stone
        // the ray meets, gives no order: the towers are their garrisons'
        // (garrison.rs).
        let on_tower = crate::selection::cursor_hit(window, camera, cam_tf, &terrain).is_some_and(|h| tower_pick(&terrain, h).is_some());
        drag.start = if on_tower { None } else { ground };
        drag.active = false;
        drag.layout.clear();
    }
    if buttons.pressed(MouseButton::Right)
        && let (Some(start), Some(cur)) = (drag.start, ground)
    {
        drag.cur = cur;
        if !drag.active && start.distance(cur) >= ORDER_DRAG_MIN {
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
                clamp_layout_to_zone(&groups, &mut drag.layout, &terrain, routes.grid());
            }
        }
    }
    if !buttons.just_released(MouseButton::Right) {
        return;
    }
    let Some(start) = drag.start.take() else { return };
    let t = time.elapsed_secs();

    if drag.active {
        drag_release(&mut groups, &mut units, &terrain, &mut drag, &selected, deploy.active, start, &mut cues, t);
    } else {
        click_release(&mut groups, &mut units, &terrain, &routes, &selection, &selected, deploy.active, start, &mut cues, t);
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
            let gd = &groups.list[p.g];
            let was = match gd.order {
                Some(Order::Move(q)) => q,
                _ => gd.anchor,
            };
            let made_room = if selected.contains(&p.g) { String::new() } else { format!(", {} to make room", made_room_how(gd, (was, gd.files), (p.anchor, p.files))) };
            let what = format!(
                "line to ({:.1}, {:.1}) facing {:.3} files {}{made_room}",
                p.anchor.x, p.anchor.y, p.facing, p.files
            );
            log_order(t, p.g, &groups.list[p.g], &what);
        }
        apply_line_order(groups, layout, start, drag.cur);
        cues.write(crate::audio::UiCue::Move);
    }
}

/// A click let go: a placement while deploying, an attack on the enemy
/// regiment under it, or a move.
#[allow(clippy::too_many_arguments)]
#[inline]
fn click_release(
    groups: &mut Groups,
    units: &mut Units,
    terrain: &Terrain,
    routes: &crate::sim::route::Routes,
    selection: &Selection,
    selected: &[usize],
    deploy_active: bool,
    start: Vec2,
    cues: &mut MessageWriter<crate::audio::UiCue>,
    t: f32,
) {
    if deploy_active {
        // No attack targets while deploying: every click is a placement,
        // on a lane the lane's places about the click, as in battle
        // (`click_order`).
        let picked: Vec<usize> = selection.picked_controllable(groups).collect();
        if lane_at(terrain, start).is_some() {
            let mut layout = line_layout(groups, terrain, &picked, start, start, Vec2::ZERO, false);
            clamp_layout_to_zone(groups, &mut layout, terrain, routes.grid());
            if layout.is_empty() {
                let why = no_room_why(groups, terrain, &picked, start, start);
                log_no_room(t, &picked, &format!("deployment click at ({:.1}, {:.1})", start.x, start.y), &why);
                return;
            }
            deploy_place_line(groups, units, terrain, layout);
        } else {
            deploy_move(groups, units, terrain, routes.grid(), &picked, start);
        }
        cues.write(crate::audio::UiCue::Deploy);
    } else if let Some(e) = enemy_regiment_at(groups, start) {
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
    } else if !click_order_logged(groups, terrain, selected, start, t) {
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

        if total <= PREVIEW_CIRCLE_CAP {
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
    gd.anchor = gd.centroid;
    gd.order = None;
    gd.lane_fill = None;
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

    /// A run of `width` on the lane from `start` along `dir`, past the
    /// runs of `taken`, which fill every row.
    fn free_run(lane: &Lane, taken: &[(f32, f32)], start: f32, dir: f32, width: f32) -> Option<(f32, f32)> {
        let held: Vec<Held> = taken.iter().map(|&run| Held { run, back: lane.across.0, front: lane.across.1, g: None }).collect();
        let width = move |_: u32| width;
        let shape = RunShape { n: 1, pitch: 1.0, width: &width };
        lane_run(lane, &held, start, false, lane.across.1, dir, 0, &shape).map(|placed| placed.1)
    }

    #[test]
    fn a_run_slides_past_a_taken_one_and_stays_on_the_lane() {
        let lane = walk();
        assert_eq!(free_run(&lane, &[(0.0, 50.0)], 10.0, 1.0, 30.0), Some((53.0, 83.0)));
        // No room on that side of the taken run: the other way.
        let run = free_run(&lane, &[(100.0, 150.0)], 120.0, 1.0, 30.0).expect("room to the west");
        assert_eq!(run, (67.0, 97.0));
        // A start past the lane's end comes back inside it.
        let run = free_run(&lane, &[], 150.0, 1.0, 30.0).expect("an empty lane");
        assert!((run.1 - lane.along.1).abs() < 1e-4 && (run.1 - run.0 - 30.0).abs() < 1e-4);
    }

    #[test]
    fn a_lane_with_no_room_gives_no_run() {
        let lane = walk();
        // One regiment holds from the gate to the east end, the next is
        // dragged westward from west of the gate and needs 174.8 m of the
        // 136 m left.
        assert_eq!(free_run(&lane, &[(-16.4, 158.4)], -39.3, -1.0, 174.8), None);
        // Wider than the lane itself.
        assert_eq!(free_run(&lane, &[], 0.0, 1.0, lane.along.1 - lane.along.0 + 1.0), None);
    }

    /// A regiment clicked onto the walk where another stands takes the rows
    /// left free behind it only where it fits behind it: 200 men behind a
    /// 61-file block with one row free would stand 200 files wide in one
    /// rank, so they stand beside it at the walk's five ranks; 150 men
    /// behind a two-rank line of 50 files fit its three free rows at 50
    /// files, so they stand behind it.
    #[test]
    fn a_regiment_stands_behind_another_only_where_it_fits_behind_it() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
        let clear = |a: (f32, f32), b: (f32, f32)| b.1 + LINE_REG_GAP <= a.0 + 0.01 || a.1 + LINE_REG_GAP <= b.0 + 0.01;
        // On the curtain east of the gatehouse: 40 files at five ranks and
        // 21 more for the drag, 61 files four deep, one row free.
        let mut groups = Groups { list: vec![archers(200, behind), archers(200, behind)] };
        assert!(lane_order(&mut groups, &lane, 0, 20.0, 20.0 + 21.0 * pitch + 0.01));
        assert_eq!((groups.list[0].files, crate::formation::grid(&groups.list[0]).1), (61, 4));
        let a = run_of(&groups.list[0]);
        let mid = crate::town_layout::lane_x(0.5 * (a.0 + a.1));
        assert!(lane_order(&mut groups, &lane, 1, mid, mid));
        assert_eq!(crate::formation::grid(&groups.list[1]).1, 5, "beside it at five ranks");
        assert!(clear(a, run_of(&groups.list[1])), "beside it, not over it");
        // A two-rank line of 100 men in 50 files, and 150 men clicked at
        // its end: its three free rows hold them at 50 files.
        let mut groups = Groups { list: vec![archers(100, behind), archers(150, behind)] };
        assert!(lane_order(&mut groups, &lane, 0, 20.0, 20.0 + 30.0 * pitch + 0.01));
        assert_eq!((groups.list[0].files, crate::formation::grid(&groups.list[0]).1), (50, 2));
        let a = run_of(&groups.list[0]);
        let end = crate::town_layout::lane_x(a.0);
        assert!(lane_order(&mut groups, &lane, 1, end, end));
        assert_eq!((groups.list[1].files, crate::formation::grid(&groups.list[1]).1), (50, 3), "behind it in its three free rows");
        let b = run_of(&groups.list[1]);
        assert!(b.0 >= a.0 - 0.01 && b.1 <= a.1 + 0.01, "within its stretch: {b:?} in {a:?}");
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
            assert!(gd.lane, "regiment {g} is a lane's");
            assert_eq!((gd.files, crate::formation::grid(gd).1), grid, "regiment {g}");
        }
        assert!(!lane_order(&mut groups, &lane, 2, 0.0, 8.0));
        let third = &groups.list[2];
        assert!(third.order.is_none() && !third.lane && third.lane_fill.is_none());
        // A click does the same, and is no march to the point on the wall.
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        assert!(!click_order(&mut groups, &terrain, &[2], Vec2::new(0.0, crate::town_layout::WALL_Z)));
        assert!(groups.list[2].order.is_none());
    }

    /// The walk's west end, its middle and its east end, in x, the points
    /// the click tests click at. The walk's ends lie in the end drums'
    /// stretches, which its measure leaves out (`lane_u`).
    fn walk_points(lane: &Lane) -> [f32; 3] {
        let ul = lane_measure(lane);
        [lane.along.0, crate::town_layout::lane_x(0.5 * (ul.along.0 + ul.along.1)), lane.along.1]
    }

    /// A click on the walk lays the block against the nearer end of the
    /// free stretch the click lands in, so a unit standing in the block a
    /// click laid, clicked again anywhere in its own block on the same half
    /// of that stretch, keeps its block: the same point and files, and
    /// every man's place where it was.
    #[test]
    fn a_click_in_a_standing_units_block_keeps_its_block() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&walk());
        for (men, first) in [(120, 40.0), (120, -40.0), (500, 0.0), (500, 100.0)] {
            let mut units = Units::default();
            let mut groups = Groups::default();
            crate::regiments::spawn_regiment(&mut units, &terrain, &mut groups.list, 0, crate::unit_types::KIND_ARCHER, Vec2::new(first, z - 40.0), men, -1.0);
            assert!(click_order(&mut groups, &terrain, &[0], Vec2::new(first, z)));
            let Some(Order::Move(at)) = groups.list[0].order else { panic!("no order") };
            let files = groups.list[0].files;
            let run = run_of(&groups.list[0]);
            let west = crate::town_layout::lane_u(first) <= 0.5 * (ul.along.0 + ul.along.1);
            let end = if west { run.0 - ul.along.0 } else { ul.along.1 - run.1 };
            assert!(end.abs() < 1e-3, "{men} clicked at {first}: the run {run:?} against the nearer end of {:?}", ul.along);
            // The unit arrives: every man on his place, the order done.
            crate::formation::assign_slots(&mut units, 0, &mut groups.list[0]);
            for i in 0..units.len() {
                let h = at + units.home[i];
                units.pos[i] = Vec3::new(h.x, units.pos[i].y, h.y);
            }
            let gd = &mut groups.list[0];
            (gd.anchor, gd.centroid, gd.order, gd.reform) = (at, at, None, false);
            let homes = units.home.to_vec();
            // Its block's two ends and its middle, at the walk's middle line
            // and its front.
            let walk = walk();
            for u in [run.0, 0.5 * (run.0 + run.1), run.1] {
                for across in [z, z + 2.0] {
                    let click = Vec2::new(crate::town_layout::lane_x(u).clamp(walk.along.0, walk.along.1), across);
                    assert!(click_order(&mut groups, &terrain, &[0], click));
                    let gd = &groups.list[0];
                    assert!(gd.order == Some(Order::Move(at)) && gd.files == files, "{men}, clicked again at {click}: the same block");
                    crate::formation::assign_slots(&mut units, 0, &mut groups.list[0]);
                    for (i, h) in homes.iter().enumerate() {
                        assert!(units.home[i].distance(*h) < 1e-4, "man {i} keeps his place: {:?} against {h:?}", units.home[i]);
                    }
                    let gd = &mut groups.list[0];
                    (gd.order, gd.reform) = (None, false);
                }
            }
        }
    }

    /// Two regiments of 500 clicked onto an empty walk stand end to end
    /// wherever the two clicks are and in either order: the first against
    /// the walk's end nearer its click, the second against the first or
    /// against the walk's other end, whichever end of the stretch the first
    /// leaves free is nearer its click, and the walk has no room for a
    /// third.
    #[test]
    fn two_clicks_anywhere_lay_two_regiments_end_to_end() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let points = walk_points(&lane);
        for p in points {
            for q in points {
                let mut groups = Groups { list: (0..3).map(|k| archers(500, Vec2::new(-60.0 + 60.0 * k as f32, z - 40.0))).collect() };
                assert!(lane_order(&mut groups, &lane, 0, p, p), "the first at {p}");
                assert!(lane_order(&mut groups, &lane, 1, q, q), "the second at {q} after the first at {p}");
                let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
                let (lo, hi) = ul.along;
                let mid = |u: f32| u <= 0.5 * (lo + hi);
                let first_west = mid(crate::town_layout::lane_u(p));
                assert!(if first_west { (a.0 - lo).abs() < 1e-3 } else { (a.1 - hi).abs() < 1e-3 }, "the first at {p}: {a:?} against the nearer end of {:?}", ul.along);
                // The stretch the first leaves free, and the second against
                // its end nearer the second's click, or past the first's
                // end where its click is on the first.
                let free = if first_west { (a.1 + LINE_REG_GAP, hi) } else { (lo, a.0 - LINE_REG_GAP) };
                let c = crate::town_layout::lane_u(q);
                let on_first = c > a.0 - LINE_REG_GAP && c < a.1 + LINE_REG_GAP;
                let to_west = if on_first { first_west } else { c - free.0 <= free.1 - c };
                assert!(if to_west { (b.0 - free.0).abs() < 1e-3 } else { (b.1 - free.1).abs() < 1e-3 }, "clicks at {p}, {q}: the second {b:?} against an end of {free:?}");
                assert!(b.1 + LINE_REG_GAP <= a.0 + 1e-3 || a.1 + LINE_REG_GAP <= b.0 + 1e-3, "clicks at {p}, {q}: {b:?} clear of {a:?}");
                for r in points {
                    assert!(!lane_order(&mut groups, &lane, 2, r, r), "no room for a third at {r}");
                    assert!(groups.list[2].order.is_none());
                }
            }
        }
    }

    /// The width of `men` archers on the walk at `files`, as `lane_layout`
    /// measures a run.
    fn walk_width(men: u32, files: u32) -> f32 {
        let normal = crate::formation::FormSpacing::Normal;
        let pitch = crate::formation::lane_pitch(normal, crate::unit_types::KIND_ARCHER).x;
        let stagger = crate::formation::lane_stagger(normal, crate::unit_types::KIND_ARCHER);
        (files - 1) as f32 * pitch + if men > files { stagger } else { 0.0 } + crate::sim::soldier::body_distance()
    }

    /// Regiment `g` laid on the walk from one end by a drag `files` wide:
    /// from the west end eastward, or with `east` from the east end
    /// westward.
    fn laid_from_end(groups: &mut Groups, lane: &Lane, g: usize, east: bool, files: u32) {
        let ul = lane_measure(lane);
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
        let fewest = groups.list[g].count.div_ceil(5) as u32;
        let len = (files - fewest) as f32 * pitch + 0.5 * pitch;
        let (a, b) = if east { (ul.along.1, ul.along.1 - len) } else { (ul.along.0, ul.along.0 + len) };
        let x = crate::town_layout::lane_x;
        assert!(lane_order(groups, lane, g, x(a), x(b)));
        assert_eq!(groups.list[g].files, files, "laid {files} files wide");
        let run = run_of(&groups.list[g]);
        assert!((if east { ul.along.1 - run.1 } else { run.0 - ul.along.0 }).abs() < 1e-3, "{run:?} at its end of {:?}", ul.along);
    }

    /// The orders onto the rest of the walk a test gives the second
    /// regiment, in the lane's measure: clicks at the free stretch's ends,
    /// its middle and on the first block, and drags from there both ways.
    fn orders_on(free: (f32, f32), first: (f32, f32)) -> Vec<(f32, f32)> {
        let mid = 0.5 * (free.0 + free.1);
        let on = 0.5 * (first.0 + first.1);
        let mut orders = Vec::new();
        for p in [free.0 + 0.5, mid, free.1 - 0.5, on, first.1 - 2.0, first.0 + 2.0] {
            orders.push((p, p));
            orders.push((p, p + 20.0));
            orders.push((p, p - 20.0));
            orders.push((p, p + 80.0));
        }
        orders
    }

    /// A regiment of 500 laid 115 files wide from one end of
    /// the walk leaves 98 m, short of the 110.65 m a second 500 needs at
    /// five ranks. Every click and drag of the second, on the rest of the
    /// walk or on the first, is given: the first is narrowed toward the
    /// end it stands at, only as far as needed, and the second stands
    /// beside it at its fewest files, both five ranks deep, clear of each
    /// other and on the walk. The same from the other end.
    #[test]
    fn a_second_regiment_narrows_a_wide_one_to_stand_beside_it() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        for east in [false, true] {
            let laid = || {
                let mut groups = Groups { list: vec![archers(500, Vec2::new(-60.0, z - 40.0)), archers(500, Vec2::new(60.0, z - 40.0))] };
                laid_from_end(&mut groups, &lane, 0, east, 115);
                groups
            };
            let first = run_of(&laid().list[0]);
            let free = if east { (ul.along.0, first.0 - LINE_REG_GAP) } else { (first.1 + LINE_REG_GAP, ul.along.1) };
            assert!(free.1 - free.0 < walk_width(500, 100), "the rest {free:?} is short of a 500 at five ranks");
            for (p, q) in orders_on(free, first) {
                let mut groups = laid();
                assert!(lane_order(&mut groups, &lane, 1, x(p), x(q)), "east {east}: the second at {p} to {q} gets its order");
                let (a, b) = (&groups.list[0], &groups.list[1]);
                let (ra, rb) = (run_of(a), run_of(b));
                println!("east {east}, {p:.1} to {q:.1}: first {} files {ra:?}, second {} files {rb:?}", a.files, b.files);
                assert_eq!(b.files, 100, "the second at its fewest files");
                assert_eq!((crate::formation::grid(a).1, crate::formation::grid(b).1), (5, 5));
                assert!(a.files >= 100 && a.files < 115, "the first narrowed: {} files", a.files);
                assert!((if east { ul.along.1 - ra.1 } else { ra.0 - ul.along.0 }).abs() < 1e-3, "the first keeps its end: {ra:?}");
                let gap = if east { ra.0 - rb.1 } else { rb.0 - ra.1 };
                assert!(gap >= LINE_REG_GAP - 1e-3, "{gap} m between them");
                assert!(rb.0 >= ul.along.0 - 1e-3 && rb.1 <= ul.along.1 + 1e-3, "the second {rb:?} on the walk");
                // Narrowed only as far as needed: a file more would not
                // leave the second its room.
                let room = ul.along.1 - ul.along.0 - walk_width(500, b.files) - LINE_REG_GAP;
                assert!(walk_width(500, a.files + 1) > room + 1e-3, "the first at {} files could stand wider", a.files);
                assert!(a.lane && a.reform && matches!(a.order, Some(Order::Move(_))), "the first re-dresses as an order of its own gives");
            }
        }
    }

    /// Three regiments of 150 clicked onto the walk beside a 500 laid wide
    /// from its east end: the first two fit, the third narrows the 500.
    /// And a 500 clicked beside three 150s laid wide end to end from the
    /// west end narrows the nearest of them.
    #[test]
    fn small_regiments_and_a_large_one_share_the_walk() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        let mut groups = Groups { list: vec![archers(500, Vec2::new(60.0, z - 40.0))] };
        groups.list.extend((0..3).map(|k| archers(150, Vec2::new(-60.0 + 20.0 * k as f32, z - 40.0))));
        laid_from_end(&mut groups, &lane, 0, true, 120);
        for g in 1..4 {
            assert!(lane_order(&mut groups, &lane, g, x(ul.along.0 + 1.0), x(ul.along.0 + 1.0)), "the 150 number {g}");
        }
        let runs: Vec<(f32, f32)> = groups.list.iter().map(run_of).collect();
        println!("{runs:?}, the 500 at {} files", groups.list[0].files);
        assert!(groups.list[0].files < 120, "the 500 narrowed");
        assert!((runs[0].1 - ul.along.1).abs() < 1e-3, "keeping its east end");
        for i in 0..4 {
            assert_eq!(crate::formation::grid(&groups.list[i]).1, 5);
            for j in 0..i {
                assert!(runs[i].1 + LINE_REG_GAP <= runs[j].0 + 1e-3 || runs[j].1 + LINE_REG_GAP <= runs[i].0 + 1e-3, "{:?} clear of {:?}", runs[i], runs[j]);
            }
        }
        // Three 150s end to end from the west end, 30, 30 and 50 files
        // wide, and a 500 clicked east of them.
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
        let mut groups = Groups { list: (0..3).map(|k| archers(150, Vec2::new(-60.0 + 20.0 * k as f32, z - 40.0))).collect() };
        groups.list.push(archers(500, Vec2::new(60.0, z - 40.0)));
        let mut from = ul.along.0;
        for (g, files) in [(0, 30), (1, 30), (2, 50)] {
            assert!(lane_order(&mut groups, &lane, g, x(from), x(from + (files - 30) as f32 * pitch + 0.5 * pitch)));
            assert_eq!(groups.list[g].files, files);
            from = run_of(&groups.list[g]).1 + LINE_REG_GAP;
        }
        let free = ul.along.1 - from;
        assert!(free < walk_width(500, 100) && free + walk_width(150, 50) - walk_width(150, 30) >= walk_width(500, 100), "the nearest 150 alone makes the room");
        assert!(lane_order(&mut groups, &lane, 3, x(ul.along.1 - 1.0), x(ul.along.1 - 1.0)));
        let runs: Vec<(f32, f32)> = groups.list.iter().map(run_of).collect();
        println!("{runs:?}, files {:?}", groups.list.iter().map(|g| g.files).collect::<Vec<_>>());
        assert_eq!((groups.list[0].files, groups.list[1].files), (30, 30), "the two farther 150s untouched");
        assert!(groups.list[2].files < 50 && (runs[2].0 - runs[1].1 - LINE_REG_GAP).abs() < 1e-3, "the nearest narrowed, keeping its west end");
        assert!(runs[2].1 + LINE_REG_GAP <= runs[3].0 + 1e-3 && runs[3].1 <= ul.along.1 + 1e-3);
    }

    /// A walk full at every regiment's fewest files: two 500s at 100 files
    /// leave no room for a third, wherever it is clicked or dragged, and
    /// the two keep their blocks.
    #[test]
    fn a_full_walk_refuses_a_third_regiment() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        let mut groups = Groups { list: (0..3).map(|k| archers(500, Vec2::new(-60.0 + 60.0 * k as f32, z - 40.0))).collect() };
        assert!(lane_order(&mut groups, &lane, 0, x(ul.along.0), x(ul.along.0)));
        assert!(lane_order(&mut groups, &lane, 1, x(ul.along.1), x(ul.along.1)));
        let kept = |groups: &Groups| (groups.list[0].order, groups.list[0].files, groups.list[1].order, groups.list[1].files);
        let before = kept(&groups);
        for p in [ul.along.0 + 1.0, 0.5 * (ul.along.0 + ul.along.1), ul.along.1 - 1.0] {
            for q in [p, p + 30.0, p - 30.0] {
                assert!(!lane_order(&mut groups, &lane, 2, x(p), x(q)), "no room for a third at {p} to {q}");
                assert!(groups.list[2].order.is_none());
                assert!(kept(&groups) == before, "the two keep their blocks");
            }
        }
    }

    /// A regiment told to attack, or fighting, is not narrowed: the order
    /// that would need it gets none.
    #[test]
    fn a_regiment_attacking_or_fighting_is_not_narrowed() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        for fighting in [false, true] {
            let mut groups = Groups { list: (0..3).map(|k| archers(500, Vec2::new(-60.0 + 60.0 * k as f32, z - 40.0))).collect() };
            laid_from_end(&mut groups, &lane, 0, false, 115);
            let gd = &mut groups.list[0];
            let Some(Order::Move(at)) = gd.order else { panic!("no order") };
            (gd.anchor, gd.centroid) = (at, at);
            if fighting {
                gd.engaged = true;
            } else {
                gd.order = Some(Order::Attack(2));
            }
            let before = (groups.list[0].order, groups.list[0].files);
            assert!(!lane_order(&mut groups, &lane, 1, x(ul.along.1 - 1.0), x(ul.along.1 - 1.0)), "fighting {fighting}: no order");
            assert!((groups.list[0].order, groups.list[0].files) == before, "fighting {fighting}: the first untouched");
        }
    }

    /// A 500 dragged thin, three ranks over most of the walk: a second 500
    /// clicked or dragged anywhere, on the first or beside it, cannot stand
    /// behind it as a block (it would need 250 files in the two free rows),
    /// so the first is narrowed and both stand five ranks deep side by
    /// side. A 200 stands behind the thin 500 in its free rows, the 500
    /// untouched.
    #[test]
    fn a_thin_regiment_is_narrowed_or_stood_behind() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        let laid = || {
            let mut groups = Groups { list: vec![archers(500, Vec2::new(-60.0, z - 40.0)), archers(500, Vec2::new(60.0, z - 40.0)), archers(200, Vec2::new(0.0, z - 40.0))] };
            laid_from_end(&mut groups, &lane, 0, false, 167);
            groups
        };
        let mut groups = laid();
        assert_eq!(crate::formation::grid(&groups.list[0]).1, 3);
        let first = run_of(&groups.list[0]);
        println!("the thin 500: {first:?}, {} m", first.1 - first.0);
        let free = (first.1 + LINE_REG_GAP, ul.along.1);
        for (p, q) in orders_on(free, first) {
            let mut groups = laid();
            assert!(lane_order(&mut groups, &lane, 1, x(p), x(q)), "the second at {p} to {q} gets its order");
            let (a, b) = (&groups.list[0], &groups.list[1]);
            let (ra, rb) = (run_of(a), run_of(b));
            println!("{p:.1} to {q:.1}: first {} files {ra:?}, second {} files {rb:?}", a.files, b.files);
            assert_eq!((crate::formation::grid(a).1, crate::formation::grid(b).1), (5, 5), "both five ranks deep");
            assert!(rb.0 >= ra.1 + LINE_REG_GAP - 1e-3 || rb.1 + LINE_REG_GAP <= ra.0 + 1e-3, "side by side: {ra:?} {rb:?}");
            assert!(ra.0 >= ul.along.0 - 1e-3 && rb.1 <= ul.along.1 + 1e-3 && rb.0 >= ul.along.0 - 1e-3);
        }
        // The 200 clicked on the thin 500 stands behind it.
        let before = (groups.list[0].order, groups.list[0].files);
        let on = x(0.5 * (first.0 + first.1));
        assert!(lane_order(&mut groups, &lane, 2, on, on));
        let small = run_of(&groups.list[2]);
        assert!((groups.list[0].order, groups.list[0].files) == before, "the thin 500 untouched");
        assert!(small.0 >= first.0 - 1e-3 && small.1 <= first.1 + 1e-3, "the 200 {small:?} behind it over {first:?}");
        assert!(crate::formation::grid(&groups.list[2]).1 <= 2, "in the two free rows");
    }

    /// Two ranks of 500 are 250 files, 275 m: longer than the walk. A drag
    /// over the whole walk asks for more files than the walk holds and
    /// gets the fewest, five ranks; the widest a drag gives is the most
    /// files the walk holds, three ranks.
    #[test]
    fn a_drag_over_the_whole_walk_gives_no_two_rank_line() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        assert!(walk_width(500, 250) > ul.along.1 - ul.along.0);
        let mut groups = Groups { list: vec![archers(500, Vec2::new(0.0, z - 40.0))] };
        assert!(lane_order(&mut groups, &lane, 0, x(ul.along.0), x(ul.along.1)));
        let gd = &groups.list[0];
        println!("a drag over the whole walk: {} files, {} ranks", gd.files, crate::formation::grid(gd).1);
        assert_eq!((gd.files, crate::formation::grid(gd).1), (100, 5));
        let most = (100..=500).take_while(|&f| walk_width(500, f) <= ul.along.1 - ul.along.0 + 0.01).last().unwrap();
        println!("the most files the walk holds: {most}, {} ranks", 500u32.div_ceil(most));
        assert_eq!(500u32.div_ceil(most), 3);
    }

    /// Regiment `g` laid on the walk at its fewest files from `from` (the
    /// lane's measure) along `dir`: a drag shorter than a file's pitch.
    fn laid_at(groups: &mut Groups, lane: &Lane, g: usize, from: f32, dir: f32) {
        let x = crate::town_layout::lane_x;
        assert!(lane_order(groups, lane, g, x(from), x(from + 0.5 * dir)));
        assert_eq!(groups.list[g].files as usize, groups.list[g].count.div_ceil(5), "at its fewest files");
    }

    /// The checks every order of the sliding tests makes: every regiment
    /// on the walk, the ones in `fewest` at their fewest files five ranks
    /// deep, each two `LINE_REG_GAP` clear of each other.
    fn walk_holds(groups: &Groups, ul: &Lane, fewest: &[usize]) -> Vec<(f32, f32)> {
        // A regiment told to attack stands at its anchor.
        let runs: Vec<(f32, f32)> = groups
            .list
            .iter()
            .map(|gd| match gd.order {
                Some(Order::Attack(_)) => run_at(gd, gd.anchor),
                _ => run_of(gd),
            })
            .collect();
        for (i, r) in runs.iter().enumerate() {
            assert!(r.0 >= ul.along.0 - 1e-3 && r.1 <= ul.along.1 + 1e-3, "g{i} {r:?} on the walk {:?}", ul.along);
            for (j, s) in runs.iter().enumerate().take(i) {
                assert!(r.1 + LINE_REG_GAP <= s.0 + 1e-3 || s.1 + LINE_REG_GAP <= r.0 + 1e-3, "g{i} {r:?} clear of g{j} {s:?}");
            }
        }
        for &g in fewest {
            let gd = &groups.list[g];
            assert_eq!((gd.files as usize, crate::formation::grid(gd).1), (gd.count.div_ceil(5), 5), "g{g} at its fewest files");
        }
        runs
    }

    /// Round 4's sweep, set-up 27: a 300 laid thin from one end of the walk
    /// (100 files, three ranks) and a 300 clicked beside it at its fewest
    /// files leave 44.2 m, short of the 66.65 m a third 300 needs. Every
    /// click and drag of the third in that stretch or on the second is
    /// given: the thin one is narrowed keeping its end at the walk's end,
    /// only as far as needed, and the second slides toward it, so the third
    /// stands at its fewest files. The same from the other end.
    #[test]
    fn a_regiment_beside_a_thin_one_slides_for_it_to_narrow() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        let len = ul.along.1 - ul.along.0;
        for east in [false, true] {
            let laid = || {
                let mut groups = Groups { list: (0..3).map(|k| archers(300, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
                laid_from_end(&mut groups, &lane, 0, east, 100);
                assert_eq!(crate::formation::grid(&groups.list[0]).1, 3);
                let a = run_of(&groups.list[0]);
                laid_at(&mut groups, &lane, 1, if east { a.0 - LINE_REG_GAP } else { a.1 + LINE_REG_GAP }, if east { -1.0 } else { 1.0 });
                groups
            };
            let groups = laid();
            let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
            assert!(if east { b.1 + LINE_REG_GAP <= a.0 + 1e-3 } else { a.1 + LINE_REG_GAP <= b.0 + 1e-3 }, "the second beside the thin one");
            let free = if east { (ul.along.0, b.0 - LINE_REG_GAP) } else { (b.1 + LINE_REG_GAP, ul.along.1) };
            println!("east {east}: thin {a:?}, second {b:?}, free {free:?}, {:.2} m", free.1 - free.0);
            assert!((free.1 - free.0 - 44.2).abs() < 0.05 && free.1 - free.0 < walk_width(300, 60));
            for (p, q) in orders_on(free, b) {
                let mut groups = laid();
                assert!(lane_order(&mut groups, &lane, 2, x(p), x(q)), "east {east}: the third at {p:.1} to {q:.1} gets its order");
                let runs = walk_holds(&groups, &ul, &[1, 2]);
                let thin = &groups.list[0];
                println!("east {east}, {p:.1} to {q:.1}: thin {} files {:?}, second {:?}, third {:?}", thin.files, runs[0], runs[1], runs[2]);
                assert!(thin.files >= 60 && thin.files < 100, "the thin one narrowed: {} files", thin.files);
                assert!((if east { ul.along.1 - runs[0].1 } else { runs[0].0 - ul.along.0 }).abs() < 1e-3, "the thin one keeps its end at the walk's end");
                // Narrowed only as far as needed: a file more would not
                // leave the other two their room.
                let room = len - 2.0 * walk_width(300, 60) - 2.0 * LINE_REG_GAP;
                assert!(walk_width(300, thin.files + 1) > room + 1e-3, "the thin one at {} files could stand wider", thin.files);
                if p > free.0 && p < free.1 {
                    let order = if east { runs[2].1 < runs[1].0 && runs[1].1 < runs[0].0 } else { runs[0].1 < runs[1].0 && runs[1].1 < runs[2].0 };
                    assert!(order, "the third on its click's side of the second");
                }
                for g in [0, 1] {
                    let gd = &groups.list[g];
                    assert!(gd.lane && gd.reform && matches!(gd.order, Some(Order::Move(_))), "g{g} re-dresses as an order of its own gives");
                }
            }
        }
    }

    /// Round 4's sweep, set-up 27 later: two 300s side by side at their
    /// fewest files with 41 m of free walk on one side and 44.2 m on the
    /// other; a third needs 66.65 m. Every click and drag of the third in
    /// either stretch or on the two is given: the two slide away from the
    /// order's point, keeping their order and files, each only as far as
    /// the stretch is short. Mirrored.
    #[test]
    fn regiments_at_their_fewest_files_slide_to_join_the_free_walk() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        for east in [false, true] {
            let s = if east { -1.0 } else { 1.0 };
            let laid = || {
                let mut groups = Groups { list: (0..3).map(|k| archers(300, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
                let from = if east { ul.along.1 - 44.0 } else { ul.along.0 + 44.0 };
                laid_at(&mut groups, &lane, 0, from, s);
                let a = run_of(&groups.list[0]);
                laid_at(&mut groups, &lane, 1, if east { a.0 - LINE_REG_GAP } else { a.1 + LINE_REG_GAP }, s);
                groups
            };
            let groups = laid();
            let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
            let (lo, hi) = (a.0.min(b.0), a.1.max(b.1));
            let stretches = [(ul.along.0, lo - LINE_REG_GAP), (hi + LINE_REG_GAP, ul.along.1)];
            println!("east {east}: {a:?} {b:?}, free {:.2} and {:.2} m", stretches[0].1 - stretches[0].0, stretches[1].1 - stretches[1].0);
            let need = walk_width(300, 60);
            let mut orders: Vec<(f32, f32)> = Vec::new();
            for st in stretches {
                assert!(st.1 - st.0 < need);
                orders.extend(orders_on(st, a).into_iter().chain(orders_on(st, b)));
            }
            for (p, q) in orders {
                let mut groups = laid();
                assert!(lane_order(&mut groups, &lane, 2, x(p), x(q)), "east {east}: the third at {p:.1} to {q:.1} gets its order");
                let runs = walk_holds(&groups, &ul, &[0, 1, 2]);
                println!("east {east}, {p:.1} to {q:.1}: {runs:?}");
                assert!((runs[1].0 - runs[0].0) * s > 0.0, "the two keep their order");
                if let Some(st) = stretches.iter().find(|st| p > st.0 && p < st.1) {
                    let short = need - (st.1 - st.0);
                    for (g, was) in [(0, a), (1, b)] {
                        let moved = (runs[g].0 - was.0).abs();
                        assert!(moved <= short + 0.01, "g{g} slid {moved:.2} m, the stretch was {short:.2} m short");
                    }
                    let side = if st.0 == ul.along.0 { runs[2].1 < runs[0].0.min(runs[1].0) } else { runs[2].0 > runs[0].1.max(runs[1].1) };
                    assert!(side, "the third on its click's side");
                }
            }
        }
    }

    /// A regiment told to attack is neither narrowed nor slid and bounds
    /// what may move: with it beside a regiment at its fewest files, 41 m
    /// free on its other side and 44.2 m beyond the regiment, a third is
    /// refused in either stretch though all three fit the walk, and the
    /// refusal names it; with it at one end of the walk and a regiment 40 m
    /// from the other, a third ordered between them is given, the regiment
    /// slid away from it and the one attacking untouched. Mirrored.
    #[test]
    fn a_regiment_attacking_bounds_the_slide() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        let attacking = |groups: &mut Groups, g: usize| {
            let gd = &mut groups.list[g];
            let Some(Order::Move(at)) = gd.order else { panic!("no order") };
            (gd.anchor, gd.centroid) = (at, at);
            gd.order = Some(Order::Attack(9));
        };
        let kept = |groups: &Groups| groups.list.iter().map(|gd| (gd.order, gd.files)).collect::<Vec<_>>();
        for east in [false, true] {
            let s = if east { -1.0 } else { 1.0 };
            let mut groups = Groups { list: (0..3).map(|k| archers(300, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
            laid_at(&mut groups, &lane, 0, if east { ul.along.1 - 44.0 } else { ul.along.0 + 44.0 }, s);
            let a = run_of(&groups.list[0]);
            laid_at(&mut groups, &lane, 1, if east { a.0 - LINE_REG_GAP } else { a.1 + LINE_REG_GAP }, s);
            attacking(&mut groups, 0);
            let b = run_of(&groups.list[1]);
            let (lo, hi) = (a.0.min(b.0), a.1.max(b.1));
            let before = kept(&groups);
            for p in [ul.along.0 + 1.0, lo - LINE_REG_GAP - 1.0, hi + LINE_REG_GAP + 1.0, ul.along.1 - 1.0] {
                let mut notes = Vec::new();
                let layout = lane_layout_noted(&groups, &lane, &[2], Vec2::new(x(p), z), Vec2::new(x(p), z), LaneFrom::Click, &mut notes);
                println!("east {east}, click at {p:.1}: {}", notes.join("; "));
                assert!(layout.is_empty(), "east {east}: no room for the third at {p:.1}");
                assert!(notes.iter().any(|n| n.contains("g0 (may not move)")), "the refusal names the one attacking");
                assert!(!lane_order(&mut groups, &lane, 2, x(p), x(p)));
                assert!(kept(&groups) == before, "nobody changed");
            }
            let total = 3.0 * walk_width(300, 60) + 2.0 * LINE_REG_GAP;
            assert!(total <= ul.along.1 - ul.along.0, "all three fit the walk: {total:.2} m");
            // The one attacking at the walk's end, a regiment 40 m from the
            // other end.
            let mut groups = Groups { list: (0..3).map(|k| archers(300, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
            laid_at(&mut groups, &lane, 0, if east { ul.along.0 } else { ul.along.1 }, -s);
            let a = run_of(&groups.list[0]);
            attacking(&mut groups, 0);
            laid_at(&mut groups, &lane, 1, if east { ul.along.1 - 40.0 } else { ul.along.0 + 40.0 }, s);
            let b = run_of(&groups.list[1]);
            let between = if east { (a.1 + LINE_REG_GAP, b.0 - LINE_REG_GAP) } else { (b.1 + LINE_REG_GAP, a.0 - LINE_REG_GAP) };
            assert!(between.1 - between.0 < walk_width(300, 60));
            let attack = groups.list[0].order;
            let p = 0.5 * (between.0 + between.1);
            assert!(lane_order(&mut groups, &lane, 2, x(p), x(p)), "east {east}: the third between them gets its order");
            let runs = walk_holds(&groups, &ul, &[1, 2]);
            println!("east {east}, between: {runs:?}");
            assert!(groups.list[0].order == attack, "the one attacking keeps its order");
            assert!((runs[1].0 - b.0) * s < -1.0, "the regiment slid away from the third");
            assert!(if east { a.1 + LINE_REG_GAP <= runs[2].0 + 1e-3 && runs[2].1 < runs[1].0 } else { runs[1].1 < runs[2].0 && runs[2].1 + LINE_REG_GAP <= a.0 + 1e-3 }, "the third between them");
        }
    }

    /// A regiment of 100 clicked onto the walk beside one of 500 finds the
    /// room left, wherever the click is.
    #[test]
    fn a_small_regiment_finds_the_room_beside_a_large_one() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let points = walk_points(&lane);
        for p in points {
            for q in points {
                let mut groups = Groups { list: vec![archers(500, Vec2::new(0.0, z - 40.0)), archers(100, Vec2::new(0.0, z - 60.0))] };
                assert!(lane_order(&mut groups, &lane, 0, p, p));
                assert!(lane_order(&mut groups, &lane, 1, q, q), "the 100 at {q} beside the 500 at {p}");
                let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
                assert!(b.1 + LINE_REG_GAP <= a.0 + 1e-3 || a.1 + LINE_REG_GAP <= b.0 + 1e-3, "at {p}, {q}: {b:?} clear of {a:?}");
                assert!(b.0 >= ul.along.0 - 1e-3 && b.1 <= ul.along.1 + 1e-3, "at {p}, {q}: {b:?} on the walk");
            }
        }
    }

    /// Regiments selected together and clicked onto the walk stand end to
    /// end from the end of the free stretch nearer the click.
    #[test]
    fn a_click_with_several_selected_lays_them_end_to_end_from_the_nearer_end() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let [west, _, east] = walk_points(&lane);
        for (p, from_west) in [(crate::town_layout::lane_x(ul.along.0 + 20.0), true), (west, true), (east, false), (crate::town_layout::lane_x(ul.along.1 - 20.0), false)] {
            let groups = Groups { list: vec![archers(200, Vec2::new(-20.0, z - 40.0)), archers(200, Vec2::new(20.0, z - 40.0))] };
            let at = Vec2::new(p, z);
            let layout = lane_layout(&groups, &lane, &[0, 1], at, at);
            assert_eq!(layout.len(), 2);
            let mut groups = groups;
            apply_line_order(&mut groups, layout, at, at);
            let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
            let (w, e) = if a.0 < b.0 { (a, b) } else { (b, a) };
            assert!((e.0 - w.1 - LINE_REG_GAP).abs() < 1e-3, "at {p}: {w:?} and {e:?} end to end");
            let end = if from_west { w.0 - ul.along.0 } else { ul.along.1 - e.1 };
            assert!(end.abs() < 1e-3, "at {p}: {w:?} and {e:?} from the nearer end of {:?}", ul.along);
        }
    }

    /// A click whose block would reach over a regiment standing five ranks
    /// deep at the walk's west end lays the second regiment beside it,
    /// wherever on the walk the click is: on the first block, at its east
    /// end and east of it.
    #[test]
    fn a_click_beside_a_full_block_places_the_next_regiment_beside_it() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let measure = lane_measure(&lane);
        for click in [-120.0, -60.0, -30.0, 20.0, 100.0] {
            let mut groups = Groups::default();
            groups.list.push(archers(500, Vec2::new(60.0, z - 40.0)));
            groups.list.push(archers(500, Vec2::new(60.0, z - 60.0)));
            assert!(lane_order(&mut groups, &lane, 0, -150.0, -150.0));
            let first = run_of(&groups.list[0]);
            assert!(lane_order(&mut groups, &lane, 1, click, click), "a click at {click} beside the block {first:?} on the walk {:?} gives an order", measure.along);
            let second = run_of(&groups.list[1]);
            assert!(second.1 <= first.0 + 1e-3 || second.0 >= first.1 - 1e-3, "at {click}: {second:?} beside {first:?}");
            assert!(second.0 >= measure.along.0 - 1e-3 && second.1 <= measure.along.1 + 1e-3, "at {click}: {second:?} on the walk");
        }
    }

    /// A drag wider than the room left takes the least width the lane's
    /// ranks allow instead of no place at all.
    #[test]
    fn a_drag_too_wide_for_the_room_takes_the_least_width() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        // The walk's length less the drums the places skip: the first
        // regiment is 750 men, five ranks of 150 (the walk holds five, the
        // floor behind them empty), and the points are 60 m and 100 m of
        // walk off its west end in the lane's measure (`lane_measure`,
        // `lane_x`).
        let ul = lane_measure(&lane);
        let at = crate::town_layout::lane_x;
        let mut groups = Groups { list: vec![archers(750, behind), archers(200, behind)] };
        // The first holds every row from 60 m off the west end, five ranks
        // of 150.
        assert!(lane_order(&mut groups, &lane, 0, at(ul.along.0 + 60.0), lane.along.1));
        assert_eq!(crate::formation::grid(&groups.list[0]).1, 5);
        // The second is dragged 100 m into the 57 m left: 40 files by 5.
        assert!(lane_order(&mut groups, &lane, 1, at(ul.along.0), at(ul.along.0 + 100.0)));
        let gd = &groups.list[1];
        assert_eq!(gd.files, 40);
        let (a, b) = (run_of(&groups.list[0]), run_of(gd));
        assert!(b.0 >= ul.along.0 - 0.01 && b.1 + LINE_REG_GAP <= a.0 + 0.01, "the runs {b:?} and {a:?}");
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
            clamp_layout_to_zone(&groups, &mut layout, &terrain, nav.as_ref());
            assert!(layout.len() == 1 && layout[0].lane, "a {len} m drag is a lane's");
            deploy_place_line(&mut groups, &mut units, &terrain, layout);
            let gd = &groups.list[0];
            assert!(gd.lane);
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

    /// A drag that starts on a thin regiment's run on the walk places the
    /// next one behind it, in the rows it leaves free; one that starts
    /// beside it goes beside it.
    #[test]
    fn a_drag_on_a_thin_regiment_places_the_next_behind_it() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let mut groups = Groups { list: (0..3).map(|_| archers(100, behind)).collect() };
        // Two ranks of 50 at the merlons, x 0 to about 55.
        assert!(lane_order(&mut groups, &lane, 0, 0.0, 55.0));
        let first = &groups.list[0];
        assert_eq!(crate::formation::grid(first).1, 2);
        let (run, Some(Order::Move(at))) = (run_of(first), first.order) else { panic!("no order") };
        let pitch = crate::formation::pitch_of(first).y;
        // Started on it: behind it, over the same stretch, its front rank
        // one rank behind the first one's rear rank.
        assert!(lane_order(&mut groups, &lane, 1, 10.0, 10.0));
        let second = &groups.list[1];
        let Some(Order::Move(at2)) = second.order else { panic!("no order") };
        let ranks2 = crate::formation::grid(second).1;
        assert!(ranks2 <= 4, "{ranks2} ranks behind two");
        let first_back = at.y - 0.5 * pitch;
        let second_front = at2.y + (ranks2 - 1) as f32 * 0.5 * pitch;
        assert!((first_back - pitch - second_front).abs() < 1e-3, "front {second_front} against the first's back {first_back}");
        let r2 = run_of(second);
        assert!(r2.0 >= run.0 - 0.01 && r2.0 < run.1, "the run {r2:?} starts over {run:?}");
        // Started beside it: at the front, clear of it. Its places skip the
        // gate's east drum and the tower at x = 80, so its run reaches past
        // that tower. The third's click 15 m past the first's run's end is
        // over nobody, so its block stands against the walk's nearer end,
        // clear of the first.
        let beside = crate::town_layout::lane_x(run.1 + 15.0);
        assert!(lane_order(&mut groups, &lane, 2, beside, beside));
        let third = &groups.list[2];
        let Some(Order::Move(at3)) = third.order else { panic!("no order") };
        assert!(at3.y > at2.y, "the third stands at the front");
        assert!(run_of(third).0 >= run.1, "and beside the first");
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
        clamp_layout_to_zone(groups, &mut layout, terrain, None);
        let placed = !layout.is_empty();
        for p in layout {
            let gd = &mut groups.list[p.g];
            (gd.anchor, gd.centroid, gd.facing, gd.files, gd.order, gd.lane) = (p.anchor, p.anchor, p.facing, p.files, None, p.lane);
        }
        placed
    }

    /// A regiment's point on the lane, its order's or else its anchor.
    fn at_of(gd: &GroupData) -> Vec2 {
        match gd.order {
            Some(Order::Move(at)) => at,
            _ => gd.anchor,
        }
    }

    /// A regiment's run on the lane and its front and rear ranks' centres
    /// across it, at its order's point or else its anchor.
    fn stand_of(gd: &GroupData) -> ((f32, f32), f32, f32) {
        let at = at_of(gd);
        let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
        let shift = if gd.count > gd.files as usize { crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind) } else { 0.0 };
        let half = (gd.files - 1) as f32 * 0.5 * pitch.x + 0.5 * shift + 0.5 * crate::sim::soldier::body_distance();
        let half_d = (gd.count as u32).div_ceil(gd.files).saturating_sub(1) as f32 * 0.5 * pitch.y;
        let u = crate::town_layout::lane_u(at.x);
        ((u - half, u + half), at.y + half_d, at.y - half_d)
    }

    /// A placement on the walk over a thin line at the merlons takes the
    /// rows the line leaves free: behind it, its front rank one rank behind
    /// the line's rear rank, wherever its stretch meets the line's. A click
    /// on the rows behind the line, a drag that starts there, and a drag
    /// that starts beside the line and runs across its stretch all give
    /// that, in battle and while deploying.
    #[test]
    fn a_placement_over_a_thin_line_goes_behind_it() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let z = crate::town_layout::WALL_Z;
        let behind = Vec2::new(0.0, z - 50.0);
        let rear = z - 2.0;
        let cases = [
            ("a click on the rows behind", Vec2::new(20.0, rear), Vec2::new(20.0, rear)),
            ("a drag from the rows behind", Vec2::new(20.0, rear), Vec2::new(45.0, rear)),
            ("a drag from beside across it", Vec2::new(-20.0, z), Vec2::new(30.0, z)),
        ];
        for deploy in [false, true] {
            for (case, a, b) in cases {
                let mut groups = Groups { list: (0..2).map(|_| archers(100, behind)).collect() };
                // Two ranks of 50 at the merlons, x 0 to about 55.
                assert!(lane_order_at(&mut groups, &terrain, 0, Vec2::new(0.0, z), Vec2::new(55.0, z), deploy));
                assert_eq!(crate::formation::grid(&groups.list[0]).1, 2);
                let (run, front, back) = stand_of(&groups.list[0]);
                assert!(front > z + 2.0, "the line stands at the merlons, its front rank at {front}");
                assert!(lane_order_at(&mut groups, &terrain, 1, a, b, deploy), "{case}: placed");
                let (run2, front2, _) = stand_of(&groups.list[1]);
                let pitch = crate::formation::lane_pitch(groups.list[1].chosen_spacing(), groups.list[1].kind).y;
                println!("deploy {deploy}, {case}: run {run2:?} front {front2:.2}, the line's run {run:?} back {back:.2}");
                assert!(run2.0 < run.1 && run2.1 > run.0, "deploy {deploy}, {case}: the run {run2:?} meets the line's {run:?}");
                assert!((back - pitch - front2).abs() < 1e-3, "deploy {deploy}, {case}: front {front2} against the line's back {back}");
            }
        }
    }

    /// Where a line stands in the middle rows, rows are free in front of it
    /// and behind it, and the point of the order across the walk chooses
    /// between them: a click on the front rows over its stretch stands in
    /// front of it, one on the rear rows behind it.
    #[test]
    fn the_point_across_the_walk_chooses_front_or_behind_when_both_are_free() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        for (across, in_front) in [(z + 2.0, true), (z - 2.0, false)] {
            let mut groups = Groups { list: vec![archers(60, Vec2::new(30.0, z)), archers(20, Vec2::new(0.0, z - 50.0))] };
            let pitch = crate::formation::lane_pitch(groups.list[0].chosen_spacing(), groups.list[0].kind).y;
            // Two ranks of 30 about the walk's middle line.
            let gd = &mut groups.list[0];
            (gd.files, gd.lane, gd.order) = (30, true, Some(Order::Move(Vec2::new(30.0, z))));
            let (run, front, back) = stand_of(&groups.list[0]);
            assert!(front + pitch <= lane.across.1 && back - pitch >= lane.across.0, "free rows on both sides");
            let p = Vec2::new(30.0, across);
            assert!(lane_order_at(&mut groups, &terrain, 1, p, p, false));
            let (run2, front2, back2) = stand_of(&groups.list[1]);
            assert!(run2.0 < run.1 && run2.1 > run.0, "the run {run2:?} meets the line's {run:?}");
            if in_front {
                assert!((front2 - lane.across.1).abs() < 1e-3 && back2 >= front + pitch - 1e-3, "in front: {back2}..{front2}");
            } else {
                assert!((front2 - (back - pitch)).abs() < 1e-3, "behind: front {front2} against the line's back {back}");
            }
        }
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

    /// Bowmen told to shoot from the walk keep their run: nobody else is
    /// placed on it while they still stand there.
    #[test]
    fn a_regiment_shooting_from_the_lane_keeps_its_run() {
        let lane = walk();
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let mut groups = Groups { list: (0..2).map(|_| archers(200, behind)).collect() };
        assert!(lane_order(&mut groups, &lane, 0, 0.0, 8.0));
        let held = run_of(&groups.list[0]);
        let gd = &mut groups.list[0];
        let Some(Order::Move(at)) = gd.order else { panic!("no order") };
        (gd.anchor, gd.centroid) = (at, at);
        gd.order = Some(Order::Attack(1));
        let runs: Vec<(f32, f32)> = lane_runs(&groups, &lane, 0, &[1]).iter().map(|h| h.run).collect();
        assert_eq!(runs, vec![held]);
        // Once its men have left the walk the run is free.
        groups.list[0].centroid = behind;
        assert!(lane_runs(&groups, &lane, 0, &[1]).is_empty());
    }

    /// A regiment holding on the walk turned to face along it: its run is
    /// its two ranks' depth along the walk, its places nearest the walk's
    /// back edge are its outer file on that side, and the next regiment
    /// dragged from beside that run is placed clear of it.
    #[test]
    fn a_block_facing_along_the_walk_holds_its_depth() {
        let lane = walk();
        let at = Vec2::new(0.0, crate::town_layout::WALL_Z);
        let behind = Vec2::new(0.0, crate::town_layout::WALL_Z - 50.0);
        let mut held = archers(100, at);
        held.files = 50;
        held.anchor = at;
        held.facing = crate::formation::facing_of(Vec2::X);
        let mut groups = Groups { list: vec![held, archers(100, behind)] };
        let gd = &groups.list[0];
        let pitch = crate::formation::lane_pitch(gd.chosen_spacing(), gd.kind);
        let stagger = crate::formation::lane_stagger(gd.chosen_spacing(), gd.kind);
        let half = 0.5 * pitch.y + 0.5 * crate::sim::soldier::body_distance();
        let back = at.y - (49.0 * 0.5 * pitch.x + 0.5 * stagger);
        let runs = lane_runs(&groups, &lane, 0, &[1]);
        assert_eq!(runs.len(), 1);
        // The run is in the lane's measure, the drums left out (`lane_u`).
        let ((lo, hi), rear) = (runs[0].run, runs[0].back);
        let u = crate::town_layout::lane_u(at.x);
        assert!((lo - (u - half)).abs() < 1e-4 && (hi - (u + half)).abs() < 1e-4, "the run ({lo}, {hi}) is the block's depth");
        assert!((rear - back).abs() < 1e-4, "the rear {rear} is the outer file at {back}");
        assert!(lane_order(&mut groups, &lane, 1, crate::town_layout::lane_x(lo - 1.0), crate::town_layout::lane_x(lo - 1.0)));
        let next = run_of(&groups.list[1]);
        assert!(
            next.0 >= hi + LINE_REG_GAP - 0.01 || next.1 <= lo - LINE_REG_GAP + 0.01,
            "the run {next:?} is clear of ({lo}, {hi})"
        );
    }

    /// Regiment `g` dragged onto the walk from `from` (the lane's measure)
    /// along `dir`, `files` wide: a drag of the fewest files at five ranks
    /// and a file's pitch for each file more.
    fn laid_wide(groups: &mut Groups, lane: &Lane, g: usize, from: f32, dir: f32, files: u32) {
        let x = crate::town_layout::lane_x;
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
        let len = (files - groups.list[g].count.div_ceil(5) as u32) as f32 * pitch + 0.5 * pitch;
        assert!(lane_order(groups, lane, g, x(from), x(from + len * dir)));
        assert_eq!(groups.list[g].files, files, "g{g} laid {files} files wide");
    }

    /// Whether two runs along the walk stand within `LINE_REG_GAP` of each
    /// other: one regiment behind or before the other.
    fn overlap(a: (f32, f32), b: (f32, f32)) -> bool {
        a.0 < b.1 + LINE_REG_GAP - 1e-3 && b.0 < a.1 + LINE_REG_GAP - 1e-3
    }

    /// The checks after an order that unstacked `stack`, which stood over
    /// `was` along the walk: every regiment on the walk and clear of every
    /// other (`walk_holds`), the ordered one `g` at its fewest files, the
    /// stack's regiments side by side, no narrower than their fewest files,
    /// its end away from `g` where it was or, slid away from `g`, at the
    /// walk's end, and only as narrow as needed: one more file for any of
    /// them would not fit the walk. Returns the runs.
    fn unstacked(groups: &Groups, ul: &Lane, g: usize, stack: &[usize], was: (f32, f32)) -> Vec<(f32, f32)> {
        let runs = walk_holds(groups, ul, &[g]);
        let lo = stack.iter().map(|&m| runs[m].0).fold(f32::INFINITY, f32::min);
        let hi = stack.iter().map(|&m| runs[m].1).fold(f32::NEG_INFINITY, f32::max);
        let kept = if runs[g].0 > hi { [was.0, ul.along.0].iter().any(|e| (lo - e).abs() < 1e-3) } else { [was.1, ul.along.1].iter().any(|e| (hi - e).abs() < 1e-3) };
        assert!(kept, "the stack keeps its end away from the ordered one: {runs:?}, the stack was {was:?}");
        for &m in stack {
            let gd = &groups.list[m];
            assert!(gd.files as usize >= gd.count.div_ceil(5) && crate::formation::grid(gd).1 <= 5, "g{m} at {} files", gd.files);
            assert!(gd.lane && gd.reform && matches!(gd.order, Some(Order::Move(_))), "g{m} re-dresses as an order of its own gives");
        }
        let total = |extra: usize| -> f32 {
            let on: Vec<usize> = (0..groups.list.len()).filter(|&h| groups.list[h].order.is_some()).collect();
            on.iter().map(|&h| walk_width(groups.list[h].count as u32, groups.list[h].files + u32::from(h == extra))).sum::<f32>() + (on.len() - 1) as f32 * LINE_REG_GAP
        };
        assert!(total(usize::MAX) <= ul.along.1 - ul.along.0 + 1e-3);
        for &m in stack {
            let gd = &groups.list[m];
            if (gd.files as usize) < gd.count {
                assert!(total(m) > ul.along.1 - ul.along.0 + 1e-3, "g{m} at {} files could stand wider", gd.files);
            }
        }
        runs
    }

    /// The new sweep's set-up 11: two 300s dragged from one end of the
    /// walk 157 files wide, two ranks each, the second behind the first in
    /// its free rows, a stack 173.35 m long, and 51.15 m free; a third 300
    /// needs 66.65 m. Every click and drag of the third on the free walk or
    /// on the stack is given: the two are laid side by side from the walk's
    /// end, the one nearer the third narrowed first, and the third stands at
    /// its fewest files. With one of the two attacking, the stack may not
    /// move and the third is refused, the refusal naming it. Mirrored.
    #[test]
    fn two_stacked_regiments_stand_side_by_side_for_a_third() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        for east in [false, true] {
            let s = if east { -1.0 } else { 1.0 };
            let from = if east { ul.along.1 } else { ul.along.0 };
            let laid = || {
                let mut groups = Groups { list: (0..3).map(|k| archers(300, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
                laid_wide(&mut groups, &lane, 0, from, s, 157);
                laid_wide(&mut groups, &lane, 1, from, s, 157);
                groups
            };
            let groups = laid();
            let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
            assert_eq!((crate::formation::grid(&groups.list[0]).1, crate::formation::grid(&groups.list[1]).1), (2, 2));
            assert!(overlap(a, b), "the second behind the first: {a:?} {b:?}");
            assert!((a.1 - a.0 - 173.35).abs() < 0.01 && (a.0 - b.0).abs() < 1e-3);
            let free = if east { (ul.along.0, a.0 - LINE_REG_GAP) } else { (a.1 + LINE_REG_GAP, ul.along.1) };
            println!("east {east}: stack {a:?}, free {free:?}, {:.2} m", free.1 - free.0);
            assert!(free.1 - free.0 < walk_width(300, 60));
            for (p, q) in orders_on(free, a) {
                let mut groups = laid();
                assert!(lane_order(&mut groups, &lane, 2, x(p), x(q)), "east {east}: the third at {p:.1} to {q:.1} gets its order");
                let runs = unstacked(&groups, &ul, 2, &[0, 1], a);
                let files: Vec<u32> = groups.list.iter().map(|g| g.files).collect();
                println!("east {east}, {p:.1} to {q:.1}: {runs:?} files {files:?}");
                // The nearer the third narrowed first: at its fewest files.
                let near = if (runs[0].0 - runs[1].0) * s > 0.0 { 0 } else { 1 };
                assert_eq!(files[near], 60, "the nearer one at its fewest files");
            }
            let mut groups = laid();
            let gd = &mut groups.list[1];
            let Some(Order::Move(at)) = gd.order else { panic!("no order") };
            (gd.anchor, gd.centroid, gd.order) = (at, at, Some(Order::Attack(9)));
            let kept = groups.list.iter().map(|gd| (gd.order, gd.files)).collect::<Vec<_>>();
            let p = 0.5 * (free.0 + free.1);
            let mut notes = Vec::new();
            let layout = lane_layout_noted(&groups, &lane, &[2], Vec2::new(x(p), z), Vec2::new(x(p), z), LaneFrom::Click, &mut notes);
            println!("east {east}, one attacking: {}", notes.join("; "));
            assert!(layout.is_empty() && notes.iter().any(|n| n.contains("(may not move)")));
            assert!(!lane_order(&mut groups, &lane, 2, x(p), x(p)));
            assert!(groups.list.iter().map(|gd| (gd.order, gd.files)).collect::<Vec<_>>() == kept, "nobody changed");
        }
    }

    /// Regiment `g` standing on the walk `files` wide from `from` (the
    /// lane's measure) along `dir`, its front rank at `front` across the
    /// walk, placed as an order gives it (`apply_line_order`): a state the
    /// set-ups' orders reached as the regiments came and went, which no one
    /// order onto the walk lays.
    fn stand(groups: &mut Groups, lane: &Lane, g: usize, from: f32, dir: f32, files: u32, front: f32) {
        let gd = &groups.list[g];
        let w = walk_width(gd.count as u32, files);
        let ranks = (gd.count as u32).div_ceil(files);
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).y;
        let anchor = Vec2::new(crate::town_layout::lane_x(from + 0.5 * w * dir), front - (ranks - 1) as f32 * 0.5 * pitch);
        apply_line_order(groups, vec![LinePlacement { g, anchor, facing: lane.facing(), files, lane: true }], anchor, anchor);
        assert!((run_of(&groups.list[g]).0 - if dir > 0.0 { from } else { from - w }).abs() < 1e-3);
    }

    /// The first sweep's set-up 23 at 24.4 s, its rows as the men's places
    /// stood: three 150s from one end of the walk, one two ranks deep and
    /// 100 files wide with its front rank a rank and a half behind the
    /// battlement, one 80 files wide beside it at the battlement, and one
    /// in a single rank of 150 files behind and over both: a stack 202.30 m
    /// long, 22.2 m free, and no row a regiment's men fill. A fourth 150
    /// needs 33.65 m, a 300 66.65 m. The 80 alone reaches the stack's end,
    /// but narrowed in its rows it would not stand within the single rank's
    /// stretch, so every click and drag of either on the free walk or on the
    /// stack is given by laying the three side by side from the walk's end
    /// in the order of their middles, the 100, the single rank, the 80, the
    /// nearest narrowed first and each only as far as needed, and the
    /// ordered one stands at its fewest files. Mirrored.
    #[test]
    fn three_stacked_regiments_make_room_for_a_fourth() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).y;
        for men in [150, 300] {
            for east in [false, true] {
                let s = if east { -1.0 } else { 1.0 };
                let from = if east { ul.along.1 } else { ul.along.0 };
                let laid = || {
                    let mut groups = Groups { list: (0..3).map(|k| archers(150, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
                    groups.list.push(archers(men, Vec2::new(60.0, z - 40.0)));
                    stand(&mut groups, &lane, 0, from, s, 100, lane.across.1 - 1.5 * pitch);
                    stand(&mut groups, &lane, 1, from + s * (walk_width(150, 100) + LINE_REG_GAP), s, 80, lane.across.1);
                    stand(&mut groups, &lane, 2, from, s, 150, lane.across.1 - 3.5 * pitch);
                    groups
                };
                let groups = laid();
                let runs: Vec<(f32, f32)> = (0..3).map(|g| run_of(&groups.list[g])).collect();
                assert!(!overlap(runs[0], runs[1]) && overlap(runs[2], runs[0]) && overlap(runs[2], runs[1]), "the single rank over both");
                let stack = (runs.iter().map(|r| r.0).fold(f32::INFINITY, f32::min), runs.iter().map(|r| r.1).fold(f32::NEG_INFINITY, f32::max));
                assert!((stack.1 - stack.0 - 202.30).abs() < 0.02, "the stack {stack:?}");
                let free = if east { (ul.along.0, stack.0 - LINE_REG_GAP) } else { (stack.1 + LINE_REG_GAP, ul.along.1) };
                println!("{men}, east {east}: {runs:?}, free {:.2} m", free.1 - free.0);
                assert!(free.1 - free.0 < walk_width(150, 30));
                for (p, q) in orders_on(free, stack) {
                    let mut groups = laid();
                    assert!(lane_order(&mut groups, &lane, 3, x(p), x(q)), "{men}, east {east}: the fourth at {p:.1} to {q:.1} gets its order");
                    let files: Vec<u32> = groups.list.iter().map(|g| g.files).collect();
                    {
                        let runs = unstacked(&groups, &ul, 3, &[0, 1, 2], stack);
                        println!("{men}, east {east}, {p:.1} to {q:.1}: {runs:?} files {files:?}");
                        assert!((runs[2].0 - runs[0].0) * s > 0.0 && (runs[1].0 - runs[2].0) * s > 0.0, "in the order of their middles");
                        let near = (0..3).min_by(|&i, &j| (runs[i].0 - runs[3].0).abs().total_cmp(&(runs[j].0 - runs[3].0).abs())).unwrap_or(0);
                        assert_eq!(files[near], 30, "the nearest at its fewest files");
                    }
                }
            }
        }
    }

    /// A stack whose end nearer the order is one regiment's alone, which
    /// can be narrowed in its rows to stand within the other's stretch: a
    /// 150 laid in one rank of 150 files from the walk's end, a 150 laid
    /// behind it, then the first laid again 100 files wide from that end,
    /// two ranks in the rows behind the second. The single rank reaches
    /// 54.45 m past the other; 59.4 m are free and a 300 needs 66.65 m.
    /// Every click and drag of the 300 on the free walk or on the stack is
    /// given: the single rank is narrowed in its rows to the most files that
    /// stand within the other's stretch, keeping its end at the walk's end,
    /// and the other is untouched. Mirrored.
    #[test]
    fn a_stack_narrows_one_regiment_in_its_rows_where_that_is_enough() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        for east in [false, true] {
            let s = if east { -1.0 } else { 1.0 };
            let from = if east { ul.along.1 } else { ul.along.0 };
            let laid = || {
                let mut groups = Groups { list: vec![archers(150, Vec2::new(-60.0, z - 40.0)), archers(150, Vec2::new(-20.0, z - 40.0)), archers(300, Vec2::new(60.0, z - 40.0))] };
                laid_wide(&mut groups, &lane, 0, from, s, 150);
                laid_wide(&mut groups, &lane, 1, from, s, 150);
                // Behind the single rank three rows are free: 50 files at the
                // least, and a file's pitch of drag for each file more.
                let pitch = crate::formation::lane_pitch(crate::formation::FormSpacing::Normal, crate::unit_types::KIND_ARCHER).x;
                assert!(lane_order(&mut groups, &lane, 0, x(from), x(from + s * (50.5 * pitch))));
                assert_eq!(groups.list[0].files, 100);
                groups
            };
            let groups = laid();
            let (a, b) = (run_of(&groups.list[0]), run_of(&groups.list[1]));
            println!("east {east}: {a:?} {b:?}, ranks {} {}", crate::formation::grid(&groups.list[0]).1, crate::formation::grid(&groups.list[1]).1);
            assert!(overlap(a, b) && b.1 - b.0 > a.1 - a.0 + 50.0);
            let free = if east { (ul.along.0, b.0 - LINE_REG_GAP) } else { (b.1 + LINE_REG_GAP, ul.along.1) };
            assert!(free.1 - free.0 < walk_width(300, 60));
            let before = (groups.list[0].order, groups.list[0].files);
            for (p, q) in orders_on(free, b) {
                let mut groups = laid();
                assert!(lane_order(&mut groups, &lane, 2, x(p), x(q)), "east {east}: the 300 at {p:.1} to {q:.1} gets its order");
                let runs = walk_holds_stacked(&groups, &ul);
                println!("east {east}, {p:.1} to {q:.1}: {runs:?} files {:?}", groups.list.iter().map(|g| g.files).collect::<Vec<_>>());
                assert!(at_fewest(&groups.list[2]), "the 300 at its fewest files");
                assert!((groups.list[0].order, groups.list[0].files) == before, "the other untouched");
                let gd = &groups.list[1];
                assert!(gd.files < 150 && overlap(runs[0], runs[1]), "the single rank narrowed, still behind the other");
                assert!(runs[1].0 >= runs[0].0 - 1e-3 && runs[1].1 <= runs[0].1 + 1e-3, "within the other's stretch");
                assert!(walk_width(150, gd.files + 1) > runs[0].1 - runs[0].0 + 0.01, "the most files within it: {}", gd.files);
                assert!((if east { ul.along.1 - runs[1].1 } else { runs[1].0 - ul.along.0 }).abs() < 1e-3, "keeping its end at the walk's end");
                assert!(gd.lane && gd.reform && matches!(gd.order, Some(Order::Move(_))));
            }
        }
    }

    /// `walk_holds` for a walk whose regiments may stand behind each other:
    /// every regiment on the walk, every two clear of each other or in rows
    /// apart.
    fn walk_holds_stacked(groups: &Groups, ul: &Lane) -> Vec<(f32, f32)> {
        let runs: Vec<(f32, f32)> = groups.list.iter().map(run_of).collect();
        let rows = |gd: &GroupData| {
            let Some(Order::Move(at)) = gd.order else { panic!("no order") };
            let (_, ranks, pitch) = crate::formation::grid(gd);
            (at.y - (ranks - 1) as f32 * 0.5 * pitch.y, at.y + (ranks - 1) as f32 * 0.5 * pitch.y)
        };
        for (i, r) in runs.iter().enumerate() {
            assert!(r.0 >= ul.along.0 - 1e-3 && r.1 <= ul.along.1 + 1e-3, "g{i} {r:?} on the walk");
            for (j, q) in runs.iter().enumerate().take(i) {
                if overlap(*r, *q) {
                    let (a, b) = (rows(&groups.list[i]), rows(&groups.list[j]));
                    assert!(a.1 < b.0 - 0.5 || b.1 < a.0 - 0.5, "g{i} rows {a:?} apart from g{j} rows {b:?}");
                }
            }
        }
        runs
    }

    /// Whether regiment `g` stands at its fewest files, five ranks deep.
    fn at_fewest(gd: &GroupData) -> bool {
        (gd.files as usize, crate::formation::grid(gd).1) == (gd.count.div_ceil(5), 5)
    }

    /// A stack of two 150s at the walk's end, 120 files and two ranks
    /// each, and a 150 three ranks deep at the other end: a fourth clicked
    /// or dragged on the free walk between them, on the stack or on the lone
    /// one is given and the stack keeps its blocks: the fourth stands in
    /// the walk's back row over the three where its single rank fits, and
    /// elsewhere the lone one is narrowed for it. Mirrored.
    #[test]
    fn a_stack_stays_where_free_walk_elsewhere_is_enough() {
        let lane = walk();
        let z = crate::town_layout::WALL_Z;
        let ul = lane_measure(&lane);
        let x = crate::town_layout::lane_x;
        for east in [false, true] {
            let s = if east { -1.0 } else { 1.0 };
            let (from, to) = if east { (ul.along.1, ul.along.0) } else { (ul.along.0, ul.along.1) };
            let laid = || {
                let mut groups = Groups { list: (0..4).map(|k| archers(150, Vec2::new(-60.0 + 40.0 * k as f32, z - 40.0))).collect() };
                laid_wide(&mut groups, &lane, 0, from, s, 120);
                laid_wide(&mut groups, &lane, 1, from, s, 120);
                laid_wide(&mut groups, &lane, 2, to, -s, 50);
                groups
            };
            let groups = laid();
            let runs: Vec<(f32, f32)> = (0..3).map(|g| run_of(&groups.list[g])).collect();
            assert!(overlap(runs[0], runs[1]) && !overlap(runs[0], runs[2]));
            let free = if east { (runs[2].1 + LINE_REG_GAP, runs[0].0 - LINE_REG_GAP) } else { (runs[0].1 + LINE_REG_GAP, runs[2].0 - LINE_REG_GAP) };
            println!("east {east}: {runs:?}, free {:.2} m", free.1 - free.0);
            assert!(free.1 - free.0 < walk_width(150, 30));
            let before: Vec<(Option<Order>, u32)> = groups.list.iter().map(|gd| (gd.order, gd.files)).collect();
            let mut made = 0;
            for (p, q) in orders_on(free, runs[0]).into_iter().chain(orders_on(free, runs[2])) {
                let mut groups = laid();
                assert!(lane_order(&mut groups, &lane, 3, x(p), x(q)), "east {east}: the fourth at {p:.1} to {q:.1} gets its order");
                walk_holds_stacked(&groups, &ul);
                for g in [0, 1] {
                    assert!((groups.list[g].order, groups.list[g].files) == before[g], "east {east}, {p:.1} to {q:.1}: the stack's g{g} untouched");
                }
                if at_fewest(&groups.list[3]) {
                    made += 1;
                    assert!(groups.list[2].files < 50, "the lone one narrowed");
                }
            }
            println!("east {east}: {made} orders made room");
            assert!(made > 0);
        }
    }
}
