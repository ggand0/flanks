//! One soldier's tick, stage by stage. `tick_chunk` runs every soldier
//! of a chunk through the stages below in order; `Step` carries what one
//! stage hands the next. The rules live in the stage comments.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use crate::sim::damage::DamageEvent;
use crate::spatial::SpatialGrid;
use crate::terrain::Terrain;

#[cfg(test)]
mod bed;
mod body;
mod contact;
mod fight;
mod motion;
mod passing;
mod steer;
mod trace;

pub(crate) use motion::{drum_men, DrumMen, RunBlock};

use body::*;
use contact::*;
use fight::*;
use motion::*;
use passing::*;
use steer::*;

pub(crate) use body::{
    body_distance, crowd_brake, physics_line, pose_level, ready_body, sep_ease, stone_radius, turn_level,
    width_level, widths,
    POSE_READY, SEP_RADIUS, STANCE_EASE, STANCE_FIGHT, STANCE_READY,
};
pub(crate) use contact::{levels_apart, KNIFE_EDGE};
pub(crate) use fight::{take_tries, GOING_SPEED, STEP_BACK_TICKS};
pub(crate) use motion::{ADVANCE_PACE, HOLD_DEADZONE, STEP_PACE, STEP_STOP};
pub(crate) use passing::{squeezing, stuck_count, stuck_trying, RING_AIMS, STUCK_LEFT};
pub(crate) use steer::{shove_speed, LEG_ACCEL, STEP_FACE_SPEED};

/// `sight` bits: a comrade blocks his way, his left, his right; a
/// comrade ahead; a comrade between him and his mark; a comrade close
/// by running to the fight; one further out (far look); a man close
/// behind him.
const SIGHT_WAY: u16 = 1;
pub(crate) const SIGHT_LEFT: u16 = 1 << 1;
pub(crate) const SIGHT_RIGHT: u16 = 1 << 2;
const SIGHT_AHEAD: u16 = 1 << 3;
const SIGHT_MARK: u16 = 1 << 4;
const SIGHT_GO: u16 = 1 << 5;
const SIGHT_GO_FAR: u16 = 1 << 6;
const SIGHT_BACK: u16 = 1 << 7;
/// An enemy stands in his weapon's reach (the scan's finding, every
/// tick): the archers' search never aims at him (sim/mod.rs
/// `clear_members`).
pub(crate) const SIGHT_FOE: u16 = 1 << 8;
/// An archer's knife: bits 10 to 14 count down (one every fourth tick)
/// from the last tick an enemy came close to him (`KNIFE_HOLD`), and
/// `SIGHT_KNIFE` is set while the knife is out, by that count or by his
/// regiment's swords-out order. With it out he draws no bow, and the
/// renderer shows the knife and hides the bow (render_units_gpu.rs).
const SIGHT_KNIFE_SHIFT: u16 = 10;
/// His aim is a ring aim (`choose_opening`): kept beside or behind him
/// until he is on it, unlike a wide-look aim, which is dropped once past.
const SIGHT_RING: u16 = 1 << 9;
const SIGHT_KNIFE_COUNT: u16 = 0x1f << SIGHT_KNIFE_SHIFT;
pub(crate) const SIGHT_KNIFE: u16 = 1 << 15;

/// What every soldier reads and none writes: the job's shared inputs.
#[derive(Clone, Copy)]
pub(crate) struct Field<'a> {
    pub grid: &'a SpatialGrid,
    pub terrain: &'a Terrain,
    /// The map has the wall's pieces (`Terrain::fine`): only there does a
    /// soldier read the towers, the floors and the battlement's gaps.
    pub walled: bool,
    /// Positions at the tick's start.
    pub pos_prev: &'a [Vec3],
    pub speed: &'a [f32],
    pub team: &'a [u8],
    pub kind: &'a [u8],
    pub group: &'a [u32],
    pub home: &'a [Vec2],
    /// Per man, the place in a drum tower he holds (units.rs `place`).
    pub place: &'a [Vec3],
    /// Per man, the spot at a battlement's gap he stands at or steps to
    /// (units.rs `bay`), at the tick's start.
    pub bay: &'a [Vec2],
    /// Facings at the tick's start, only when a spearwall stands on the field.
    pub yaw_snap: &'a [f32],
    // Per regiment.
    pub orders: &'a [Option<Vec2>],
    pub anchors: &'a [Vec2],
    pub broken: &'a [bool],
    pub press: &'a [bool],
    /// Per regiment: walking through a friend that opened for it.
    pub passing: &'a [bool],
    /// Per regiment: under a Move order (sim/job.rs `moving`).
    pub moving: &'a [bool],
    /// Per regiment: the stance its men are drawn in (STANCE_*).
    pub stance: &'a [u8],
    /// Per regiment: the one enemy regiment its men fight (sim/job.rs
    /// `focus`), None for any.
    pub focus: &'a [Option<u32>],
    pub engaged: &'a [bool],
    pub contact: &'a [bool],
    pub fight_point: &'a [Option<Vec2>],
    /// Per regiment, its fighting line along `form_face` (NaN none;
    /// orders.rs `fight_line`).
    pub fight_line: &'a [f32],
    /// Per-regiment lateral span of the fighting line across `form_face`
    /// (`sim/job.rs` `fight_span`): `x` is the center offset, `y` is half-width.
    pub fight_span: &'a [Vec2],
    pub melee_ticks: &'a [u32],
    pub hold: &'a [bool],
    /// Per regiment: an archer regiment standing on the wall (sim/job.rs
    /// `wall_archers`): its men with their bows take no far target.
    pub wall_archers: &'a [bool],
    /// Per regiment: the drum the regiment it attacks holds, `u16::MAX`
    /// for none (sim/job.rs `assault`).
    pub assault: &'a [u16],
    /// Per drum, the living men in it on its hall's floor and on its
    /// roof's, read once a tick (motion.rs `drum_men`); empty for a drum
    /// no regiment attacks.
    pub drum_men: &'a [DrumMen],
    pub threat: &'a [Vec2],
    pub form_face: &'a [Vec2],
    pub wall: &'a [u8],
    pub charging: &'a [bool],
    /// Per regiment: where its charge and crash take it (sim/job.rs
    /// `run_goals`).
    pub run_goal: &'a [Option<Vec2>],
    /// Per-regiment target block where `run_goal` is `Some` (`sim/job.rs` `run_blocks`).
    pub run_block: &'a [Option<motion::RunBlock>],
    pub fat_speed: &'a [f32],
    pub fat_nocharge: &'a [bool],
    pub shoot_at: &'a [Option<crate::sim::job::ShootAt>],
    pub target_members: &'a [Vec<u32>],
    /// Per regiment under search: its clear men, ascending (sim/mod.rs
    /// `clear_members`).
    pub clear_members: &'a [Vec<u32>],
    /// Per regiment under search: the blocks of the shooters' side near it
    /// (sim/job.rs `clear_blocks_near`), which a blind shot's point stays
    /// clear of (`blind_fire`).
    pub clear_blocks: &'a [Vec<crate::sim::job::ClearBlock>],
    /// Per archer regiment: the blocks its men search in, nearest first.
    pub search_blocks: &'a [Vec<u32>],
    /// Per archer regiment: the other blocks its men may shoot at, with
    /// their drift (sim/job.rs `TickJob::other_blocks`).
    pub other_blocks: &'a [Vec<(u32, Vec2)>],
    /// Per regiment: why its men take their knives out (archers only).
    pub sidearm: &'a [crate::sim::job::Sidearm],
    /// The death column at the tick's start: another man's life, read
    /// by the archer who picks him.
    pub death_snap: &'a [u8],
    /// The out-of-rank column at the tick's start: which comrades have left
    /// their rank (`join_touch`).
    pub out_form: &'a [bool],
    pub blocks: &'a [Vec<crate::arrows::LoftBlock>; 2],
    pub faces_spearwall: [bool; 2],
    /// The battle's set-up turns on "Auto-engage nearby units"
    /// (`BattleConfig::engage_near`): a soldier standing at his place goes
    /// for an enemy he sees (`look_radius`, `decide_to_join`), a man out
    /// of his rank closes from as far as he sees (`close_on`), and a man
    /// who sees a comrade of his regiment leave his rank for a fight
    /// follows him (`look_around`).
    pub engage_near: bool,
    /// The battle's set-up option "Blind fire" (`BattleConfig::blind_fire`).
    /// On, an archer shoots at enemies he does not see: out of a search at
    /// a point of the man's block (`loose`), in a search, with no man he
    /// may shoot at and sees, at a point of a searched block clear of his
    /// friends (`blind_quarry`, `blind_point`); and one whose regiment has
    /// left the unseen man's block since he drew looses nothing (`loose`).
    /// Off, he picks no man he does not see and looses at none
    /// (`pick_quarry`, `other_quarry`, `loose`).
    pub blind_fire: bool,
    pub dt: f32,
    pub tick_seed: u32,
    pub tick: u32,
    pub bounds_min: Vec2,
    pub bounds_max: Vec2,
    /// Per regiment: its route, and the grid (sim/route.rs).
    pub paths: crate::sim::route::KernelRoutes<'a>,
}

/// One soldier's own row: the columns his tick writes.
pub(crate) struct Soldier<'a> {
    pub i: usize,
    /// His new position (the output column).
    pub pos: &'a mut Vec3,
    pub vel: &'a mut Vec3,
    pub yaw: &'a mut f32,
    pub yaw_prev: &'a mut f32,
    pub target: &'a mut u32,
    pub swing: &'a mut u8,
    pub swing_t: &'a mut u8,
    pub flash: &'a mut u8,
    pub death_t: &'a mut u8,
    pub ammo: &'a mut u8,
    pub out_form: &'a mut bool,
    pub sight: &'a mut u16,
    pub way: &'a mut Vec2,
    pub chain: &'a mut u8,
    pub pose: &'a mut u8,
    pub quarry: &'a mut u32,
    pub stuck: &'a mut u16,
    pub aim: &'a mut Vec2,
    pub imposed: &'a mut Vec2,
    /// He stood last tick (`steer`); read by the scan, then written anew.
    pub stood: &'a mut bool,
    /// The spot at a battlement's gap he stands at or steps to (units.rs
    /// `bay`).
    pub bay: &'a mut Vec2,
    /// He is still running in from his regiment's charge
    /// (`keep_running_in`); read at the tick's start (`begin`), then written
    /// anew after the scan.
    pub run_in: &'a mut bool,
}

/// The rows of one chunk of soldiers, in index order.
pub(crate) struct Rows<'a> {
    pub start: usize,
    pub pos: &'a mut [Vec3],
    pub vel: &'a mut [Vec3],
    pub yaw: &'a mut [f32],
    pub yaw_prev: &'a mut [f32],
    pub target: &'a mut [u32],
    pub swing: &'a mut [u8],
    pub swing_t: &'a mut [u8],
    pub flash: &'a mut [u8],
    pub death_t: &'a mut [u8],
    pub ammo: &'a mut [u8],
    pub out_form: &'a mut [bool],
    pub sight: &'a mut [u16],
    pub way: &'a mut [Vec2],
    pub chain: &'a mut [u8],
    pub pose: &'a mut [u8],
    pub quarry: &'a mut [u32],
    pub stuck: &'a mut [u16],
    pub aim: &'a mut [Vec2],
    pub imposed: &'a mut [Vec2],
    pub stood: &'a mut [bool],
    pub bay: &'a mut [Vec2],
    pub run_in: &'a mut [bool],
}

/// What a chunk emits beside its rows: landed swings, loosed arrows, and
/// the asks of men cut off from their regiment's route for a way back
/// (sim/route.rs `WayAsk`).
pub(crate) struct ChunkOut<'a> {
    pub events: &'a mut Vec<DamageEvent>,
    pub arrows: &'a mut Vec<crate::arrows::ArrowSpawn>,
    pub asks: &'a mut Vec<crate::sim::route::WayAsk>,
}

/// What one stage of a soldier's tick hands the next: who he is and his
/// wish at the top, the rest grouped by the stage that writes it.
struct Step {
    /// His position at the tick's start, on the ground plane.
    p: Vec2,
    /// His regiment.
    gi: usize,
    my_kind: usize,
    /// The radius his body keeps off blocked ground
    /// (`Terrain::body_radius_of`), 0 on a map with none.
    body_r: f32,
    dying: bool,
    routed: bool,
    /// Where he wants to go, as a velocity; stages add to it and scale it.
    desired: Vec2,
    /// What the scan measured around him (`scan`, the overlap read in
    /// `yield_to_crowd`).
    scan: Scanned,
    /// The enemy in his reach and the one he remembers (`scan`).
    foe: Foe,
    /// What he sees of his comrades and the way he is going (`look_around`).
    sight: Sight,
    /// The choice of opening and the squeeze (`scan`, `choose_opening`).
    open: Opening,
    /// His regiment's melee and his part in it (`begin`, `drive`,
    /// `decide_to_join`, `swing`).
    fight: Fight,
    /// From his wish to his step (`drive`, `yield_to_crowd`, `try_a_side`,
    /// `steer`, `slide`).
    walk: Walk,
    /// He runs in this tick (`keep_running_in`): his regiment charges or
    /// crashes, or he is still running in from its charge. He does not
    /// slow for his place (`drive`), the men ahead do not fade his wish
    /// (`yield_to_crowd`), he keeps the charge pace (`steer`) and he is
    /// not cut to the crowd walk (`crowd_walk`).
    runs_in: bool,
    /// He is still running in from his regiment's charge after its crash
    /// has ended (`keep_running_in`): he heads where the crash took him
    /// (`drive`), and he has no mark to keep (`look_around`).
    runs_on: bool,
    /// FL_TRACE's record of this tick (trace.rs), for a traced soldier
    /// only; read by nothing else.
    tr: Option<Box<trace::Rec>>,
}

/// What the scan measured around him.
struct Scanned {
    push: Vec2,
    corr: Vec2,
    /// The shared speed (`Contact::overlap`): what
    /// he gives up of the closing speed he shares with the bodies he
    /// overlaps, the mean over those bodies.
    trade: Vec2,
    crowd: f32,
    /// The still men ahead of him (the friction contact's brake): the
    /// neighbours within the spring on the half-plane ahead of his wish,
    /// by their closeness and by how little they moved along his way.
    crowd_still: f32,
    /// The crowd ahead of him on his way: the neighbours within the
    /// spring whose direction is within 60 degrees of his wish, by their
    /// closeness (`try_a_side`).
    ahead: f32,
    /// How deep a body is in his on each of his four sides about his wish
    /// (ahead, behind, left, right; 0 none, 1 in full; `press_shares`, the
    /// crowd walk in `steer`).
    press4: [f32; 4],
    /// The crowd at which his drive starts to fade and is gone, for his
    /// width (`Width`).
    brake: (f32, f32),
    /// How far off the comrade in his way stands, a walker to the fight
    /// under the arm's length rule (`keep_arm_length`): the nearest living
    /// comrade within SEP_RADIUS and 45 degrees of his way who is not
    /// walking away along it; f32::INFINITY for nobody.
    way_gap: f32,
    /// The bodies inside his arm's length, a walker to the fight under the
    /// arm's length rule: the sum of the unit vectors from each to him, each
    /// by how far inside his arm's length it stands (1 at his own place, 0
    /// at arm's length).
    crowding: Vec2,
    /// The room a walker to the fight under the arm's length rule has now:
    /// the distance to his nearest living body of either team, his arm's
    /// length at most.
    room: f32,
    scan_r: f32,
    my_team_bit: u32,
}
impl Scanned {
    /// Nothing measured yet.
    const NONE: Scanned = Scanned {
        push: Vec2::ZERO,
        corr: Vec2::ZERO,
        trade: Vec2::ZERO,
        crowd: 0.0,
        crowd_still: 0.0,
        ahead: 0.0,
        press4: [0.0; 4],
        brake: (0.0, 0.0),
        way_gap: f32::INFINITY,
        crowding: Vec2::ZERO,
        room: 0.0,
        scan_r: 0.0,
        my_team_bit: 0,
    };
}

/// The enemy in his reach and the one he remembers.
struct Foe {
    best_idx: u32,
    sticky: bool,
    prev_target: u32,
    memo_valid: bool,
    memo_d2: f32,
}
impl Foe {
    /// Nobody in reach and nobody remembered.
    const NONE: Foe =
        Foe { best_idx: u32::MAX, sticky: false, prev_target: u32::MAX, memo_valid: false, memo_d2: f32::MAX };
}

/// What he remembers and sees.
struct Sight {
    memo_dir: Vec2,
    side_dir: Vec2,
    watch_go: bool,
    way_blocked: bool,
    left_blocked: bool,
    right_blocked: bool,
    comrade_ahead: bool,
    slot_blocked: bool,
    back_blocked: bool,
}
impl Sight {
    /// Nothing seen yet.
    const NONE: Sight = Sight {
        memo_dir: Vec2::ZERO,
        side_dir: Vec2::ZERO,
        watch_go: false,
        way_blocked: false,
        left_blocked: false,
        right_blocked: false,
        comrade_ahead: false,
        slot_blocked: false,
        back_blocked: false,
    };
}

/// The choice of opening and the squeeze (`choose_opening`,
/// `try_a_side`): whether he reads the comrades ahead this tick, his
/// normal body and spring (not squeezed), whether the scan saw an
/// obstacle ahead and the opening it found among them (across and
/// along his way, its fit), a body at each of his sides, and the
/// opening he aims at (its fit: 0 none, 1 his depth, 2 his width;
/// `gap`: it fits his depth only; `gap_near`: that crack within his
/// spring).
struct Opening {
    open_on: bool,
    body0: f32,
    sep0: f32,
    saw: bool,
    near: (f32, f32, u8),
    /// The near opening's air across his way and the far side of its
    /// passage along it (`choose_opening`'s taken crack).
    near_span: (f32, f32, f32),
    between: bool,
    aim_fit: u8,
    gap: bool,
    gap_near: bool,
}
impl Opening {
    /// No opening read.
    const NONE: Opening = Opening {
        open_on: false,
        body0: 0.0,
        sep0: 0.0,
        saw: false,
        near: (0.0, 0.0, 0),
        near_span: (0.0, 0.0, 0.0),
        between: false,
        aim_fit: 0,
        gap: false,
        gap_near: false,
    };
}

/// His regiment's melee and his part in it.
struct Fight {
    in_melee: bool,
    may_leave: bool,
    committed: bool,
    join_fp: Option<Vec2>,
    /// He walks to the fight (`joins_as_walker`): out of formation with no
    /// enemy in his reach, his wish from `drive` is the way to the enemy
    /// he remembers, to his regiment's fighting line or to its fight, not
    /// to his slot (`join_goal`).
    joining: bool,
    /// He left his place to join the fight on this tick (`decide_to_join`):
    /// he sets off as a walker, so his stood bit is cleared (`steer`) and he
    /// walks up to the men ahead before he stands again (`drive`).
    set_off: bool,
    /// His wish to his slot from `drive`, kept when the join replaced it,
    /// for the tick he comes back into formation (`decide_to_join`).
    slot_wish: Vec2,
    /// The way he walks to the fight (`join_goal`, a unit vector, zero for
    /// none), set by `drive` for a walker to the fight, for the scan and
    /// his look.
    join_dir: Vec2,
    /// Where the swing turns him (`swing`, `face`).
    face_target: Option<Vec2>,
}

/// From his wish to his step.
struct Walk {
    /// His drive before the crowd's brake faded it (`try_a_side`).
    wish: Vec2,
    /// What the crowd's brake has taken off his wish since `yield_to_crowd`,
    /// so that `desired + fade` is his own wish unfaded (`steer`).
    fade: Vec2,
    /// The sidestep of his try at a side (`try_a_side`), part of `desired`;
    /// left out of whether he stands (`steer`).
    side: Vec2,
    /// How far he is from his place (`drive`): his regiment's order or
    /// anchor plus his slot, never a route's waypoint; and whether he is a
    /// holding soldier inside the hold deadzone. Either within STEP_STOP or
    /// parked, he has arrived (`steer`).
    place_dist: f32,
    parked: bool,
    /// His wish is the way round blocked ground on his regiment's route
    /// (`follow_route`), not the straight way to his place.
    rounding: bool,
    jam: f32,
    /// The press's hold on his body this tick (`steer`): the brake's value
    /// before a charge takes his own stopping away.
    body_jam: f32,
    new_v: Vec2,
    /// The part of the shared speed in `new_v` that his feet take back on
    /// the ticks after this one (`steer`, `integrate`), less its part
    /// across an edge he could not pass (`slide`).
    trade: Vec2,
    /// Where his step ends on the ground plane (`slide`).
    next: Vec2,
    /// He steps into an opening that fits him this tick (`drive`,
    /// `step_into_opening`).
    open_step: bool,
    /// True when a post-charge soldier running past his slot has no part of
    /// the targeted enemy block remaining ahead along his facing.
    ran_past: bool,
}
impl Walk {
    /// No wish and no step yet, and no place.
    const NONE: Walk = Walk {
        wish: Vec2::ZERO,
        fade: Vec2::ZERO,
        side: Vec2::ZERO,
        place_dist: f32::INFINITY,
        parked: false,
        rounding: false,
        jam: 0.0,
        body_jam: 0.0,
        new_v: Vec2::ZERO,
        trade: Vec2::ZERO,
        next: Vec2::ZERO,
        open_step: false,
        ran_past: false,
    };
}

/// Run every soldier of a chunk through his tick: the tick built for a map
/// with the wall where `Field::walled` holds, else the one built for a
/// map without it, which reads no tower, floor or gap.
pub(crate) fn tick_chunk(f: &Field, rows: Rows, out: &mut ChunkOut) {
    if f.walled { tick_impl::<true>(f, rows, out) } else { tick_impl::<false>(f, rows, out) }
}

/// `tick_chunk` with `W` the map's `Field::walled`, known when the tick is
/// built, so that a map without the wall runs none of its tests. Each of
/// the two is a function of its own.
#[inline(never)]
fn tick_impl<const W: bool>(f: &Field, rows: Rows, out: &mut ChunkOut) {
    debug_assert_eq!(W, f.walled);
    // The scan's scratch lists.
    let mut lists = ScanLists::default();
    for j in 0..rows.pos.len() {
        let mut s = Soldier {
            i: rows.start + j,
            pos: &mut rows.pos[j],
            vel: &mut rows.vel[j],
            yaw: &mut rows.yaw[j],
            yaw_prev: &mut rows.yaw_prev[j],
            target: &mut rows.target[j],
            swing: &mut rows.swing[j],
            swing_t: &mut rows.swing_t[j],
            flash: &mut rows.flash[j],
            death_t: &mut rows.death_t[j],
            ammo: &mut rows.ammo[j],
            out_form: &mut rows.out_form[j],
            sight: &mut rows.sight[j],
            way: &mut rows.way[j],
            chain: &mut rows.chain[j],
            pose: &mut rows.pose[j],
            quarry: &mut rows.quarry[j],
            stuck: &mut rows.stuck[j],
            aim: &mut rows.aim[j],
            imposed: &mut rows.imposed[j],
            stood: &mut rows.stood[j],
            bay: &mut rows.bay[j],
            run_in: &mut rows.run_in[j],
        };
        let tr = trace::open(f, &s);
        let mut st = begin(f, &mut s);
        st.tr = tr;
        drive::<W>(f, &mut s, &mut st, out.asks);
        scan::<W>(f, &mut s, &mut st, out, &mut lists);
        keep_running_in(f, &mut s, &mut st);
        look_around::<W>(f, &mut s, &mut st);
        choose_opening::<W>(f, &mut s, &mut st);
        hold_the_frame(f, &mut st);
        acquire::<W>(f, &mut s, &mut st);
        decide_to_join(f, &mut s, &mut st);
        swing::<W>(f, &mut s, &mut st, out);
        yield_to_crowd(&mut st);
        keep_arm_length(&mut st);
        step_into_opening(&mut st);
        try_a_side(f, &mut s, &mut st);
        close_in(f, &mut s, &mut st);
        steer(f, &mut s, &mut st);
        slide::<W>(f, s.i, &mut st);
        face::<W>(f, &mut s, &mut st);
        integrate::<W>(f, &mut s, &mut st);
        trace::close(f, &s, &mut st);
    }
}

/// The tick's bookkeeping before any decision: who he is, whether he is
/// dying or broken, the hit flash and the death countdown, and his part
/// in his regiment's melee.
#[inline(always)]
fn begin(f: &Field, s: &mut Soldier) -> Step {
    let Field { pos_prev, kind, group, broken, fight_point, hold, moving, melee_ticks, .. } = *f;
    let i = s.i;
    let p = pos_prev[i].xz();
    let my_kind = kind[i] as usize;
    let dying = *s.death_t > 0;
    // Hit flash decays here (set by the serial apply pass). A twitch code
    // (sim/damage.rs TWITCH_TICKS) counts its low nibble down and goes
    // at once.
    *s.flash = if *s.flash >= 16 {
        if *s.flash & 15 > 1 { *s.flash - 1 } else { 0 }
    } else {
        s.flash.saturating_sub(1)
    };
    // Corpses play out their death anim: no orders, no combat; they stay as
    // an obstacle until swept.
    if dying && *s.death_t > 1 {
        *s.death_t -= 1;
    }
    let gi = group[i] as usize;
    let routed = broken[gi];
    // In melee: his regiment has a fight. Out of formation (out_form): he
    // left his slot to fight, his own state, not his regiment's (M2TW's
    // isInFormation). It sticks while he sees an enemy or his regiment has
    // a fight to head for (decide_to_join); a Move order, a hold order, a
    // rout and death bring him back. Fighting takes him out of formation.
    // Keyed on the regiment's melee instead, a man whose regiment had no
    // fight on its clock, with an enemy standing off his flank, went to
    // him and was pulled back to his slot, over and over. A held regiment
    // with a melee on its clock has its fight too, and its soldiers may
    // leave their ranks for it and walk straight up to its fighting line
    // (`look_around`); they close on an enemy only within 2.2 m
    // (`join_way`).
    let in_melee = (fight_point[gi].is_some() || (hold[gi] && melee_ticks[gi] > 0)) && !routed && !dying;
    let may_leave = !routed && !dying && !moving[gi];
    if !may_leave {
        *s.out_form = false;
    } else if *s.swing & crate::units::SWING_STATE_MASK
        != crate::units::SWING_READY
        && *s.swing & crate::units::SWING_STATE_MASK
            != crate::units::SWING_DEFEND
        && *s.swing & crate::units::SWING_RANGED == 0
    {
        *s.out_form = true;
    }
    // With no melee on his regiment's clock he watches no comrade go, unless
    // the battle's set-up turns on "Auto-engage nearby units" (`look_around`).
    if !f.engage_near && !in_melee {
        *s.sight &= !(SIGHT_GO | SIGHT_GO_FAR);
    }
    let committed = *s.out_form;
    let join_fp = if in_melee { fight_point[gi] } else { None };
    let (runs_in, runs_on) = running_in(f, gi, *s.run_in, dying, routed);
    Step {
        p,
        gi,
        my_kind,
        body_r: f.terrain.body_radius_of(kind[i]),
        dying,
        routed,
        desired: Vec2::ZERO,
        scan: Scanned::NONE,
        foe: Foe::NONE,
        sight: Sight::NONE,
        open: Opening::NONE,
        fight: Fight {
            in_melee,
            may_leave,
            committed,
            join_fp,
            joining: false,
            set_off: false,
            slot_wish: Vec2::ZERO,
            join_dir: Vec2::ZERO,
            face_target: None,
        },
        walk: Walk::NONE,
        runs_in,
        runs_on,
        tr: None,
    }
}
