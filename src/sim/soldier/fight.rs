//! The fight: the far look for an enemy, leaving formation to join, the
//! swing and the archer's shot, and the footwork about the enemy in reach.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use super::*;
use crate::sim::damage::DamageEvent;
use crate::unit_types::TYPES;

/// A man blocked by a comrade on the way to his enemy sidesteps toward
/// an open lane in some one-second windows (M2TW's isSideStepping),
/// and waits in the others.
const SIDESTEP_WINDOW: u32 = 30;
/// A man fights at his weapon's length. A blade lands with its far end,
/// so he stands where that end meets his enemy: he closes to this share
/// of his reach, and steps back to it from an enemy who has come inside
/// it when the ground behind him is open.
pub(super) const FIGHT_SHARE: f32 = 0.9;
/// He lets an enemy this far inside his fighting distance before he
/// steps back, and then steps all the way out to it: a real step, as on
/// the way back to his mark.
const BACK_SLACK: f32 = 0.3;
/// Man-ticks of that step back since the room log last read them
/// (FL_LOG_ROOM).
pub(crate) static STEP_BACK_TICKS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);
/// Share of those windows in which a blocked man sidesteps
/// (FL_SIDESTEP, 0 to 1). A play-testing knob.
fn sidestep_chance() -> f32 {
    static P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *P.get_or_init(|| crate::util::env_or("FL_SIDESTEP", 0.2))
}

/// When a soldier still in formation reacts to an enemy he sees, or to a
/// comrade of his regiment going to the fight. Under the rule of joining
/// as a walker (`joins_as_walker`) he leaves at once: the chance is 1, and
/// the only spread left is his look, which comes every few ticks in his
/// own rhythm. Without that rule he reacts with a chance of 0.2 in each
/// half-second window, so the line rolls up from the contact outward, a
/// man at a time. FL_JOIN_REACT=<chance> sets the chance under either.
/// Once going he keeps going.
const JOIN_WINDOW: u32 = 15;
fn join_react_chance() -> f32 {
    static P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let chance = if joins_as_walker() { 1.0_f32 } else { 0.2_f32 };
        crate::util::env_or("FL_JOIN_REACT", chance).clamp(0.0, 1.0)
    })
}
/// Ground speed toward the fight that reads as "going to it". A regiment
/// starts a charge only when its centre closes on its target this fast
/// (frontline.rs).
pub(crate) const GOING_SPEED: f32 = 1.0;
/// How far a man notices a comrade of his own regiment running to the
/// fight (on his far look, below).
const JOIN_SEE_R: f32 = 6.0;
/// Even with nobody going in sight, a man joins once his regiment has
/// been in melee longer than his own patience, spread between these
/// (seconds; FL_JOIN_PATIENCE sets the upper end): the fight's noise and
/// the officers carry further than sight. Far men join late, never not.
const JOIN_PATIENCE_MIN: f32 = 25.0;
fn join_patience_max() -> f32 {
    static D: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *D.get_or_init(|| crate::util::env_or("FL_JOIN_PATIENCE", 50.0_f32).max(JOIN_PATIENCE_MIN))
}

/// How far a soldier sees an enemy to go to (FL_SEEK_R, meters): the
/// look of a man of a fighting regiment, and, when the battle's set-up
/// turns on "Auto-engage nearby units", of a man out of his rank and of a
/// man standing at his place (`look_radius`).
#[inline]
pub(super) fn seek_radius() -> f32 {
    static R: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *R.get_or_init(|| crate::util::env_or("FL_SEEK_R", 15.0))
}

/// How near an enemy of any regiment must be, coming at a man whose
/// regiment fights one ordered target (sim/job.rs `focus`), before he
/// turns to fight him (FL_THREAT_R, meters). Beyond it he goes after the
/// target's men only. A play-testing knob: M2TW's seek radius is not
/// known. At the combat jog a man covers 4 m in 1.4 s, a
/// quarter second of which is his next look and a second a full turn.
#[inline]
pub(super) fn threat_radius() -> f32 {
    static R: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *R.get_or_init(|| crate::util::env_or("FL_THREAT_R", 4.0))
}
/// The short look (meters): how far a soldier of a regiment that is not
/// fighting looks for an enemy, so a regiment on the march, in its charge
/// or standing keeps its ranks until the enemy is close (`look_radius`).
/// When the battle's set-up turns on "Auto-engage nearby units", only a
/// man in his rank who walks or runs to his place has this look.
pub(super) const WIDE_ACQUIRE_R: f32 = 4.0;

/// He stands at his place: parked in the hold deadzone, or within a
/// step (STEP_STOP) of his place (`drive` sets both before the scan).
#[inline]
pub(super) fn stands_at_place(st: &Step) -> bool {
    st.walk.parked || st.walk.place_dist <= STEP_STOP
}

/// How far a soldier looks for an enemy to go to: as far as he sees
/// (`seek_radius`) when his regiment fights (`engaged`), and, when the
/// battle's set-up turns on "Auto-engage nearby units" (`engage_near`),
/// when he is out of his rank or stands at his place; else the short look
/// (WIDE_ACQUIRE_R), as while he walks or runs to his place in his rank.
#[inline]
pub(super) fn look_radius(engage_near: bool, engaged: bool, st: &Step) -> f32 {
    let far = engaged || (engage_near && (st.fight.committed || stands_at_place(st)));
    if far { seek_radius() } else { WIDE_ACQUIRE_R }
}
/// Speed fraction above which a newly started swing counts as a charge.
/// The momentum bonus (attacker's charge_bonus attack points) resolves in
/// the damage pass — a braced SPEARWALL nullifies it (points beat momentum).
pub(super) const CHARGE_SPEED_FRAC: f32 = 0.6;

/// The far look, every eighth tick: a pressing man with nobody in reach
/// and no bodies pressed against his remembers the nearest enemy within his sight
/// (`look_radius`: 15 m for a man of a fighting regiment, 4 m for the
/// others; when the battle's set-up turns on "Auto-engage nearby units",
/// 15 m also for a man out of his rank and a man standing at his place;
/// with his regiment focused on one target, its men, and any man within
/// his threat distance coming at him), and a man still in formation in
/// his regiment's melee, or, with that option on, standing at his place,
/// notices a comrade of his regiment going to the fight within 6 m. An
/// archer of a regiment on the wall with his bow in hand does neither.
#[inline(always)]
pub(super) fn acquire<const W: bool>(f: &Field, s: &mut Soldier, st: &mut Step) {
    let Field { grid, press, engaged, focus, tick_seed, paths, wall_archers, .. } = *f;
    let i = s.i;
    let p = st.p;
    let gi = st.gi;
    let dying = st.dying;
    let routed = st.routed;
    let best_idx = st.foe.best_idx;
    let crowd = st.scan.crowd;
    let watch_go = st.sight.watch_go;
    let memo_dir = st.sight.memo_dir;
    let my_team_bit = st.scan.my_team_bit;
    // Sparse-fight acquisition (see WIDE_ACQUIRE_R): a pressing unit with an
    // empty scan memoizes a farther enemy in `target` so the closing drive
    // below can restore contact. Limited (press + no near enemy + not packed
    // + 1/8 cadence) to stay off the 200k hot path. Packed is the crowd at
    // which his drive is gone, six bodies pressed against his (`Width`): a
    // soldier standing an arm's length from his comrades still looks, and
    // turns to an enemy who comes near (`face`).
    let acquire_crowd_lim = st.scan.brake.1;
    // How far he looks on his far look (`look_radius`).
    let far_look = (i as u32).wrapping_add(tick_seed).is_multiple_of(8);
    if far_look {
        *s.sight &= !SIGHT_GO_FAR;
    }
    // An archer of a regiment on the wall, his bow in hand, keeps his
    // place and shoots from it: he goes for no enemy he sees off the end
    // of the walk or below it, nor after a comrade running. With his
    // knife out he fights like any man.
    let keeps_place = wall_archers[gi]
        && TYPES[st.my_kind].missile.is_some()
        && *s.sight & SIGHT_KNIFE == 0;
    if best_idx == u32::MAX
        && !dying
        && !routed
        && !keeps_place
        && press[gi]
        && crowd < acquire_crowd_lim
        && far_look
    {
        let look = look_radius(f.engage_near, engaged[gi], st);
        let mut far_d2 = look * look;
        // He goes for an enemy he can walk to straight: on a map with
        // blocked ground not one behind a wall, on its walk above him or
        // at its foot below, nor one across a cliff, nor in a drum tower
        // one on another of its floors than his own (nav.rs
        // `walk_line_on`: the line read at his feet, ending on the
        // enemy's floor). Where nothing blocks the ground there is no grid
        // and every enemy is one he can walk to.
        let feet = f.pos_prev[i].y - crate::unit_types::half_height(f.kind[i] as usize);
        let goes_to = |o: &crate::spatial::SortedUnit| {
            paths.nav.is_none_or(|nav| {
                let j = o.idx as usize;
                let o_feet = f.pos_prev[j].y - crate::unit_types::half_height(f.kind[j] as usize);
                nav.walk_line_on(p, feet, o.xz(), Some(o_feet))
            })
        };
        if let Some(t) = focus[gi] {
            // His regiment fights one ordered target (sim/job.rs `focus`):
            // he looks for its men anywhere in his sight, and for any
            // enemy within his threat distance who is coming at him,
            // closing faster than GOING_SPEED. A man of another regiment
            // standing off or going elsewhere is not his business. The
            // same cells as the look below, with each man's velocity.
            let threat2 = threat_radius() * threat_radius();
            grid.for_each_candidate_vel(p, look, |o, ov| {
                let enemy = (o.meta & crate::spatial::META_TEAM) != my_team_bit
                    && (o.meta & crate::spatial::META_DYING) == 0;
                if enemy {
                    let d = p - o.xz();
                    let d2 = d.length_squared();
                    let closing = ov.dot(d);
                    let counts = crate::spatial::meta_group(o.meta) as u32 == t
                        || (d2 < threat2
                            && closing > 0.0
                            && closing * closing > GOING_SPEED * GOING_SPEED * d2);
                    if counts && d2 < far_d2 && goes_to(o) {
                        far_d2 = d2;
                        *s.target = o.idx;
                    }
                }
            });
        } else {
            grid.for_each_candidate(p, look, |o| {
                let enemy = (o.meta & crate::spatial::META_TEAM) != my_team_bit
                    && (o.meta & crate::spatial::META_DYING) == 0;
                if enemy {
                    let d2 = (p - o.xz()).length_squared();
                    if d2 < far_d2 && goes_to(o) {
                        far_d2 = d2;
                        *s.target = o.idx;
                    }
                }
            });
        }
        // Further than the neighbor scan, within JOIN_SEE_R: a comrade of his
        // own regiment running to the fight, toward it in the melee; with no
        // melee, out of his rank and moving faster than GOING_SPEED. On a
        // map with the wall, a comrade on his own level (`Levels`): one on
        // the walk above him or in the hall below runs to no fight of his.
        let in_melee = st.fight.in_melee;
        let levels = Levels::walled::<W>(f, i);
        if watch_go
            && grid.any_candidate_vel(p, look.min(JOIN_SEE_R), |o, ov| {
                o.idx as usize != i
                    && crate::spatial::meta_group(o.meta) == gi
                    && !(W && levels.apart(f, o.idx))
                    && (p - o.xz()).length_squared() < JOIN_SEE_R * JOIN_SEE_R
                    && if in_melee {
                        ov.dot(memo_dir) > GOING_SPEED
                    } else {
                        f.out_form[o.idx as usize] && ov.length_squared() > GOING_SPEED * GOING_SPEED
                    }
            })
        {
            *s.sight |= SIGHT_GO_FAR;
        }
    }
}

/// Leaving formation to fight, in his own time: a chance per half-second
/// window while he sees an enemy or a comrade going, and patience as the
/// backstop. "Sees": in his regiment's melee, any enemy he remembers;
/// without it, an enemy within the short look (WIDE_ACQUIRE_R), a comrade
/// out of his rank who stopped him, and, when the battle's set-up turns on
/// "Auto-engage nearby units", standing at his place, an enemy he
/// remembers with no comrade ahead of him on the way to him at his last
/// look, or a comrade of his regiment who has left his rank and is
/// going. He leaves only once he is stopped (his own speed under a
/// step's pace) or an enemy is in his reach: a soldier running in his
/// rank keeps his rank. Once out he never dresses on his slot while he sees an
/// enemy within his look (`look_radius`) or his regiment's melee runs. A
/// man walking to the fight keeps the wish `drive` gave him until an
/// enemy is in his reach.
#[inline(always)]
pub(super) fn decide_to_join(f: &Field, s: &mut Soldier, st: &mut Step) {
    let Field { melee_ticks, engaged, tick, .. } = *f;
    let i = s.i;
    let in_melee = st.fight.in_melee;
    let may_leave = st.fight.may_leave;
    let gi = st.gi;
    let memo_valid = st.foe.memo_valid;
    let memo_d2 = st.foe.memo_d2;
    let best_idx = st.foe.best_idx;
    let mut desired = st.desired;
    let mut committed = st.fight.committed;
    // Out of formation with his regiment's melee over, or never begun: he
    // comes back to his slot once he sees no enemy, nobody in reach and no
    // remembered enemy within his closing range (close_in). While his
    // regiment's melee runs he stays out until it ends, heading for the
    // fight when he sees nobody.
    if committed && !in_melee {
        let look = look_radius(f.engage_near, engaged[gi], st);
        let sees = best_idx != u32::MAX
            || (memo_valid && memo_d2 < (look + 1.0) * (look + 1.0));
        // While a comrade out of his rank stands ahead of him between him
        // and the fight he stays out (`join_touch`, `look_around`), and so
        // he does, when the battle's set-up turns on "Auto-engage nearby
        // units", while he sees a comrade of his regiment going
        // (`look_around`).
        let held = (join_touch() && *s.sight & (SIGHT_WAY | SIGHT_AHEAD) != 0)
            || (f.engage_near && *s.sight & (SIGHT_GO | SIGHT_GO_FAR) != 0);
        if !sees && !held {
            committed = false;
            *s.out_form = false;
        }
    }
    // Leaving formation to fight, in his own time: he reacts to an enemy in
    // sight or a comrade seen running to the fight (a chance per half-second
    // window), or his patience with the fight's noise runs out. Near men go
    // first and the line rolls up outward. With no melee on his regiment's
    // clock (a lone enemy at the flank, a thin contact) he goes for an enemy
    // within the short look (WIDE_ACQUIRE_R). When the battle's set-up turns
    // on "Auto-engage nearby units" he also goes, standing at his place,
    // for an enemy he remembers when his look, which comes every LOOK_TICKS
    // in his own rhythm, finds no comrade ahead of him on the way to that
    // enemy: the front of a standing regiment goes for an enemy it sees,
    // and a man standing at his place who sees a comrade of his regiment
    // out of his rank and going follows him.
    if may_leave && !committed {
        let patience = (JOIN_PATIENCE_MIN
            + (join_patience_max() - JOIN_PATIENCE_MIN)
                * crate::units::hash01((i as u32).wrapping_mul(0x3C6E) ^ 0xF372))
            * 30.0;
        let saw_comrade_go = *s.sight & (SIGHT_GO | SIGHT_GO_FAR) != 0;
        let sees = if in_melee {
            memo_valid || saw_comrade_go
        } else {
            // A comrade out of his rank who stopped him counts as a comrade
            // seen going (`join_touch`).
            (memo_valid && memo_d2 < WIDE_ACQUIRE_R * WIDE_ACQUIRE_R)
                || (join_touch() && *s.sight & SIGHT_GO != 0)
                || (f.engage_near
                    && stands_at_place(st)
                    && memo_valid
                    && (i as u32).wrapping_add(tick).is_multiple_of(LOOK_TICKS)
                    && *s.sight & SIGHT_AHEAD == 0)
                || (f.engage_near && stands_at_place(st) && saw_comrade_go)
        };
        let react = sees && {
            let window = (tick.wrapping_add((i as u32).wrapping_mul(11)) / JOIN_WINDOW)
                .wrapping_mul(0x9E37_79B1);
            crate::units::hash01(window ^ (i as u32).wrapping_mul(0x6A09))
                < join_react_chance()
        };
        // A soldier still running does not leave his rank: he leaves it
        // once the bodies have stopped him (his own speed under a step's
        // pace, STEP_PACE) or an enemy is in his reach. One who left it at a
        // run stood with no wish among the running bodies of his own
        // regiment, and they threw him out of the back of its mass.
        let stopped = best_idx != u32::MAX || s.vel.xz().length_squared() < STEP_PACE * STEP_PACE;
        if stopped && (react || (in_melee && melee_ticks[gi] as f32 > patience)) {
            committed = true;
            *s.out_form = true;
            st.fight.set_off = true;
        }
    }
    // Out of formation he never dresses on his slot: he fights, goes for an
    // enemy he sees, heads for the fight, or stands where he is when
    // blocked. Inferring this from his speed made a man who slowed down run
    // back to his slot and come out again, over and over. A man walking to
    // the fight (`joining`) keeps that walk from `drive` until an enemy is
    // in his reach this tick; then he fights (`close_in`). A man who came
    // back into formation this tick walks to his slot again.
    if committed && (!st.fight.joining || best_idx != u32::MAX) {
        desired = Vec2::ZERO;
        st.fight.joining = false;
    } else if st.fight.joining && !committed {
        desired = st.fight.slot_wish;
        st.fight.joining = false;
    }
    st.fight.committed = committed;
    st.desired = desired;
}

/// The swing state machine: an archer's draw and loose, a wind-up and
/// its strike (a damage event, resolved by the serial apply), the recovery,
/// and a ready man's choice of target in his forward half-plane.
#[inline]
pub(super) fn swing<const W: bool>(f: &Field, s: &mut Soldier, st: &mut Step, out: &mut ChunkOut) {
    let params = &TYPES[st.my_kind];
    let mut desired = st.desired;
    // Swing state machine. All writes are to this unit's own row; damage goes
    // through the chunk event buffer.
    let mut face_target = None;
    if !st.dying {
        match *s.swing & crate::units::SWING_STATE_MASK {
            crate::units::SWING_WINDUP
                if *s.swing & crate::units::SWING_RANGED != 0 =>
            {
                face_target = draw(f, s, st, out, &mut desired);
            }
            crate::units::SWING_WINDUP => face_target = wind_up(f, s, st, out, &mut desired),
            crate::units::SWING_DEFEND => face_target = defend(f, s, st, out, &mut desired),
            crate::units::SWING_RECOVER => {
                recover(s);
                // Only a map with the wall has cover behind a gap.
                if W {
                    step_out_of_cover(f, s, st);
                }
            }
            _ => start_a_swing::<W>(f, s, st, out),
        }
        // A reloading archer contacted in melee drops the reload: he defends
        // at knife tempo instead of standing through the 8 s bow cycle.
        if params.missile.is_some()
            && st.foe.best_idx != u32::MAX
            && *s.swing & crate::units::SWING_STATE_MASK
                == crate::units::SWING_RECOVER
            && *s.swing_t > params.cooldown_ticks
        {
            *s.swing_t = params.cooldown_ticks;
        }
    }
    st.desired = desired;
    st.fight.face_target = face_target;
}

/// Drawing the bow at the man he picked, with his feet planted, and the
/// loose when the draw is done; with the target gone or his knife out he
/// lets the draw go. Returns where he looks.
#[inline(never)]
fn draw(f: &Field, s: &mut Soldier, st: &Step, out: &mut ChunkOut, desired: &mut Vec2) -> Option<Vec2> {
    let Field { pos_prev, shoot_at, .. } = *f;
    let gi = st.gi;
    let mut face_target = None;
    // Drawing the bow: feet planted, eyes on the target block.
    // A man whose knife came out lets the draw go.
    *desired = Vec2::ZERO;
    let knife = *s.sight & SIGHT_KNIFE != 0;
    if let Some(shot) = shoot_at[gi].as_ref().filter(|_| !knife) {
        let q = *s.quarry as usize;
        face_target =
            Some(if q < pos_prev.len() { pos_prev[q].xz() } else { shot.c });
        if *s.swing_t == 0 {
            loose(f, s, st, out, shot);
        } else {
            *s.swing_t -= 1;
        }
    } else {
        // Target gone mid-draw, or the knife out: ease off and
        // reassess shortly.
        *s.swing = crate::units::SWING_RECOVER;
        *s.swing_t = TYPES[st.my_kind].missile.map_or(0, |m| m.cancel_ticks);
    }
    face_target
}

/// The loose: an arrow at the man he drew at, led for his block's drift,
/// leaving the bow off the solved launch by the bow's miss for how much of
/// the man he sees, and the reload. With blind fire off
/// (`Field::blind_fire`), none at a man he does not see. With it on, in a
/// search an arrow at a clear man he sees, else at a point of the man's
/// block clear of friends (`blind_point`), else none; and with his
/// regiment not searching, none at a man he does not see of a block it
/// does not shoot at.
/// Out of line: it runs once an arrow, and `draw` runs every tick of every
/// drawing man.
#[inline(never)]
fn loose(f: &Field, s: &mut Soldier, st: &Step, out: &mut ChunkOut, shot: &crate::sim::job::ShootAt) {
    use crate::unit_types::missile;
    let Field { terrain, pos_prev, team, group, kind, target_members, blocks, tick_seed, .. } = *f;
    let i = s.i;
    // Only a kind with a bow draws.
    let Some(bow) = TYPES[st.my_kind].missile else {
        *s.swing = crate::units::SWING_RECOVER;
        return;
    };
    let p = st.p;
    let h = |k: u32| {
        crate::units::hash01(
            tick_seed
                ^ (i as u32).wrapping_mul(k).wrapping_add(k),
        )
    };
    // Aim: the man he drew at (every man has his own aim target) while he
    // lives, else another man of the block; the footprint-disc spot stands
    // in only if every member died this tick. A man he does not see at all
    // he cannot aim at: with blind fire off he looses no arrow at him,
    // whether the man went behind a wall in the draw or stands in for one
    // who died in it. With it on he knows where the man's unit stands, not
    // where its men are, and shoots at a random point of the unit's block
    // at its floor; where no arc reaches that point (it lies in the stone
    // the block stands against, or under the battlement below him), at the
    // man he drew at, as his pick found an arc to him (`can_hit`). Then a
    // lead for the block's drift over the flight. Whether he may shoot that
    // man was settled when he picked him (`pick_quarry`): the loose does not
    // ask it again of what his regiment shoots at now, which can change in
    // the draw's second and a half (sim/job.rs `bows_target`), except for a
    // man he does not see with blind fire on, his regiment searching
    // (`blind` below) or not (`left`).
    let q = *s.quarry as usize;
    let man = if q < pos_prev.len() && team[q] != team[i] && f.death_snap[q] == 0 {
        Some(q)
    } else {
        let members = &target_members[shot.t];
        (!members.is_empty()).then(|| members[(h(0x1F3B) * members.len() as f32) as usize % members.len()] as usize)
    };
    // Where he looses from and looks from (`bow_at`): over his head, or at
    // an arrow loop the slit he shoots through. The bow leaves above the
    // body-hit band (arrows.rs): a shaft leaving at head height is inside
    // its own shooter's hit cylinder at flight-time zero and kills him.
    let toward = man.map_or(shot.c, |m| pos_prev[m].xz());
    let (from, eye, start) = bow_at(f, i, p, toward);
    let sees = man.map_or(0, |m| crate::arrows::seen(eye, feet_of(f, m), 2.0 * crate::unit_types::half_height(kind[m] as usize), start, terrain));
    let unit_block = man.filter(|_| sees == 0).and_then(|m| blocks[team[m] as usize].iter().find(|b| b.group == group[m]));
    let (base, floor) = match (man, unit_block) {
        (Some(m), _) if sees > 0 => (pos_prev[m].xz(), None),
        (_, Some(b)) => (point_in(&b.rect, h(0x2E5D), h(0x1F3B)), Some(b.floor)),
        _ => {
            let ang = h(0x1F3B) * std::f32::consts::TAU;
            let rad = shot.r * 0.85 * h(0x2E5D).sqrt();
            (shot.c + Vec2::new(ang.cos(), ang.sin()) * rad, None)
        }
    };
    let drift = man.map_or(shot.vel, |m| drift_of(f, group[i] as usize, shot, group[m]));
    let hidden = sees == 0;
    // In a search with blind fire on, he shoots straight at a man
    // only while he sees him and the man is clear of friends, or is a man
    // of the other blocks his regiment may shoot, which are in no melee
    // (`other_quarry`). Any other shot is a blind one at a point of the
    // man's block clear of friends, or none: with no such point in his
    // tries, or with the man's block not among those searched, whose
    // friends near it are not listed.
    let aimed = |m: usize| {
        sees > 0
            && (f.clear_members[group[m] as usize].binary_search(&(m as u32)).is_ok()
                || f.other_blocks[group[i] as usize].iter().any(|o| o.0 == group[m]))
    };
    let blind = shot.search && f.blind_fire && !man.is_some_and(aimed);
    // With blind fire on he may have drawn at a man he does not see
    // of a searched block, and his regiment stopped searching in the draw. A
    // blind shot is aimed at a block, not at a man, and whether a block is
    // shot at is his regiment's choice at the loose: he looses none at a
    // block it shoots at no more.
    let left = f.blind_fire
        && !shot.search
        && hidden
        && man.is_some_and(|m| group[m] as usize != shot.t && f.other_blocks[group[i] as usize].iter().all(|o| o.0 != group[m]));
    let sees = if blind { 0 } else { sees };
    // The bow's miss for how much of the man he sees: no shot whose
    // typical miss would end in the stone he stands on
    // (`arrows::solve_shot`).
    let err = bow.aim_err * missile::SIGHT_ERR[sees as usize];
    // The launch at the point `base`, led for the drift. The floor under
    // the point aimed at: the man's own where it is a man's point, read at
    // his feet, so a man on a roof or in a room is aimed at where he
    // stands; the unit's (`floor`) where it is a point of his unit's block.
    let launch = |base: Vec2, floor: Option<f32>| {
        let aim = led(base, drift, p);
        let to_floor = match (man, floor) {
            (_, Some(fl)) => fl,
            (Some(m), None) => terrain.floor_at(aim.x, aim.y, feet_of(f, m).y),
            (None, None) => terrain.height_at(aim.x, aim.y),
        };
        arc_to(f, i, p, (from, start), aim, to_floor, sees).map(|(vel, lob)| (from, vel, lob))
    };
    let solved = if left || (hidden && !f.blind_fire) {
        None
    } else if blind {
        man.map(|m| group[m])
            .filter(|b| f.search_blocks[group[i] as usize].contains(b))
            .and_then(|b| (0..QUARRY_TRIES).find_map(|k| blind_point(f, i, p, b, drift, 0x6C8E_9CF5, k)))
    } else {
        launch(base, floor).or_else(|| man.filter(|_| unit_block.is_some()).and_then(|m| launch(pos_prev[m].xz(), None)))
    };
    // No arc reaches the man without striking the ground, the wall or its
    // battlements first (he or his man moved in the draw), he does not see
    // the man with blind fire off, a blind shot finds no point, or his
    // regiment has left the block: he lowers the bow and draws at another
    // man.
    let Some((from, vel, lob)) = solved else {
        *s.quarry = u32::MAX;
        *s.swing = crate::units::SWING_RECOVER;
        *s.swing_t = bow.cancel_ticks;
        return;
    };
    // The bow's miss: the shaft leaves turned off the solved launch in
    // heading and elevation and a little fast or slow, and flies as every
    // shaft does from there, into whatever it meets. The miss grows with
    // the launch's elevation (`missile::scatter`).
    let err = err * missile::scatter(vel.y.atan2(vel.xz().length()));
    let draw = |a: u32, b: u32| h(a) + h(b) - 1.0;
    let vel = missed_launch(vel, err, [draw(0x3B7F, 0x45A3), draw(0x5DC1, 0x6B8D), draw(0x7A31, 0x8C4F)]);
    out.arrows.push(crate::arrows::ArrowSpawn { pos: from, vel, team: team[i], group: group[i], shooter: i as u32, lob, unseen: hidden || blind });
    *s.ammo = s.ammo.saturating_sub(1);
    *s.swing = crate::units::SWING_RECOVER;
    // Reload: the M2TW volley cycle is animation-bound at
    // ~10 s; the jitter keeps later volleys ragged.
    *s.swing_t =
        (bow.reload_ticks as f32
            * (0.8 + 0.25 * h(0x77F1)))
            .min(255.0)
            as u8;
}

/// The launch `vel` turned by the bow's miss `err` (radians, the elevation's
/// scatter in it, `missile::scatter`): `draws`, each in -1..1, turn its
/// heading by `err` times the first and its elevation by `err` times the
/// second (`missile::ELEVATION_ERR`), held short of the vertical as the
/// solver reads it (`missile::short_of_vertical`), and make it faster or
/// slower by `err` times the third as a share (`missile::SPEED_ERR`).
#[inline]
fn missed_launch(vel: Vec3, err: f32, draws: [f32; 3]) -> Vec3 {
    use crate::unit_types::missile;
    let [turn, rise, fast] = draws;
    let heading = vel.x.atan2(vel.z) + turn * err;
    let elevation = missile::short_of_vertical(vel.y.atan2(vel.xz().length()) + rise * err * missile::ELEVATION_ERR);
    let speed = vel.length() * (1.0 + fast * err * missile::SPEED_ERR);
    Vec3::new(heading.sin() * elevation.cos(), elevation.sin(), heading.cos() * elevation.cos()) * speed
}

/// The drift an archer of regiment `gi` leads a shot at regiment `b` for:
/// its own where it is one of the other blocks he may shoot, else that of
/// his regiment's target.
#[inline]
fn drift_of(f: &Field, gi: usize, shot: &crate::sim::job::ShootAt, b: u32) -> Vec2 {
    if b as usize == shot.t {
        return shot.vel;
    }
    f.other_blocks[gi].iter().find(|o| o.0 == b).map_or(shot.vel, |o| o.1)
}

/// The point `base` led for the block's drift `drift` (m/s) over the
/// flight of a shaft loosed at `p`, taken at 30 m/s.
#[inline]
fn led(base: Vec2, drift: Vec2, p: Vec2) -> Vec2 {
    base + drift * (base.distance(p) / 30.0)
}

/// Try `k` of a blind shot in a search (`Field::blind_fire`): where
/// archer `i` at `p` looses from, his launch and whether it is the lob, at
/// a random point of enemy regiment `b`'s block, led for `drift` as `loose`
/// leads. None when the block is broken, when the point lies out of his
/// reach or within `clear_reach` of a friend's block near `b` on its level
/// (sim/job.rs `ClearBlock`, the test `clear_members` takes a man by), or
/// when no arc reaches it. `b` is a block under search, for no other has
/// its friends near listed. `salt` keeps the points of one caller apart
/// from another's. The friends are read before the arc is solved, so a try
/// among them costs a rectangle test each and no solve.
#[inline(never)]
fn blind_point(f: &Field, i: usize, p: Vec2, b: u32, drift: Vec2, salt: u32, k: u32) -> Option<(Vec3, Vec3, bool)> {
    let block = f.blocks[1 - f.team[i] as usize].iter().find(|o| o.group == b)?;
    let h = |c: u32| {
        crate::units::hash01(f.tick_seed ^ (i as u32).wrapping_mul(salt).wrapping_add(salt ^ (2 * k + c).wrapping_mul(0x2545_F491)))
    };
    let aim = led(point_in(&block.rect, h(0), h(1)), drift, p);
    let reach = crate::unit_types::bow_reach(f.kind[i]);
    let clear_r = crate::sim::job::clear_reach();
    if aim.distance_squared(p) > reach * reach
        || !f.clear_blocks[b as usize].iter().all(|o| o.clears(aim, block.floor, 0.5 * block.head, clear_r))
    {
        return None;
    }
    let (from, _, start) = bow_at(f, i, p, aim);
    arc_to(f, i, p, (from, start), aim, block.floor, 0).map(|(vel, lob)| (from, vel, lob))
}

/// The arc of archer `i` at `p`, loosing from `from` with the stone read
/// from `start` on (`bow_at`), to a man's chest over the floor `to_floor`
/// at `at`, with the miss of a man who sees `sees` of the four points up
/// his mark's body, and whether it is the lob (`arrows::solve_shot`). At a
/// man or a point he sees nothing of (`sees` 0), the blind shot, it is the
/// lob or none.
#[inline]
fn arc_to(f: &Field, i: usize, p: Vec2, (from, start): (Vec3, f32), at: Vec2, to_floor: f32, sees: u8) -> Option<(Vec3, bool)> {
    use crate::unit_types::missile;
    let bow = crate::unit_types::missile_of(f.kind[i])?;
    let to = Vec3::new(at.x, to_floor + crate::arrows::AIM_HEIGHT * crate::unit_types::tallest(), at.y);
    let sd = bow.aim_err * missile::SIGHT_ERR[sees as usize] * missile::MISS_SD;
    crate::arrows::solve_shot(from, own_floor(f, i, p), to, to_floor, start, sd, sees == 0, bow, f.group[i], &f.blocks[f.team[i] as usize], f.terrain)
}

/// The point of block `rect` at shares `u` and `v` (0 to 1) across its
/// width and down its depth; of a disc, at `u` of the way round and `v`
/// out, spread evenly over its area.
#[inline]
fn point_in(rect: &crate::formation::BlockRect, u: f32, v: f32) -> Vec2 {
    if rect.fwd == Vec2::ZERO {
        let a = u * std::f32::consts::TAU;
        return rect.centre + Vec2::new(a.cos(), a.sin()) * rect.half_w * v.sqrt();
    }
    let right = Vec2::new(rect.fwd.y, -rect.fwd.x);
    rect.centre + right * ((2.0 * u - 1.0) * rect.half_w) + rect.fwd * ((2.0 * v - 1.0) * rect.half_d)
}

/// Where man `i`'s eye is: over his feet by `arrows::EYE_SHARE` of his
/// height.
#[inline]
fn eye_of(f: &Field, i: usize) -> Vec3 {
    let hh = crate::unit_types::half_height(f.kind[i] as usize);
    f.pos_prev[i] + Vec3::Y * ((2.0 * crate::arrows::EYE_SHARE - 1.0) * hh)
}

/// Where man `m`'s feet are.
#[inline]
fn feet_of(f: &Field, m: usize) -> Vec3 {
    f.pos_prev[m] - Vec3::Y * crate::unit_types::half_height(f.kind[m] as usize)
}

/// The floor man `i` standing at `p` stands on, read at his feet.
#[inline]
fn own_floor(f: &Field, i: usize, p: Vec2) -> f32 {
    f.terrain.floor_at(p.x, p.y, feet_of(f, i).y)
}

/// Where man `i` standing at `p` looses from and looks from at a man at
/// `at`, and how far along the line from there the stone is first read.
/// A man who holds an arrow loop's place and stands on it (his body over
/// it, on its floor) shooting at a man out beyond the loop puts his arrow
/// into the slit: he looses and looks from the slit's inner end, at his
/// bow's and his eye's height held between its sill and its head, and the
/// stone counts from there on. A man standing at a battlement's gap's place
/// (town_layout.rs `Gap`) shooting at a man out beyond the battlement's
/// face leans out over its sill: he looses and looks from the sill's outer
/// edge straight out from him, at his bow's and his eye's height, so he
/// sees and shoots down the wall's face and along its foot past the
/// merlons beside him; at a man out beyond the sill's inner edge but not
/// beyond its outer edge, from the inner edge. The stone counts from there
/// on; his body stays where it stands. Anyone else looses from over his
/// head and looks from his eye, the stone read past his own body.
#[inline]
fn bow_at(f: &Field, i: usize, p: Vec2, at: Vec2) -> (Vec3, Vec3, f32) {
    let terrain = f.terrain;
    let over = crate::unit_types::half_height(f.kind[i] as usize) + crate::arrows::LAUNCH_OVER_HEAD;
    let bow = Vec3::new(p.x, f.pos_prev[i].y + over, p.y);
    let eye = eye_of(f, i);
    let place = f.place[i];
    if place.x.is_finite()
        && let Some(slit) = slit_held(terrain, place, p, feet_of(f, i).y)
        && (at - slit.0.pivot).dot(slit.1) > 0.0
    {
        let (sl, _) = slit;
        // A slice inside the opening, the stone's own grain.
        let hold = |y: f32| y.clamp(sl.sill + crate::town_fill::SLICE, sl.head - crate::town_fill::SLICE);
        return (Vec3::new(sl.pivot.x, hold(bow.y), sl.pivot.y), Vec3::new(sl.pivot.x, hold(eye.y), sl.pivot.y), 0.0);
    }
    if let Some(g) = terrain.fine().and_then(|fine| fine.gap_at(p, feet_of(f, i).y))
        && (at - g.mouth).dot(g.face) > 0.0
    {
        let over = |y: f32| y.max(g.sill + crate::town_fill::SLICE);
        let lip = if (at - g.outer).dot(g.face) > 0.0 { g.outer } else { g.mouth };
        return (Vec3::new(lip.x, over(bow.y), lip.y), Vec3::new(lip.x, over(eye.y), lip.y), 0.0);
    }
    (bow, eye, crate::arrows::body_start(terrain))
}

/// The slit of the arrow loop whose place `place` a man at `p` with his
/// feet at `feet` holds and stands on, with the way it faces out: his
/// body over the place and his feet on its floor.
#[inline]
fn slit_held(terrain: &crate::terrain::Terrain, place: Vec3, p: Vec2, feet: f32) -> Option<(crate::town_layout::Slit, Vec2)> {
    if place.xz().distance_squared(p) > (0.5 * super::ready_body()).powi(2) || !crate::town_fill::steps(feet, place.y) {
        return None;
    }
    terrain.fine()?.towers().iter().find(|t| t.holds(place.xz()))?.slit_at(place.xz())
}

/// A wind-up and its strike: feet planted, eyes on the target, and on the
/// last tick the blow as a damage event. Returns where he looks.
#[inline(always)]
fn wind_up(f: &Field, s: &mut Soldier, st: &Step, out: &mut ChunkOut, desired: &mut Vec2) -> Option<Vec2> {
    let Field { pos_prev, group, broken, tick_seed, .. } = *f;
    let i = s.i;
    let params = &TYPES[st.my_kind];
    let mut face_target = None;
    // Feet planted while winding up — EXCEPT against a routing
    // target: the cut-down happens at a run, or the runner is 3 m
    // gone by the strike tick and every blow whiffs (the pursuit
    // treadmill).
    let t = *s.target as usize;
    let target_routed =
        t < pos_prev.len() && broken[group[t] as usize];
    if !target_routed {
        *desired *= 0.25;
    }
    if t < pos_prev.len() {
        face_target = Some(pos_prev[t].xz());
    }
    if *s.swing_t == 0 {
        // Strike lands; validity (still alive, still in reach,
        // still an enemy) is checked in the apply pass — a dodged
        // or dead target is a whiff. A cut lands harder.
        let cut = params.is_cut(*s.swing);
        let mut jit =
            0.85 + 0.3 * crate::units::hash01(tick_seed ^ (i as u32));
        if cut {
            jit *= params.cut_weight();
        }
        out.events.push(DamageEvent {
            victim: *s.target,
            attacker: i as u32,
            jit,
            charge: *s.swing & crate::units::SWING_CHARGE != 0,
            impale: false,
            warn: 0,
            chain: 0,
        });
        *s.swing = crate::units::SWING_RECOVER;
        let cjit = (1.0 - crate::unit_types::COOLDOWN_JITTER)
            + 2.0
                * crate::unit_types::COOLDOWN_JITTER
                * crate::units::hash01(
                    tick_seed ^ (i as u32).wrapping_mul(0x9E37),
                );
        *s.swing_t = (params.cooldown_ticks as f32 * cjit) as u8;
        if cut {
            *s.swing_t = (*s.swing_t).max(params.cut_return_ticks);
        }
    } else {
        *s.swing_t -= 1;
    }
    face_target
}

/// Answering a swing he saw coming, and the counter of a parry that
/// stopped the blow. Returns where he looks.
#[inline(always)]
fn defend(f: &Field, s: &mut Soldier, st: &Step, out: &mut ChunkOut, desired: &mut Vec2) -> Option<Vec2> {
    let Field { pos_prev, tick_seed, .. } = *f;
    let i = s.i;
    let params = &TYPES[st.my_kind];
    let mut face_target = None;
    // Answering a swing he saw coming (sim/damage.rs): feet
    // planted, eyes on the attacker, the shield or the blade
    // up to meet the blow, then back on guard. The damage
    // apply set this and may end it early: a parry that
    // stopped the blow turns into the counter's wind-up.
    *desired *= 0.25;
    let t = *s.target as usize;
    if t < pos_prev.len() {
        face_target = Some(pos_prev[t].xz());
    }
    // A parry that stopped the blow counters: a stab at
    // the man he parried. In his kind's window he launches
    // it with a chance each tick by his skill, at the
    // window's end for sure.
    let stopped = *s.swing & crate::sim::damage::GUARD_STOPPED != 0;
    let elapsed = crate::sim::damage::PARRY_LEN.saturating_sub(*s.swing_t);
    let (from, by) = crate::sim::damage::COUNTER_WINDOW[st.my_kind];
    let launch = stopped
        && elapsed >= from
        && (elapsed >= by
            || crate::units::hash01(tick_seed ^ (i as u32).wrapping_mul(0x7F4A_7C15))
                < params.defence_skill * crate::sim::damage::counter_per_tick());
    if launch {
        *s.swing = crate::units::SWING_WINDUP
            | (*s.swing & crate::units::SWING_STAGGER_IMMUNE);
        *s.swing_t = ((params.windup_ticks as f32
            * crate::sim::damage::counter_windup())
            .ceil() as u8)
            .clamp(1, params.windup_ticks);
        // The man he parried is warned like any target, one
        // deeper in the exchange: he may answer from the
        // bind, with less chance each time (sim/damage.rs).
        out.events.push(DamageEvent {
            victim: *s.target,
            attacker: i as u32,
            jit: 0.0,
            charge: false,
            impale: false,
            warn: *s.swing_t,
            chain: s.chain.saturating_add(1),
        });
    } else if *s.swing_t == 0 {
        *s.swing = crate::units::SWING_READY
            | (*s.swing & crate::units::SWING_STAGGER_IMMUNE);
    } else {
        *s.swing_t -= 1;
    }
    face_target
}

/// The recovery after a blow, a shot or a stagger, back to ready.
#[inline]
fn recover(s: &mut Soldier) {
    if *s.swing_t == 0 {
        // A stagger that just wore off leaves one free pass
        // against the next one (anti-stunlock); a plain recovery
        // carries an unspent pass forward.
        let immune = if *s.swing
            & crate::units::SWING_STAGGERED
            != 0
        {
            crate::units::SWING_STAGGER_IMMUNE
        } else {
            *s.swing & crate::units::SWING_STAGGER_IMMUNE
        };
        *s.swing = crate::units::SWING_READY | immune;
    } else {
        *s.swing_t -= 1;
    }
}

/// A ready man: a swing at the enemy in reach he faces, or an archer's
/// draw at a man of the block his regiment shoots at.
#[inline]
fn start_a_swing<const W: bool>(f: &Field, s: &mut Soldier, st: &Step, out: &mut ChunkOut) {
    let Field { pos_prev, speed, shoot_at, tick_seed, .. } = *f;
    let i = s.i;
    let params = &TYPES[st.my_kind];
    let p = st.p;
    let gi = st.gi;
    let routed = st.routed;
    let sticky = st.foe.sticky;
    let prev_target = st.foe.prev_target;
    let best_idx = st.foe.best_idx;
    // Ready: pick a target from the scan. Stick with the previous
    // one when still in reach (duels), else nearest. Routing
    // units never start attacks (they still defend nothing —
    // pursuit is free hits).
    let chosen = if sticky { prev_target } else { best_idx };
    // No eyes in the back of his head: a man only opens on a
    // target in his forward half-plane. Being struck tells him
    // where to turn (the flash facing in `face`), but it does NOT let
    // him swing backward over his shoulder — he attacks once he
    // has turned far enough, at the human turn-speed cap. Without
    // this gate every rear-approached victim counter-wound-up on
    // proximity and was face-on before the first blow landed; the
    // rear sector never fired in practice.
    let aware = chosen != u32::MAX && {
        let t = chosen as usize;
        t < pos_prev.len() && {
            let to_t = pos_prev[t].xz() - p;
            let fwd = Vec2::new(
                s.yaw.sin(),
                s.yaw.cos(),
            );
            fwd.dot(to_t) >= 0.0
        }
    };
    if chosen != u32::MAX && !routed && aware {
        *s.target = chosen;
        // Arriving at speed = a charging blow: momentum converts
        // to damage + a bigger lunge (render reads the flag).
        let v2 = s.vel.xz().length_squared();
        let cs = speed[i] * CHARGE_SPEED_FRAC;
        // Attack style for this swing: 0 = stab, 1 = the classic
        // overhead swing (2 = slash exists in the shader but
        // benched). A kind with a cut draws 1 as its slow cut;
        // its 2 is the overhead swing at the stab's pace, drawn
        // once the overhead is a clip of its own (the code's
        // swing over the guard turns the blade sideways). Spears
        // only ever thrust, and a charging man with a cut stabs:
        // a slow cut at a run carries him into the man before it
        // lands.
        let charge = v2 > cs * cs;
        let style = if params.weapon == crate::unit_types::Weapon::Spear
            || (charge && params.cut_windup_ticks > 0)
        {
            0
        } else {
            (crate::units::hash01(
                tick_seed ^ (i as u32).wrapping_mul(0x51ED),
            ) * 2.0) as u8
        };
        let style = style << crate::units::SWING_STYLE_SHIFT;
        *s.swing = if charge {
            crate::units::SWING_WINDUP
                | crate::units::SWING_CHARGE
                | style
        } else {
            crate::units::SWING_WINDUP | style
        };
        *s.swing_t = params.windup_for(*s.swing);
        // The target is told of the swing now, so that he
        // can answer it with a block or a parry timed to the
        // strike (sim/damage.rs).
        out.events.push(DamageEvent {
            victim: chosen,
            attacker: i as u32,
            jit: 0.0,
            charge: false,
            impale: false,
            warn: *s.swing_t,
            chain: 0,
        });
    } else if let Some(bow) = &params.missile
        && !routed
        && *s.ammo > 0
        && *s.sight & SIGHT_KNIFE == 0
        && s.vel.xz().length_squared() < 4.0
        && st.desired.length_squared() < 4.0
        && let Some(shot) = &shoot_at[gi]
        && let Some(q) = archer_pick::<W>(f, s, st, shot)
    {
        // Nock and draw at his man (foot archers shoot standing
        // only; the speed test keeps a marching or skirmishing
        // man's bow on his back). The pace he means to walk at
        // counts as well as the pace he goes: a man walking to his
        // place whom the crowd on a stair slows to a creep is still
        // on his way, and draws once his walk is a step. Style bits
        // stay 0: the stab pull-back IS the string draw.
        *s.quarry = q;
        *s.swing = crate::units::SWING_WINDUP
            | crate::units::SWING_RANGED;
        *s.swing_t = bow.draw_ticks
            + (crate::units::hash01(
                tick_seed ^ (i as u32).wrapping_mul(0x2C9F),
            ) * 20.0) as u8;
    }
}

/// The man a ready archer draws at now, if any (`pick_quarry`), and his
/// step to a battlement's gap. At his place in the rank at a battlement,
/// with no flat shot from there (only the lob, or none in his look), he
/// steps to the gap beside his place when it is free (`bay_for`) and he
/// has a shot through it, and draws there. On his way to it he draws nothing.
/// Standing at it he draws at the man he picks through it; a look that
/// finds none sends him back to his place (`keep_bay`). On his way back
/// he steps to no gap.
/// A man whose place is a gap's cover spot behind its merlon (a tower
/// garrison's, `Gap::cover`) looks only from the gap: from his cover he
/// draws at nobody, and steps to the gap when the look from it finds a man
/// (`step_to_gap`).
#[inline]
fn archer_pick<const W: bool>(f: &Field, s: &mut Soldier, st: &Step, shot: &crate::sim::job::ShootAt) -> Option<u32> {
    let (i, p, gi) = (s.i, st.p, st.gi);
    // With no wall there is no gap to step to and no cover behind one, and
    // nobody holds a gap's spot (`bay_for`).
    if !W {
        return pick_quarry(f, s, p, gi, shot).map(|(q, _)| q);
    }
    let bay = *s.bay;
    if bay.x == f32::INFINITY {
        return pick_quarry(f, s, p, gi, shot).map(|(q, _)| q);
    }
    if bay.x.is_finite() {
        if !at_bay(f, i, p, bay) {
            return None;
        }
        let pick = pick_quarry(f, s, p, gi, shot);
        if pick.is_none() && looks(f.tick, i) {
            *s.bay = BACK;
        }
        return pick.map(|(q, _)| q);
    }
    if cover_gap(f, i).is_some() {
        if looks(f.tick, i) {
            step_to_gap(f, s, st, shot);
        }
        return None;
    }
    let pick = pick_quarry(f, s, p, gi, shot);
    let flat = matches!(pick, Some((_, false)));
    if !flat && (pick.is_some() || looks(f.tick, i)) && step_to_gap(f, s, st, shot) {
        return None;
    }
    pick.map(|(q, _)| q)
}

/// He takes the spot at the gap beside his place (`bay_for`) when he stands
/// at his place, his regiment stands, no fight and no enemy is near him,
/// and the look from that spot finds a man to shoot. Whether he took it.
#[inline]
fn step_to_gap(f: &Field, s: &mut Soldier, st: &Step, shot: &crate::sim::job::ShootAt) -> bool {
    let (i, gi) = (s.i, st.gi);
    if !f.moving[gi]
        && !st.fight.in_melee
        && st.foe.best_idx == u32::MAX
        && *s.sight & super::SIGHT_FOE == 0
        && stands_at_place(st)
        && let Some(b) = bay_for(f, i, f.orders[gi].unwrap_or(f.anchors[gi]) + f.home[i])
        && pick_quarry(f, s, b, gi, shot).is_some()
    {
        *s.bay = b;
        return true;
    }
    false
}

/// The gap whose cover spot man `i`'s place in a drum is (`Gap::cover`),
/// if it is one.
#[inline]
fn cover_gap(f: &Field, i: usize) -> Option<crate::town_layout::Gap> {
    let place = f.place[i];
    if !place.x.is_finite() {
        return None;
    }
    f.terrain.fine()?.towers().iter().find(|t| t.holds(place.xz()))?.cover_at(place.xz()).copied()
}

/// The ticks a man takes to step at the step pace (`STEP_PACE`) from his
/// cover spot `from` to the gap's spot `to`.
#[inline]
fn step_ticks(from: Vec2, to: Vec2) -> u8 {
    (from.distance(to) / STEP_PACE * crate::game_state::SIM_HZ as f32).ceil().min(255.0) as u8
}

/// A man reloading in cover behind his gap's merlon (`cover_gap`) steps
/// out so that he reaches the gap as his reload ends: once the reload's
/// ticks left are no more than his step's (`step_ticks`), with arrows, his
/// regiment shooting and his knife away, on a look tick, he takes the
/// gap's spot as a ready man does (`step_to_gap`).
#[inline]
fn step_out_of_cover(f: &Field, s: &mut Soldier, st: &Step) {
    let i = s.i;
    if TYPES[st.my_kind].missile.is_none()
        || *s.swing & crate::units::SWING_STATE_MASK != crate::units::SWING_RECOVER
        || !s.bay.x.is_nan()
        || st.routed
        || *s.ammo == 0
        || *s.sight & SIGHT_KNIFE != 0
        || !looks(f.tick, i)
    {
        return;
    }
    let Some(g) = cover_gap(f, i) else { return };
    if *s.swing_t > step_ticks(f.place[i].xz(), g.at.xz()) {
        return;
    }
    if let Some(shot) = &f.shoot_at[st.gi] {
        step_to_gap(f, s, st, shot);
    }
}

/// Whether man `i` at `p` stands at the gap whose spot `bay` is his
/// (`Gap::stands`): his body over the gap's place, on its floor.
#[inline]
pub(super) fn at_bay(f: &Field, i: usize, p: Vec2, bay: Vec2) -> bool {
    let feet = feet_of(f, i).y;
    f.terrain.fine().and_then(|fine| fine.gap_at(p, feet)).is_some_and(|g| g.stands(bay, feet))
}

/// Where man `i`, whose place is `place` in the rank at a battlement (his
/// body against it, as the gaps' places stand) or a gap's cover spot,
/// stands to shoot through his gap (`FineGround::gap_of`):
/// the point of the gap's place's own ground (`Gap::stands`) nearest its
/// middle that is a body clear of every other living man there and of
/// every spot another man stands at or steps to (units.rs `bay`), so he
/// walks there and stands there in nobody's body and nobody else takes
/// it. None when his place is no such place, when his place is already
/// at the gap (he shoots through it as he stands), or when no such point
/// is free.
#[inline]
fn bay_for(f: &Field, i: usize, place: Vec2) -> Option<Vec2> {
    let feet = feet_of(f, i).y;
    let g = f.terrain.fine()?.gap_of(place, feet)?;
    let body = super::ready_body();
    let at = g.at.xz();
    let in_rank = g.cover.xz().distance_squared(place) < 1e-4 || (place - at).dot(g.face).abs() <= 0.5 * body;
    if !in_rank || g.stands(place, feet) {
        return None;
    }
    // Along the battlement through the gap's place, the stretch the gap's
    // ground spans and the stretches a body about each other man shuts.
    let side = Vec2::new(-g.face.y, g.face.x);
    let reach = 0.5 * body;
    let mut shut = crate::util::Few::<(f32, f32), 32>::new((0.0, 0.0));
    let mut shut_by = |q: Vec2| {
        let d = q - at;
        let across = d.dot(g.face);
        if across.abs() < body {
            let half = (body * body - across * across).sqrt();
            let along = d.dot(side);
            shut.push((along - half, along + half));
        }
    };
    f.grid.for_each_candidate(at, reach + body + 2.0 * body, |o| {
        let j = o.idx as usize;
        if j == i || f.death_snap[j] != 0 || !crate::town_fill::steps(feet_of(f, j).y, g.at.y) {
            return;
        }
        shut_by(f.pos_prev[j].xz());
        if f.bay[j].x.is_finite() {
            shut_by(f.bay[j]);
        }
    });
    // The point nearest the middle outside every shut stretch, where his
    // body stands clear of the stone (on a drum's floors, `Terrain::room_on_r`):
    // the middle itself, or an end of a shut stretch.
    let r = f.terrain.body_radius_of(f.kind[i]);
    let clear = |q: Vec2| f.terrain.room_on_r(q.x, q.y, feet, r).is_none_or(|room| room >= r - crate::terrain::ROOM_EPS);
    let free = |t: f32| t.abs() <= reach && shut.iter().all(|&(a, b)| t <= a || t >= b) && clear(at + side * t);
    let best = std::iter::once(0.0)
        .chain(shut.iter().flat_map(|&(a, b)| [a, b]))
        .filter(|&t| free(t))
        .min_by(|a, b| a.abs().total_cmp(&b.abs()))?;
    Some(at + side * best)
}

/// The `bay` of a man stepping back from a gap's spot to his place, until
/// he stands at his place off the gap (motion.rs `drive`).
pub(super) const BACK: Vec2 = Vec2::new(f32::INFINITY, f32::INFINITY);

/// His spot at a battlement's gap (units.rs `bay`) while it still serves:
/// he keeps it while his arrow is ready or drawn, or, stepping out of
/// cover, while the last of his reload is no longer than his step, and
/// nothing calls him off,
/// and steps back to his place (`BACK`) once he has loosed or lowered the
/// bow, at a fight, with an enemy in his reach or his knife out, when his
/// regiment has nobody to shoot or he has no arrows, when his place is no
/// longer beside that gap, or when another man goes to the same spot from
/// nearer it. When his regiment is ordered to move, he walks with it.
#[inline]
pub(super) fn keep_bay(f: &Field, s: &mut Soldier, st: &Step) {
    let bay = *s.bay;
    let (i, p, gi) = (s.i, st.p, st.gi);
    if bay.x.is_nan() {
        return;
    }
    if st.dying || st.routed || f.moving[gi] {
        *s.bay = Vec2::NAN;
        return;
    }
    if bay.x == f32::INFINITY {
        return;
    }
    let state = *s.swing & crate::units::SWING_STATE_MASK;
    let drawing = state == crate::units::SWING_WINDUP && *s.swing & crate::units::SWING_RANGED != 0;
    let feet = feet_of(f, i).y;
    let place = f.orders[gi].unwrap_or(f.anchors[gi]) + f.home[i];
    // A man stepping out of cover before his reload ends (`step_out_of_cover`).
    let coming = state == crate::units::SWING_RECOVER && cover_gap(f, i).is_some_and(|g| *s.swing_t <= step_ticks(place, g.at.xz()));
    let keep = (state == crate::units::SWING_READY || drawing || coming)
        && !st.fight.in_melee
        && *s.sight & (super::SIGHT_FOE | super::SIGHT_KNIFE) == 0
        && *s.ammo > 0
        && f.shoot_at[gi].is_some()
        && f.terrain.fine().and_then(|fine| fine.gap_of(place, feet)).is_some_and(|g| g.stands(bay, feet))
        && {
            let mine = p.distance_squared(bay);
            let body = super::ready_body();
            let mut first = true;
            f.grid.for_each_candidate(bay, 3.0 * body, |o| {
                let j = o.idx as usize;
                let theirs = f.bay[j];
                if j != i && theirs.x.is_finite() && theirs.distance_squared(bay) < body * body {
                    let d = f.pos_prev[j].xz().distance_squared(theirs);
                    if d < mine || (d == mine && j < i) {
                        first = false;
                    }
                }
            });
            first
        };
    if !keep {
        *s.bay = BACK;
    }
}

/// The share of the archers who keep shooting at the same man while he
/// lives and stays in reach; the rest pick afresh for every shot, as men
/// in the chaos of a battle do.
const KEEP_QUARRY_SHARE: f32 = 1.0 / 3.0;
/// An archer without a man to shoot looks for one every this many ticks.
const QUARRY_LOOK_TICKS: u32 = 8;
/// Whether archer `i` looks for a man to shoot on tick `tick`
/// (QUARRY_LOOK_TICKS).
#[inline]
fn looks(tick: u32, i: usize) -> bool {
    tick.wrapping_add((i as u32).wrapping_mul(7)).is_multiple_of(QUARRY_LOOK_TICKS)
}

/// Random members he tries in one look, and random points in one look or
/// one loose of a blind shot in a search (`blind_quarry`, `loose`).
const QUARRY_TRIES: u32 = 3;

/// Whether `m` is a man this archer may shoot as far as his regiment's
/// fire goes: an enemy of a block his regiment shoots at, alive, within
/// his reach and, in a search, among his block's clear men (sim/mod.rs
/// `clear_members`). Whether he sees him is asked apart (`sight`,
/// `unseen_ok`).
#[inline]
fn quarry_ok(
    f: &Field,
    p: Vec2,
    my_team: u8,
    reach2: f32,
    shot: &crate::sim::job::ShootAt,
    blocks: &[u32],
    m: u32,
) -> bool {
    let Field { pos_prev, team, group, death_snap, clear_members, .. } = *f;
    let mi = m as usize;
    mi < pos_prev.len()
        && team[mi] != my_team
        && death_snap[mi] == 0
        && blocks.contains(&group[mi])
        && pos_prev[mi].xz().distance_squared(p) <= reach2
        && (!shot.search || clear_members[group[mi] as usize].binary_search(&m).is_ok())
}

/// The man an archer draws at: the one he keeps, when he is one of the
/// men who keep theirs and the man still serves; else a new pick from
/// his regiment's blocks (sim/job.rs `shoot_at`, `search_blocks`): a
/// random living member, or in a search a random clear member, the
/// nearest block with such men first, a few tries a look and a look every
/// few ticks; with no arc among those, as many of its men nearest the way
/// he looks out over his battlement, and only then another regiment's;
/// and with none of those, in a search with blind fire on, a man of a
/// searched block he lobs blind at (`blind_quarry`). A man he does not see
/// serves only with blind fire on (`Field::blind_fire`) and out of a
/// search. None: he waits with the bow down. With the man, whether his
/// shot at him is the lob (`arrows::solve_shot`).
#[inline]
fn pick_quarry(
    f: &Field,
    s: &Soldier,
    p: Vec2,
    gi: usize,
    shot: &crate::sim::job::ShootAt,
) -> Option<(u32, bool)> {
    let Field { team, kind, target_members, clear_members, search_blocks, tick, tick_seed, .. } =
        *f;
    let i = s.i;
    let my_team = team[i];
    let reach = crate::unit_types::bow_reach(kind[i]);
    let reach2 = reach * reach;
    let single = [shot.t as u32];
    let blocks: &[u32] = if shot.search && !search_blocks[gi].is_empty() {
        &search_blocks[gi]
    } else {
        &single
    };
    let keeps =
        crate::units::hash01((i as u32).wrapping_mul(0x9E37) ^ 0x1B3D) < KEEP_QUARRY_SHARE;
    // A kept man he does not see he keeps only where he may shoot him
    // unseen (`unseen_ok`); in a search with blind fire on, the pick goes
    // on to a point clear of friends (`blind_quarry`).
    if keeps && quarry_ok(f, p, my_team, reach2, shot, blocks, *s.quarry) {
        let sees = sight(f, i, p, *s.quarry as usize);
        if (sees > 0 || unseen_ok(f, shot.search))
            && let Some(lob) = tried(f, i, *s.quarry, can_hit(f, i, p, *s.quarry, sees))
        {
            return Some((*s.quarry, lob));
        }
    }
    if !looks(tick, i) {
        return None;
    }
    // His tries go round the blocks with men to try, nearest first: a
    // block with no man left to shoot gives its tries to the next.
    let list_of = |b: u32| -> &[u32] {
        let b = b as usize;
        if shot.search { &clear_members[b] } else { &target_members[b] }
    };
    let n_open = blocks.iter().filter(|&&b| !list_of(b).is_empty()).count();
    if n_open == 0 {
        return other_quarry(f, i, p, gi, reach2, shot.search).or_else(|| blind_quarry(f, i, p, gi, shot));
    }
    // Of the men he may shoot and has an arc to, the one he sees most
    // (arrows.rs `seen`); the first he sees whole ends the look. A man he
    // cannot see is shot at a point of his unit's block (`loose`), where he
    // may shoot him unseen (`unseen_ok`).
    let mut best: Option<(u8, u32, bool)> = None;
    for k in 0..QUARRY_TRIES {
        let Some(list) = blocks.iter().map(|&b| list_of(b)).filter(|l| !l.is_empty()).nth(k as usize % n_open) else {
            continue;
        };
        let h = crate::units::hash01(
            tick_seed
                ^ (i as u32).wrapping_mul(0x7F4A_7C15).wrapping_add(k.wrapping_mul(0x2545_F491)),
        );
        let m = list[((h * list.len() as f32) as usize).min(list.len() - 1)];
        if quarry_ok(f, p, my_team, reach2, shot, blocks, m) {
            let sees = sight(f, i, p, m as usize);
            if sees == 0 && !unseen_ok(f, shot.search) {
                continue;
            }
            let Some(lob) = tried(f, i, m, can_hit(f, i, p, m, sees)) else { continue };
            if sees == 4 {
                return Some((m, lob));
            }
            if best.is_none_or(|(b, _, _)| sees > b) {
                best = Some((sees, m, lob));
            }
        }
    }
    if best.is_some() {
        return best.map(|(_, m, lob)| (m, lob));
    }
    // None of those: before another regiment, the men of these he looks
    // out at, those nearest the way he faces through his gap or over his
    // parapet (`out_bearing`), whom the random tries pass by when the
    // target stands along the wall from him.
    if let Some(out) = out_bearing(f, i, p) {
        let near = men_out(f, p, out, my_team, reach2, shot, blocks);
        for &(_, m) in near.iter().filter(|e| e.1 != u32::MAX) {
            let sees = sight(f, i, p, m as usize);
            if sees == 0 && !unseen_ok(f, shot.search) {
                continue;
            }
            let Some(lob) = tried(f, i, m, can_hit(f, i, p, m, sees)) else { continue };
            if best.is_none_or(|(b, _, _)| sees > b) {
                best = Some((sees, m, lob));
            }
        }
        if best.is_some() {
            return best.map(|(_, m, lob)| (m, lob));
        }
    }
    other_quarry(f, i, p, gi, reach2, shot.search).or_else(|| blind_quarry(f, i, p, gi, shot))
}

/// The men of `blocks` an archer at `p` may shoot (`quarry_ok`) who stand
/// nearest the way `out` he faces, QUARRY_TRIES of them, each with the
/// cosine of his bearing off it, the nearest first; `u32::MAX` where there
/// are fewer. In a search the blocks' clear men, else their living ones.
/// One pass over the blocks' men, eight at a time: a chunk none of whom
/// can be kept is passed over whole (arrows.rs `none_to_keep`).
#[inline(never)]
fn men_out(f: &Field, p: Vec2, out: Vec2, my_team: u8, reach2: f32, shot: &crate::sim::job::ShootAt, blocks: &[u32]) -> [(f32, u32); QUARRY_TRIES as usize] {
    let mut near = [(f32::NEG_INFINITY, u32::MAX); QUARRY_TRIES as usize];
    let lists = blocks.iter().map(|&b| if shot.search { &f.clear_members[b as usize][..] } else { &f.target_members[b as usize][..] });
    for chunk in lists.flat_map(|l| l.chunks(crate::arrows::OUT_CHUNK)) {
        if crate::arrows::none_to_keep(f.pos_prev, p, out, reach2, near[QUARRY_TRIES as usize - 1].0, chunk) {
            continue;
        }
        for &m in chunk {
            let to = f.pos_prev[m as usize].xz() - p;
            // Most men stand farther off the way he faces than the three
            // kept, which this tells without a root.
            let (last, along) = (near[QUARRY_TRIES as usize - 1].0, to.dot(out));
            if last > 1e-3 && (along <= 0.0 || along * along < last * last * to.length_squared() * (1.0 - 1e-5)) {
                continue;
            }
            let c = to.normalize_or_zero().dot(out);
            if c > near[QUARRY_TRIES as usize - 1].0 && quarry_ok(f, p, my_team, reach2, shot, blocks, m) {
                near[QUARRY_TRIES as usize - 1] = (c, m);
                near.sort_by(|x, y| y.0.total_cmp(&x.0));
            }
        }
    }
    near
}

/// In a search with blind fire on (`Field::blind_fire`), with no man he
/// may shoot and sees: a random living man of a searched block with a
/// point clear of friends he has an arc to (`blind_point`), QUARRY_TRIES
/// points in all, around the blocks with living men, the nearest first. He
/// draws facing that man; the loose is at a point of the block, not at him
/// (`loose`). None otherwise, and at once out of a search or with blind
/// fire off.
#[inline]
fn blind_quarry(f: &Field, i: usize, p: Vec2, gi: usize, shot: &crate::sim::job::ShootAt) -> Option<(u32, bool)> {
    if !shot.search || !f.blind_fire {
        return None;
    }
    let open = || f.search_blocks[gi].iter().map(|&b| (b, &f.target_members[b as usize][..])).filter(|(_, l)| !l.is_empty());
    let n_open = open().count();
    if n_open == 0 {
        return None;
    }
    (0..QUARRY_TRIES).find_map(|k| {
        let (b, list) = open().nth(k as usize % n_open)?;
        let h = crate::units::hash01(f.tick_seed ^ (i as u32).wrapping_mul(0x3C6E_F372).wrapping_add(k.wrapping_mul(0x2545_F491)));
        let m = list[((h * list.len() as f32) as usize).min(list.len() - 1)];
        let arc = blind_point(f, i, p, b, drift_of(f, gi, shot, b), 0x1B87_3593, k).map(|(_, _, lob)| lob);
        tried(f, i, m, arc).map(|lob| (m, lob))
    })
}

/// The way archer `i` at `p` looks out over his battlement: in a drum out
/// from its centre, on the walk's floor out through the walk's gap nearest
/// him (`Gap::face`). None elsewhere, and off a map with the wall's pieces.
#[inline]
fn out_bearing(f: &Field, i: usize, p: Vec2) -> Option<Vec2> {
    let fine = f.terrain.fine()?;
    if let Some(t) = fine.towers().iter().find(|t| t.holds(p)) {
        return Some((p - t.centre).normalize_or_zero());
    }
    let w = fine.walk_gaps();
    let j = w.partition_point(|g| g.at.x < p.x);
    let g = [j.wrapping_sub(1), j].into_iter().filter_map(|k| w.get(k)).min_by(|a, b| a.at.xz().distance_squared(p).total_cmp(&b.at.xz().distance_squared(p)))?;
    crate::town_fill::steps(feet_of(f, i).y, g.at.y).then_some(g.face)
}

/// With no man of his regiment's target he can hit in this look, a man of
/// the other blocks his regiment may shoot (sim/job.rs `other_blocks`, in
/// range and not in melee): the same tries, a man in his reach he has an
/// arc to, each look on the next blocks round the list, the nearest first,
/// so his looks go round them all; the one he sees most, and only with
/// none seen a man he does not see, shot blind at a point of his unit's
/// block (`loose`), only with blind fire on and never in a search
/// (`unseen_ok`; in a search he lobs at a searched block instead,
/// `blind_quarry`). A man in a tower whose loop or roof does not look on
/// the block his regiment shoots at shoots at a block it does; with blind
/// fire on, a man behind the gaps' rank who sees nothing beyond the
/// battlement lobs blind over it.
#[inline]
fn other_quarry(f: &Field, i: usize, p: Vec2, gi: usize, reach2: f32, search: bool) -> Option<(u32, bool)> {
    let Field { team, pos_prev, death_snap, target_members, other_blocks, tick, tick_seed, .. } = *f;
    let open = || other_blocks[gi].iter().map(|&(b, _)| &target_members[b as usize][..]).filter(|l| !l.is_empty());
    let n_open = open().count();
    if n_open == 0 {
        return None;
    }
    let look = (tick / QUARRY_LOOK_TICKS) as usize * QUARRY_TRIES as usize;
    let mut best: Option<(u8, u32, bool)> = None;
    let mut blind: Option<(u32, bool)> = None;
    for k in 0..QUARRY_TRIES {
        let Some(list) = open().nth((look + k as usize) % n_open) else { continue };
        let h = crate::units::hash01(tick_seed ^ (i as u32).wrapping_mul(0x5851_F42D).wrapping_add(k.wrapping_mul(0x2545_F491)));
        let m = list[((h * list.len() as f32) as usize).min(list.len() - 1)];
        let mi = m as usize;
        if team[mi] == team[i] || death_snap[mi] != 0 || pos_prev[mi].xz().distance_squared(p) > reach2 {
            continue;
        }
        let sees = sight(f, i, p, mi);
        // One blind man is enough: a man he does not see is tried only
        // while he has none.
        if sees == 0 && (!unseen_ok(f, search) || blind.is_some()) {
            continue;
        }
        let Some(lob) = tried(f, i, m, can_hit(f, i, p, m, sees)) else { continue };
        if sees == 4 {
            return Some((m, lob));
        }
        if sees == 0 {
            blind = Some((m, lob));
        } else if best.is_none_or(|(b, _, _)| sees > b) {
            best = Some((sees, m, lob));
        }
    }
    best.map(|(_, m, lob)| (m, lob)).or(blind)
}

/// FL_LOG_ARROWS=1: per archer and per regiment he tried a man of, his
/// tries for an arc (`can_hit`) and those that found one, since the last
/// read (`take_tries`).
fn tries_log() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("FL_LOG_ARROWS").is_ok_and(|v| v == "1"))
}

type Tries = std::collections::BTreeMap<(u32, u32), (u32, u32)>;

fn tries() -> &'static std::sync::Mutex<Tries> {
    static T: std::sync::OnceLock<std::sync::Mutex<Tries>> = std::sync::OnceLock::new();
    T.get_or_init(Default::default)
}

/// Count archer `i`'s try for an arc to man `m` and whether it found one
/// (`arc`, which this returns), for the arrow log.
#[inline]
fn tried(f: &Field, i: usize, m: u32, arc: Option<bool>) -> Option<bool> {
    if tries_log() {
        let mut t = tries().lock().unwrap_or_else(|e| e.into_inner());
        let e = t.entry((i as u32, f.group[m as usize])).or_default();
        e.0 += 1;
        e.1 += arc.is_some() as u32;
    }
    arc
}

/// The tries counted since the last read: per (archer, regiment of the men
/// tried), tries and arcs found.
pub(crate) fn take_tries() -> Tries {
    std::mem::take(&mut *tries().lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether archer `i` at `p` has an arc to man `m` as he stands
/// (`arrows::solve_shot`): none for a man behind a wall, or under its
/// battlements below him. He draws only at a man he can hit, or a slow
/// archer in a crowd would plant his feet to draw at men he cannot reach,
/// over and over. He sees `sees` of the four points up the man's body
/// (`sight`), which sets his miss, and no shot whose typical miss would
/// end in the stone he stands on counts. One launch solve a try. With an
/// arc, whether it is the lob.
#[inline]
fn can_hit(f: &Field, i: usize, p: Vec2, m: u32, sees: u8) -> Option<bool> {
    let m = m as usize;
    let at = f.pos_prev[m].xz();
    let (from, _, start) = bow_at(f, i, p, at);
    let to_floor = f.terrain.floor_at(at.x, at.y, feet_of(f, m).y);
    arc_to(f, i, p, (from, start), at, to_floor, sees).map(|(_, lob)| lob)
}

/// How much of man `m` archer `i` at `p` sees from where he would loose at
/// him (`bow_at`, `arrows::seen`), 0 to 4.
#[inline]
fn sight(f: &Field, i: usize, p: Vec2, m: usize) -> u8 {
    let (_, eye, start) = bow_at(f, i, p, f.pos_prev[m].xz());
    crate::arrows::seen(eye, feet_of(f, m), 2.0 * crate::unit_types::half_height(f.kind[m] as usize), start, f.terrain)
}

/// Whether an archer may pick a man he does not see (`sight` 0), to shoot
/// at a point of the man's block (`loose`): only with blind fire on
/// (`Field::blind_fire`) and with his regiment not searching (`search`),
/// for in a search his blind shot is at a point clear of friends
/// (`blind_quarry`).
#[inline]
fn unseen_ok(f: &Field, search: bool) -> bool {
    f.blind_fire && !search
}

/// A waiting man's sidestep: in some one-second windows he steps toward
/// whichever side is open, at the shuffle's pace, and in the others he
/// stands.
#[inline(always)]
fn sidestep(i: usize, tick: u32, left_blocked: bool, right_blocked: bool, side_dir: Vec2) -> Vec2 {
    let window = (tick.wrapping_add((i as u32).wrapping_mul(7)) / SIDESTEP_WINDOW)
        .wrapping_mul(0x2545_F491);
    let roll = crate::units::hash01(window ^ (i as u32).wrapping_mul(0x9E37));
    let chance = sidestep_chance();
    let side = match (left_blocked, right_blocked) {
        _ if roll >= chance => Vec2::ZERO,
        (false, true) => side_dir,
        (true, false) => -side_dir,
        (false, false) if roll < 0.5 * chance => side_dir,
        (false, false) => -side_dir,
        (true, true) => Vec2::ZERO,
    };
    side * STEP_PACE
}

/// His footwork around the enemy in reach: closing to his weapon's
/// length and stepping back to it from an enemy who has come inside it.
/// With nobody in reach, going to the enemy he
/// remembers through open ground (waiting behind a comrade, sidestepping
/// now and then), or, with nobody to close on, joining his regiment's
/// fight at the jog. Under the friction contact's brake a joining
/// soldier's walk comes from `drive` (`join_goal`), and this does neither.
#[inline(always)]
pub(super) fn close_in(f: &Field, s: &mut Soldier, st: &mut Step) {
    let mut desired = st.desired;
    let mut fade = st.walk.fade;
    let (close_to, memo_close) = close_target(f, s, st);
    let d_surge = close_on(f, s, st, close_to, memo_close, &mut desired);
    join_the_fight(f, s, st, d_surge, &mut desired, &mut fade);
    st.desired = desired;
    st.walk.fade = fade;
}

/// Whom he closes on (`close_in`): his locked swing target, the enemy in
/// reach, or out of formation in open space the enemy he remembers; and
/// whether that is the one he remembers.
#[inline]
fn close_target(f: &Field, s: &Soldier, st: &Step) -> (u32, bool) {
    let committed = st.fight.committed;
    let best_idx = st.foe.best_idx;
    let crowd = st.scan.crowd;
    // Fighters close the last meter to swing range. Only active when an enemy
    // is ALREADY in reach — this is combat execution (like the wind-up foot
    // plant), not steering; it bypasses the jam yield on purpose so front
    // lines stay joined instead of settling at the separation standoff just
    // outside sword range. Close toward the LOCKED swing target when there is
    // one — the per-tick nearest enemy flips in a clog and flip-flopping the
    // close direction reads as twitch. A lock stands only on a living enemy
    // on his level and near him (`lock_stands`): the man may have died, or
    // a death sweep may have put somebody else in his row. Falls back to
    // the far-acquisition memo
    // in `target` when the near scan is empty AND the unit is in open space —
    // in a dense press the memo would let second ranks drive through the jam
    // and compress the crowd into overlap. The memo may be stale after
    // death sweeps reindex, so it is validated as "some enemy within closing
    // range" — a legitimate closing target regardless of identity. Only a
    // man out of formation goes to a remembered enemy: a formed man seeing
    // one leaves formation first (decide_to_join), so the slot never pulls
    // against the chase. Under the friction contact's brake a joining
    // soldier's walk to the enemy he remembers comes from `drive`
    // (`join_goal`), and this does not run for him.
    let swing_state = *s.swing & crate::units::SWING_STATE_MASK;
    let bow_in_hand = TYPES[st.my_kind].missile.is_some()
        && (*s.sight & SIGHT_KNIFE == 0);
    let melee_swing = !bow_in_hand
        && (*s.swing & crate::units::SWING_RANGED == 0)
        && swing_state != crate::units::SWING_READY;
    let near = if swing_state == crate::units::SWING_WINDUP {
        WIDE_ACQUIRE_R + 1.0
    } else {
        TYPES[st.my_kind].reach * 1.15 + 0.5
    };
    let locked = melee_swing && lock_stands(f, s.i, st.p, *s.target, near);
    let remembers = !joins_as_walker() && crowd < st.scan.brake.0 && committed;
    close_choice(locked, *s.target, best_idx, remembers)
}

/// `close_target`'s choice: the locked swing target while the lock
/// stands, else the enemy in reach, else the enemy he remembers.
#[inline(always)]
fn close_choice(locked: bool, target: u32, best_idx: u32, remembers: bool) -> (u32, bool) {
    if locked {
        (target, false)
    } else if best_idx != u32::MAX {
        (best_idx, false)
    } else if remembers {
        (target, true)
    } else {
        (u32::MAX, false)
    }
}

/// Whether soldier `i` at `p` can keep closing on the man in row `t`, the
/// target of his melee swing: a living enemy on his level (`Levels`)
/// within `near` (the short look and a metre while winding up, weapon
/// reach and half a metre while recovering or defending). The row is read
/// as it is this tick, so a comrade or a far enemy moved into it by a
/// death sweep does not count.
#[inline]
fn lock_stands(f: &Field, i: usize, p: Vec2, t: u32, near: f32) -> bool {
    (t as usize) < f.pos_prev.len()
        && f.death_snap[t as usize] == 0
        && f.team[t as usize] != f.team[i]
        && f.pos_prev[t as usize].xz().distance_squared(p) <= near * near
        && !Levels::new(f, i).apart(f, t)
}

/// Closing on `close_to` to his weapon's length, or stepping back to it
/// from an enemy who has come inside it (`close_in`). Returns the surge
/// toward him, part of his wish.
#[inline(always)]
fn close_on(f: &Field, s: &mut Soldier, st: &Step, close_to: u32, memo_close: bool, desired: &mut Vec2) -> Vec2 {
    let Field { pos_prev, speed, team, group, broken, wall, engaged, hold, moving, focus, tick, .. } = *f;
    let i = s.i;
    let params = &TYPES[st.my_kind];
    let p = st.p;
    let gi = st.gi;
    let dying = st.dying;
    let routed = st.routed;
    let committed = st.fight.committed;
    let jam = st.walk.jam;
    let way_blocked = st.sight.way_blocked;
    let left_blocked = st.sight.left_blocked;
    let right_blocked = st.sight.right_blocked;
    let comrade_ahead = st.sight.comrade_ahead;
    let side_dir = st.sight.side_dir;
    let mut d_surge = Vec2::ZERO;
    // A man sent somewhere by a Move order closes on nobody: he walks on,
    // striking only a man in front of him (the swing above). With his
    // regiment focused on one target he closes on a man of another
    // regiment only within his threat distance (look_around).
    if !dying
        && !routed
        && !moving[gi]
        && (close_to as usize) < pos_prev.len()
        && team[close_to as usize] != team[i]
        && focus[gi].is_none_or(|t| {
            group[close_to as usize] == t
                || pos_prev[close_to as usize].xz().distance_squared(p)
                    < threat_radius() * threat_radius()
        })
    {
        let to_enemy = pos_prev[close_to as usize].xz() - p;
        let dist = to_enemy.length();
        // Held regiments fight at arm's length only. A man of a fighting
        // regiment, and, when the battle's set-up turns on "Auto-engage
        // nearby units", a man out of his rank, closes from as far as he
        // sees (`seek_radius`); any other man closes only on an enemy
        // within the short look (WIDE_ACQUIRE_R), so a swing target never
        // pulls a man standing in his rank out of his place from afar.
        let look = if engaged[gi] || (f.engage_near && committed) { seek_radius() } else { WIDE_ACQUIRE_R };
        let max_close = if hold[gi] { 2.2 } else { look + 1.0 };
        // He closes on an enemy in reach to his weapon's length. Going to
        // a seen enemy, each man stops at his own distance, between that
        // and just inside his reach.
        let own = crate::units::hash01((i as u32).wrapping_mul(0x3C1B) ^ 0x51F7);
        let fight = FIGHT_SHARE * params.reach;
        let stop = if memo_close { fight + 0.8 * (params.reach - fight) * own } else { fight };
        if dist > stop && dist < max_close {
            let mut urge = ((dist - stop) / 0.8).clamp(0.0, 1.0);
            // The surge toward a REMEMBERED enemy (no one in reach yet) is
            // steering, not combat execution: it yields to the jam like all
            // steering, so the press brakes on genuine body-pack. Ungated
            // this factor is always 1 (the memo gate above already required
            // a crowd under the brake's start, i.e. jam == 0).
            if memo_close {
                urge *= 1.0 - jam;
                // He steps toward a remembered enemy only through open
                // ground. With a comrade in the way he stands and waits for
                // room instead of leaning on the man's back (M2TW's crowded
                // soldier).
                if way_blocked {
                    urge = 0.0;
                    // Waiting; in some windows he sidesteps toward whichever
                    // side is open.
                    *desired += sidestep(i, tick, left_blocked, right_blocked, side_dir);
                }
            }
            let pace = if !memo_close {
                speed[i] * 0.35
            } else if dist > JOG_BEYOND && !comrade_ahead {
                COMBAT_JOG_PACE
            } else {
                ADVANCE_PACE
            };
            *desired += to_enemy * (pace * urge / dist);
            d_surge = to_enemy * (pace * urge / dist);
        } else if !memo_close
            && committed
            && wall[gi] == 0
            && !st.sight.back_blocked
            && *s.swing & crate::units::SWING_STATE_MASK != crate::units::SWING_WINDUP
            && !broken[group[close_to as usize] as usize]
            && dist > 1e-3
        {
            // The enemy has come inside his weapon's length: out of
            // formation, with open ground behind him and no blow under way,
            // he steps back to it. He lets the man well inside first, and a
            // step once begun goes all the way out. A man in formation holds
            // his place, and nobody backs off a broken enemy.
            let stepping = s.vel.xz().dot(to_enemy) < -0.5 * STEP_PACE * dist;
            let inside = if stepping { fight } else { fight - BACK_SLACK };
            if dist < inside {
                *desired -= to_enemy * (STEP_PACE / dist);
                STEP_BACK_TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    d_surge
}

/// Joining his regiment's fight at the jog when he has no enemy to close
/// on (`close_in`), without the friction contact's brake.
#[inline(always)]
fn join_the_fight(f: &Field, s: &Soldier, st: &Step, d_surge: Vec2, desired: &mut Vec2, fade: &mut Vec2) {
    let Field { tick, .. } = *f;
    let i = s.i;
    let p = st.p;
    let committed = st.fight.committed;
    let memo_valid = st.foe.memo_valid;
    let join_fp = st.fight.join_fp;
    let best_idx = st.foe.best_idx;
    let jam = st.walk.jam;
    let way_blocked = st.sight.way_blocked;
    let left_blocked = st.sight.left_blocked;
    let right_blocked = st.sight.right_blocked;
    let comrade_ahead = st.sight.comrade_ahead;
    let side_dir = st.sight.side_dir;
    // Joining: no enemy to close on, so he heads for the enemy unit his
    // regiment fights, jogging over open ground, walking with a comrade close
    // ahead, waiting or sidestepping when blocked. He picks a soldier to
    // fight once one is in sight (the acquisition above). Under the friction
    // contact's brake this walk comes from `drive` (`join_goal`) instead.
    if !joins_as_walker()
        && committed
        && !memo_valid
        && let Some(fp) = join_fp
        && best_idx == u32::MAX
        && d_surge == Vec2::ZERO
        && *s.swing & crate::units::SWING_STATE_MASK == crate::units::SWING_READY
    {
        let to_fp = fp - p;
        let dist = to_fp.length();
        if dist > 1.0 {
            let dir = to_fp / dist;
            *desired = if !way_blocked {
                let pace = if comrade_ahead { ADVANCE_PACE } else { COMBAT_JOG_PACE };
                *fade = dir * pace * jam;
                dir * pace * (1.0 - jam)
            } else {
                *fade = Vec2::ZERO;
                sidestep(i, tick, left_blocked, right_blocked, side_dir)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::bed::{Bed, Man, Row};
    use super::*;
    use crate::formation::BlockRect;
    use crate::sim::job::{clear_reach, ClearBlock, ShootAt};
    use crate::terrain::MapKind;
    use crate::town_layout::{WALK, WALL_HALF, WALL_Z};
    use crate::unit_types::{half_height, KIND_ARCHER, KIND_LIGHT};

    fn man(team: u8, feet: Vec3) -> Man {
        Man { team, kind: KIND_LIGHT, group: team as u32, feet }
    }

    /// A lock that stands is closed on; one that does not gives way to
    /// the enemy in reach, and with nobody in reach to the enemy he
    /// remembers, when he may go to one.
    #[test]
    fn a_lock_that_fell_gives_way_to_the_enemy_in_reach() {
        assert_eq!(close_choice(true, 7, 3, true), (7, false));
        assert_eq!(close_choice(false, 7, 3, true), (3, false));
        assert_eq!(close_choice(false, 7, u32::MAX, true), (7, true));
        assert_eq!(close_choice(false, 7, u32::MAX, false), (u32::MAX, false));
    }

    /// A soldier's lock stands on a living enemy a metre off; it falls
    /// when that man is dying, when his row holds a comrade, and when it
    /// holds an enemy 30 m away, as a death sweep can leave it.
    #[test]
    fn a_lock_stands_only_on_a_living_enemy_near_him() {
        let at = Vec3::new(0.0, 0.0, 40.0);
        let mut bed = Bed::new(
            MapKind::Grassland,
            2,
            &[
                man(0, at),
                man(1, at + Vec3::new(0.0, 0.0, 1.0)),
                man(0, at + Vec3::new(1.0, 0.0, 0.0)),
                man(1, at + Vec3::new(0.0, 0.0, 30.0)),
            ],
        );
        let p = at.xz();
        let windup_near = WIDE_ACQUIRE_R + 1.0;
        let recover_near = TYPES[KIND_LIGHT as usize].reach * 1.15 + 0.5;
        assert!(lock_stands(&bed.field(), 0, p, 1, windup_near));
        assert!(lock_stands(&bed.field(), 0, p, 1, recover_near));
        assert!(!lock_stands(&bed.field(), 0, p, 2, windup_near), "a comrade");
        assert!(!lock_stands(&bed.field(), 0, p, 3, windup_near), "an enemy 30 m away");
        assert!(!lock_stands(&bed.field(), 0, p, 9, windup_near), "no such row");
        bed.units.pos_prev[1] = at + Vec3::new(0.0, 0.0, 4.5);
        assert!(lock_stands(&bed.field(), 0, p, 1, windup_near), "within wind-up reach");
        assert!(!lock_stands(&bed.field(), 0, p, 1, recover_near), "out of melee reach during recovery");
        bed.units.pos_prev[1] = at + Vec3::new(0.0, 0.0, 1.0);
        bed.units.death_t[1] = 5;
        assert!(!lock_stands(&bed.field(), 0, p, 1, windup_near), "a dying man");
    }

    /// At the foot of the wall a soldier's lock does not stand on an
    /// enemy on the walk above him, a metre off in plan, and stands on
    /// one beside him on the ground.
    #[test]
    fn a_lock_does_not_stand_across_levels() {
        let foot = Vec3::new(0.0, 0.0, WALL_Z - 6.0);
        let bed = Bed::new(
            MapKind::WallDebug,
            2,
            &[man(0, foot), man(1, foot + Vec3::new(0.0, WALK, 1.0)), man(1, foot + Vec3::new(1.0, 0.0, 0.0))],
        );
        let f = bed.field();
        let near = WIDE_ACQUIRE_R + 1.0;
        assert!(!lock_stands(&f, 0, foot.xz(), 1, near), "the man on the walk");
        assert!(lock_stands(&f, 0, foot.xz(), 2, near), "the man beside him");
    }

    /// The ticks a test asks an archer over: 200 of his looks.
    const TICKS: u32 = 200 * QUARRY_LOOK_TICKS;

    /// An archer at the walk's inner edge, whose regiment (0) searches
    /// regiment 1, whose block stands about its one man 24 m out from the
    /// wall's face, hidden from the archer by the battlement; and his
    /// regiment's fire at it.
    fn hidden_below() -> (Bed, ShootAt) {
        hidden_below_of(2)
    }

    /// `hidden_below` with `groups` regiments, those past the second empty.
    fn hidden_below_of(groups: usize) -> (Bed, ShootAt) {
        hidden_below_with(groups, &[])
    }

    /// Where `hidden_below`'s archer stands, and its enemy.
    fn hidden_spots() -> (Vec2, Vec2) {
        (Vec2::new(-44.0, WALL_Z - 2.5), Vec2::new(-44.0, WALL_Z + WALL_HALF + 24.0))
    }

    /// `hidden_below_of` with the men `more` after its two.
    fn hidden_below_with(groups: usize, more: &[Man]) -> (Bed, ShootAt) {
        let (at, foe) = hidden_spots();
        let terrain = crate::terrain::build_terrain(MapKind::WallDebug);
        let ground = |p: Vec2| terrain.ground_at(p.x, p.y);
        let mut men = vec![
            Man { team: 0, kind: KIND_ARCHER, group: 0, feet: Vec3::new(at.x, ground(at) + WALK, at.y) },
            man(1, Vec3::new(foe.x, ground(foe), foe.y)),
        ];
        men.extend(more.iter().map(|m| Man { team: m.team, kind: m.kind, group: m.group, feet: m.feet }));
        let mut bed = Bed::new(MapKind::WallDebug, groups, &men);
        bed.blocks[1].push(crate::arrows::LoftBlock {
            rect: BlockRect { centre: foe, fwd: Vec2::Y, half_w: 15.0, half_d: 4.0 },
            floor: ground(foe),
            head: 2.0 * half_height(KIND_LIGHT as usize),
            rank: 1.2,
            group: 1,
        });
        bed.target_members[1] = vec![1];
        bed.clear_members[1] = vec![1];
        bed.search_blocks[0] = vec![1];
        (bed, ShootAt { c: foe, vel: Vec2::ZERO, r: 15.0, t: 1, search: true })
    }

    /// `hidden_below` with its regiment shooting at the block in no search:
    /// the block is in no melee.
    fn hidden_below_unsearched() -> (Bed, ShootAt) {
        let (mut bed, mut shot) = hidden_below();
        bed.search_blocks[0].clear();
        bed.clear_members[1].clear();
        shot.search = false;
        (bed, shot)
    }

    /// A friend's block on the level of `hidden_below`'s enemy, over its
    /// block grown by `grow` m each way and moved by `off`.
    fn friend_over(bed: &Bed, grow: f32, off: Vec2) -> ClearBlock {
        let b = bed.blocks[1][0];
        let rect = BlockRect { centre: b.rect.centre + off, half_w: b.rect.half_w + grow, half_d: b.rect.half_d + grow, ..b.rect };
        ClearBlock { rect, level: Some((b.floor, half_height(KIND_LIGHT as usize))) }
    }

    /// What archer 0 picks on tick `tick`, with nobody kept.
    fn picks(bed: &mut Bed, shot: &ShootAt, tick: u32) -> Option<(u32, bool)> {
        picks_of(bed, shot, tick, 0, u32::MAX)
    }

    /// What archer `a` picks on tick `tick` with man `kept` as the man he
    /// drew at last.
    fn picks_of(bed: &mut Bed, shot: &ShootAt, tick: u32, a: usize, kept: u32) -> Option<(u32, bool)> {
        (bed.tick, bed.tick_seed) = (tick, tick.wrapping_mul(0x9E37_79B9));
        let mut row = Row::of(bed, a);
        row.quarry = kept;
        let f = bed.field();
        pick_quarry(&f, &row.soldier(), bed.units.pos_prev[a].xz(), 0, shot)
    }

    /// Archer 0's loose on tick `tick` at man `quarry`: the arrows, his
    /// swing and its clock after.
    fn looses(bed: &mut Bed, shot: &ShootAt, tick: u32, quarry: u32) -> (Vec<crate::arrows::ArrowSpawn>, u8, u8) {
        let (arrows, swing, swing_t, _) = looses_keeping(bed, shot, tick, quarry);
        (arrows, swing, swing_t)
    }

    /// `looses`, and the man he holds as drawn at after.
    fn looses_keeping(bed: &mut Bed, shot: &ShootAt, tick: u32, quarry: u32) -> (Vec<crate::arrows::ArrowSpawn>, u8, u8, u32) {
        (bed.tick, bed.tick_seed) = (tick, tick.wrapping_mul(0x9E37_79B9));
        let mut row = Row::of(bed, 0);
        (row.quarry, row.swing) = (quarry, crate::units::SWING_WINDUP | crate::units::SWING_RANGED);
        let f = bed.field();
        let (mut events, mut arrows, mut asks) = (Vec::new(), Vec::new(), Vec::new());
        let mut s = row.soldier();
        let st = super::super::begin(&f, &mut s);
        loose(&f, &mut s, &st, &mut ChunkOut { events: &mut events, arrows: &mut arrows, asks: &mut asks }, shot);
        (arrows, row.swing, row.swing_t, row.quarry)
    }

    /// The ticks of the bow's draw let go: the swing and its clock.
    fn let_go() -> (u8, u8) {
        (crate::units::SWING_RECOVER, crate::unit_types::missile_of(KIND_ARCHER).expect("a bow").cancel_ticks)
    }

    /// With blind fire off, an archer in a search whose only enemy he does
    /// not see picks nobody.
    #[test]
    fn a_searching_archer_waits_when_he_sees_nobody() {
        let (mut bed, shot) = hidden_below();
        bed.blind_fire = false;
        assert_eq!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 1), 0, "the battlement hides the man");
        for tick in 0..TICKS {
            assert_eq!(picks(&mut bed, &shot, tick), None, "tick {tick}");
        }
    }

    /// With it on and no friend near the enemy's block, he picks a man of
    /// that block for the lob on the ticks he looks and on no other, and
    /// the loose at him is one arrow, lobbed and unseen.
    #[test]
    fn a_searching_archer_lobs_blind_at_a_block_clear_of_friends() {
        let (mut bed, shot) = hidden_below();
        bed.blind_fire = true;
        assert_eq!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 1), 0, "the battlement hides the man");
        let mut n = 0;
        for tick in 0..TICKS {
            let pick = picks(&mut bed, &shot, tick);
            assert!(pick.is_none() || (looks(tick, 0) && pick == Some((1, true))), "tick {tick}: {pick:?}");
            if pick.is_none() {
                continue;
            }
            n += 1;
            let (arrows, swing, _) = looses(&mut bed, &shot, tick, 1);
            assert_eq!(arrows.len(), 1, "tick {tick}");
            assert!(arrows[0].lob && arrows[0].vel.y > 0.0, "tick {tick}: {:?}", arrows[0].vel);
            assert!(arrows[0].unseen, "tick {tick}");
            assert_eq!(swing, crate::units::SWING_RECOVER);
        }
        assert!(n > 190, "{n} picks in 200 looks");
    }

    /// With a friend's block over all of the enemy's and a shaft's reach
    /// around it, he picks nobody, and a loose at the hidden man lets the
    /// draw go with no arrow.
    #[test]
    fn a_searching_archer_never_lobs_blind_among_friends() {
        let (mut bed, shot) = hidden_below();
        bed.blind_fire = true;
        bed.clear_blocks[1] = vec![friend_over(&bed, clear_reach(), Vec2::ZERO)];
        for tick in 0..TICKS {
            assert_eq!(picks(&mut bed, &shot, tick), None, "tick {tick}");
            let (arrows, swing, swing_t) = looses(&mut bed, &shot, tick, 1);
            assert!(arrows.is_empty(), "tick {tick}: an arrow among friends");
            assert_eq!((swing, swing_t), let_go(), "tick {tick}");
        }
    }

    /// With blind fire off, in a search he finds no point to lob blind at
    /// (`blind_quarry`) where with it on he finds one.
    #[test]
    fn no_blind_lob_in_a_search_with_blind_fire_off() {
        let (mut bed, shot) = hidden_below();
        let (mut on, mut off) = (0, 0);
        for tick in 0..TICKS {
            (bed.tick, bed.tick_seed) = (tick, tick.wrapping_mul(0x9E37_79B9));
            bed.blind_fire = false;
            off += usize::from(blind_quarry(&bed.field(), 0, bed.units.pos_prev[0].xz(), 0, &shot).is_some());
            bed.blind_fire = true;
            on += usize::from(blind_quarry(&bed.field(), 0, bed.units.pos_prev[0].xz(), 0, &shot).is_some());
        }
        assert_eq!(off, 0, "a blind point with blind fire off");
        assert!(on > 1400, "{on} blind points in {TICKS} ticks with it on");
    }

    /// An enemy in no melee behind the battlement, whom the archer does not
    /// see: with blind fire off he picks nobody and a loose at the man lets
    /// the draw go with no arrow; with it on he picks the man on the ticks
    /// he looks and looses one arrow over the battlement, unseen.
    #[test]
    fn an_unseen_man_in_no_melee_is_shot_only_with_blind_fire_on() {
        let (mut bed, shot) = hidden_below_unsearched();
        assert_eq!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 1), 0, "the battlement hides the man");
        bed.blind_fire = false;
        for tick in 0..TICKS {
            assert_eq!(picks(&mut bed, &shot, tick), None, "tick {tick}: off");
            let (arrows, swing, swing_t) = looses(&mut bed, &shot, tick, 1);
            assert!(arrows.is_empty(), "tick {tick}: an arrow with blind fire off");
            assert_eq!((swing, swing_t), let_go(), "tick {tick}");
        }
        bed.blind_fire = true;
        let mut n = 0;
        for tick in 0..TICKS {
            let pick = picks(&mut bed, &shot, tick);
            assert!(pick.is_none() || (looks(tick, 0) && pick.is_some_and(|(m, _)| m == 1)), "tick {tick}: {pick:?}");
            if pick.is_none() {
                continue;
            }
            n += 1;
            let (arrows, swing, _) = looses(&mut bed, &shot, tick, 1);
            assert_eq!(arrows.len(), 1, "tick {tick}");
            assert!(arrows[0].unseen && arrows[0].vel.y > 0.0, "tick {tick}: {:?}", arrows[0].vel);
            assert_eq!(swing, crate::units::SWING_RECOVER);
        }
        assert!(n > 190, "{n} picks in 200 looks");
    }

    /// The man he drew at went behind the battlement in the draw, his
    /// regiment not searching: with blind fire off he lets the draw go, no
    /// arrow and no man held; with it on he looses one arrow, unseen.
    #[test]
    fn a_man_lost_from_sight_in_the_draw_is_shot_only_with_blind_fire_on() {
        let (mut bed, shot) = hidden_below_unsearched();
        for tick in 0..20 {
            bed.blind_fire = false;
            let (arrows, swing, swing_t, quarry) = looses_keeping(&mut bed, &shot, tick, 1);
            assert!(arrows.is_empty(), "tick {tick}: an arrow with blind fire off");
            assert_eq!((swing, swing_t, quarry), (let_go().0, let_go().1, u32::MAX), "tick {tick}");
            bed.blind_fire = true;
            let (arrows, _, _, quarry) = looses_keeping(&mut bed, &shot, tick, 1);
            assert_eq!(arrows.len(), 1, "tick {tick}: on");
            assert!(arrows[0].unseen, "tick {tick}");
            assert_eq!(quarry, 1, "tick {tick}");
        }
    }

    /// The man he drew at, in sight on the walk, died in the draw, and the
    /// man of the block who stands in for him is behind the battlement:
    /// with blind fire off he lets the draw go with no arrow.
    #[test]
    fn a_stand_in_he_does_not_see_is_not_shot_with_blind_fire_off() {
        let (at, _) = hidden_spots();
        let terrain = crate::terrain::build_terrain(MapKind::WallDebug);
        let on_walk = Vec2::new(at.x + 15.0, at.y);
        let dead = man(1, Vec3::new(on_walk.x, terrain.ground_at(on_walk.x, on_walk.y) + WALK, on_walk.y));
        let (mut bed, mut shot) = hidden_below_with(2, &[dead]);
        bed.search_blocks[0].clear();
        bed.clear_members[1].clear();
        shot.search = false;
        assert!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 2) > 0, "the man on the walk in sight");
        bed.units.death_t[2] = 1;
        bed.blind_fire = false;
        for tick in 0..20 {
            let (arrows, swing, swing_t) = looses(&mut bed, &shot, tick, 2);
            assert!(arrows.is_empty(), "tick {tick}: an arrow at the stand-in");
            assert_eq!((swing, swing_t), let_go(), "tick {tick}");
        }
        bed.blind_fire = true;
        assert_eq!(looses(&mut bed, &shot, 0, 2).0.len(), 1, "with it on");
    }

    /// An archer who keeps his man (`KEEP_QUARRY_SHARE`), the man gone
    /// behind the battlement: with blind fire off he lets him go, and in a
    /// search with it on as well, so that on a tick he does not look he
    /// picks nobody; out of a search with it on he keeps him on every tick.
    #[test]
    fn a_kept_man_behind_the_battlement_is_let_go_unless_blind_fire_allows_him() {
        // Archer 5 keeps his man; 2 to 4 stand far off along the walk.
        let (at, _) = hidden_spots();
        let terrain = crate::terrain::build_terrain(MapKind::WallDebug);
        let walk = |dx: f32| {
            let p = Vec2::new(at.x + dx, at.y);
            Man { team: 0, kind: KIND_ARCHER, group: 0, feet: Vec3::new(p.x, terrain.ground_at(p.x, p.y) + WALK, p.y) }
        };
        let more = [walk(-90.0), walk(-95.0), walk(-100.0), walk(1.0)];
        let keeper = 5;
        assert!(crate::units::hash01((keeper as u32).wrapping_mul(0x9E37) ^ 0x1B3D) < KEEP_QUARRY_SHARE, "archer 5 keeps his man");
        let (mut bed, search) = hidden_below_with(2, &more);
        assert_eq!(sight(&bed.field(), keeper, bed.units.pos_prev[keeper].xz(), 1), 0, "the battlement hides the man");
        let (mut quiet, mut unsearched) = hidden_below_with(2, &more);
        quiet.search_blocks[0].clear();
        quiet.clear_members[1].clear();
        unsearched.search = false;
        for tick in (0..TICKS).filter(|&t| !looks(t, keeper)).take(100) {
            bed.blind_fire = false;
            assert_eq!(picks_of(&mut bed, &search, tick, keeper, 1), None, "tick {tick}: off, in a search");
            bed.blind_fire = true;
            assert_eq!(picks_of(&mut bed, &search, tick, keeper, 1), None, "tick {tick}: on, in a search");
            quiet.blind_fire = false;
            assert_eq!(picks_of(&mut quiet, &unsearched, tick, keeper, 1), None, "tick {tick}: off, no search");
            quiet.blind_fire = true;
            assert!(picks_of(&mut quiet, &unsearched, tick, keeper, 1).is_some_and(|(m, _)| m == 1), "tick {tick}: on, no search");
        }
    }

    /// A man of another block his regiment may shoot, in no melee, whom the
    /// archer does not see (`other_quarry`): with blind fire off he passes
    /// him over, with it on he takes him out of a search.
    #[test]
    fn an_unseen_man_of_another_block_is_taken_only_with_blind_fire_on() {
        let (mut bed, mut shot) = hidden_below_of(3);
        // The regiment shoots at a third block, with no man left.
        (shot.search, shot.t) = (false, 2);
        bed.search_blocks[0].clear();
        bed.clear_members[1].clear();
        bed.other_blocks[0] = vec![(1, Vec2::ZERO)];
        let (p, reach2) = (bed.units.pos_prev[0].xz(), crate::unit_types::bow_reach(KIND_ARCHER).powi(2));
        let mut n = 0;
        for tick in 0..TICKS {
            (bed.tick, bed.tick_seed) = (tick, tick.wrapping_mul(0x9E37_79B9));
            bed.blind_fire = false;
            assert_eq!(other_quarry(&bed.field(), 0, p, 0, reach2, false), None, "tick {tick}: off");
            assert_eq!(picks(&mut bed, &shot, tick), None, "tick {tick}: off");
            bed.blind_fire = true;
            assert_eq!(other_quarry(&bed.field(), 0, p, 0, reach2, true), None, "tick {tick}: on, in a search");
            let taken = other_quarry(&bed.field(), 0, p, 0, reach2, false);
            assert!(taken.is_none_or(|(m, _)| m == 1), "tick {tick}: {taken:?}");
            n += usize::from(taken.is_some());
        }
        assert!(n > 1500, "{n} of {TICKS} ticks take him with it on");
    }

    /// A clear man he sees he shoots at as with blind fire off: the same
    /// pick and the same arrow, not unseen.
    #[test]
    fn a_clear_man_in_sight_is_shot_the_same_with_blind_fire_on_and_off() {
        let (mut bed, shot) = hidden_below();
        // On the walk, 15 m along it from the archer.
        bed.units.pos_prev[1] = bed.units.pos_prev[0] + Vec3::X * 15.0;
        same_with_blind_fire_on_and_off(&mut bed, &shot);
    }

    /// A man he sees of the block his regiment shoots at in no search is
    /// shot the same with blind fire on and off.
    #[test]
    fn a_man_in_sight_in_no_melee_is_shot_the_same_with_blind_fire_on_and_off() {
        let (mut bed, shot) = hidden_below_unsearched();
        bed.units.pos_prev[1] = bed.units.pos_prev[0] + Vec3::X * 15.0;
        same_with_blind_fire_on_and_off(&mut bed, &shot);
    }

    /// The picks and the loose of archer 0 at man 1, whom he sees, over
    /// `TICKS` ticks, equal with blind fire on and off, and the arrows not
    /// unseen.
    fn same_with_blind_fire_on_and_off(bed: &mut Bed, shot: &ShootAt) {
        assert!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 1) > 0, "the man in sight");
        let mut n = 0;
        for tick in 0..TICKS {
            bed.blind_fire = false;
            let (pick_off, off) = (picks(bed, shot, tick), looses(bed, shot, tick, 1));
            bed.blind_fire = true;
            let (pick_on, on) = (picks(bed, shot, tick), looses(bed, shot, tick, 1));
            assert_eq!(pick_off, pick_on, "tick {tick}");
            n += usize::from(pick_on.is_some());
            assert_eq!((off.0.len(), on.0.len()), (1, 1), "tick {tick}");
            assert_eq!((off.0[0].pos, off.0[0].vel, off.0[0].lob), (on.0[0].pos, on.0[0].vel, on.0[0].lob), "tick {tick}");
            assert!(!off.0[0].unseen && !on.0[0].unseen, "tick {tick}");
        }
        assert!(n > 190, "{n} picks in 200 looks");
    }

    /// A man he sees of another block his regiment may shoot, one in no
    /// melee and so with no clear men listed, he shoots at as with blind
    /// fire off: the same arrow.
    #[test]
    fn a_man_in_sight_of_another_block_is_shot_the_same_with_blind_fire_on() {
        let (mut bed, shot) = hidden_below();
        bed.units.pos_prev[1] = bed.units.pos_prev[0] + Vec3::X * 15.0;
        assert!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 1) > 0, "the man in sight");
        bed.clear_members[1].clear();
        bed.search_blocks[0].clear();
        bed.other_blocks[0] = vec![(1, Vec2::ZERO)];
        for tick in 0..20 {
            bed.blind_fire = false;
            let off = looses(&mut bed, &shot, tick, 1);
            bed.blind_fire = true;
            let on = looses(&mut bed, &shot, tick, 1);
            assert_eq!((off.0.len(), on.0.len()), (1, 1), "tick {tick}");
            assert_eq!((off.0[0].pos, off.0[0].vel, off.0[0].lob), (on.0[0].pos, on.0[0].vel, on.0[0].lob), "tick {tick}");
        }
    }

    /// A draw at a man he does not see, of a block his regiment shoots at no
    /// more, with the search over at the loose: he lets the draw go with no
    /// arrow, with blind fire on as with it off. Where the block is one of
    /// the others his regiment may shoot, he looses with it on.
    #[test]
    fn a_blind_shot_at_a_block_the_regiment_has_left_is_not_loosed() {
        let (mut bed, mut shot) = hidden_below_of(3);
        // The regiment shoots at a third one.
        (shot.search, shot.t) = (false, 2);
        bed.search_blocks[0].clear();
        assert_eq!(sight(&bed.field(), 0, bed.units.pos_prev[0].xz(), 1), 0, "the battlement hides the man");
        for tick in 0..20 {
            bed.other_blocks[0].clear();
            for blind_fire in [false, true] {
                bed.blind_fire = blind_fire;
                let (arrows, swing, swing_t) = looses(&mut bed, &shot, tick, 1);
                assert!(arrows.is_empty(), "tick {tick}, blind fire {blind_fire}: an arrow at the block left");
                assert_eq!((swing, swing_t), let_go(), "tick {tick}");
            }
            bed.other_blocks[0] = vec![(1, Vec2::ZERO)];
            assert_eq!(looses(&mut bed, &shot, tick, 1).0.len(), 1, "tick {tick}: one of the other blocks");
            bed.blind_fire = false;
            assert!(looses(&mut bed, &shot, tick, 1).0.is_empty(), "tick {tick}: one of the other blocks, off");
        }
    }

    /// The steepest lob the solver gives, turned up by the widest miss a
    /// blind shot has there, leaves short of the vertical and the way the
    /// lob was aimed, turned either way in heading or not, and fast, slow or
    /// neither.
    #[test]
    fn a_lob_turned_up_by_the_widest_miss_leaves_short_of_the_vertical() {
        use crate::unit_types::missile;
        let (up, flat) = (missile::ELEVATION_MAX.to_radians(), Vec2::new(0.6, -0.8));
        let solved = Vec3::new(flat.x * up.cos(), up.sin(), flat.y * up.cos()) * 30.0;
        let bow = crate::unit_types::missile_of(KIND_ARCHER).expect("a bow");
        let err = bow.aim_err * missile::SIGHT_ERR[0] * missile::scatter(solved.y.atan2(solved.xz().length()));
        assert!(up + err * missile::ELEVATION_ERR > std::f32::consts::FRAC_PI_2, "the widest miss turns the lob past the vertical");
        for turn in [-1.0, 0.0, 1.0] {
            for fast in [-1.0, 0.0, 1.0] {
                let vel = missed_launch(solved, err, [turn, 1.0, fast]);
                let elevation = vel.y.atan2(vel.xz().length());
                assert!(elevation < std::f32::consts::FRAC_PI_2, "turn {turn}, fast {fast}: {} degrees", elevation.to_degrees());
                assert!(vel.xz().dot(flat) > 0.0, "turn {turn}, fast {fast}: the shaft leaves back over the archer");
            }
        }
    }

    /// A shot well inside the band leaves as the miss's three turns give it,
    /// bit for bit: the bound short of the vertical leaves it alone.
    #[test]
    fn a_mid_range_miss_is_the_unbounded_turn() {
        use crate::unit_types::missile;
        let up = 30f32.to_radians();
        let solved = Vec3::new(0.8 * up.cos(), up.sin(), 0.6 * up.cos()) * 35.0;
        let bow = crate::unit_types::missile_of(KIND_ARCHER).expect("a bow");
        let err = bow.aim_err * missile::SIGHT_ERR[2] * missile::scatter(up);
        let (turn, rise, fast) = (0.3, -0.2, 0.1);
        let heading = solved.x.atan2(solved.z) + turn * err;
        let elevation = solved.y.atan2(solved.xz().length()) + rise * err * missile::ELEVATION_ERR;
        let speed = solved.length() * (1.0 + fast * err * missile::SPEED_ERR);
        let free = Vec3::new(heading.sin() * elevation.cos(), elevation.sin(), heading.cos() * elevation.cos()) * speed;
        assert_eq!(missed_launch(solved, err, [turn, rise, fast]).to_array().map(f32::to_bits), free.to_array().map(f32::to_bits));
    }

    /// The three men an archer keeps in the look out over the battlement
    /// (`men_out`) are the three a plain scan keeps, which puts every man of
    /// the lists through the same test with no chunk passed over: men out to
    /// half again his reach on every side of him, a tenth of them dead,
    /// lists of no man, under a chunk, of one, two or three chunks and
    /// between, one to three blocks in three orders, in a search and out of
    /// one.
    #[test]
    fn men_out_keeps_the_men_a_plain_scan_keeps() {
        const PER: usize = 24;
        let mut men = vec![Man { team: 0, kind: KIND_ARCHER, group: 0, feet: Vec3::ZERO }];
        men.extend((0..3 * PER).map(|k| Man { team: 1, kind: KIND_LIGHT, group: 1 + (k / PER) as u32, feet: Vec3::ZERO }));
        let mut bed = Bed::new(MapKind::Grassland, 4, &men);
        let (reach, lens) = (60.0f32, [0, 3, 7, 8, 9, 15, 16, 17, 24]);
        let last = QUARRY_TRIES as usize - 1;
        let mut passed = 0;
        for case in 0..400u32 {
            let r = |k: u32| crate::units::hash01(case.wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B));
            let p = Vec2::new(r(0) * 40.0 - 20.0, r(1) * 40.0 - 20.0);
            let out = Vec2::from_angle(r(2) * std::f32::consts::TAU);
            for m in 1..men.len() {
                let k = 10 + 3 * m as u32;
                let to = Vec2::from_angle(r(k) * std::f32::consts::TAU) * r(k + 1) * 1.5 * reach;
                bed.units.pos_prev[m] = Vec3::new(p.x + to.x, 0.0, p.y + to.y);
                bed.units.death_t[m] = u8::from(r(k + 2) < 0.1);
            }
            for b in 1..4 {
                let len = lens[(r(4 + b as u32) * lens.len() as f32) as usize];
                let list: Vec<u32> = (0..len).map(|k| (1 + (b - 1) * PER + k) as u32).collect();
                (bed.target_members[b], bed.clear_members[b]) = (list.clone(), list);
            }
            let order = [[1u32, 2, 3], [3, 1, 2], [2, 3, 1]][(r(8) * 3.0) as usize];
            let blocks = &order[..1 + (r(9) * 3.0) as usize];
            let shot = ShootAt { c: Vec2::ZERO, vel: Vec2::ZERO, r: 0.0, t: blocks[0] as usize, search: r(3) < 0.5 };
            let f = bed.field();
            let mut plain = [(f32::NEG_INFINITY, u32::MAX); QUARRY_TRIES as usize];
            for &b in blocks {
                for chunk in f.target_members[b as usize].chunks(crate::arrows::OUT_CHUNK) {
                    passed += usize::from(crate::arrows::none_to_keep(f.pos_prev, p, out, reach * reach, plain[last].0, chunk));
                    for &m in chunk {
                        let c = (f.pos_prev[m as usize].xz() - p).normalize_or_zero().dot(out);
                        if c > plain[last].0 && quarry_ok(&f, p, 0, reach * reach, &shot, blocks, m) {
                            plain[last] = (c, m);
                            plain.sort_by(|x, y| y.0.total_cmp(&x.0));
                        }
                    }
                }
            }
            assert_eq!(men_out(&f, p, out, 0, reach * reach, &shot, blocks), plain, "case {case}");
        }
        assert!(passed > 100, "{passed} chunks passed over in all");
    }
}
