//! Regiment fatigue, the M2TW model:
//! an accumulator fed by activity — fighting fastest, then charging and
//! running — that recovers while standing, banded into the six M2TW
//! display states. Effects follow the MTW1 official-guide table (the
//! only numeric table in the engine family; M2TW's own rates were never
//! extracted): attack penalties from winded, morale penalties from
//! tired, exhausted men cannot charge. Speed loss is community-attested
//! qualitatively; the multipliers here are our calibration.
//!
//! Per-REGIMENT, not per-soldier (M2TW stores a per-soldier 4-bit level
//! and quantizes to the unit): one f32 per regiment is the 200k-scale
//! budget and the display granularity is the unit card anyway.

use bevy::prelude::*;

use crate::orders::Groups;
use crate::unit_types::TYPES;

pub struct FatiguePlugin;

impl Plugin for FatiguePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            FixedUpdate,
            // After the death sweep, which reads the regiments' broken
            // state as morale left it on the tick before.
            update_fatigue
                .after(crate::combat::process_deaths)
                .before(crate::morale::update_morale)
                .in_set(crate::game_state::SimSet),
        );
    }
}

/// The six M2TW fatigue states (engine display names).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum FatigueState {
    Fresh = 0,
    WarmedUp,
    Winded,
    Tired,
    VeryTired,
    Exhausted,
}

/// Band boundaries on the 0..100 accumulator.
const BANDS: [f32; 5] = [15.0, 30.0, 50.0, 70.0, 85.0];
const ORDER: [FatigueState; 6] = [
    FatigueState::Fresh,
    FatigueState::WarmedUp,
    FatigueState::Winded,
    FatigueState::Tired,
    FatigueState::VeryTired,
    FatigueState::Exhausted,
];

/// Per-state effects, indexed by `state(f) as usize`: display name,
/// attack penalty, morale modifier, and locomotion speed multiplier.
const EFFECTS: [(&str, f32, f32, f32); 6] = [
    ("Fresh", 0.0, 0.0, 1.0),
    ("Warmed up", 0.0, 0.0, 1.0),
    ("Winded", -2.0, 0.0, 1.0),
    ("Tired", -3.0, -3.0, 0.95),
    ("Very tired", -4.0, -6.0, 0.88),
    ("Exhausted", -6.0, -8.0, 0.78),
];

#[inline]
pub fn state(fatigue: f32) -> FatigueState {
    ORDER[BANDS.iter().position(|b| fatigue < *b).unwrap_or(5)]
}

pub fn state_name(s: FatigueState) -> &'static str {
    EFFECTS[s as usize].0
}

#[inline]
pub fn attack_penalty(fatigue: f32) -> f32 {
    EFFECTS[state(fatigue) as usize].1
}

/// Per-state multiplier on defence skill for guard timing and parry
/// counter chance, indexed by `state(f) as usize`. Scaling by a fraction
/// instead of subtracting flat points keeps every unit kind above zero
/// even when exhausted.
const GUARD_SHARE: [f32; 6] = [1.0, 1.0, 0.85, 0.70, 0.55, 0.40];

/// Multiplier on defence skill kept for guard timing and parry counters.
#[inline]
pub fn guard_share(fatigue: f32) -> f32 {
    GUARD_SHARE[state(fatigue) as usize]
}

#[inline]
pub fn morale_penalty(fatigue: f32) -> f32 {
    EFFECTS[state(fatigue) as usize].2
}

#[inline]
pub fn speed_mult(fatigue: f32) -> f32 {
    EFFECTS[state(fatigue) as usize].3
}

/// MTW1: completely exhausted units "cannot run or charge" — the charge
/// bonus and the charge-phase sprint are denied.
#[inline]
pub fn cannot_charge(fatigue: f32) -> bool {
    state(fatigue) == FatigueState::Exhausted
}

// --- Accumulation rates (per second, before the kind fatigue_rate
// mult). M2TW's exact rates are hardcoded and were never published for
// ANY title in the lineage, so these are knobs — but they now have a
// MEASURED anchor: reading the engine's own per-unit
// fatigue counter through two live battles, 855 s of hard fighting
// moved units only to 2-5 on the engine's 0..15 scale, i.e. roughly
// warmed up to winded. M2TW tires men SLOWLY; nothing came close to
// exhausted in a quarter-hour battle.
//
// Calibrated to that anchor, then to the feel passes (first
// round: far too fast; second round: "could deplete slightly faster").
// Now: continuous melee reaches Tired at ~4 min and Exhausted at
// ~7 min; standing recovers Very Tired -> Fresh in ~10 min. Ordering
// (fight > charge > move, idle recovers) remains the evidenced part.
const FAT_FIGHT: f32 = 0.20;
const FAT_CHARGE: f32 = 0.28;
/// All ordered movement runs today; when the walk/run toggle lands,
/// walking drops to a token trickle and this becomes the RUN rate.
const FAT_MOVE: f32 = 0.11;
const FAT_RECOVER: f32 = 0.12;

/// Per-tick fatigue update (serial, ~200 rows). Runs after step_sim so
/// `engaged`/`charging` are this tick's truth, before the morale tick
/// that reads the result.
pub fn update_fatigue(mut groups: ResMut<Groups>, time: Res<Time>) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Fatigue);
    let dt = time.delta_secs();
    for g in groups.list.iter_mut() {
        if g.count == 0 {
            continue;
        }
        tire(g, dt);
    }
}

/// One regiment's fatigue over `dt` seconds. A regiment that stands
/// though it has an order (`GroupData::march_order`: archers standing
/// off their target or holding at a block in their path, a held contact
/// frame with nobody fighting) rests like one with no order.
#[inline]
fn tire(g: &mut crate::orders::GroupData, dt: f32) {
    let moving = g.march_order().is_some();
    let rate = if g.engaged {
        FAT_FIGHT
    } else if g.charge.active {
        FAT_CHARGE
    } else if g.state.is_broken() || moving {
        // Broken regiments are running for their lives.
        FAT_MOVE
    } else {
        -FAT_RECOVER
    };
    let mult = if rate > 0.0 {
        TYPES[g.kind as usize].fatigue_rate
    } else {
        1.0
    };
    g.fatigue = (g.fatigue + rate * mult * dt).clamp(0.0, 100.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::{GroupData, Order};

    /// A fresh or warmed-up man keeps his whole guard; each state past
    /// them keeps less, and an exhausted man still keeps some.
    #[test]
    fn a_tired_man_keeps_a_share_of_his_guard() {
        let at = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0];
        assert_eq!(guard_share(at[0]), 1.0);
        assert_eq!(guard_share(at[1]), 1.0);
        for w in at[1..].windows(2) {
            assert!(guard_share(w[1]) < guard_share(w[0]), "{} against {}", w[1], w[0]);
        }
        assert!(guard_share(100.0) > 0.0);
        // Every kind's guard skill stays above zero.
        for k in 0..crate::unit_types::NUM_KINDS {
            assert!(crate::unit_types::TYPES[k].defence_skill * guard_share(100.0) > 0.0, "kind {k}");
        }
    }

    /// Archers under an attack order who stand off their target, or stand
    /// at a block in their path, rest as a regiment with no order does;
    /// archers marching on their target tire.
    #[test]
    fn archers_standing_under_an_attack_order_rest() {
        let archers = || {
            let mut g = GroupData::new(0, crate::unit_types::KIND_ARCHER, Vec2::ZERO, 200);
            g.fatigue = 30.0;
            g.order = Some(Order::Attack(1));
            g
        };
        let mut idle = archers();
        idle.order = None;
        tire(&mut idle, 1.0);
        assert!(idle.fatigue < 30.0);

        let mut standing = archers();
        standing.standoff.active = true;
        tire(&mut standing, 1.0);
        assert_eq!(standing.fatigue, idle.fatigue);

        let mut holding = archers();
        holding.skirmish.hold = Some(1);
        tire(&mut holding, 1.0);
        assert_eq!(holding.fatigue, idle.fatigue);

        let mut marching = archers();
        tire(&mut marching, 1.0);
        assert!(marching.fatigue > 30.0);
    }
}
