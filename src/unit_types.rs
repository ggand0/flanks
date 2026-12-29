//! Per-type unit parameters. Types are data, not code: sim systems index
//! this table by the `kind` SoA column.

/// Unit kind ids (the `kind` column value and the render bucket index).
/// The spatial grid packs the kind into a 4-bit meta field (spatial.rs
/// META_KIND) and the unit renderer has room for 8 kinds
/// (render_units_gpu.rs MAX_KINDS).
pub const KIND_HEAVY: u8 = 0;
pub const KIND_LIGHT: u8 = 1;
pub const KIND_SPEAR: u8 = 2;
pub const KIND_ARCHER: u8 = 3;
pub const NUM_KINDS: usize = 4;

/// Weapon class: indexes `BASE_DMG` and (later) spear/pike special rules.
/// The swing CYCLE is already per-kind via windup/cooldown ticks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Weapon {
    Sword,
    Spear,
}

/// Damage of a blow that lands, per weapon class, the same whatever the
/// stats: the stats decide whether it lands (sim/damage.rs
/// `land_chance`), and hit points add the landed
/// blows up. Anchored at what the median matchup dealt per hit before the
/// roll (light against light, frontal: 18 for the sword, 20 for the spear),
/// so a man-at-arms still falls to five sword blows and a knight to nine.
pub const BASE_DMG: [f32; 2] = [18.0, 20.0];

/// Ranged stats. A kind's own numbers are its `MissileSpec` row in `TYPES`,
/// filled from the foot archer's values here: `ATTACK`, `AMMO`, the ticks of
/// the draw, the reload and the pause, the launch's speed and elevation
/// bands and `AIM_ERR`. An arrow in flight (arrows.rs) and the unit shaders'
/// draw read `ATTACK`, `DRAW_TICKS` and `CANCEL_TICKS` from here whatever
/// the kind. Everything else here is shared by every kind that shoots and
/// has no field in the row.
pub mod missile {
    /// EDU missile attack: Peasant Archers 5, Longbowmen 6, Yeoman 8.
    /// Plain-archer tier with a bit of punch: plain archers first.
    pub const ATTACK: f32 = 6.0;
    /// How far a man shoots at a man, as a share of his kind's
    /// `bow_range`: stretched by a fifth, since the regiment is in range
    /// by its front edge and the rear ranks stand that much further back.
    pub const REACH_FACTOR: f32 = 1.2;
    /// Arrows per man — 30 for every vanilla foot archer.
    pub const AMMO: u8 = 30;
    /// Draw time before the loose (ticks at 30 Hz): 1.5 s.
    pub const DRAW_TICKS: u8 = 45;
    /// Reload between volleys: 8 s -> a ~9.5 s cycle, matching the
    /// animation-bound ~10 s / "6 volleys a minute" M2TW longbow cycle.
    pub const RELOAD_TICKS: u8 = 240;
    /// Pause after a draw whose target went away before the loose. Far
    /// shorter than any reload, which is how the renderer tells the two
    /// apart.
    pub const CANCEL_TICKS: u8 = 20;
    /// Launch speed band the arc solver may use (verbatim `velocity 20 48`).
    pub const SPEED_MIN: f32 = 20.0;
    pub const SPEED_MAX: f32 = 48.0;
    /// The launch's elevation band the arc solver may use, in degrees over
    /// the flat (`MissileSpec::elevation_min`).
    pub const ELEVATION_MIN: f32 = -45.0;
    pub const ELEVATION_MAX: f32 = 80.0;
    /// M2TW solves arcs in SI units; arrows fall at real gravity.
    pub const GRAVITY: f32 = 9.81;
    /// The bow's miss, for a man the archer sees whole: the shaft leaves
    /// turned off the launch he solved by up to this many radians in
    /// heading (two draws summed, so most shafts leave near the line,
    /// sim/soldier/fight.rs `loose`), so the miss grows with the distance.
    /// The elevation errs in the same way by `ELEVATION_ERR` times this,
    /// and the speed by `SPEED_ERR` times this as a share of the speed.
    pub const AIM_ERR: f32 = 0.016;
    pub const ELEVATION_ERR: f32 = 1.0;
    pub const SPEED_ERR: f32 = 0.5;

    /// How the bow's miss grows with the launch's elevation, `elevation`
    /// radians over the flat: half the miss for a level shot or one aimed
    /// down (a shot downward counts as level), rising to the whole miss at
    /// 45 degrees and three times it at 63 (`0.5 + e/90` to 45 degrees,
    /// `1 + (e - 45)/9` above, `e` in degrees). A high lob is a shot at a
    /// spot, its fall drifts and the archer cannot follow it down. It
    /// multiplies the miss where the arrow is loosed and in the miss the
    /// solver reads (arrows.rs `miss_clears`, `flat_clears`, `lob_clears`).
    #[inline]
    pub fn scatter(elevation: f32) -> f32 {
        let e = elevation.to_degrees().max(0.0);
        if e <= 45.0 { 0.5 + e / 90.0 } else { 1.0 + (e - 45.0) / 9.0 }
    }
    /// `elevation` (radians over the flat) held a thousandth of a radian
    /// short of the vertical, up and down: a shaft turned past it by the
    /// bow's miss would fly back over the archer. The same bound where the
    /// arrow is loosed (sim/soldier/fight.rs `missed_launch`) and in the
    /// miss the solver reads (arrows.rs `solve_shot`, `miss_clears`,
    /// `lob_clears`).
    #[inline]
    pub fn short_of_vertical(elevation: f32) -> f32 {
        elevation.clamp(-std::f32::consts::FRAC_PI_2 + 1e-3, std::f32::consts::FRAC_PI_2 - 1e-3)
    }
    /// The bow's typical miss as a share of its widest: the turn is two
    /// draws from 0 to 1 summed less one, which spreads over -1..1 with
    /// one standard deviation of the square root of 1/6. An archer judges
    /// a shot by where his typical miss goes, not his widest.
    pub const MISS_SD: f32 = 0.408_248_3;
    /// The bow's miss as a multiple of `AIM_ERR`, by how many of the four
    /// points up the man's body the archer sees (arrows.rs `seen`): the
    /// less he sees, the worse he shoots. Index 0, a man he does not see
    /// at all, is the blind shot at a spot of the man's unit, which an
    /// archer looses only where the battle's set-up turns blind fire on
    /// (sim/soldier/mod.rs `Field::blind_fire`).
    pub const SIGHT_ERR: [f32; 5] = [6.0, 4.0, 3.0, 2.0, 1.0];
    /// Missile damage curve, CALIBRATED against archery-range logs.
    /// Arrows use a steeper factor multiplier than melee:
    /// armour and shields blunt a falling shaft far harder than they
    /// blunt a sword, and with the melee curve the measured spread was
    /// only 2.5x between shielded lights (9.4% kills/arrow — hotter
    /// than M2TW's measured 10% vs UNARMORED men) and plate heavies
    /// (3.7%). With this curve, measured: ~11% vs unarmored (the
    /// Withwnar anchor), ~4% vs shielded lights, ~1% vs heavies, and
    /// archer-vs-archer duels stay lethal (their factor is +5).
    pub const FACTOR_MULT: f32 = 1.28;
    /// Damage of a landed arrow at missile factor 0.
    pub const BASE_DMG: f32 = 20.0;
    /// The share of the arrows that strike a man which wound him; the
    /// rest glance off armour, helmet or the shield's rim and do
    /// nothing, as M2TW's lethality has it. Set in the archery scene so
    /// a block dies as fast as under the curve above with the 1.0 to
    /// 1.1 m bodies it was calibrated with: a 1.70 m man takes 13 to 18
    /// percent more strikes per arrow, and since hit points add the
    /// strikes up, the dead rose up to 1.9 times. At 0.83 a block of
    /// men-at-arms loses the same men within a tenth over a minute,
    /// spearmen within 4 percent and knights within a fifth over two
    /// minutes. Kills per arrow that lands, in the archery scene: 9.5
    /// percent against men-at-arms, 4 against spearmen, 0.4 against
    /// knights, 18 against bowmen, 0.2.1's rates within a tenth and the
    /// 10 percent M2TW measures against unarmoured men. FL_WOUND
    /// overrides it.
    pub const WOUND_SHARE: f32 = 0.83;
}

/// What a kind shoots with, the row of a kind with a bow.
#[derive(Clone, Copy)]
pub struct MissileSpec {
    /// The bow's range in metres. Every distance a shooting regiment
    /// measures follows from it: the regiment's range test is the gap
    /// between the two blocks' edges (sim/job.rs `in_bow_range`), the
    /// attack order closes in to `sim/job.rs::CLOSE_IN` of it, a man shoots
    /// a man within `missile::REACH_FACTOR` of it (`bow_reach`). The
    /// archer's 120 is the vanilla `arrow` range (bodkin and composite
    /// reach 160).
    pub range: f32,
    /// Missile attack points (`missile::ATTACK`).
    pub attack: f32,
    /// Arrows per man at the start.
    pub ammo: u8,
    /// Ticks of the draw before the loose, of the reload after it, and of
    /// the pause after a draw whose target went away (`missile`).
    pub draw_ticks: u8,
    pub reload_ticks: u8,
    pub cancel_ticks: u8,
    /// Launch speed band the arc solver may use, m/s.
    pub speed_min: f32,
    pub speed_max: f32,
    /// The launch's elevation band the arc solver may use, in degrees over
    /// the flat. The archer's: no shot is loosed steeper than 45 degrees
    /// down (a bow cannot be drawn pointing steeper down over a wall's
    /// foot) or 80 up (an archer cannot aim a lob that steep).
    pub elevation_min: f32,
    pub elevation_max: f32,
    /// The bow's miss for a man seen whole, radians (`missile::AIM_ERR`).
    pub aim_err: f32,
    /// A new regiment of the kind starts in skirmish mode.
    pub skirmish_default: bool,
    /// He carries a knife and draws it when the enemy is close
    /// (sim/soldier/contact.rs `draw_knife`).
    pub sidearm: bool,
}

impl MissileSpec {
    /// Whether a launch whose slope (rise over run) is `tan` lies in the
    /// bow's elevation band (`elevation_min`, `elevation_max`).
    #[inline]
    pub fn elevation_ok(&self, tan: f32) -> bool {
        tan >= self.elevation_min.to_radians().tan() && tan <= self.elevation_max.to_radians().tan()
    }
}

/// The formation orders a kind takes.
#[derive(Clone, Copy)]
pub struct FormationCaps {
    /// Wall order locks shields.
    pub shieldwall: bool,
    /// Wall order braces a spearwall: the tight stance, and the levelled
    /// spears a charging enemy runs onto.
    pub spearwall: bool,
    /// Takes loose order.
    pub loose: bool,
}

pub struct UnitTypeParams {
    pub hp: f32,
    /// Combat stats. `attack + situational - defence` is the
    /// chance a blow lands (sim/damage.rs `land_chance`), resolved by
    /// sector at damage apply: defence_skill counts in full from the
    /// front and half from the sides, never from the rear; shield covers
    /// the front and LEFT side only (shield arm); armour counts
    /// everywhere, halved by `ap` attackers. A landed blow deals
    /// `BASE_DMG[weapon]`.
    pub attack: f32,
    /// Extra attack points while the swing carries the charge flag
    /// (momentum). A braced spearwall victim nullifies it.
    pub charge_bonus: f32,
    /// Also how often his answer to a swing he sees is on time: skill
    /// times `GUARD_PER_SKILL` (sim/damage.rs).
    pub defence_skill: f32,
    pub armour: f32,
    pub shield: f32,
    /// How often a man with a shield meets a blow from its side with the
    /// weapon instead of the shield (sim/damage.rs): the parry is the
    /// risky answer that counters at once, the block the safe one.
    /// Without a shield every answer is a parry.
    pub parry_share: f32,
    /// Armour-piercing weapon: halves the victim's armour points.
    pub ap: bool,
    pub weapon: Weapon,
    /// Melee reach in meters (swing target must be inside).
    pub reach: f32,
    /// Fixed ticks (30 Hz) of wind-up before a swing lands.
    pub windup_ticks: u8,
    /// Base ticks between swings (±COOLDOWN_JITTER applied per swing).
    pub cooldown_ticks: u8,
    /// The slow cut (swing style 1): fixed ticks from its start to the
    /// blow, 0 when the kind swings style 1 at `windup_ticks` like a stab.
    pub cut_windup_ticks: u8,
    /// Fixed ticks the cut takes to come back once it lands. The pause
    /// after a cut is never shorter, so he is on guard before he swings
    /// again.
    pub cut_return_ticks: u8,
    /// Base move speed m/s (±10% per-unit jitter at spawn).
    pub speed: f32,
    /// Relative shove weight in separation (heavier pushes lighter).
    pub mass: f32,
    /// Base morale level (M2TW `stat_mental` first field). The situational
    /// modifier sum in morale.rs rides on top of this; vanilla M2TW scale:
    /// measured vanilla range is 1..11 (peasants 1, militia 3, sergeants
    /// and pikemen 5, knights 9-11).
    pub base_morale: f32,
    /// Multiplier on morale SHOCK modifiers (flanked, rout contagion) —
    /// M2TW discipline: "determines the amount of morale lost when morale
    /// shocks occur". Lower = steadier under shock.
    pub discipline: f32,
    /// Fatigue accumulation multiplier — the M2TW `stat_heat` analog:
    /// heavy armour tires its wearer faster. Recovery is unscaled.
    pub fatigue_rate: f32,
    /// Half the soldier's height, feet to helmet top; units sit on the
    /// terrain at this Y. Every kind is 1.70 m.
    pub half_height: f32,
    /// The radius his body keeps off stone, in metres: half the ready body
    /// of the contact between two soldiers (sim/soldier/body.rs BODY_EASE),
    /// so stone stops a man where another man would
    /// (`Terrain::body_radius_of`).
    pub body_radius: f32,
    /// His bow, None for a kind without one.
    pub missile: Option<MissileSpec>,
    pub formation: FormationCaps,
}

/// The bow of a kind, None for a kind without one.
#[inline]
pub fn missile_of(kind: u8) -> Option<&'static MissileSpec> {
    let types: &'static [UnitTypeParams; NUM_KINDS] = &TYPES;
    types[kind as usize].missile.as_ref()
}

/// Whether a kind shoots.
#[inline]
pub fn has_missile(kind: u8) -> bool {
    TYPES[kind as usize].missile.is_some()
}

/// Whether a kind carries a sidearm to draw in melee.
#[inline]
pub fn has_sidearm(kind: u8) -> bool {
    TYPES[kind as usize].missile.is_some_and(|m| m.sidearm)
}

/// Whether a kind forms a wall of either sort under Wall order.
#[inline]
pub fn can_wall(kind: u8) -> bool {
    let caps = &TYPES[kind as usize].formation;
    caps.shieldwall || caps.spearwall
}

/// Whether a kind takes loose order.
#[inline]
pub fn can_loose(kind: u8) -> bool {
    TYPES[kind as usize].formation.loose
}

/// Whether the wall a kind forms is a spearwall.
#[inline]
pub fn is_spearwall(kind: u8) -> bool {
    TYPES[kind as usize].formation.spearwall
}

/// The longest reach of a kind that braces a spearwall, in metres: how far
/// out a charging man looks for levelled spears.
pub const SPEARWALL_REACH: f32 = {
    let mut reach = 0.0;
    let mut k = 0;
    while k < NUM_KINDS {
        if TYPES[k].formation.spearwall && TYPES[k].reach > reach {
            reach = TYPES[k].reach;
        }
        k += 1;
    }
    reach
};

/// The bow's range of a kind (metres), 0 for a kind without one.
#[inline]
pub fn bow_range(kind: u8) -> f32 {
    TYPES[kind as usize].missile.map_or(0.0, |m| m.range)
}

/// How far a man of `kind` shoots at a man (metres).
pub fn bow_reach(kind: u8) -> f32 {
    bow_range(kind) * missile::REACH_FACTOR
}

/// The pause between swings is `cooldown_ticks` times a factor drawn
/// evenly from 1 - this to 1 + this.
pub const COOLDOWN_JITTER: f32 = 0.25;

impl UnitTypeParams {
    /// Whether a swing byte's blow is this kind's slow cut.
    pub fn is_cut(&self, swing: u8) -> bool {
        use crate::units::{SWING_RANGED, SWING_STYLE_MASK, SWING_STYLE_SHIFT};
        self.cut_windup_ticks > 0
            && swing & SWING_RANGED == 0
            && swing & SWING_STYLE_MASK == 1 << SWING_STYLE_SHIFT
    }

    /// Fixed ticks from the start of this swing to its blow.
    pub fn windup_for(&self, swing: u8) -> u8 {
        if self.is_cut(swing) { self.cut_windup_ticks } else { self.windup_ticks }
    }

    /// Seconds the cut takes to come back once it lands (30 Hz ticks).
    pub fn cut_return_s(&self) -> f32 {
        self.cut_return_ticks as f32 / 30.0
    }

    /// How much harder a cut lands than a stab: the ratio of their mean
    /// cycles, wind-up plus pause, so both deal the same damage over time.
    /// A cut is the slower, heavier blow; its price is the long wind-up,
    /// in which the enemy strikes first or steps out of reach.
    pub fn cut_weight(&self) -> f32 {
        let c = self.cooldown_ticks as f32;
        let (lo, hi) = (c * (1.0 - COOLDOWN_JITTER), c * (1.0 + COOLDOWN_JITTER));
        let r = self.cut_return_ticks as f32;
        // The mean of the jittered pause held at the return or above.
        let held = ((r - lo) / (hi - lo)).clamp(0.0, 1.0);
        let pause = held * r + (1.0 - held) * (r.max(lo) + hi) * 0.5;
        (self.cut_windup_ticks as f32 + pause) / (self.windup_ticks as f32 + c)
    }
}

/// The foot archer's bow.
const BOW: MissileSpec = MissileSpec {
    range: 120.0,
    attack: missile::ATTACK,
    ammo: missile::AMMO,
    draw_ticks: missile::DRAW_TICKS,
    reload_ticks: missile::RELOAD_TICKS,
    cancel_ticks: missile::CANCEL_TICKS,
    speed_min: missile::SPEED_MIN,
    speed_max: missile::SPEED_MAX,
    elevation_min: missile::ELEVATION_MIN,
    elevation_max: missile::ELEVATION_MAX,
    aim_err: missile::AIM_ERR,
    skirmish_default: true,
    sidearm: true,
};

// An arrow in flight reads `missile::ATTACK` whatever kind shot it, and the
// unit shaders play one draw and one cancelled draw for every kind: a row
// with another value there would shoot by one number and strike or draw by
// the other. Every row also has the one speed band, `missile::SPEED_MIN` to
// `missile::SPEED_MAX`.
const _: () = {
    let mut k = 0;
    while k < NUM_KINDS {
        if let Some(m) = &TYPES[k].missile {
            assert!(m.attack == missile::ATTACK && m.speed_min == missile::SPEED_MIN && m.speed_max == missile::SPEED_MAX);
            assert!(m.draw_ticks == missile::DRAW_TICKS && m.cancel_ticks == missile::CANCEL_TICKS);
        }
        k += 1;
    }
};

/// Half the ready body of the contact between two soldiers, 0.9 m.
const FOOT_BODY_RADIUS: f32 = 0.45;

/// The kind's name on every screen (army picker, unit panel).
pub fn kind_name(kind: u8) -> &'static str {
    match kind {
        KIND_HEAVY => "Knights",
        KIND_SPEAR => "Spearmen",
        KIND_ARCHER => "Bowmen",
        _ => "Men-at-Arms",
    }
}

/// The kind's class in M2TW's words (battle.txt: Heavy Infantry, Light
/// Infantry, Spearmen, Missile), shown in brackets after the name as
/// M2TW's unit panel does.
pub fn kind_class(kind: u8) -> &'static str {
    match kind {
        KIND_HEAVY => "Heavy Infantry",
        KIND_SPEAR => "Spearmen",
        KIND_ARCHER => "Missile",
        _ => "Light Infantry",
    }
}

/// FL_UNIT_SCALE=f scales every soldier's height from the true 1.70 m.
/// Soldiers stand on the terrain at their half height and arrows test
/// against it, so this moves the sim and breaks the behaviour baselines
/// when set.
pub fn unit_scale() -> f32 {
    static S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::util::env_or("FL_UNIT_SCALE", 1.0_f32).clamp(0.5, 2.5))
}

/// Half height of a kind at the display scale. Soldiers stand on the
/// terrain at this and their meshes are built to it.
pub fn half_height(kind: usize) -> f32 {
    TYPES[kind].half_height * unit_scale()
}

/// Height of the tallest kind, feet to helmet top.
pub fn tallest() -> f32 {
    (0..NUM_KINDS).map(half_height).fold(0.0, f32::max) * 2.0
}

/// Indexed by kind. Baseline feel: the median frontal matchup (light vs
/// light) keeps its ~5-9 s 1v1 kill so battle lines grind instead of
/// evaporating. Stats are scaled from the vanilla M2TW EDU:
/// heavies ~ Dismounted Feudal Knights, lights ~ Armored Sergeants'
/// sword-and-board cousins, spears ~ upper Spear Militia. Elite frontal
/// fights run LONGER than the old flat model (grindy shield-on-shield,
/// by design); rear/flank hits skip skill+shield and kill 2-4x
/// faster — facing is the defensive resource now.
pub const TYPES: [UnitTypeParams; NUM_KINDS] = [
    // KIND_HEAVY — knights: slow, armored, hard-hitting, shove-heavy.
    UnitTypeParams {
        // The 1.5x "pacing placeholder" HP bump from before the morale
        // rework is reverted across all kinds: 240/135/150 back to the
        // M2TW stat model's original
        // 160/90/100 anchors.
        hp: 160.0,
        attack: 13.0,
        charge_bonus: 5.0,
        defence_skill: 6.0,
        armour: 5.0,
        shield: 5.0,
        parry_share: 0.5,
        ap: false,
        weapon: Weapon::Sword,
        reach: 1.8,
        windup_ticks: 12,
        cooldown_ticks: 48,
        // The cut clip lands its blow 1.20 s in and is back 1.40 s later
        // (assets/units/knight.cut.json, contact and length). In play it
        // runs twice that fast, 0.6 s to the blow and 0.7 s back: faster
        // reads as a clip sped up.
        cut_windup_ticks: 18,
        cut_return_ticks: 21,
        speed: 6.0,
        // Masses sit on the vanilla EDU scale (militia 0.8 / spears 1.0 /
        // sergeants 1.2 / dismounted knights 1.5) so future cavalry mounts
        // (~3.5) slot in above; mass drives separation shove and charge
        // knockback ratios.
        mass: 1.5,
        // MEASURED vanilla EDU scale: base morale runs
        // 1..11 across all 413 units — 11 is the CEILING (Dismounted
        // English Knights, Demi Lancers, Norman Knights), not a midpoint.
        // Our heavies map to the dismounted-knight rows.
        base_morale: 11.0,
        discipline: 0.6,
        fatigue_rate: 1.3,
        half_height: 0.85,
        body_radius: FOOT_BODY_RADIUS,
        missile: None,
        formation: FormationCaps { shieldwall: true, spearwall: false, loose: true },
    },
    // KIND_LIGHT — men-at-arms: fast, fragile, quicker swings, spear reach.
    UnitTypeParams {
        hp: 90.0,
        attack: 9.0,
        charge_bonus: 3.0,
        defence_skill: 4.0,
        armour: 3.0,
        shield: 4.0,
        parry_share: 0.35,
        ap: false,
        weapon: Weapon::Sword,
        reach: 2.0,
        windup_ticks: 9,
        cooldown_ticks: 33,
        // The knight's cut: he plays the knight's clips
        // (unit_glb.rs CLIP_KIND), the cut among them.
        cut_windup_ticks: 18,
        cut_return_ticks: 21,
        speed: 9.5,
        mass: 0.9,
        // Armored Sergeants / Billmen row = 5 on the measured scale.
        base_morale: 5.0,
        discipline: 1.0,
        fatigue_rate: 1.0,
        half_height: 0.85,
        body_radius: FOOT_BODY_RADIUS,
        missile: None,
        formation: FormationCaps { shieldwall: true, spearwall: false, loose: true },
    },
    // KIND_SPEAR — spear infantry: chainmail line troops behind big
    // shields. Longest reach (first strike on contact), steadier than
    // lights, slower swings; low attack is the M2TW spear anti-infantry
    // penalty folded in (the anti-cavalry bonus waits for cavalry). The
    // spearwall (formation.rs) is where they earn their keep.
    UnitTypeParams {
        hp: 100.0,
        attack: 7.0,
        charge_bonus: 2.0,
        defence_skill: 3.0,
        armour: 4.0,
        shield: 6.0,
        parry_share: 0.2,
        ap: false,
        weapon: Weapon::Spear,
        reach: 2.4,
        windup_ticks: 10,
        cooldown_ticks: 38,
        cut_windup_ticks: 0,
        cut_return_ticks: 0,
        speed: 8.5,
        mass: 1.0,
        // Pikemen row = 5 (highly_trained); spear militia sit at 3.
        base_morale: 5.0,
        discipline: 0.85,
        fatigue_rate: 1.1,
        half_height: 0.85,
        body_radius: FOOT_BODY_RADIUS,
        missile: None,
        formation: FormationCaps { shieldwall: false, spearwall: true, loose: true },
    },
    // KIND_ARCHER: levy bowmen, the ranged kind (the bow is `BOW`); the
    // melee stats of this row are their WEAK fallback. Flesh-tier
    // protection, knife-and-buckler-less scrap, fast on their feet.
    // Scaled from the Peasant Archers / Longbowmen EDU band:
    // melee attack 2..7, armour 0..1, no shield, morale 3 untrained,
    // mass 0.8.
    UnitTypeParams {
        hp: 80.0,
        attack: 4.0,
        charge_bonus: 1.0,
        defence_skill: 2.0,
        armour: 1.0,
        shield: 0.0,
        parry_share: 1.0,
        ap: false,
        weapon: Weapon::Sword,
        reach: 1.6,
        windup_ticks: 9,
        cooldown_ticks: 33,
        cut_windup_ticks: 0,
        cut_return_ticks: 0,
        speed: 9.5,
        mass: 0.8,
        base_morale: 3.0,
        discipline: 1.15,
        fatigue_rate: 0.9,
        half_height: 0.85,
        body_radius: FOOT_BODY_RADIUS,
        missile: Some(BOW),
        // No shield to lock: no wall of either sort.
        formation: FormationCaps { shieldwall: false, spearwall: false, loose: true },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The four kinds' rows give what each kind did by its name: only the
    /// bowmen shoot, skirmish and carry a knife, the spearmen brace a
    /// spearwall, the knights and men-at-arms lock shields, the bowmen
    /// form no wall, every kind takes loose order, and every body keeps
    /// the map's radius off stone.
    #[test]
    fn the_rows_give_each_kind_its_orders_and_its_bow() {
        for kind in 0..NUM_KINDS as u8 {
            let bow = missile_of(kind);
            assert_eq!(has_missile(kind), kind == KIND_ARCHER);
            assert_eq!(bow.is_some_and(|m| m.skirmish_default && m.sidearm), kind == KIND_ARCHER);
            assert_eq!(bow_range(kind), if kind == KIND_ARCHER { 120.0 } else { 0.0 });
            assert_eq!(bow.map_or(0, |m| m.ammo), if kind == KIND_ARCHER { missile::AMMO } else { 0 });
            assert_eq!(is_spearwall(kind), kind == KIND_SPEAR);
            assert_eq!(can_wall(kind), kind != KIND_ARCHER);
            assert!(TYPES[kind as usize].formation.loose);
            assert_eq!(TYPES[kind as usize].body_radius, crate::sim::soldier::ready_body() * 0.5);
        }
        assert_eq!(SPEARWALL_REACH, TYPES[KIND_SPEAR as usize].reach);
    }

    /// A knight's cuts and stabs deal the same damage over time: the cut's
    /// weight is the ratio of their mean cycles, the pause after a cut
    /// averaged over the cooldown jitter as the sim draws it.
    #[test]
    fn cut_weight_matches_the_mean_cycles() {
        let t = &TYPES[KIND_HEAVY as usize];
        let steps = 100_000;
        let (mut stab, mut cut) = (0.0_f64, 0.0_f64);
        for k in 0..steps {
            let h = (k as f32 + 0.5) / steps as f32;
            let pause = t.cooldown_ticks as f32 * ((1.0 - COOLDOWN_JITTER) + 2.0 * COOLDOWN_JITTER * h);
            stab += (t.windup_ticks as f32 + pause) as f64;
            cut += (t.cut_windup_ticks as f32 + pause.max(t.cut_return_ticks as f32)) as f64;
        }
        let ratio = (cut / stab) as f32;
        assert!((t.cut_weight() - ratio).abs() < 1e-3, "{} vs {ratio}", t.cut_weight());
    }
}
