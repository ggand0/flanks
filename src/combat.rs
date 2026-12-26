//! Death processing: swap-remove dead units from every SoA column (keeping
//! the selection mask in sync), count kills, and occasionally carve a small
//! crater where someone died.

use bevy::prelude::*;

use crate::terrain::Terrain;
use crate::units::{Units, hash01};

/// Fraction of kills that leave a crater. Disabled — deaths
/// don't blow holes in the ground; craters return with explosives/artillery.
const CRATER_CHANCE: f32 = 0.0;
/// Remesh guard: max craters carved per tick.
const CRATERS_PER_TICK: usize = 2;

#[derive(Resource, Default)]
pub struct CombatStats {
    pub kills: [u64; 2],
    pub alive: [usize; 2],
    /// Routed units that escaped off their own map edge (not kills).
    pub fled: [u64; 2],
    /// What `alive` was last counted against (`process_deaths`).
    living_basis: Option<LivingBasis>,
}

/// The world `alive` was counted in, its size after that tick's sweep,
/// and the kills and fled at that moment.
#[derive(Clone, Copy)]
struct LivingBasis {
    generation: u64,
    len: usize,
    kills: [u64; 2],
    fled: [u64; 2],
}

pub struct CombatPlugin;

impl Plugin for CombatPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CombatStats>().add_systems(
            FixedUpdate,
            process_deaths
                .after(crate::sim::step_sim)
                .before(crate::orders::clear_arrived_orders)
                .in_set(crate::game_state::SimSet),
        );
    }
}

#[allow(clippy::too_many_arguments)] // bevy system params
pub fn process_deaths(
    mut units: ResMut<Units>,
    mut terrain: ResMut<Terrain>,
    mut stats: ResMut<CombatStats>,
    groups: Res<crate::orders::Groups>,
    mut corpses: Option<ResMut<crate::render_units::Corpses>>,
    (pipeline, runs): (Res<crate::sim::TickPipeline>, Res<crate::sim::RegimentRuns>),
) {
    let _span = info_span!("process_deaths").entered();
    let len_at_start = units.len();
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Deaths);
    let tick_log_sweep = crate::frame_log::tick::time(crate::frame_log::tick::Part::DeathsSweep);
    let (edge_min, edge_max) = (terrain.min().y + 8.0, terrain.max().y - 8.0);
    let mut craters: Vec<(Vec2, f32)> = Vec::new();
    // Slots the dead leave in formed regiments, filled after the sweep.
    let mut vacated: Vec<(u32, Vec2)> = Vec::new();
    let mut moves = SweepMoves::default();
    // Kills are counted at the hp<=0 transition (damage apply pass);
    // the sweep removes corpses whose death anim has played out, and
    // despawns routed units that reach their own map edge (fled). The
    // job listed every man this can apply to (the countdowns that ran
    // out, the living men near their edge), so the sweep visits those
    // positions in ascending order and nobody else. A swap-remove
    // brings the last man into the hole, and he is examined in the
    // same place, exactly as a scan of every position did; the columns
    // end up in the same order.
    let removable = |units: &Units, i: usize| -> (bool, bool) {
        let team = units.team[i] as usize;
        let dead = units.death_t[i] == 1;
        let fled = units.death_t[i] == 0
            && groups.list[units.group[i] as usize].state.is_broken()
            && if team == 0 {
                units.pos[i].z < edge_min
            } else {
                units.pos[i].z > edge_max
            };
        (dead, fled)
    };
    for &c in &pipeline.sweep_candidates {
        let c = c as usize;
        if c >= units.len() {
            break;
        }
        let i = c;
        loop {
            let (dead, fled) = removable(&units, i);
            if !(dead || fled) {
                break;
            }
            let team = units.team[i] as usize;
            if fled {
                stats.fled[team] += 1;
            }
            if dead {
                let gd = &groups.list[units.group[i] as usize];
                if gd.shape == crate::formation::FormShape::Rect && !gd.state.is_broken() && gd.garrison.is_none() {
                    vacated.push((units.group[i], units.home[i]));
                }
                // Leave the body where it fell, frozen in its final topple
                // pose (fx = 2.0 is the shader's fully-dead state). Escaped
                // units leave nothing. The bodies are the view's; a run
                // with no view keeps none.
                if let Some(corpses) = corpses.as_mut() {
                    corpses.push(
                    units.kind[i] as usize,
                    crate::render_units::InstanceData {
                        position: units.pos[i],
                        w: 0.0,
                        color: units.color[i],
                        anim: [units.yaw[i], 0.0, 0.0, 2.0],
                        anim2: [0.0; 4],
                    },
                    );
                }
            }
            let seed = stats.kills[team] as u32 ^ ((team as u32) << 30);
            if dead && craters.len() < CRATERS_PER_TICK && hash01(seed) < CRATER_CHANCE {
                craters.push((
                    Vec2::new(units.pos[i].x, units.pos[i].z),
                    4.5 + 4.0 * hash01(seed ^ 0x5bd1_e995),
                ));
            }
            swap_remove_man(&mut units, i);
            moves.swap_remove(i, units.len() + 1);
            // The hole took the last man; a popped tail took nobody.
            if i >= units.len() {
                break;
            }
        }
    }
    for (c, r) in craters {
        terrain.carve_crater(c, r, r * 0.4);
    }
    drop(tick_log_sweep);
    let tick_log_fill = crate::frame_log::tick::time(crate::frame_log::tick::Part::DeathsFill);
    fill_vacated_slots(&mut units, &groups, &vacated, &runs, &moves);
    drop(tick_log_fill);

    crate::frame_log::tick::units(units.len());
    let _tick_log_count = crate::frame_log::tick::time(crate::frame_log::tick::Part::DeathsCount);
    count_the_living(&mut stats, &units, len_at_start);
}

/// Man `i` out of every column: the last man takes his place.
#[inline]
fn swap_remove_man(units: &mut Units, i: usize) {
    units.pos.swap_remove(i);
    units.pos_prev.swap_remove(i);
    units.vel.swap_remove(i);
    units.speed.swap_remove(i);
    units.team.swap_remove(i);
    units.kind.swap_remove(i);
    units.yaw.swap_remove(i);
    units.yaw_prev.swap_remove(i);
    units.group.swap_remove(i);
    units.color.swap_remove(i);
    units.hp.swap_remove(i);
    units.target.swap_remove(i);
    units.quarry.swap_remove(i);
    units.swing.swap_remove(i);
    units.swing_t.swap_remove(i);
    units.flash.swap_remove(i);
    units.death_t.swap_remove(i);
    units.home.swap_remove(i);
    units.place.swap_remove(i);
    units.ammo.swap_remove(i);
    units.out_form.swap_remove(i);
    units.sight.swap_remove(i);
    units.chain.swap_remove(i);
    units.way.swap_remove(i);
    units.pose.swap_remove(i);
    units.stuck.swap_remove(i);
    units.aim.swap_remove(i);
    units.imposed.swap_remove(i);
    units.stood.swap_remove(i);
    units.bay.swap_remove(i);
    units.run_in.swap_remove(i);
}

/// The living per team, from the last count less the kills and the fled
/// since, or counted afresh for a new army.
#[inline]
fn count_the_living(stats: &mut CombatStats, units: &Units, len_at_start: usize) {
    // The living per team. A man stops living only where a kill is
    // counted (the damage apply, an arrow hit) or where he leaves the field
    // (`fled`, above), and nothing brings a dead man back; men are added
    // only when a battle is built, which starts a new `generation` and
    // these stats over. So, for the army last counted, the living are the
    // last count less the kills and the fled since.
    let basis = stats
        .living_basis
        .filter(|b| b.generation == units.generation && b.len == len_at_start);
    match basis {
        Some(b) => {
            let lost = |t: usize| (stats.kills[t] - b.kills[t] + stats.fled[t] - b.fled[t]) as usize;
            let lost = [lost(0), lost(1)];
            stats.alive[0] -= lost[0];
            stats.alive[1] -= lost[1];
        }
        None => stats.alive = count_living(units),
    }
    stats.living_basis = Some(LivingBasis {
        generation: units.generation,
        len: units.len(),
        kills: stats.kills,
        fled: stats.fled,
    });
}

/// The living per team, counted over the whole army.
fn count_living(units: &Units) -> [usize; 2] {
    let mut alive = [0, 0];
    for (&t, &d) in units.team.iter().zip(&units.death_t[..]) {
        if d == 0 {
            alive[t as usize] += 1;
        }
    }
    alive
}

/// Where the death sweep's swap-removes took each man: positions in the
/// columns as the tick started (the regiment runs' layout) against
/// positions after the sweep. A swap-remove brings the last man into the
/// hole, so only the men removed and the men moved into holes change.
#[derive(Default)]
struct SweepMoves {
    /// Position after the sweep -> position at the tick's start, for every
    /// position whose man changed.
    origin: bevy::platform::collections::HashMap<u32, u32>,
    removed: bevy::platform::collections::HashSet<u32>,
}

impl SweepMoves {
    /// The man at `i` is removed and the last of `len` takes his place.
    fn swap_remove(&mut self, i: usize, len: usize) {
        let origin_of = |k: u32| self.origin.get(&k).copied().unwrap_or(k);
        let (i, last) = (i as u32, len as u32 - 1);
        self.removed.insert(origin_of(i));
        let moved = origin_of(last);
        self.origin.remove(&last);
        if i != last {
            self.origin.insert(i, moved);
        }
    }

    /// Where the man at `start` (the tick's start layout) stands now, if he
    /// is still in the columns.
    fn now(&self, start: u32, placed: &bevy::platform::collections::HashMap<u32, u32>) -> Option<u32> {
        if self.removed.contains(&start) {
            None
        } else {
            Some(placed.get(&start).copied().unwrap_or(start))
        }
    }
}

/// Losses are replaced from behind (M2TW: "losses replaced by the back
/// ranks", and its RESHUFFLE unit task). Behind each slot a
/// dead man leaves, his file closes up: every living man behind the hole
/// who is not fighting moves up one place, nearest first, so the file
/// stays closed behind its front and the holes collect at the back.
/// Files are read from the slot grid itself, so this works for any
/// width, depth and spacing; a hole with nobody behind it stays. Front
/// holes are closed first, each against the slots the earlier ones left.
fn fill_vacated_slots(
    units: &mut Units,
    groups: &crate::orders::Groups,
    vacated: &[(u32, Vec2)],
    runs: &crate::sim::RegimentRuns,
    moves: &SweepMoves,
) {
    if vacated.is_empty() {
        return;
    }
    // The living members of each regiment with a hole, in ascending
    // position: its men at the tick's start (the regiment runs), where the
    // sweep left them.
    let placed: bevy::platform::collections::HashMap<u32, u32> =
        moves.origin.iter().map(|(&now, &start)| (start, now)).collect();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); groups.list.len()];
    for &(g, _) in vacated {
        let list = &mut members[g as usize];
        if !list.is_empty() {
            continue;
        }
        for &(s, e) in runs.of(g as usize) {
            list.extend(
                (s..e)
                    .filter_map(|i| moves.now(i, &placed))
                    .map(|i| i as usize)
                    .filter(|&i| units.death_t[i] == 0),
            );
        }
        list.sort_unstable();
    }
    let depth_of = |k: usize| {
        let gd = &groups.list[vacated[k].0 as usize];
        vacated[k].1.dot(crate::formation::facing_dir(gd.facing))
    };
    let mut order: Vec<usize> = (0..vacated.len()).collect();
    order.sort_by(|&a, &b| depth_of(b).total_cmp(&depth_of(a)));
    let mut file: Vec<(f32, usize)> = Vec::new();
    for k in order {
        let (g, hole) = vacated[k];
        let gd = &groups.list[g as usize];
        let f = crate::formation::facing_dir(gd.facing);
        let r = Vec2::new(f.y, -f.x);
        let pitch = crate::formation::grid(gd).2;
        let stagger = crate::formation::stagger_of(gd);
        // The men who may move up: within half a file of the hole's file,
        // or, where every other rank stands shifted, within the files the
        // hole can reach by going from rank to rank and back.
        let reach = 0.5 * pitch.x + 1.5 * stagger;
        file.clear();
        for &i in &members[g as usize] {
            if units.swing[i] & crate::units::SWING_STATE_MASK != crate::units::SWING_READY {
                continue;
            }
            let d = hole - units.home[i];
            let behind = d.dot(f);
            if behind > 0.1 && d.dot(r).abs() < reach {
                file.push((behind, i));
            }
        }
        if stagger > 0.0 {
            close_shifted_file(&mut units.home, &mut file, hole, (f, r), pitch, stagger);
            continue;
        }
        file.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut hole = hole;
        for &(_, i) in &file {
            hole = std::mem::replace(&mut units.home[i], hole);
        }
    }
}

/// `fill_vacated_slots` for a block whose every other rank stands
/// `stagger` metres along the rank from the one before it: no man stands
/// straight behind a hole, so the nearer of the two men of the next rank
/// behind it moves up, then one man of the rank behind him, and so on to
/// the rear. One man a rank moves, the one nearest the hole as it then
/// stands, of two alike the one nearer the first hole's file. `file` is
/// the ready men behind the first hole, each with how far behind;
/// `axes` the block's facing and its right.
fn close_shifted_file(
    home: &mut [Vec2],
    file: &mut Vec<(f32, usize)>,
    first: Vec2,
    axes: (Vec2, Vec2),
    pitch: Vec2,
    stagger: f32,
) {
    let (f, r) = axes;
    let step_half = 0.5 * pitch.x + 0.5 * stagger;
    // Millimetres, so that two men the same distance off compare equal.
    let mm = |x: f32| (x * 1000.0).round() as i64;
    let mut hole = first;
    while !file.is_empty() {
        // The next rank behind the hole that has a man within reach.
        let next = file
            .iter()
            .map(|&(_, i)| hole - home[i])
            .filter(|d| d.dot(f) > 0.1 && d.dot(r).abs() < step_half)
            .map(|d| d.dot(f))
            .fold(f32::INFINITY, f32::min);
        if !next.is_finite() {
            break;
        }
        let best = file
            .iter()
            .enumerate()
            .filter(|&(_, &(_, i))| {
                let d = hole - home[i];
                d.dot(f) > 0.1 && d.dot(f) < next + 0.5 * pitch.y && d.dot(r).abs() < step_half
            })
            .min_by_key(|&(_, &(_, i))| (mm((hole - home[i]).dot(r).abs()), mm((first - home[i]).dot(r).abs()), i))
            .map(|(k, _)| k);
        let Some(k) = best else { break };
        let (_, i) = file.swap_remove(k);
        hole = std::mem::replace(&mut home[i], hole);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formation::{lane_pitch, lane_stagger, slot_offsets, FormShape, FormSpacing};
    use crate::unit_types::KIND_ARCHER;

    /// Twelve archers in four files and three ranks, every man ready, and
    /// the hole the front rank's second man leaves, closed.
    fn closed(lane: bool) -> (Vec<Vec2>, Vec<Vec2>) {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::Grassland);
        let mut gd = crate::orders::GroupData::new(0, KIND_ARCHER, Vec2::ZERO, 12);
        gd.shape = FormShape::Rect;
        gd.facing = 0.0;
        gd.files = 4;
        gd.lane.active = lane;
        let slots = slot_offsets(12, 4, crate::formation::pitch_of(&gd), crate::formation::stagger_of(&gd));
        let mut units = Units::default();
        for (k, s) in slots.iter().enumerate() {
            crate::units::push_unit(&mut units, &terrain, k as u32, 0, KIND_ARCHER, 0, s.x, s.y, Vec2::ZERO);
            units.home[k] = *s;
            units.swing[k] = crate::units::SWING_READY;
        }
        units.death_t[1] = 1;
        let groups = crate::orders::Groups { list: vec![gd] };
        let runs = crate::sim::RegimentRuns { runs: vec![vec![(0, 12)]], ..default() };
        fill_vacated_slots(&mut units, &groups, &[(0, slots[1])], &runs, &SweepMoves::default());
        (slots, units.home.to_vec())
    }

    /// On a lane every other rank stands half a file along the rank. The
    /// front rank's second man falls: one of the two men of the second
    /// rank behind him takes his place, the man of the third rank in the
    /// dead man's file takes that man's, and nobody else moves; the other
    /// man of the second rank behind the hole keeps his place.
    #[test]
    fn a_shifted_file_closes_up_one_man_a_rank() {
        let pitch = lane_pitch(FormSpacing::Normal, KIND_ARCHER);
        assert!(lane_stagger(FormSpacing::Normal, KIND_ARCHER) > 0.4 * pitch.x);
        let (slots, home) = closed(true);
        assert_eq!(home[4], slots[1], "the second rank's man steps up");
        assert_eq!(home[9], slots[4], "the third rank's man steps up behind him");
        assert_eq!(home[5], slots[5], "the other man behind the hole keeps his place");
        for k in (0..12).filter(|k| ![1, 4, 9].contains(k)) {
            assert_eq!(home[k], slots[k], "man {k}");
        }
    }

    /// Off a lane the ranks stand straight and the dead man's file moves
    /// up: the men behind him, each into the place ahead.
    #[test]
    fn a_straight_file_closes_up() {
        let (slots, home) = closed(false);
        assert_eq!(home[5], slots[1]);
        assert_eq!(home[9], slots[5]);
        for k in (0..12).filter(|k| ![1, 5, 9].contains(k)) {
            assert_eq!(home[k], slots[k], "man {k}");
        }
    }
}
