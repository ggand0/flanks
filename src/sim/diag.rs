//! The tick's diagnostics: the FL_LOG_STEP cost line, the neighbour
//! audit, the FL_HASH fingerprint that gates refactors, and the spike
//! line that names a slow tick.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;
use bevy::tasks::ComputeTaskPool;
use std::time::Instant;

use super::SimStats;
use crate::spatial::SpatialGrid;
use crate::units::Units;

/// FL_LOG_STEP=1: the mean kernel and grid time over each 150 ticks
/// (5 s), for cost comparisons between builds and knobs.
pub(super) fn log_step(stats: &mut SimStats, step_ms: f32, grid_ms: f32, units: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("FL_LOG_STEP").is_ok()) {
        stats.log_step_sum += step_ms as f64;
        stats.log_grid_sum += grid_ms as f64;
        stats.log_step_n += 1;
        if stats.log_step_n == 150 {
            info!(
                "[step] mean step {:.2} ms, grid {:.2} ms, {} units",
                stats.log_step_sum / 150.0,
                stats.log_grid_sum / 150.0,
                units
            );
            stats.log_step_sum = 0.0;
            stats.log_grid_sum = 0.0;
            stats.log_step_n = 0;
        }
    }
}

/// Men per task of the neighbour audit. Its sums are taken per task and
/// then added, so the size is part of its numbers and stays as it is.
const AUDIT_CHUNK: usize = 16_384;

/// The overlap and movement audit over the full population runs on the
/// ticks whose number after the install is a multiple of 60, every 2 s.
pub(super) fn audit_tick(tick_after_install: u32) -> bool {
    tick_after_install.is_multiple_of(60)
}

/// Two men whose heights differ by more than this stand on different
/// floors (m): a tower's floors are three metres and more apart, a
/// stair's tread a fifth of a metre.
const FLOOR_APART: f32 = 1.5;

/// The neighbour half of the audit, from the tick job: per chunk of
/// `AUDIT_CHUNK` men, the smallest squared nearest-neighbour distance,
/// the sum of the nearest-neighbour distances and how many men had a
/// neighbour; and the time it took.
pub(crate) struct NeighbourSums {
    partials: Vec<(f32, f64, u64)>,
    ms: f32,
    /// The address of the positions they were taken from.
    positions: usize,
}

impl NeighbourSums {
    /// Taken from these very positions: the install made the job's start
    /// positions `pos_prev` without a copy, so nothing wrote them since.
    pub(super) fn of(&self, pos_prev: &[Vec3]) -> bool {
        self.positions == pos_prev.as_ptr() as usize
    }
}

/// The nearest neighbour of every living man at the tick's start, from the
/// grid built of those positions, in parallel over chunks. A dying man has
/// no neighbour and is nobody's: a man may stand over a corpse. Neither is
/// a man more than a step above or below, on another floor of a tower or
/// on the walk over a gate. Runs at the end of the tick job
/// (`run_tick_job`), so its scope is `sim_scope`.
pub(super) fn neighbour_sums(grid: &SpatialGrid, pos_prev: &[Vec3]) -> NeighbourSums {
    let _span = info_span!("nn_audit").entered();
    let t0 = Instant::now();
    let partials: Vec<(f32, f64, u64)> = crate::util::sim_scope(|scope| {
        for (ci, chunk) in pos_prev.chunks(AUDIT_CHUNK).enumerate() {
            let start = ci * AUDIT_CHUNK;
            scope.spawn(async move {
                let mut min_d2 = f32::MAX;
                let mut sum_d = 0.0f64;
                let mut counted = 0u64;
                for (j, p) in chunk.iter().enumerate() {
                    let i = start + j;
                    let p2 = p.xz();
                    let mut best = f32::MAX;
                    // The grid holds the man himself, with his dying flag
                    // as of these positions.
                    let mut dying = false;
                    grid.for_each_candidate(p2, crate::sim::soldier::SEP_RADIUS, |o| {
                        if o.idx as usize == i {
                            dying = o.meta & crate::spatial::META_DYING != 0;
                        } else if o.meta & crate::spatial::META_DYING == 0
                            && (p.y - pos_prev[o.idx as usize].y).abs() <= FLOOR_APART
                        {
                            best = best.min(p2.distance_squared(o.xz()));
                        }
                    });
                    if !dying && best < f32::MAX {
                        min_d2 = min_d2.min(best);
                        sum_d += best.sqrt() as f64;
                        counted += 1;
                    }
                }
                (min_d2, sum_d, counted)
            });
        }
    });
    NeighbourSums {
        partials,
        ms: t0.elapsed().as_secs_f32() * 1000.0,
        positions: pos_prev.as_ptr() as usize,
    }
}

/// The audit's numbers for the overlay: the job's neighbour sums, and the
/// mean per-tick displacement, taken here because it reads the positions
/// after the damage apply's shoves. The displacement is summed per chunk
/// of `AUDIT_CHUNK` men like the neighbour sums. `audit_ms` is the
/// neighbour half's time in the job.
pub(super) fn audit_stats(stats: &mut SimStats, sums: &NeighbourSums, pos: &[Vec3], pos_prev: &[Vec3]) {
    let pos_now = pos;
    let disp: Vec<f64> = ComputeTaskPool::get().scope(|scope| {
        for (ci, chunk) in pos_prev.chunks(AUDIT_CHUNK).enumerate() {
            let start = ci * AUDIT_CHUNK;
            scope.spawn(async move {
                let mut sum_disp = 0.0f64;
                for (j, p) in chunk.iter().enumerate() {
                    sum_disp += p.xz().distance(pos_now[start + j].xz()) as f64;
                }
                sum_disp
            });
        }
    });
    let partials = &sums.partials;
    let min_d2 = partials.iter().fold(f32::MAX, |m, p| m.min(p.0));
    let sum_d: f64 = partials.iter().map(|p| p.1).sum();
    let counted: u64 = partials.iter().map(|p| p.2).sum();
    let sum_disp: f64 = disp.iter().copied().sum();
    stats.nn_min = min_d2.sqrt();
    stats.nn_avg = if counted > 0 {
        (sum_d / counted as f64) as f32
    } else {
        0.0
    };
    stats.move_avg = (sum_disp / pos_prev.len().max(1) as f64) as f32;
    stats.audit_ms = sums.ms;
}

/// FL_HASH: an FNV-1a fingerprint of the sim state on a fixed tick
/// cadence (every 150 ticks, or every FL_HASH=n ticks), the bit-identity
/// gate for refactors and optimisations. Log samplers ride wall time, so
/// the same binary logs different casualty digits run to run and log
/// diffs prove nothing; equal hashes at equal ticks do. `now` prints it
/// on this tick whether FL_HASH is set or not.
pub(super) fn fingerprint(tick: u32, now: bool, units: &Units) {
    static HASH_EVERY: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let hash_every = *HASH_EVERY.get_or_init(|| {
        let n: u32 = std::env::var("FL_HASH").ok()?.parse().unwrap_or(0);
        Some(if n > 1 { n } else { 150 })
    });
    if now || hash_every.is_some_and(|every| tick.is_multiple_of(every)) {
        info!("[hash] tick {} n {} state {:016x}", tick, units.pos.len(), state_hash_value(units));
    }
}

/// The FNV-1a hash of the sim state: every man's position with its
/// height, so that two runs that differ only in a floor, a stair or a
/// roof differ here, his facing, health, death and swing timers and ammo.
pub(crate) fn state_hash_value(units: &Units) -> u64 {
    let Units {
        pos,
        yaw,
        hp,
        swing,
        swing_t,
        death_t,
        ammo,
        ..
    } = units;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for i in 0..pos.len() {
        for v in [
            pos[i].x.to_bits(),
            pos[i].y.to_bits(),
            pos[i].z.to_bits(),
            yaw[i].to_bits(),
            hp[i].to_bits(),
            u32::from_le_bytes([death_t[i], swing[i], swing_t[i], ammo[i]]),
        ] {
            h ^= v as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Name any tick that blows past the norm, with its component costs:
/// lag hunting works on facts. The audit runs in the job after the step,
/// outside the step's time and the threshold; on an audit tick the line
/// also prints the audit's time in the job.
pub(super) fn spike_line(stats: &SimStats, tick: u32, units: usize) {
if stats.step_ms + stats.grid_ms > 14.0 {
    info!(
        "[spike] step {:.1} + grid {:.1}{} ms ({} damage events, {} units)",
        stats.step_ms,
        stats.grid_ms,
        if audit_tick(tick) {
            format!(" (audit in the job {:.1})", stats.audit_ms)
        } else {
            String::new()
        },
        stats.events,
        units,
    );
}

}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest nearest-neighbour distance the audit finds among these
    /// men, the square root of `f32::MAX` when no man has a neighbour.
    fn nn_min(pos: &[Vec3], death_t: &[u8]) -> f32 {
        bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let n = pos.len();
        let mut grid = SpatialGrid::default();
        grid.rebuild(pos, &vec![Vec3::ZERO; n], &vec![0; n], &vec![0; n], &vec![0; n], death_t, &vec![0; n], &vec![false; n], &[false]);
        let sums = neighbour_sums(&grid, pos);
        sums.partials.iter().fold(f32::MAX, |m, p| m.min(p.0)).sqrt()
    }

    #[test]
    fn the_audit_counts_only_living_men_on_one_level() {
        let a = Vec3::new(10.0, 0.0, 10.0);
        // Two living men in one spot are an overlap.
        assert_eq!(nn_min(&[a, a], &[0, 0]), 0.0);
        // Two tower floors apart they are not neighbours.
        assert!(nn_min(&[a, a + Vec3::Y * 3.0], &[0, 0]) > 1.0e6);
        // Nor is a living man over a corpse.
        assert!(nn_min(&[a, a], &[0, 5]) > 1.0e6);
        // A third man beside them is the neighbour of the living one only.
        let d = nn_min(&[a, a, a + Vec3::X * 0.5], &[0, 5, 0]);
        assert!((d - 0.5).abs() < 1.0e-5, "nearest living neighbour at {d} m");
    }
}
