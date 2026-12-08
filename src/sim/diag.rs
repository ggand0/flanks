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

/// The nearest neighbour of every man at the tick's start, from the grid
/// built of those positions, in parallel over chunks. Runs at the end of
/// the tick job (`run_tick_job`), so its scope is `sim_scope`.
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
                    grid.for_each_candidate(p2, crate::sim::soldier::SEP_RADIUS, |o| {
                        if o.idx as usize != i {
                            best = best.min(p2.distance_squared(o.xz()));
                        }
                    });
                    if best < f32::MAX {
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
static HASH_EVERY: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
let hash_every = *HASH_EVERY.get_or_init(|| {
    let n: u32 = std::env::var("FL_HASH").ok()?.parse().unwrap_or(0);
    Some(if n > 1 { n } else { 150 })
});
if now || hash_every.is_some_and(|every| tick.is_multiple_of(every)) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for i in 0..pos.len() {
        for v in [
            pos[i].x.to_bits(),
            pos[i].z.to_bits(),
            yaw[i].to_bits(),
            hp[i].to_bits(),
            u32::from_le_bytes([death_t[i], swing[i], swing_t[i], ammo[i]]),
        ] {
            h ^= v as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    info!("[hash] tick {} n {} state {:016x}", tick, pos.len(), h);
}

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

/// FL_PACK=<n>: every n ticks a line on how tightly the living soldiers
/// stand, per side: the shares whose nearest living body is under 0.5,
/// 0.6, 0.7, 0.8 and 0.9 m, the shares with two and with three or more
/// living bodies within 0.75 m, and the median nearest distance of the
/// soldiers who have a body within the separation distance. With
/// FL_PACK_DUMP=<folder> each line also writes `pack-<tick>.bin`: per
/// living soldier x, z, nearest distance, speed x and z (f32), side and
/// regiment (u32).
pub(super) fn pack_line(tick: u32, units: &Units, grid: &SpatialGrid) {
    static EVERY: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| crate::util::env_or("FL_PACK", 0u32));
    if every == 0 || !tick.is_multiple_of(every) {
        return;
    }
    let pos = &units.pos_prev;
    let dump = std::env::var("FL_PACK_DUMP").ok();
    let mut bytes: Vec<u8> = Vec::new();
    let r = crate::sim::soldier::SEP_RADIUS;
    for side in 0..2u8 {
        let mut n = 0u32;
        let mut under = [0u32; 5];
        let (mut two, mut three) = (0u32, 0u32);
        let mut near: Vec<f32> = Vec::new();
        for i in 0..pos.len() {
            if units.team[i] != side || units.death_t[i] != 0 {
                continue;
            }
            let p = pos[i].xz();
            let mut best = f32::MAX;
            let mut k = 0u32;
            grid.for_each_candidate(p, r, |o| {
                let j = o.idx as usize;
                if j != i && units.death_t[j] == 0 && (pos[j].y - pos[i].y).abs() < 1.0 {
                    let d2 = p.distance_squared(o.xz());
                    best = best.min(d2);
                    k += (d2 < 0.75 * 0.75) as u32;
                }
            });
            let d = best.sqrt();
            n += 1;
            for (b, lim) in [0.5f32, 0.6, 0.7, 0.8, 0.9].iter().enumerate() {
                under[b] += (d < *lim) as u32;
            }
            two += (k >= 2) as u32;
            three += (k >= 3) as u32;
            if d < r {
                near.push(d);
            }
            if dump.is_some() {
                for v in [p.x, p.y, d.min(9.0), units.vel[i].x, units.vel[i].z] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                bytes.extend_from_slice(&(side as u32).to_le_bytes());
                bytes.extend_from_slice(&units.group[i].to_le_bytes());
            }
        }
        near.sort_by(|a, b| a.total_cmp(b));
        let med = near.get(near.len() / 2).copied().unwrap_or(0.0);
        let sh = |c: u32| 100.0 * c as f32 / n.max(1) as f32;
        info!(
            "[pack] tick {} side {} n {} under0.5 {:.2} 0.6 {:.2} 0.7 {:.2} 0.8 {:.2} 0.9 {:.2} k2 {:.2} k3 {:.2} med {:.3}",
            tick, side, n, sh(under[0]), sh(under[1]), sh(under[2]), sh(under[3]), sh(under[4]), sh(two), sh(three), med
        );
    }
    if let Some(dir) = dump {
        let _ = std::fs::write(format!("{dir}/pack-{tick:06}.bin"), bytes);
    }
}

/// FL_TWITCH=<file>: every tick from FL_TWITCH_FROM to FL_TWITCH_TO, the
/// place and facing of the living soldiers who stood in the box
/// FL_TWITCH_BOX (x0,x1,z0,z1; the whole field without it) on the first of
/// those ticks, every FL_TWITCH_EVERY-th of them by index. The file: the
/// count n (u32); then per tick the tick (u32) and n records of x, z, yaw
/// (f32) and a mark of who he is (u32, from his regiment and his place in
/// it; 0 for a soldier who is dead or gone), so a record that another
/// soldier took in the death sweep reads as another soldier.
pub(super) fn twitch_dump(tick: u32, units: &Units) {
    struct Dump {
        file: std::io::BufWriter<std::fs::File>,
        from: u32,
        to: u32,
        every: usize,
        boxed: Option<[f32; 4]>,
        who: Vec<u32>,
    }
    static DUMP: std::sync::OnceLock<Option<std::sync::Mutex<Dump>>> = std::sync::OnceLock::new();
    let Some(dump) = DUMP.get_or_init(|| {
        let file = std::fs::File::create(std::env::var("FL_TWITCH").ok()?).ok()?;
        let boxed = std::env::var("FL_TWITCH_BOX").ok().and_then(|b| {
            let v: Vec<f32> = b.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            <[f32; 4]>::try_from(v).ok()
        });
        Some(std::sync::Mutex::new(Dump {
            file: std::io::BufWriter::new(file),
            from: crate::util::env_or("FL_TWITCH_FROM", 0u32),
            to: crate::util::env_or("FL_TWITCH_TO", u32::MAX),
            every: crate::util::env_or("FL_TWITCH_EVERY", 1usize).max(1),
            boxed,
            who: Vec::new(),
        }))
    }) else {
        return;
    };
    let Ok(mut d) = dump.lock() else { return };
    if tick < d.from || tick > d.to {
        return;
    }
    use std::io::Write;
    let mark = |i: usize| {
        let h = units.home[i];
        (units.group[i].wrapping_mul(0x9E37_79B1) ^ h.x.to_bits().rotate_left(13) ^ h.y.to_bits()) | 1
    };
    if tick == d.from {
        let boxed = d.boxed;
        let every = d.every;
        d.who = (0..units.pos.len())
            .filter(|&i| {
                let p = units.pos[i];
                i.is_multiple_of(every)
                    && units.death_t[i] == 0
                    && boxed.is_none_or(|b| p.x >= b[0] && p.x <= b[1] && p.z >= b[2] && p.z <= b[3])
            })
            .map(|i| i as u32)
            .collect();
        let n = d.who.len() as u32;
        let _ = d.file.write_all(&n.to_le_bytes());
    }
    let _ = d.file.write_all(&tick.to_le_bytes());
    let Dump { file, who, .. } = &mut *d;
    for &i in who.iter() {
        let i = i as usize;
        let live = i < units.pos.len() && units.death_t[i] == 0;
        let (p, yaw, id) = if live { (units.pos[i], units.yaw[i], mark(i)) } else { (Vec3::ZERO, 0.0, 0) };
        for v in [p.x, p.z, yaw] {
            let _ = file.write_all(&v.to_le_bytes());
        }
        let _ = file.write_all(&id.to_le_bytes());
    }
    if tick == d.to {
        let _ = d.file.flush();
    }
}
