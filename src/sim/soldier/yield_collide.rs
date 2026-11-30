//! The yield-and-collide contact of 2026-11-08 and 2026-11-09, for
//! comparison clips: FL_CONTACT=hard8 and FL_CONTACT=still2.
//!
//! A man's legs alone set his velocity (no spring, no grip, no stance, no
//! shared speed on his legs' velocity); his feet take back what his legs
//! do not want. After every man has stepped, the bodies are set apart by
//! position: each pass removes every overlap whole, each man of a pair
//! moving the other man's mass share of it, his corrections averaged over
//! the men he touches and multiplied by SET_APART_WEIGHT. Then the
//! collision: each man's actual move over the tick; for every pair still
//! overlapping and closing on those moves, he takes the other man's mass
//! share of the closing speed along the line between them, summed over his
//! pairs, added to his kept velocity. `hard8` is the contact of 2026-11-08
//! (eight passes, no brake). `still2` is the build of 2026-11-09 (two
//! passes and the still-man brake: a man's drive fades for the standing
//! men ahead of him by the old brake's band, never under the step pace).
//!
//! Both play on the old contact's rules everywhere else (`friction_contact`
//! is false under them): the body widths, the walking, the charge blow
//! moving its man by position in one tick, and none of the friction
//! contact's later rules.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use super::*;

/// FL_CONTACT=hard8 or FL_CONTACT=still2: the yield-and-collide contact.
#[inline]
pub(crate) fn yield_collide() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("FL_CONTACT").is_ok_and(|v| v == "hard8" || v == "still2"))
}
/// FL_CONTACT=still2: two passes and the still-man brake.
#[inline]
pub(crate) fn still_man() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("FL_CONTACT").is_ok_and(|v| v == "still2"))
}
/// The passes of the setting apart: eight under hard8, two under still2.
pub(crate) fn set_apart_passes() -> usize {
    if still_man() { 2 } else { 8 }
}
/// His feet (m/s^2): each tick they take back up to FEET x dt of the
/// velocity his legs do not want, the part across his drive and the
/// excess along it, with no memory.
const FEET: f32 = 7.0;
const SET_APART_WEIGHT: f32 = 1.5;
/// A neighbour is on his list of the tick's touching pairs when the two
/// would stand within the pair's body distance plus TOUCH_SLACK after each
/// steps a tick at his velocity of the tick's start (metres).
pub(super) const TOUCH_SLACK: f32 = 0.10;

/// One neighbour a man may touch this tick: his index, the pair's body
/// distance and the other man's share of the pair's mass, m_o / (m_i + m_o).
#[derive(Clone, Copy)]
pub(crate) struct Touch {
    pub b: u32,
    pub hard: f32,
    pub share: f32,
}

/// His velocity under the yield-and-collide contact: his legs toward his
/// drive at their acceleration, his feet taking back up to FEET x dt of
/// what his legs do not want (his velocity across his drive and the excess
/// along it), under the acceleration cap and his speed cap.
#[inline]
pub(super) fn legs_and_feet(desired: Vec2, v: Vec2, vmax: f32, dt: f32) -> Vec2 {
    let mut legs = (desired - v) * STEER_GAIN;
    let l2 = legs.length_squared();
    if l2 > LEG_ACCEL * LEG_ACCEL {
        legs *= LEG_ACCEL / l2.sqrt();
    }
    let want = desired.length();
    let unwanted = if want < 1e-6 {
        v
    } else {
        let d_hat = desired / want;
        v - d_hat * v.dot(d_hat).clamp(0.0, want)
    };
    let ul = unwanted.length();
    if ul > 1e-12 {
        let bleed = ul.min(FEET * dt);
        legs -= unwanted * (bleed / ul / dt);
    }
    let a2 = legs.length_squared();
    if a2 > MAX_ACCEL * MAX_ACCEL {
        legs *= MAX_ACCEL / a2.sqrt();
    }
    let mut new_v = v + legs * dt;
    let v2 = new_v.length_squared();
    if v2 > vmax * vmax {
        new_v *= vmax / v2.sqrt();
    }
    new_v
}

/// A move from `from` to `to` on the ground plane, clamped to the field,
/// sliding along impassable ground and stepped off blocked ground as his
/// own step is (`slide`).
#[inline]
fn ground_step(f: &Field, from: Vec2, to: Vec2) -> Vec2 {
    let Field { terrain, bounds_min, bounds_max, .. } = *f;
    let mut nx = to.x.clamp(bounds_min.x, bounds_max.x);
    let mut nz = to.y.clamp(bounds_min.y, bounds_max.y);
    let (px, pz) = (from.x, from.y);
    let r = terrain.body_radius();
    let step = Vec2::new(nx - px, nz - pz);
    if !terrain.body_free(nx, nz, r, step.x, step.y) {
        if terrain.body_free(nx, pz, r, step.x, 0.0) {
            nz = pz;
        } else if terrain.body_free(px, nz, r, 0.0, step.y) {
            nx = px;
        } else {
            nx = px;
            nz = pz;
        }
    }
    if r > 0.0 {
        let off = terrain.body_overlap(nx, nz, r);
        if off != Vec2::ZERO && !terrain.blocked_at(nx + off.x, nz + off.y) {
            nx = (nx + off.x).clamp(bounds_min.x, bounds_max.x);
            nz = (nz + off.y).clamp(bounds_min.y, bounds_max.y);
        }
    }
    Vec2::new(nx, nz)
}

/// The touching pairs of a run of men: all of them in man order, and for
/// each man the end of his run in them.
pub(crate) struct TouchRows<'a> {
    pub start: usize,
    pub touch: &'a [Touch],
    pub touch_end: &'a [u32],
}

impl TouchRows<'_> {
    #[inline]
    fn run(&self, j: usize) -> &[Touch] {
        let from = if j == 0 { 0 } else { self.touch_end[j - 1] } as usize;
        &self.touch[from..self.touch_end[j] as usize]
    }
}

/// Where each man of a chunk stands before the first pass, in both place
/// buffers: a man with a touching pair at his step from the tick's start
/// at his legs' velocity, unclamped (`q` only; the first pass writes his
/// `next`); any other man where the kernel set him down, in both, since no
/// pass moves him. Returns how many men of the chunk have a touching pair.
pub(crate) fn set_apart_start(f: &Field, rows: &TouchRows, vel: &[Vec3], pos: &[Vec3], q: &mut [Vec2], next: &mut [Vec2]) -> u32 {
    let mut listed = 0;
    for (j, (q, next)) in q.iter_mut().zip(next.iter_mut()).enumerate() {
        let i = rows.start + j;
        if rows.run(j).is_empty() {
            *q = pos[j].xz();
            *next = *q;
        } else {
            listed += 1;
            *q = f.pos_prev[i].xz() + vel[j].xz() * f.dt;
        }
    }
    listed
}

/// One pass of the setting apart, for one chunk: every man reads the
/// overlaps with the men of his touching pairs where the last pass left
/// everyone (`cur`), removes each whole, moving the other man's mass share
/// of it away from him, averages his corrections over the men he touches,
/// multiplies them by SET_APART_WEIGHT and steps by them on the ground
/// (`next`). The first pass steps from the tick's start, the rest from
/// where the last pass left him. A man touching nobody is skipped.
pub(crate) fn set_apart(f: &Field, rows: &TouchRows, first: bool, cur: &[Vec2], next: &mut [Vec2]) {
    for (j, n) in next.iter_mut().enumerate() {
        let run = rows.run(j);
        if run.is_empty() {
            continue;
        }
        let i = rows.start + j;
        let me = cur[i];
        let mut corr = Vec2::ZERO;
        let mut count = 0u32;
        for t in run {
            let dq = me - cur[t.b as usize];
            let l2 = dq.length_squared();
            let hard = t.hard;
            if l2 < hard * hard && l2 > 1e-12 {
                let l = l2.sqrt();
                corr += dq * ((hard - l) * t.share / l);
                count += 1;
            }
        }
        let from = if first { f.pos_prev[i].xz() } else { me };
        *n = if count == 0 && !first {
            me
        } else {
            let corr = corr * (SET_APART_WEIGHT / count.max(1) as f32);
            ground_step(f, from, me + corr)
        };
    }
}

/// The collision after the setting apart, for one chunk: each man's move
/// over the tick, from the tick's start to where the last pass left him;
/// for every pair still touching there and closing on those moves, he
/// takes the other man's mass share of the closing speed along the line
/// between them, summed over his pairs and added to his kept velocity.
/// Parting or sliding pairs give nothing. His position is set down on the
/// ground. Returns the chunk's men's pairs still overlapping there, each
/// counted from the man's side.
pub(crate) fn collide(f: &Field, rows: &TouchRows, cur: &[Vec2], vel: &mut [Vec3], pos: &mut [Vec3]) -> u32 {
    let inv_dt = 1.0 / f.dt;
    let mut overlapping = 0;
    for j in 0..vel.len() {
        let i = rows.start + j;
        let run = rows.run(j);
        if run.is_empty() {
            continue;
        }
        let me = cur[i];
        let u = (me - f.pos_prev[i].xz()) * inv_dt;
        let mut dv = Vec2::ZERO;
        for t in run {
            let b = t.b as usize;
            let dq = me - cur[b];
            let l2 = dq.length_squared();
            let hard = t.hard;
            if l2 < hard * hard && l2 > 1e-12 {
                overlapping += 1;
                let n = dq / l2.sqrt();
                let u_b = (cur[b] - f.pos_prev[b].xz()) * inv_dt;
                let c = (u_b - u).dot(n);
                if c > 0.0 {
                    dv += n * (c * t.share);
                }
            }
        }
        vel[j].x += dv.x;
        vel[j].z += dv.y;
        pos[j] = Vec3::new(
            me.x,
            f.terrain.height_at(me.x, me.y) + crate::unit_types::half_height(f.kind[i] as usize),
            me.y,
        );
    }
    overlapping
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A man walking as he wants feels nothing of his feet; a man thrown
    /// across his way loses FEET x dt of it a tick.
    #[test]
    fn the_feet_take_only_the_unwanted_speed() {
        let dt = 1.0 / 30.0;
        let v = legs_and_feet(Vec2::new(0.0, 2.0), Vec2::new(0.0, 2.0), 10.0, dt);
        assert!((v - Vec2::new(0.0, 2.0)).length() < 1e-6);
        let v = legs_and_feet(Vec2::ZERO, Vec2::new(5.0, 0.0), 10.0, dt);
        // The legs at LEG_ACCEL and the feet at FEET, both against him.
        assert!((v.x - (5.0 - (LEG_ACCEL + FEET) * dt)).abs() < 1e-5, "{v}");
    }
}
