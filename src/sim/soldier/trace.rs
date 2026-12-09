//! FL_TRACE=<file>: a read-only per-soldier trace of one soldier's tick,
//! from his position at the tick's start to the move he made, for the
//! regiments in FL_TRACE_UNITS (comma list), ticks FL_TRACE_FROM to
//! FL_TRACE_TO, every FL_TRACE_STEP-th tick of them, every
//! FL_TRACE_EVERY-th soldier by index. It reads the tick's values and
//! writes nothing the sim reads.

use std::io::Write;

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use super::*;

struct Config {
    file: std::sync::Mutex<std::fs::File>,
    units: Vec<usize>,
    from: u32,
    to: u32,
    step: u32,
    every: usize,
}

fn config() -> Option<&'static Config> {
    static C: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let path = std::env::var("FL_TRACE").ok()?;
        let file = std::fs::File::create(&path).ok()?;
        let units = std::env::var("FL_TRACE_UNITS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|u| u.trim().parse().ok())
            .collect();
        let mut file = file;
        let _ = writeln!(
            file,
            "tick i gi kind px pz vx vz wishx wishz desx desz jam bjam still stood0 stood1 pose brace \
             melee joining committed way corrx corrz rawx rawz behx behz ahdx ahdz nbeh nahd deepbeh deepahd \
             tradex tradez imp0x imp0z imp1x imp1z cutx cutz footx footz vfx vfz legx legz damp sharex sharez \
             backx backz newvx newvz movex movez facex facez run press0 foe \
             pressx pressz leanx leanz heldx heldz may yaw sidex sidez stuck slack tired"
        );
        Some(Config {
            file: std::sync::Mutex::new(file),
            units,
            from: crate::util::env_or("FL_TRACE_FROM", 0u32),
            to: crate::util::env_or("FL_TRACE_TO", u32::MAX),
            step: crate::util::env_or("FL_TRACE_STEP", 1u32).max(1),
            every: crate::util::env_or("FL_TRACE_EVERY", 1usize).max(1),
        })
    })
    .as_ref()
}

/// Whether soldier `i` is traced on this tick: his regiment is listed, the
/// tick is in range and a multiple of FL_TRACE_STEP, and his index is a
/// multiple of FL_TRACE_EVERY.
#[inline]
pub(super) fn traced(f: &Field, i: usize) -> bool {
    match config() {
        None => false,
        Some(c) => {
            f.tick >= c.from
                && f.tick <= c.to
                && f.tick.is_multiple_of(c.step)
                && i.is_multiple_of(c.every)
                && c.units.contains(&(f.group[i] as usize))
        }
    }
}

/// What the trace keeps of one tick of one soldier.
#[derive(Default)]
pub(super) struct Rec {
    pub vel0: Vec2,
    pub imposed0: Vec2,
    pub stood0: bool,
    pub face: Vec2,
    pub corr_raw: Vec2,
    pub corr_behind: Vec2,
    pub corr_ahead: Vec2,
    pub n_behind: u32,
    pub n_ahead: u32,
    pub deep_behind: f32,
    pub deep_ahead: f32,
    pub brace: usize,
    pub desired_in: Vec2,
    pub cut: Vec2,
    pub foot: Vec2,
    pub v_feet: Vec2,
    pub legs: Vec2,
    pub damp: f32,
    pub share: Vec2,
    pub way: bool,
    /// The crowd's pressure (sim/pressure.rs): the ground the lean gave
    /// him this tick, the part of his wish the mass held, and the speed the
    /// bodies ahead left him and his slack (each 99 for none). The line
    /// ends with how far he has given up pressing (`Soldier::tired`).
    pub lean: Vec2,
    pub held: Vec2,
    pub may: f32,
    pub slack: f32,
}

/// At the tick's start, before `begin`: a record for a traced soldier,
/// None for any other.
#[inline]
pub(super) fn open(f: &Field, s: &Soldier) -> Option<Box<Rec>> {
    if !traced(f, s.i) {
        return None;
    }
    Some(record(s))
}

/// A traced soldier's record at the tick's start (`open`).
#[cold]
#[inline(never)]
fn record(s: &Soldier) -> Box<Rec> {
    let yaw = *s.yaw;
    Box::new(Rec {
        vel0: s.vel.xz(),
        imposed0: *s.imposed,
        stood0: *s.stood,
        face: Vec2::new(yaw.sin(), yaw.cos()),
        ..Rec::default()
    })
}

/// After `integrate`: one line for a traced soldier, whose record it
/// takes out of his step.
#[inline(always)]
pub(super) fn close(f: &Field, s: &Soldier, st: &mut Step) {
    if let Some(r) = st.tr.take() {
        write_line(f, s, st, &r);
    }
}

/// The line of `close`.
#[cold]
#[inline(never)]
fn write_line(f: &Field, s: &Soldier, st: &Step, r: &Rec) {
    let Some(c) = config() else { return };
    let p = st.p;
    let mv = st.walk.next - p;
    let line = format!(
        "{} {} {} {} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.3} {:.3} {:.3} {} {} {} {} {} {} {} {} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {:.5} {} {} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.5} {:.5} {:.3} {:.3} {} {:.4} {} {:.3} {:.3} {:.5} {:.5} {:.4} {:.4} {:.3} {:.4} {:.3} {:.3} {} {:.3} {:.3}\n",
        f.tick,
        s.i,
        st.gi,
        st.my_kind,
        p.x,
        p.y,
        r.vel0.x,
        r.vel0.y,
        st.walk.wish.x,
        st.walk.wish.y,
        r.desired_in.x,
        r.desired_in.y,
        st.walk.jam,
        st.walk.body_jam,
        st.scan.crowd_still,
        r.stood0 as u8,
        *s.stood as u8,
        pose_level(*s.pose),
        r.brace,
        st.fight.in_melee as u8,
        st.fight.joining as u8,
        st.fight.committed as u8,
        r.way as u8,
        st.scan.corr.x,
        st.scan.corr.y,
        r.corr_raw.x,
        r.corr_raw.y,
        r.corr_behind.x,
        r.corr_behind.y,
        r.corr_ahead.x,
        r.corr_ahead.y,
        r.n_behind,
        r.n_ahead,
        r.deep_behind,
        r.deep_ahead,
        st.scan.trade.x,
        st.scan.trade.y,
        r.imposed0.x,
        r.imposed0.y,
        s.imposed.x,
        s.imposed.y,
        r.cut.x,
        r.cut.y,
        r.foot.x,
        r.foot.y,
        r.v_feet.x,
        r.v_feet.y,
        r.legs.x,
        r.legs.y,
        r.damp,
        r.share.x,
        r.share.y,
        st.walk.trade.x,
        st.walk.trade.y,
        st.walk.new_v.x,
        st.walk.new_v.y,
        mv.x,
        mv.y,
        r.face.x,
        r.face.y,
        *s.run_in as u8,
        st.scan.press4[0],
        (st.foe.best_idx != u32::MAX) as u8,
        st.scan.press.x,
        st.scan.press.y,
        r.lean.x,
        r.lean.y,
        r.held.x,
        r.held.y,
        r.may,
        *s.yaw,
        st.walk.side.x,
        st.walk.side.y,
        *s.stuck,
        r.slack,
        s.tired.length(),
    );
    if let Ok(mut file) = c.file.lock() {
        let _ = file.write_all(line.as_bytes());
    }
}
