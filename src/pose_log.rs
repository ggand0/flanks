//! `FL_LOG_POSE=<file>`: a per-tick log of what the GPU holds for each
//! soldier, for measuring the drawn body. After the build and pose passes
//! (render_units_gpu.rs `run_unit_build_pass`) the frame copies the
//! smoothing state (`Smooth`), the instance records, the camera's draw
//! places, the build counters, the pose sources and the four pose buffers
//! into staging buffers; after the submit the read maps them, waits, and
//! writes one block per sim tick.
//! A debug tool for headless runs with `--shots`: the wait stalls the
//! renderer every frame. It reads GPU buffers only, so the sim is the same
//! with it on.
//!
//! Which soldiers: every living soldier the filter keeps whom the camera
//! drew at a level under SKEL_LODS this tick or within the last `RECENT`
//! ticks; the block's head counts every living soldier by team and kind.
//! (The held level does not pick them: a soldier never in view keeps
//! level 0, where his smoothing state starts.)
//! `FL_LOG_POSE_FROM=<tick>` starts the log at that tick;
//! `FL_LOG_POSE_BLUE_Z=<m>` keeps only the blue soldiers within that many
//! metres of z = 0 (orange all). `FL_LOG_POSE_SLOTS` caps the pose slots
//! read per kind (default 60000): a posed soldier past it is flagged
//! unread. The layout is written to `layout.txt` beside the log.

use std::io::Write;

use bevy::prelude::*;
use bevy::render::{
    Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    render_resource::*,
    renderer::RenderDevice,
};

use crate::render_units_gpu::{COUNTERS, GpuUnitBuffers, GpuUnitInput, SKEL_LODS, SMOOTH_BYTES, UnitAlloc};
use crate::unit_types::NUM_KINDS;

/// The log's path, read once; `None` logs nothing.
pub fn path() -> Option<&'static str> {
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| std::env::var("FL_LOG_POSE").ok().filter(|p| !p.is_empty())).as_deref()
}

/// The usage a buffer the log copies from needs: COPY_SRC with the log on.
pub fn copy_usage() -> BufferUsages {
    match path() {
        Some(_) => BufferUsages::COPY_SRC,
        None => BufferUsages::empty(),
    }
}

/// Ticks a soldier stays in the log after the camera last drew him at a
/// level under SKEL_LODS.
const RECENT: u32 = 50;
/// Bytes of one soldier record.
const RECORD_BYTES: usize = 48;
/// Bytes of one instance record (render_units.rs InstanceData).
const INSTANCE_BYTES: usize = 64;
/// The build counters (unit_build.wgsl): the near pose slots taken per
/// kind.
const POSE_COUNTER: usize = 49;
const NO_DRAW: u32 = 0xffff_ffff;

const LAYOUT: &str = "\
FL_LOG_POSE layout, little-endian, written by src/pose_log.rs.
The file is a run of tick blocks:
  head, 4 + 4 + 4 + 4 + 2*4*5*4 + 4 bytes:
    [u8; 4]  b\"PTCK\"
    u32      tick (BattleClock tick extracted with the frame's soldier snapshot)
    u32      n, living soldiers this tick (sim indices 0..n)
    u32      m, soldier records that follow
    u32[2][4][5]  per team (0 blue, 1 orange) and kind (0 knight, 1 man-at-arms,
             2 spearman, 3 archer), over every living soldier (no filter):
             [alive, logged this tick, drawn by the camera, drawn at level < 2,
              drawn and skeleton-posed (pose read)]
    u32      posed soldiers whose pose slot was past the read cap (unread)
  then m records of 48 bytes:
    0  u32  i, the sim's soldier index (the build pass's soldiers[i])
    4  f32  x, sim position this tick (the snapshot the build pass read)
    8  f32  y
    12 f32  z
    16 i16  walk * 1000 (m/s, Smooth.walk)
    18 i16  band * 10000 (Smooth.band)
    20 u16  step * 65535 (Smooth.step, 0..1)
    22 u16  step_w * 65535 (Smooth.step_w, 0..1)
    24 u8   step_clip (Smooth.step_clip; 0 left, 1 right, 2 forward, 3 back,
            4 half left, 5 half right)
    25 u8   held level (Smooth.lod & LOD_MASK) in the low 4 bits, the level the
            camera draws him at in the high 4 bits (15: not drawn)
    26 u8   flags: 1 skeleton-posed and drawn, pose read (the pelvis fields hold
            his pose); 2 drawn by the camera; 4 dying (death_t > 0); 8 posed by
            skeleton but the slot was past the read cap
    27 u8   team << 4 | kind
    28 u16  pelvis (joint 0, the root) origin y in his model space, as the pose
            pass packed it: raw IEEE half (pack_joint's org.y)
    30 u16  pelvis origin z, raw IEEE half
    32 i16  P_POS.w * 10000: the whole figure's vertical offset (m)
    34 i16  P_HIP.w * 30000: the stagger pitch's sin (cos = sqrt(1 - s^2))
    36 f32  his instance record's anim.z: the attack (0 none, a blow's digit * 2 +
            its progress, a shot from RANGED_BASE) or the cheer
    40 f32  anim2.w: the stagger 0..1, a block 1 + progress, a parry 2 + progress,
            a twitch 3 + side + what is left (unit_build.wgsl `build_soldier`)
    44 f32  anim.w: fx, the hit flash 0..1 or 1 + death progress
  Pelvis fields are 0 unless flag 1 is set; the record fields are this frame's
  only for a soldier the camera draws (flag 2).
The drawn pelvis above the record position, for a living man without the
death topple: y_rel = (org_y + half) * c - org_z * s - half + offset, with half
the kind's half height (unit_pose.wgsl `place`, the stagger turns him about
his soles); without a stagger (s = 0) y_rel = org_y + offset.
";

/// The tick, and each regiment's team, main world side, extracted.
#[derive(Resource, Default)]
struct PoseLogFrame {
    battle: bool,
    tick: u32,
    group_team: Vec<u8>,
}

/// The staging buffers of one buffer allocation.
struct Staging {
    smooth: Buffer,
    records: Buffer,
    draws: Buffer,
    counts: Buffer,
    pose_src: Buffer,
    poses: [Buffer; NUM_KINDS],
    /// Pose slots read per kind.
    slots: [u32; NUM_KINDS],
    /// The allocation they were made for: live capacity, pose capacity and
    /// stride per kind.
    key: (usize, [u32; NUM_KINDS], [u32; NUM_KINDS]),
    pose_src_base: [u32; NUM_KINDS],
    pose_stride: [u32; NUM_KINDS],
}

/// Render world side: the staging buffers, this frame's copy, the file.
#[derive(Resource)]
pub struct PoseLogGpu {
    staging: Option<Staging>,
    /// This frame's soldiers and tick, set in prepare.
    n: u32,
    tick: u32,
    due: bool,
    /// The copy is in this frame's commands.
    copied: bool,
    last_tick: Option<u32>,
    from: u32,
    blue_z: Option<f32>,
    slot_cap: u32,
    group_team: Vec<u8>,
    /// Per soldier index, the last tick the camera drew him at a level
    /// under SKEL_LODS.
    near_at: Vec<u32>,
    file: Option<std::io::BufWriter<std::fs::File>>,
    out: Vec<u8>,
    bytes: u64,
}

impl PoseLogGpu {
    /// Record the copies after the pose pass.
    pub(crate) fn copy(&mut self, encoder: &mut CommandEncoder, alloc: &UnitAlloc) {
        if !self.due {
            return;
        }
        let Some(st) = &self.staging else {
            return;
        };
        let n = self.n as u64;
        if n > 0 {
            encoder.copy_buffer_to_buffer(&alloc.smooth, 0, &st.smooth, 0, n * SMOOTH_BYTES as u64);
            encoder.copy_buffer_to_buffer(&alloc.records, 0, &st.records, 0, n * INSTANCE_BYTES as u64);
            encoder.copy_buffer_to_buffer(&alloc.draws, 0, &st.draws, 0, n * 12);
        }
        encoder.copy_buffer_to_buffer(&alloc.counts, 0, &st.counts, 0, (COUNTERS * 4) as u64);
        encoder.copy_buffer_to_buffer(&alloc.pose_src, 0, &st.pose_src, 0, st.pose_src.size());
        for k in 0..NUM_KINDS {
            let bytes = st.slots[k] as u64 * st.pose_stride[k] as u64 * 16;
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(&alloc.poses[k], 0, &st.poses[k], 0, bytes);
            }
        }
        self.copied = true;
    }
}

fn staging(device: &RenderDevice, label: &str, bytes: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn extract_pose_log(
    mut frame: ResMut<PoseLogFrame>,
    clock: Extract<Option<Res<crate::game_state::BattleClock>>>,
    state: Extract<Option<Res<State<crate::game_state::GameState>>>>,
    groups: Extract<Option<Res<crate::orders::Groups>>>,
) {
    frame.battle = state.as_ref().is_some_and(|s| *s.get() == crate::game_state::GameState::Battle);
    frame.tick = clock.as_ref().map_or(0, |c| c.tick);
    frame.group_team.clear();
    if let Some(groups) = groups.as_ref() {
        frame.group_team.extend(groups.list.iter().map(|g| g.team));
    }
}

/// Make the staging buffers for the current allocation and mark the frame
/// due when it shows a new tick.
fn prepare_pose_log(
    mut log: ResMut<PoseLogGpu>,
    frame: Res<PoseLogFrame>,
    buffers: Res<GpuUnitBuffers>,
    input: Res<GpuUnitInput>,
    device: Res<RenderDevice>,
) {
    log.due = false;
    let Some(alloc) = &buffers.alloc else {
        return;
    };
    if !frame.battle || frame.tick < log.from || log.last_tick == Some(frame.tick) || input.n == 0 {
        return;
    }
    let key = (alloc.live_cap, alloc.pose_cap, alloc.pose_stride);
    if log.staging.as_ref().is_none_or(|s| s.key != key) {
        let slots: [u32; NUM_KINDS] = std::array::from_fn(|k| alloc.pose_cap[k].min(log.slot_cap));
        let sources: u64 = (alloc.pose_src_base[NUM_KINDS - 1] + alloc.pose_cap[NUM_KINDS - 1]) as u64 * 4;
        log.staging = Some(Staging {
            smooth: staging(&device, "pose log smoothing", (alloc.live_cap * SMOOTH_BYTES) as u64),
            records: staging(&device, "pose log records", (alloc.live_cap * INSTANCE_BYTES) as u64),
            draws: staging(&device, "pose log draws", alloc.live_cap as u64 * 12),
            counts: staging(&device, "pose log counts", (COUNTERS * 4) as u64),
            pose_src: staging(&device, "pose log sources", sources),
            poses: std::array::from_fn(|k| {
                staging(&device, "pose log poses", slots[k] as u64 * alloc.pose_stride[k] as u64 * 16)
            }),
            slots,
            key,
            pose_src_base: alloc.pose_src_base,
            pose_stride: alloc.pose_stride,
        });
        info!("FL_LOG_POSE: staging for {} soldiers, pose slots read per kind {slots:?}", alloc.live_cap);
    }
    log.n = input.n.min(alloc.live_cap as u32);
    log.tick = frame.tick;
    log.group_team.clone_from(&frame.group_team);
    log.due = true;
}

/// The pose slot of joint 0 for a kind of this pose stride, if the kind
/// has a skeleton (render_units_gpu.rs `prepare_gpu_units`).
fn skel_slot(stride: u32) -> Option<u32> {
    let j = crate::unit_meshes::SKEL_JOINTS as u32;
    match stride {
        s if s == 17 + j || s == 46 + j => Some(s - j),
        _ => None,
    }
}

fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn float(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// After the submit: map the copies, wait, write the tick's block.
fn read_pose_log(mut log: ResMut<PoseLogGpu>, input: Res<GpuUnitInput>, device: Res<RenderDevice>) {
    if !log.copied {
        return;
    }
    log.copied = false;
    let log = &mut *log;
    let Some(st) = &log.staging else {
        return;
    };
    let n = log.n as usize;
    let mut slices = vec![
        st.smooth.slice(..),
        st.records.slice(..),
        st.draws.slice(..),
        st.counts.slice(..),
        st.pose_src.slice(..),
    ];
    for k in 0..NUM_KINDS {
        slices.push(st.poses[k].slice(..));
    }
    let (tx, rx) = std::sync::mpsc::channel();
    for (k, slice) in slices.iter().enumerate() {
        let tx = tx.clone();
        device.map_buffer(slice, MapMode::Read, move |r| {
            let _ = tx.send((k, r.is_ok()));
        });
    }
    drop(tx);
    if let Err(e) = device.poll(wgpu::PollType::wait_indefinitely()) {
        error!("FL_LOG_POSE: the GPU wait failed: {e:?}");
        return;
    }
    let ok = rx.iter().filter(|(_, ok)| *ok).count() == slices.len();
    if !ok {
        error!("FL_LOG_POSE: a staging buffer did not map");
        for b in [&st.smooth, &st.records, &st.draws, &st.counts, &st.pose_src].into_iter().chain(st.poses.iter()) {
            b.unmap();
        }
        return;
    }
    {
        let smooth = slices[0].get_mapped_range();
        let instances = slices[1].get_mapped_range();
        let draws = slices[2].get_mapped_range();
        let counts = slices[3].get_mapped_range();
        let sources = slices[4].get_mapped_range();
        let poses: Vec<_> = (0..NUM_KINDS).map(|k| slices[5 + k].get_mapped_range()).collect();
        let near: [u32; NUM_KINDS] = std::array::from_fn(|k| word(&counts, (POSE_COUNTER + k) * 4));
        if log.near_at.len() < n {
            log.near_at.resize(n, u32::MAX);
        }
        let mut summary = [[[0u32; 5]; NUM_KINDS]; 2];
        let mut unread = 0u32;
        let mut m = 0u32;
        log.out.clear();
        let tick = log.tick;
        for i in 0..n.min(input.records.len()) {
            let rec = &input.records[i];
            let kind = (rec.a & 0x7f) as usize;
            if kind >= NUM_KINDS {
                continue;
            }
            let group = (rec.b & 0x00ff_ffff) as usize;
            let team = log.group_team.get(group).copied().unwrap_or(0).min(1) as usize;
            let dying = rec.b >> 24 != 0;
            let sm = &smooth[i * SMOOTH_BYTES..(i + 1) * SMOOTH_BYTES];
            let held = word(sm, 16) & 0xff;
            let d = word(&draws, i * 12);
            let entry = word(&draws, i * 12 + 8);
            let drawn = d != NO_DRAW;
            let draw_lod = if drawn { entry >> 30 } else { 15 };
            let mut flags = 0u8;
            let mut pelvis = [0u16; 2];
            let mut offset = 0f32;
            let mut stagger = 0f32;
            if drawn {
                flags |= 2;
                let slot = entry & 0x1fff_ffff;
                let src = word(&sources, (st.pose_src_base[kind] + slot) as usize * 4);
                if ((src >> 30) as usize) < SKEL_LODS
                    && slot < near[kind]
                    && let Some(js) = skel_slot(st.pose_stride[kind])
                {
                    if slot < st.slots[kind] {
                        flags |= 1;
                        let base = (slot * st.pose_stride[kind]) as usize * 16;
                        let p = &poses[kind];
                        offset = float(p, base + 12);
                        stagger = float(p, base + 3 * 16 + 12);
                        let j = base + js as usize * 16;
                        pelvis = [(word(p, j + 8) >> 16) as u16, (word(p, j + 12) & 0xffff) as u16];
                    } else {
                        flags |= 8;
                        unread += 1;
                    }
                }
            }
            if dying {
                flags |= 4;
            }
            let s = &mut summary[team][kind];
            s[0] += 1;
            if (drawn && (draw_lod as usize) < SKEL_LODS) || flags & 1 != 0 {
                log.near_at[i] = tick;
            }
            if drawn {
                s[2] += 1;
                if (draw_lod as usize) < SKEL_LODS {
                    s[3] += 1;
                }
            }
            if flags & 1 != 0 {
                s[4] += 1;
            }
            let z = rec.pos[2];
            let kept = team == 1 || log.blue_z.is_none_or(|r| z.abs() <= r);
            let recent = log.near_at[i] != u32::MAX && tick.wrapping_sub(log.near_at[i]) <= RECENT;
            if !kept || !recent {
                continue;
            }
            s[1] += 1;
            m += 1;
            let o = &mut log.out;
            o.extend_from_slice(&(i as u32).to_le_bytes());
            for v in rec.pos {
                o.extend_from_slice(&v.to_le_bytes());
            }
            let q16 = |v: f32, k: f32| ((v * k).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes();
            let u16q = |v: f32| ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes();
            o.extend_from_slice(&q16(float(sm, 0), 1000.0));
            o.extend_from_slice(&q16(float(sm, 4), 10000.0));
            o.extend_from_slice(&u16q(float(sm, 48)));
            o.extend_from_slice(&u16q(float(sm, 56)));
            o.push(word(sm, 52).min(255) as u8);
            o.push((held.min(15) | draw_lod.min(15) << 4) as u8);
            o.push(flags);
            o.push(((team as u8) << 4) | kind as u8);
            o.extend_from_slice(&pelvis[0].to_le_bytes());
            o.extend_from_slice(&pelvis[1].to_le_bytes());
            o.extend_from_slice(&q16(offset, 10000.0));
            o.extend_from_slice(&q16(stagger, 30000.0));
            let inst = &instances[i * INSTANCE_BYTES..(i + 1) * INSTANCE_BYTES];
            o.extend_from_slice(&inst[40..44]);
            o.extend_from_slice(&inst[60..64]);
            o.extend_from_slice(&inst[44..48]);
        }
        debug_assert_eq!(log.out.len(), m as usize * RECORD_BYTES);
        let mut head = Vec::with_capacity(16 + 2 * NUM_KINDS * 5 * 4 + 4);
        head.extend_from_slice(b"PTCK");
        head.extend_from_slice(&tick.to_le_bytes());
        head.extend_from_slice(&(n as u32).to_le_bytes());
        head.extend_from_slice(&m.to_le_bytes());
        for team in &summary {
            for kind in team {
                for v in kind {
                    head.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        head.extend_from_slice(&unread.to_le_bytes());
        if let Some(file) = &mut log.file {
            let written = file.write_all(&head).and_then(|_| file.write_all(&log.out)).and_then(|_| file.flush());
            if let Err(e) = written {
                error!("FL_LOG_POSE: cannot write: {e}");
                log.file = None;
            }
        }
        log.bytes += (head.len() + log.out.len()) as u64;
        if tick.is_multiple_of(150) {
            let posed: u32 = summary.iter().flatten().map(|s| s[4]).sum();
            info!(
                "FL_LOG_POSE: tick {tick}, {n} living, {m} logged, {posed} skeleton-posed and drawn, {unread} unread, {:.1} MB so far",
                log.bytes as f64 / 1e6
            );
        }
        log.last_tick = Some(tick);
        drop(poses);
    }
    for b in [&st.smooth, &st.records, &st.draws, &st.counts, &st.pose_src].into_iter().chain(st.poses.iter()) {
        b.unmap();
    }
}

fn init_pose_log(mut commands: Commands) {
    let Some(path) = path() else {
        return;
    };
    let path = std::path::Path::new(path);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
        if let Err(e) = std::fs::write(dir.join("layout.txt"), LAYOUT) {
            error!("FL_LOG_POSE: cannot write the layout: {e}");
        }
    }
    let file = match std::fs::File::create(path) {
        Ok(f) => Some(std::io::BufWriter::with_capacity(1 << 22, f)),
        Err(e) => {
            error!("FL_LOG_POSE: cannot create {}: {e}", path.display());
            None
        }
    };
    let from = crate::util::env_or("FL_LOG_POSE_FROM", 0_u32);
    let blue_z = std::env::var("FL_LOG_POSE_BLUE_Z").ok().and_then(|v| v.parse().ok());
    let slot_cap = crate::util::env_or("FL_LOG_POSE_SLOTS", 60_000_u32);
    info!("FL_LOG_POSE: logging to {} from tick {from}, blue within {blue_z:?} m of z = 0", path.display());
    commands.insert_resource(PoseLogGpu {
        staging: None,
        n: 0,
        tick: 0,
        due: false,
        copied: false,
        last_tick: None,
        from,
        blue_z,
        slot_cap,
        group_team: Vec::new(),
        near_at: Vec::new(),
        file,
        out: Vec::new(),
        bytes: 0,
    });
}

/// With `FL_LOG_POSE` set: the log. Without it, nothing.
pub struct PoseLogPlugin;

impl Plugin for PoseLogPlugin {
    fn build(&self, app: &mut App) {
        if path().is_none() {
            return;
        }
        app.sub_app_mut(RenderApp)
            .init_resource::<PoseLogFrame>()
            .add_systems(bevy::render::RenderStartup, init_pose_log)
            .add_systems(ExtractSchedule, extract_pose_log)
            .add_systems(
                Render,
                (
                    prepare_pose_log
                        .in_set(RenderSystems::PrepareResources)
                        .after(crate::render_units_gpu::prepare_gpu_units),
                    read_pose_log.in_set(RenderSystems::Cleanup),
                ),
            );
    }
}
