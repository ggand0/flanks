// The pose pass (render_units_gpu.rs): after the build pass, one thread per
// drawn soldier of one kind poses him once into his kind's pose buffer, and
// every corner of his mesh reads it back (unit_instancing.wgsl). One
// dispatch per kind, with the kind's rig and pose buffer bound at group 3,
// its size from the build pass's count of the kind's pose slots.
#import bevy_render::globals::Globals
#import flanks::unit_pose::pose_write

// The instance record (render_units.rs InstanceData).
struct Record {
    pos_scale: vec4<f32>,
    color: vec4<f32>,
    anim: vec4<f32>,
    anim2: vec4<f32>,
};

// A value per kind is two vec4s, four kinds each: kind k is lane k & 3 of
// element k >> 2, for the 8 kinds the build has room for
// (render_units_gpu.rs MAX_KINDS).
struct Params {
    // Per kind: the first entry of its region in `pose_src`, pose slots
    // per soldier in its pose buffer, and the slots in its region.
    src_base: array<vec4<u32>, 2>,
    stride: array<vec4<u32>, 2>,
    cap: array<vec4<u32>, 2>,
    // Per kind, how a man drawn at the last level is posed
    // (unit_pose.wgsl `pose_write`).
    body: array<vec4<u32>, 2>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> records: array<Record>;
// Per pose slot, the record it poses, with the soldier's detail level in
// the top two bits (unit_build.wgsl `list_entry`).
@group(0) @binding(2) var<storage, read> pose_src: array<u32>;
// The build pass's counters (unit_build.wgsl `counts`): per kind, the pose
// slots taken from the front of its region by the near levels and from
// the back by the far levels.
@group(0) @binding(3) var<storage, read> counts: array<u32>;
@group(0) @binding(4) var<uniform> globals: Globals;
// x = the kind this dispatch poses.
@group(3) @binding(10) var<uniform> kind: vec4<u32>;

// As in unit_build.wgsl: 32 buckets, 32 caster lists and the ring count
// before the near slots, then 8 kinds and 32 buckets of 128 depth bins
// before the far ones.
const POSE_COUNTER: u32 = 97u;
const POSE_FAR_COUNTER: u32 = 105u + 32u * 128u;

@compute @workgroup_size(64)
fn pose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = kind.x;
    let near = counts[POSE_COUNTER + k];
    let far = counts[POSE_FAR_COUNTER + k];
    if gid.x >= near + far {
        return;
    }
    // The near slots, then the far ones from the back of the region.
    var slot = gid.x;
    if gid.x >= near {
        slot = params.cap[k >> 2u][k & 3u] - 1u - (gid.x - near);
    }
    let src = pose_src[params.src_base[k >> 2u][k & 3u] + slot];
    let r = records[src & 0x3fffffffu];
    pose_write(
        slot * params.stride[k >> 2u][k & 3u],
        r.pos_scale,
        r.color,
        r.anim,
        r.anim2,
        globals.time,
        src >> 30u,
        params.body[k >> 2u][k & 3u],
    );
}
