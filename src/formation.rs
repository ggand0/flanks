//! Rigid regiment formations: a slot generator writing into the existing
//! `units.home` column. A regiment
//! order stays ONE point; formations only change the per-unit offset from
//! it — the movement hot path is untouched.
//!
//! Shapes: `Rect` (rank-and-file grid with facing, the default) and `Blob`
//! (the pre-formations look: spawn-captured or regenerated loose cluster —
//! kept for low-morale levies later and for the FL_TEST_* geometry).
//! Spacing modes: Normal, Loose (missile dispersion later), Wall
//! (shieldwall for sword kinds, spearwall for spears: tight files),
//! Open (columns with lanes between them while a friend passes through;
//! the officer's order, never the player's).
//!
//! Slots are recomputed on EVENTS (new order, mode toggle, rally, close
//! ranks), never per tick: `reform` on `GroupData` requests it, and
//! `apply_reforms` runs before the sim step so fresh offsets take effect
//! the tick they were asked for.

use bevy::prelude::*;

use crate::orders::{GroupData, Groups};
use crate::units::{Units, hash01};

/// Slot pitch inside a regiment block in normal order, every kind's
/// default (per-mode multipliers below).
pub const BASE_SPACING: f32 = 1.4;

/// A kind's slot pitch in normal order: how far apart its men stand.
/// FL_GAP=k,m,s,a sets it per kind in metres (knights, men-at-arms,
/// spearmen, bowmen). Never under the separation rest distance at ease
/// (sim/soldier/body.rs `sep_ease`): the physics pushes closer slots apart.
pub fn gap(kind: u8) -> f32 {
    static GAPS: std::sync::OnceLock<[f32; crate::unit_types::NUM_KINDS]> =
        std::sync::OnceLock::new();
    GAPS.get_or_init(|| {
        let mut gaps = [BASE_SPACING; crate::unit_types::NUM_KINDS];
        if let Ok(v) = std::env::var("FL_GAP") {
            let parsed: Vec<f32> = v.split(',').filter_map(|t| t.trim().parse().ok()).collect();
            match <[f32; crate::unit_types::NUM_KINDS]>::try_from(parsed) {
                Ok(given) => {
                    let floor = crate::sim::soldier::sep_ease();
                    if given.iter().any(|g| *g < floor) {
                        warn!("FL_GAP: a gap under {floor} m cannot be held, raised to it");
                    }
                    gaps = given.map(|g| g.clamp(floor, 6.0));
                }
                Err(_) => warn!(
                    "FL_GAP wants {} comma-separated numbers",
                    crate::unit_types::NUM_KINDS
                ),
            }
        }
        gaps
    })[kind as usize]
}

/// The widest normal-order pitch of any kind: army layouts size every
/// block's ground with it.
pub fn widest_gap() -> f32 {
    (0..crate::unit_types::NUM_KINDS as u8).map(gap).fold(0.0, f32::max)
}
/// Files-to-ranks bias of the default block (~2.2:1, wider than deep).
const DEFAULT_ASPECT: f32 = 2.2;
/// Close ranks when this fraction of the last-formed strength has fallen
/// (and at least 8 men, so skirmish dribble doesn't churn the grid).
const CLOSE_RANKS_FRAC: f32 = 0.06;
/// Ticks between close-ranks checks per regiment (staggered by index).
/// Nobody dresses while engaged: the fight owns the block until the
/// melee ends and the regiment re-forms.
const CLOSE_RANKS_PERIOD: u32 = 90;

/// Formation shape of a regiment.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum FormShape {
    /// Rank-and-file grid with facing — the default battle formation.
    Rect,
    /// Loose cluster: spawn-captured offsets (test geometry) or a
    /// regenerated jittered disc (B toggle). Facing is meaningless.
    Blob,
}

/// A regiment coming onto a lane (town_layout.rs `Lane`) fills its run
/// from the far end as its men arrive: `fill_lane_slots`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LaneFill {
    /// Ordered onto the lane; its slots are not written yet.
    Fresh,
    /// The men (unit indices) still on their way to the lane, each holding
    /// a place another arrival may take over.
    Pending(Vec<u32>),
}

/// Slot density of a Rect formation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum FormSpacing {
    Normal,
    /// Open order: spread against missiles (arrows later), weak in melee.
    Loose,
    /// Shieldwall (sword kinds) / spearwall (spears): tight files, braced.
    Wall,
    /// Groups of files shoulder to shoulder with a lane between groups,
    /// across the block's frontage, the men stacked front to back in each
    /// file, so a friendly regiment can walk through the lanes
    /// (`OpenOrder`, sim/job.rs `open_for_passers`). The spacing to go
    /// back to is `GroupData::close_to`.
    Open,
}

/// The most files a group of the open order stands.
const OPEN_FILES_MAX: u8 = 4;
/// Free ground the open order leaves before a block in front or behind
/// (metres).
const OPEN_ROOM_MARGIN: f32 = 3.0;
/// Ground further than this counts as all the room there is (metres).
pub const OPEN_ROOM_MAX: f32 = 60.0;

/// How an open regiment stands: `files` files to a group, the men of a
/// group `sep` apart (their spring rest), the groups `pitch` apart from
/// the first man of one to the first of the next, the block grown
/// `front` metres ahead of its closed front and `back` behind its closed
/// rear (negative when it stands shorter), and the anchor it had closed.
#[derive(Clone, Copy, Default)]
pub struct OpenOrder {
    pub files: u8,
    pub sep: f32,
    pub pitch: f32,
    /// The lanes run across the facing, not along it: for a friend
    /// crossing the block from the side. The groups are then groups of
    /// ranks, each rank keeps the closed frontage, and the block grows
    /// deeper as it does for lanes along the facing.
    pub across: bool,
    /// Metres grown past the closed front and behind the closed rear,
    /// negative when the block stands shorter.
    pub front: f32,
    pub back: f32,
    pub closed_anchor: Vec2,
}

impl OpenOrder {
    /// How far the anchor stands ahead of the closed one: half the
    /// difference between the growth in front and behind.
    pub fn shift(&self) -> f32 {
        0.5 * (self.front - self.back)
    }
}

impl FormSpacing {
    /// (lateral, depth) slot pitch of a kind in meters. Wall matches the
    /// tightened separation rest distance (sim/soldier/contact.rs WALL_SEP_RADIUS):
    /// slots the physics refuses to hold are lies.
    pub fn pitch(self, kind: u8) -> Vec2 {
        match self {
            FormSpacing::Normal => Vec2::splat(gap(kind)),
            FormSpacing::Loose => Vec2::splat(gap(kind) * 1.9),
            FormSpacing::Wall => Vec2::new(1.05, 1.15),
            FormSpacing::Open => Vec2::splat(gap(kind)),
        }
    }
}

/// The slot pitch of a regiment on a lane (the wall's walk). In normal
/// order its files are the rest distance of two men at ease
/// (sim/soldier/body.rs `sep_ease`) apart, the closest two standing men
/// keep without pushing each other, and every other rank stands shifted
/// half a file (`lane_stagger`), so a man stands between the two men
/// ahead of him and the ranks come closer: the depth at which those two
/// are at the rest distance from him too. The 6 m walk holds six such
/// ranks, against five standing straight behind each other; the other
/// spacings keep their own pitch, unshifted.
pub fn lane_pitch(spacing: FormSpacing, kind: u8) -> Vec2 {
    match spacing {
        FormSpacing::Normal => {
            let sep = crate::sim::soldier::sep_ease();
            Vec2::new(sep, (sep * sep - 0.25 * sep * sep).sqrt())
        }
        _ => spacing.pitch(kind),
    }
}

/// How far every other rank of a lane's block stands shifted along the
/// rank (`lane_pitch`): half a file in normal order, none in the others.
pub fn lane_stagger(spacing: FormSpacing, kind: u8) -> f32 {
    match spacing {
        FormSpacing::Normal => 0.5 * lane_pitch(spacing, kind).x,
        _ => 0.0,
    }
}

/// A regiment's spots on the wall's walk (orders.rs `take_spots`): where
/// its men stand there, which need be no rectangle, since a regiment laid
/// behind or beside others takes the spots they leave free.
#[derive(Clone, Debug, PartialEq)]
pub struct WalkSpots {
    /// The point the spots are measured from: the regiment's point (its
    /// order's, or its anchor without one) when its men take them.
    pub at: Vec2,
    /// Each spot's offset from `at`, in the order taken: the front row
    /// first, each row's from the middle of its stretch outward. A
    /// regiment that loses men closes up onto the first of them.
    pub offs: Vec<Vec2>,
    /// The lane's measure (town_layout.rs `lane_u`) of the middle of the
    /// spots' file 0: file k's middle is k file pitches on, and each row's
    /// spots stand a quarter of a file either side of their file's middle.
    pub file_u0: f32,
    /// The spacing the spots are laid at.
    pub spacing: FormSpacing,
    /// The files and the rows the spots span.
    pub files: u32,
    pub rows: u32,
}

impl WalkSpots {
    pub fn new(at: Vec2, offs: Vec<Vec2>, file_u0: f32, spacing: FormSpacing, kind: u8) -> Self {
        let mut w = Self { at, offs, file_u0, spacing, files: 0, rows: 0 };
        w.span(kind);
        w
    }

    /// The spots as world points.
    pub fn points(&self) -> impl Iterator<Item = Vec2> + '_ {
        self.offs.iter().map(|&o| self.at + o)
    }

    /// The file a spot at offset `off` stands in.
    pub fn file_of(&self, off: Vec2, pitch_x: f32) -> i32 {
        ((crate::town_layout::lane_u(self.at.x + off.x) - self.file_u0) / pitch_x).round() as i32
    }

    /// The stretch along the walk (the lane's measure) of its outer spots.
    pub fn stretch(&self) -> (f32, f32) {
        self.points().map(|p| crate::town_layout::lane_u(p.x)).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), u| (a.min(u), b.max(u)))
    }

    /// Counts the files and rows the spots span.
    fn span(&mut self, kind: u8) {
        let pitch = lane_pitch(self.spacing, kind);
        let (mut f0, mut f1, mut y0, mut y1) = (i32::MAX, i32::MIN, f32::INFINITY, f32::NEG_INFINITY);
        for &o in &self.offs {
            let f = self.file_of(o, pitch.x);
            (f0, f1, y0, y1) = (f0.min(f), f1.max(f), y0.min(o.y), y1.max(o.y));
        }
        if self.offs.is_empty() {
            (self.files, self.rows) = (0, 0);
        } else {
            self.files = (f1 - f0 + 1) as u32;
            self.rows = ((y1 - y0) / pitch.y).round() as u32 + 1;
        }
    }

    /// Measured from `at` from now on; every spot stays where it is.
    pub fn rebase(&mut self, at: Vec2) -> Vec2 {
        let d = self.at - at;
        if d != Vec2::ZERO {
            for o in &mut self.offs {
                *o += d;
            }
            self.at = at;
        }
        d
    }

    /// Its first `n` spots: a regiment of `n` men closes up onto its
    /// frontmost spots.
    pub fn close_up(&mut self, n: usize, kind: u8) {
        if n < self.offs.len() {
            self.offs.truncate(n);
            self.span(kind);
        }
    }
}

/// The yaw of a block facing out over the wall (town_layout.rs
/// `Lane::facing`).
pub fn walk_facing() -> f32 {
    facing_of(Vec2::Y)
}

/// A regiment's spots on the walk where its men stand in them: its block
/// is the lane's, a closed block facing out over the wall, at the spacing
/// the spots were laid at.
pub fn walk_of(gd: &GroupData) -> Option<&WalkSpots> {
    let w = gd.lane.walk.as_ref()?;
    (gd.lane.active && gd.shape == FormShape::Rect && gd.spacing == w.spacing && (gd.facing - walk_facing()).abs() < 1e-3).then_some(w)
}

/// A regiment's rank shift as it stands (`lane_stagger`): none off a lane.
pub fn stagger_of(gd: &GroupData) -> f32 {
    if gd.lane.active { lane_stagger(gd.spacing, gd.kind) } else { 0.0 }
}

/// A regiment's slot pitch as it stands: its spacing's, or the lane's
/// while its block is on a lane (`GroupData::lane`).
pub fn pitch_of(gd: &GroupData) -> Vec2 {
    if gd.lane.active { lane_pitch(gd.spacing, gd.kind) } else { gd.spacing.pitch(gd.kind) }
}

/// The groups the open order `o` lays: for lanes along the facing, the
/// groups of files that cover the closed frontage of `files` files at
/// `closed` spacing within half a group pitch, never more files than
/// men; for lanes across it, the closed ranks in groups of `o.files`.
pub(crate) fn open_groups(files: usize, n: usize, closed: FormSpacing, kind: u8, o: &OpenOrder) -> usize {
    let a = o.files.max(1) as usize;
    if o.across {
        return n.max(1).div_ceil(files.max(1)).div_ceil(a);
    }
    let width = (files.max(1) - 1) as f32 * closed.pitch(kind).x;
    ((width / o.pitch).round() as usize + 1).clamp(1, n.max(1).div_ceil(a))
}

/// Each line's offset from the block's middle along the open order's
/// span: a file's lateral offset, or a rank's forward offset for lanes
/// across the facing. Lines of a group `sep` apart, groups `pitch`
/// apart; `lines` of them, centred.
pub(crate) fn open_lane_offsets(groups: usize, lines: usize, o: &OpenOrder) -> Vec<f32> {
    let a = o.files.max(1) as usize;
    let lines = lines.clamp(1, groups * a);
    let at = |f: usize| (f / a) as f32 * o.pitch + (f % a) as f32 * o.sep;
    let mid = 0.5 * at(lines - 1);
    (0..lines).map(|f| at(f) - mid).collect()
}

/// The lines of an open order: its files, or its ranks for lanes across
/// the facing (one line per closed rank, each keeping the closed
/// frontage).
pub(crate) fn open_lines(files: usize, n: usize, groups: usize, o: &OpenOrder) -> usize {
    let a = o.files.max(1) as usize;
    let lines = if o.across { n.max(1).div_ceil(files.max(1)) } else { groups * a };
    lines.clamp(1, n.max(1))
}

/// A Rect regiment's grid as it stands: files, ranks and slot pitch. In
/// the open order the lines of every group (files, or ranks for lanes
/// across the facing) and the mean pitch along the span, so the block's
/// extent comes out right. Every reader of the block's extent goes
/// through here.
pub fn grid(gd: &GroupData) -> (usize, usize, Vec2) {
    let n = gd.count.max(1);
    let files = (gd.files.max(1) as usize).min(n);
    if let Some(w) = walk_of(gd) {
        return (w.files.max(1) as usize, w.rows.max(1) as usize, pitch_of(gd));
    }
    if gd.spacing != FormSpacing::Open {
        return (files, n.div_ceil(files), pitch_of(gd));
    }
    let groups = open_groups(files, n, gd.close_to, gd.kind, &gd.open);
    let lines = open_lines(files, n, groups, &gd.open);
    let at = open_lane_offsets(groups, lines, &gd.open);
    let span = at.last().copied().unwrap_or(0.0) - at[0];
    let mean = if lines > 1 { span / (lines - 1) as f32 } else { 0.0 };
    let closed = gd.spacing.pitch(gd.kind);
    if gd.open.across {
        (files, lines, Vec2::new(closed.x, mean))
    } else {
        (lines, n.div_ceil(lines), Vec2::new(mean, closed.y))
    }
}

/// The open order a holding regiment takes to let a friend through
/// (sim/job.rs `open_for_passers`), with `room_front` and `room_back`
/// metres of free ground before its closed front and behind its closed
/// rear. Lanes `across` the facing, for a friend coming from the side,
/// are the ranks in groups at the same pitch, each rank keeping the
/// closed frontage, so the block grows deeper either way. Its men stand at their spring rest at their present width (the
/// ready stance's when `ready`), the lane the air for two men at ease
/// abreast (a lane narrower than two men abreast slows a pass
/// steeply). It takes the fewest files to a group whose
/// added depth fits the room on both sides together, less a margin on
/// each; None when no layout fits, and the regiment stays closed. A
/// layout of a single group leaves no lane, so it is no open order and is
/// never taken. The added depth goes to the two sides in proportion to
/// their room, so the block backs up only into free ground.
pub fn choose_open(gd: &GroupData, ready: bool, across: bool, room_front: f32, room_back: f32) -> Option<OpenOrder> {
    let front = (room_front - OPEN_ROOM_MARGIN).max(0.0);
    let back = (room_back - OPEN_ROOM_MARGIN).max(0.0);
    let layout = open_layouts(gd, ready, across);
    let (mut o, added) = (1..=OPEN_FILES_MAX).filter_map(layout).find(|&(_, added)| added <= front + back)?;
    let share = if added > 0.0 && front + back > 0.0 { front / (front + back) } else { 0.5 };
    o.front = added * share;
    o.back = added - o.front;
    o.closed_anchor = gd.anchor;
    Some(o)
}

/// The least depth any open layout adds to the block (metres): what
/// `choose_open` needs on both sides together, past the margins, to open
/// at all. None when no layout leaves a lane.
pub fn least_open_growth(gd: &GroupData, ready: bool, across: bool) -> Option<f32> {
    let layout = open_layouts(gd, ready, across);
    (1..=OPEN_FILES_MAX).filter_map(layout).map(|(_, added)| added).reduce(f32::min)
}

/// The open layout of `a` files to a group for `gd` (`choose_open`), with
/// the depth it adds to the closed block; its growth on each side and its
/// closed anchor still unset. None when it comes to a single group: the
/// lanes are the gaps between groups, and one group has none. None for a
/// regiment on the wall's walk: the walk's rows are all the ground it has.
fn open_layouts(gd: &GroupData, ready: bool, across: bool) -> impl Fn(u8) -> Option<(OpenOrder, f32)> {
    let on_lane = gd.lane.active;
    let n = gd.count.max(1);
    let files = (gd.files.max(1) as usize).min(n);
    let closed = gd.chosen_spacing();
    let width = &crate::sim::soldier::widths()[if ready { 3 } else { 0 }];
    let ease = &crate::sim::soldier::widths()[0];
    let shut = (n.div_ceil(files) - 1) as f32 * closed.pitch(gd.kind).y;
    let kind = gd.kind;
    move |a: u8| {
        if on_lane {
            return None;
        }
        let o = OpenOrder {
            files: a,
            sep: width.sep,
            pitch: (a - 1) as f32 * width.sep + width.body + 2.0 * ease.body,
            across,
            ..OpenOrder::default()
        };
        let groups = open_groups(files, n, closed, kind, &o);
        if groups < 2 {
            return None;
        }
        let lines = open_lines(files, n, groups, &o);
        let depth = if across {
            // The ranks at their lane offsets.
            let at = open_lane_offsets(groups, lines, &o);
            at.last().copied().unwrap_or(0.0) - at[0]
        } else {
            (n.div_ceil(lines) - 1) as f32 * gap(kind)
        };
        Some((o, depth - shut))
    }
}

/// Where an open regiment's closed block is centred: its centroid less
/// the anchor's shift along the facing.
pub fn closed_centre(gd: &GroupData) -> Vec2 {
    gd.centroid - facing_dir(gd.facing) * gd.open.shift()
}

/// The block of a regiment about `centre` as it stands closed: an open
/// regiment's ground when it is not letting anyone through, `centre`
/// its closed centre.
pub fn closed_rect_at(gd: &GroupData, centre: Vec2) -> BlockRect {
    if gd.spacing != FormSpacing::Open || gd.shape == FormShape::Blob || gd.files == 0 {
        return block_rect_at(gd, centre);
    }
    let n = gd.count.max(1);
    let files = (gd.files as usize).min(n);
    let pitch = gd.close_to.pitch(gd.kind);
    BlockRect {
        centre,
        fwd: facing_dir(gd.facing),
        half_w: (files - 1) as f32 * 0.5 * pitch.x + 1.0,
        half_d: (n.div_ceil(files) - 1) as f32 * 0.5 * pitch.y + 1.0,
    }
}

/// A regiment holding its ground, the kind that opens for a friend
/// passing through: no order to go anywhere (none, or archers standing
/// off their target or holding before a block), not in a fight and not
/// broken. A regiment holding a drum tower is no block: its men stand at
/// the drum's places, and none of them can step aside for a friend.
pub fn holds_ground(gd: &GroupData) -> bool {
    (gd.order.is_none() || gd.standoff.active || gd.skirmish.hold.is_some())
        && gd.garrison.is_none()
        && !gd.engaged
        && gd.melee_ticks == 0
        && !gd.state.is_broken()
        && gd.count > 0
}

/// An open regiment goes back to the spacing it had and reforms. Its
/// anchor goes back to where it stood closed unless something moved it
/// since it opened (an order).
pub fn close_order(gd: &mut GroupData) {
    if gd.spacing == FormSpacing::Open {
        if gd.anchor == open_anchor(gd) {
            gd.anchor = gd.open.closed_anchor;
        }
        gd.spacing = gd.close_to;
        gd.reform = true;
    }
}

/// A holding regiment opens into `o`: its anchor moves along the facing
/// so the block grows `o.front` ahead and `o.back` behind.
pub fn open_order(gd: &mut GroupData, o: OpenOrder) {
    gd.close_to = gd.spacing;
    gd.spacing = FormSpacing::Open;
    gd.open = o;
    gd.anchor = open_anchor(gd);
    gd.reform = true;
}

/// Where an open regiment's anchor stands.
fn open_anchor(gd: &GroupData) -> Vec2 {
    gd.open.closed_anchor + facing_dir(gd.facing) * gd.open.shift()
}

/// Where a regiment holds its ground: its anchor, or while it stands in
/// the open order the anchor it had closed. Opening moves the anchor
/// along the facing so the block grows where it has room; the regiment
/// has not gone anywhere. An order given since it opened sets a new
/// anchor, which `close_order` keeps, and it then holds there.
pub fn hold_point(gd: &GroupData) -> Vec2 {
    if gd.spacing == FormSpacing::Open && gd.anchor == open_anchor(gd) {
        gd.open.closed_anchor
    } else {
        gd.anchor
    }
}

/// Default file count for a regiment of `n` (the ~2.2:1 block the armies
/// have always spawned with).
pub fn default_files(n: usize) -> u32 {
    ((n as f32 * DEFAULT_ASPECT).sqrt().ceil() as u32).max(1)
}

/// Facing direction (unit yaw convention: 0 = +Z).
#[inline]
pub fn facing_dir(facing: f32) -> Vec2 {
    let (s, c) = facing.sin_cos();
    Vec2::new(s, c)
}

/// Yaw angle of a direction (inverse of `facing_dir`).
#[inline]
pub fn facing_of(dir: Vec2) -> f32 {
    dir.x.atan2(dir.y)
}

/// Row-major LOCAL slot offsets (x = lateral, y = forward) for `n` units
/// in `files` columns: front rank first, left to right, partial last rank
/// centered, block centered on the origin. With a `stagger` (a lane's,
/// `lane_stagger`) every other rank stands that far to the right of the
/// one ahead, the block still centred, and a partial last rank keeps to
/// its rank's files, as near the middle as they go: centred freely, it
/// could stand a man straight behind another at the ranks' close depth.
/// The one grid used by slot assignment AND the drag-order placement
/// preview: what you see is where they stand.
pub fn slot_offsets(n: usize, files: usize, pitch: Vec2, stagger: f32) -> Vec<Vec2> {
    let files = files.clamp(1, n.max(1));
    let ranks = n.div_ceil(files);
    let half_depth = (ranks - 1) as f32 / 2.0;
    let stagger = if ranks > 1 { stagger } else { 0.0 };
    let full = (files - 1) as f32 / 2.0;
    let mut out = Vec::with_capacity(n);
    for r in 0..ranks {
        let in_row = files.min(n - r * files);
        let fwd = (half_depth - r as f32) * pitch.y;
        let (first, shift) = if stagger > 0.0 {
            let shift = if r % 2 == 1 { 0.5 * stagger } else { -0.5 * stagger };
            (((files - in_row) / 2) as f32 - full, shift)
        } else {
            (-((in_row - 1) as f32 / 2.0), 0.0)
        };
        for c in 0..in_row {
            out.push(Vec2::new((first + c as f32) * pitch.x + shift, fwd));
        }
    }
    out
}

/// Radius of the loose Blob disc holding `n` men at roughly normal
/// density — the one blob footprint, shared by slot generation and the
/// deployment zone clamp.
pub fn blob_radius(n: usize) -> f32 {
    (n as f32).sqrt() * BASE_SPACING * 0.55
}

/// Rewrite the `home` slot offsets of regiment `g` for its current shape,
/// files, spacing, and facing. Rect: row-major grid centered on the
/// anchor, front rank toward `facing`, partial last rank centered. Units
/// are assigned to slots front-to-back / left-to-right in their CURRENT
/// relative order, so a reform never marches men through each other.
/// Returns the living member indices so callers (the deployment teleport)
/// don't rescan the unit buffer for the set this already built.
pub fn assign_slots(units: &mut Units, g: u32, gd: &mut GroupData) -> Vec<u32> {
    gd.slots_dealt = gd.slots_dealt.wrapping_add(1);
    // (unit index, forward coord, lateral coord) relative to the anchor.
    let fwd = facing_dir(gd.facing);
    let right = Vec2::new(fwd.y, -fwd.x);
    let mut members: Vec<(u32, f32, f32)> = Vec::new();
    for i in 0..units.len() {
        if units.group[i] == g && units.death_t[i] == 0 {
            let d = Vec2::new(units.pos[i].x, units.pos[i].z) - gd.anchor;
            members.push((i as u32, d.dot(fwd), d.dot(right)));
        }
    }
    let n = members.len();
    if n == 0 {
        return Vec::new();
    }
    // A regiment in a tower stands at its places there (garrison.rs).
    if gd.garrison.is_some() {
        gd.count_at_reform = n;
        gd.reform = false;
        return members.into_iter().map(|m| m.0).collect();
    }

    match gd.shape {
        FormShape::Blob => {
            // Jittered disc sized to hold n at roughly normal density.
            let r_max = blob_radius(n);
            for (k, m) in members.iter().enumerate() {
                let seed = g.wrapping_mul(0x9E37_79B1) ^ (k as u32);
                let a = hash01(seed.wrapping_mul(3) + 1) * std::f32::consts::TAU;
                let r = r_max * hash01(seed.wrapping_mul(3) + 2).sqrt();
                units.home[m.0 as usize] = Vec2::new(r * a.cos(), r * a.sin());
            }
        }
        FormShape::Rect if gd.spacing == FormSpacing::Open && gd.open.across => {
            // Lanes across the facing: the ranks down the depth in their
            // groups, the men dealt to them evenly by their forward order
            // and laid left to right in each in their lateral order at the
            // closed file pitch, centred, so nobody crosses anybody.
            let files = (gd.files.max(1) as usize).min(n);
            let groups = open_groups(files, n, gd.close_to, gd.kind, &gd.open);
            let rows = open_lines(files, n, groups, &gd.open);
            let ys = open_lane_offsets(groups, rows, &gd.open);
            let pitch = gd.spacing.pitch(gd.kind);
            members.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut stacks: Vec<Vec<(u32, f32, f32)>> = vec![Vec::new(); rows];
            for (k, m) in members.iter().enumerate() {
                stacks[k * rows / n].push(*m);
            }
            for (r, row) in stacks.iter_mut().enumerate() {
                row.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
                let half_w = (row.len().max(1) - 1) as f32 * 0.5;
                for (c, m) in row.iter().enumerate() {
                    let x = (c as f32 - half_w) * pitch.x;
                    // The rows run front to back from the last offset.
                    units.home[m.0 as usize] = right * x + fwd * ys[rows - 1 - r];
                }
            }
        }
        FormShape::Rect if gd.spacing == FormSpacing::Open => {
            // Files across the frontage in their groups, the men dealt to
            // them evenly by their lateral order and stacked front to back
            // in each in their forward order, so nobody crosses anybody.
            // The files stand front-aligned, the deepest one centred on
            // the anchor.
            let files = (gd.files.max(1) as usize).min(n);
            let groups = open_groups(files, n, gd.close_to, gd.kind, &gd.open);
            let cols = open_lines(files, n, groups, &gd.open);
            let xs = open_lane_offsets(groups, cols, &gd.open);
            let pitch = gd.spacing.pitch(gd.kind);
            let half_d = (n.div_ceil(cols) - 1) as f32 * 0.5;
            members.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
            let mut stacks: Vec<Vec<(u32, f32, f32)>> = vec![Vec::new(); cols];
            for (k, m) in members.iter().enumerate() {
                stacks[k * cols / n].push(*m);
            }
            for (c, column) in stacks.iter_mut().enumerate() {
                column.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                for (r, m) in column.iter().enumerate() {
                    let y = (half_d - r as f32) * pitch.y;
                    units.home[m.0 as usize] = right * xs[c] + fwd * y;
                }
            }
        }
        FormShape::Rect if walk_of(gd).is_some_and(|w| w.offs.len() >= n) => {
            // On the walk its men take its spots, closed up onto the
            // frontmost when it has lost men: row by row from the front,
            // the men front to back and each row's left to right, as the
            // grid below deals them.
            let at = match gd.order {
                Some(crate::orders::Order::Move(p)) => p,
                _ => gd.anchor,
            };
            let kind = gd.kind;
            let pitch_y = pitch_of(gd).y;
            let w = gd.lane.walk.as_mut().expect("walk_of");
            w.rebase(at);
            w.close_up(n, kind);
            gd.files = w.files;
            let offs = &w.offs;
            let mut idx: Vec<usize> = (0..offs.len()).collect();
            idx.sort_unstable_by(|&a, &b| offs[b].y.total_cmp(&offs[a].y).then(offs[a].x.total_cmp(&offs[b].x)));
            members.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut k = 0;
            while k < n {
                let y = offs[idx[k]].y;
                let end = k + idx[k..].iter().take_while(|&&i| (offs[i].y - y).abs() < 0.25 * pitch_y).count();
                let row = &mut members[k..end];
                row.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
                for (m, &i) in row.iter().zip(&idx[k..end]) {
                    units.home[m.0 as usize] = offs[i];
                }
                k = end;
            }
        }
        FormShape::Rect => {
            let files = (gd.files.max(1) as usize).min(n);
            let pitch = pitch_of(gd);
            let slots = slot_offsets(n, files, pitch, stagger_of(gd));
            // Front-to-back, then left-to-right within each rank: the
            // greedy crossing-minimizer, matching the slots' row-major
            // order.
            members.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for row in members.chunks_mut(files) {
                row.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
            }
            // A lane block's places are about the point it goes to.
            let at = match gd.order {
                Some(crate::orders::Order::Move(p)) => p,
                _ => gd.anchor,
            };
            for (m, slot) in members.iter().zip(&slots) {
                units.home[m.0 as usize] = if gd.lane.active { lane_home(at, right, fwd, *slot) } else { right * slot.x + fwd * slot.y };
            }
        }
    }
    gd.count_at_reform = n;
    gd.reform = false;
    members.into_iter().map(|m| m.0).collect()
}

/// A lane block's place at `slot` (its grid's offset, `slot_offsets`)
/// about `anchor`, facing `fwd` with `right` along its ranks: where the
/// ranks run along the walk, the place skips every drum's stretch between
/// it and the anchor (town_layout.rs `lane_skip`), so a run laid across a
/// drum stands on both sides of it.
pub fn lane_home(anchor: Vec2, right: Vec2, fwd: Vec2, slot: Vec2) -> Vec2 {
    let off = right * slot.x + fwd * slot.y;
    if right.y.abs() > 1e-3 {
        return off;
    }
    Vec2::new(crate::town_layout::lane_skip(anchor.x, off.x), off.y)
}

/// Axis-aligned half extents of a regiment block at `facing`: the
/// deployment zone clamp keeps the whole block inside, not just its
/// anchor. Lives here with the rest of the block geometry (pitch,
/// `slot_offsets`, `blob_radius`) so a density retune can't silently
/// diverge from the clamp footprint. The block at `files` in the spacing
/// it closes to: a new placement is a new order, and an order closes an
/// open regiment. `lane`: the placement is a lane's, at the lane's pitch
/// and rank shift, whatever the regiment stands on now.
pub fn block_half_extents(gd: &GroupData, files: u32, facing: f32, lane: bool) -> Vec2 {
    if gd.shape == FormShape::Blob {
        return Vec2::splat(blob_radius(gd.count));
    }
    let files = (files.max(1) as usize).min(gd.count.max(1));
    let ranks = gd.count.max(1).div_ceil(files);
    let (pitch, stagger) = if lane {
        (lane_pitch(gd.chosen_spacing(), gd.kind), lane_stagger(gd.chosen_spacing(), gd.kind))
    } else {
        (gd.chosen_spacing().pitch(gd.kind), 0.0)
    };
    let stagger = if ranks > 1 { stagger } else { 0.0 };
    let half_w = (files - 1) as f32 * 0.5 * pitch.x + 0.5 * stagger + 1.0;
    let half_d = (ranks - 1) as f32 * 0.5 * pitch.y + 1.0;
    turned_half_extents(half_w, half_d, facing)
}

/// Axis-aligned half extents (x, z) of a rectangle `half_w` wide along
/// its ranks and `half_d` deep, turned to `facing`.
pub fn turned_half_extents(half_w: f32, half_d: f32, facing: f32) -> Vec2 {
    let fwd = facing_dir(facing);
    let right = Vec2::new(fwd.y, -fwd.x);
    Vec2::new(
        (right.x * half_w).abs() + (fwd.x * half_d).abs(),
        (right.y * half_w).abs() + (fwd.y * half_d).abs(),
    )
}

/// How far a regiment's block edge stands from its centre toward the
/// unit direction `dir` (the rectangle's support in that direction):
/// the gap between two blocks is their centre distance less both of
/// these along the line between them (sim/job.rs `edge_gap`). A blob,
/// or a block not yet given its files, answers its footprint radius.
pub fn block_reach_along(gd: &GroupData, dir: Vec2) -> f32 {
    block_rect(gd).reach_along(dir)
}

/// A regiment's block as the gap tests see it: its rectangle (files and
/// ranks at its spacing, a metre of margin around the outer men, turned
/// to its facing) about its centroid, or for a blob a disc.
#[derive(Clone, Copy, Debug)]
pub struct BlockRect {
    pub centre: Vec2,
    /// The facing, zero for a disc.
    pub fwd: Vec2,
    /// Half its width and half its depth; a disc's radius in both.
    pub half_w: f32,
    pub half_d: f32,
}

impl BlockRect {
    /// How far the edge stands from the centre toward the unit direction
    /// `dir`.
    pub fn reach_along(&self, dir: Vec2) -> f32 {
        if self.fwd == Vec2::ZERO {
            return self.half_w;
        }
        let right = Vec2::new(self.fwd.y, -self.fwd.x);
        dir.dot(right).abs() * self.half_w + dir.dot(self.fwd).abs() * self.half_d
    }

    /// The point of the block nearest `p`: `p` itself inside.
    pub fn closest(&self, p: Vec2) -> Vec2 {
        let d = p - self.centre;
        if self.fwd == Vec2::ZERO {
            let len = d.length();
            return if len <= self.half_w { p } else { self.centre + d * (self.half_w / len) };
        }
        let right = Vec2::new(self.fwd.y, -self.fwd.x);
        let across = d.dot(right).clamp(-self.half_w, self.half_w);
        let along = d.dot(self.fwd).clamp(-self.half_d, self.half_d);
        self.centre + right * across + self.fwd * along
    }

    /// The stretch of the line `from + dir * s` (`dir` a unit vector)
    /// inside the block: the distances along it where it enters and where
    /// it leaves, either below zero behind `from`; None where it misses.
    pub fn line_span(&self, from: Vec2, dir: Vec2) -> Option<(f32, f32)> {
        let d = from - self.centre;
        if self.fwd == Vec2::ZERO {
            let b = d.dot(dir);
            let disc = b * b - (d.length_squared() - self.half_w * self.half_w);
            return (disc >= 0.0).then(|| (-b - disc.sqrt(), -b + disc.sqrt()));
        }
        let right = Vec2::new(self.fwd.y, -self.fwd.x);
        let (mut lo, mut hi) = (f32::NEG_INFINITY, f32::INFINITY);
        for (axis, half) in [(right, self.half_w), (self.fwd, self.half_d)] {
            let (at, along) = (d.dot(axis), dir.dot(axis));
            if along.abs() < 1e-9 {
                if at.abs() > half {
                    return None;
                }
                continue;
            }
            let (a, b) = ((-half - at) / along, (half - at) / along);
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
        }
        (lo <= hi).then_some((lo, hi))
    }

    /// The distance from `p` to the nearest point of the block, 0 inside.
    pub fn distance(&self, p: Vec2) -> f32 {
        let d = p - self.centre;
        if self.fwd == Vec2::ZERO {
            return (d.length() - self.half_w).max(0.0);
        }
        let right = Vec2::new(self.fwd.y, -self.fwd.x);
        let out = Vec2::new(
            (d.dot(right).abs() - self.half_w).max(0.0),
            (d.dot(self.fwd).abs() - self.half_d).max(0.0),
        );
        out.length()
    }
}

/// The block of a regiment (`BlockRect`). A blob, or a block not yet
/// given its files, is a disc of its footprint radius.
pub fn block_rect(gd: &GroupData) -> BlockRect {
    block_rect_at(gd, gd.centroid)
}

/// The block of a regiment as it stands about `centre`: its frame when
/// `centre` is its anchor, the dressed formation rather than the men's
/// average, which stragglers drag off it.
pub fn block_rect_at(gd: &GroupData, centre: Vec2) -> BlockRect {
    block_rect_with(gd, centre, 1.0)
}

/// The block of a regiment as it stands about `centre`, `margin` metres
/// past its outer places on every side (a blob's disc as it is).
pub fn block_rect_with(gd: &GroupData, centre: Vec2, margin: f32) -> BlockRect {
    if gd.shape == FormShape::Blob || gd.files == 0 {
        let r = if gd.radius > 0.0 { gd.radius } else { blob_radius(gd.count) };
        return BlockRect { centre, fwd: Vec2::ZERO, half_w: r, half_d: r };
    }
    BlockRect {
        centre,
        fwd: facing_dir(gd.facing),
        half_w: half_width(gd) + margin,
        half_d: front_offset(gd) + margin,
    }
}

/// Half the width of a Rect block's places as it stands, outer centre to
/// outer centre: its files, and a lane block's rank shift
/// (`lane_stagger`) when it has more than one rank.
fn half_width(gd: &GroupData) -> f32 {
    let (files, ranks, pitch) = grid(gd);
    let stagger = if ranks > 1 { stagger_of(gd) } else { 0.0 };
    (files - 1) as f32 * 0.5 * pitch.x + 0.5 * stagger
}

/// A radius about the centroid that holds the whole of `block_rect`
/// (the corner's distance), found without the facing: the cheap first
/// test of a gap or a path hit, exact because no `reach_along` exceeds
/// it.
pub fn block_bound(gd: &GroupData) -> f32 {
    if gd.shape == FormShape::Blob || gd.files == 0 {
        return if gd.radius > 0.0 { gd.radius } else { blob_radius(gd.count) };
    }
    let half_w = half_width(gd) + 1.0;
    let half_d = front_offset(gd) + 1.0;
    (half_w * half_w + half_d * half_d).sqrt()
}

/// How far a block's front rank stands ahead of its frame centre: the
/// slots' own half depth. A blob's is its radius.
pub fn front_offset(gd: &GroupData) -> f32 {
    if gd.shape == FormShape::Blob || gd.files == 0 {
        return if gd.radius > 0.0 { gd.radius } else { blob_radius(gd.count) };
    }
    let (_, ranks, pitch) = grid(gd);
    (ranks - 1) as f32 * 0.5 * pitch.y
}

/// Deployment placement: rebake slots, then TELEPORT every man onto his
/// mark (pos, prev, yaw, zero velocity) — TW deployment moves are
/// instant, and the sim is frozen so nobody could march there anyway.
/// Also pins the (sim-owned, now stale) centroid to the anchor so
/// selection, banners, and follow-up placements read the new spot.
pub fn snap_to_slots(
    units: &mut Units,
    terrain: &crate::terrain::Terrain,
    g: u32,
    gd: &mut GroupData,
) {
    // A block placed on the wall's walk stands in the lane's places, which
    // skip the drums and go on past them, as a lane order's do.
    if terrain.kind.has_wall() && gd.garrison.is_none() {
        gd.lane.active = stands_on_lane(gd, &crate::town_layout::walk_lane(terrain.body_radius()));
    }
    for i in assign_slots(units, g, gd) {
        let i = i as usize;
        // Off blocked ground (a block deployed over a wall's foot): a man
        // whose centre is on a blocked vertex could never move again. One
        // whose place is in stone stands on the block's own floor.
        let p = gd.anchor + units.home[i];
        let p = terrain.nearest_on_floor(p, gd.anchor, 12.0).unwrap_or(p);
        let hh = crate::unit_types::half_height(units.kind[i] as usize);
        let pos = Vec3::new(p.x, terrain.place_height(p.x, p.y) + hh, p.y);
        units.pos[i] = pos;
        units.pos_prev[i] = pos;
        units.vel[i] = Vec3::ZERO;
        units.yaw[i] = gd.facing;
        units.yaw_prev[i] = gd.facing;
    }
    gd.centroid = gd.anchor;
}

/// While deploying, formation commands (wall/loose/blob, width) re-dress
/// the block instantly: `apply_reforms` lives in the frozen sim, so the
/// pending `reform` flags are snapped here instead, right after the
/// input sets that raise them.
fn deploy_reform_snap(
    mut units: ResMut<Units>,
    terrain: Res<crate::terrain::Terrain>,
    mut groups: ResMut<Groups>,
) {
    for g in 0..groups.list.len() {
        let gd = &mut groups.list[g];
        if gd.reform && gd.team == crate::orders::PLAYER_TEAM && gd.count > 0 {
            snap_to_slots(&mut units, &terrain, g as u32, gd);
        }
    }
}

/// Wall flavor of a regiment (spacing == Wall and still fighting):
/// 0 = none, 1 = shieldwall, 2 = spearwall, by what its kind forms
/// (unit_types.rs `FormationCaps`). Shared by the sim damage model and the
/// render wall pose.
#[inline]
pub fn wall_kind(gd: &GroupData) -> u8 {
    if gd.spacing != FormSpacing::Wall || gd.state.is_broken() || !crate::unit_types::can_wall(gd.kind) {
        0
    } else if crate::unit_types::is_spearwall(gd.kind) {
        2
    } else {
        1
    }
}

pub struct FormationPlugin;

impl Plugin for FormationPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            FixedUpdate,
            (
                // The reforms deal the men's places (`home`) and the lane
                // fill swaps them; the regiment sums read those places, so
                // both go before the sums. The ammo tally and the density
                // field read no places and sit between the two.
                apply_reforms
                    .before(crate::arrows::ammo_tally)
                    .before(crate::frontline::update_field),
                fill_lane_slots
                    .after(crate::arrows::ammo_tally)
                    .after(crate::frontline::update_field)
                    .before(crate::frontline::update_groups),
            )
                .chain()
                .after(crate::sim::take_tick)
                .before(crate::sim::step_sim)
                .in_set(crate::game_state::SimSet),
        );
    }
}

/// The player's formation commands: the hotkeys, and the deployment's
/// instant re-dress.
pub struct FormationViewPlugin;

impl Plugin for FormationViewPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            (
                formation_keys.in_set(crate::game_state::BattleInputSet),
                deploy_reform_snap
                    .after(crate::game_state::BattleInputSet)
                    .run_if(
                        in_state(crate::game_state::GameState::Battle)
                            .and_then(crate::game_state::deploying),
                    ),
            ),
        );
    }
}

/// Formation commands for the current selection. One code path for the
/// hotkeys and the control-panel buttons (unit_cards.rs).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FormCmd {
    /// Wall on/off (shieldwall for sword regiments, spearwall for spears).
    Wall,
    /// Loose order on/off.
    Loose,
    /// Hold position <-> at ease.
    Hold,
    /// Fire-at-will on/off (archer regiments in the selection only).
    FireAtWill,
    /// Skirmish mode on/off (archer regiments in the selection only).
    Skirmish,
    /// Swords out on/off (archer regiments in the selection only). The F
    /// key is `Wall`, which does this to the archers it finds.
    Melee,
}

/// Formation hotkeys for the selection: F wall (swords out for archers),
/// L loose, B hold position, T fire-at-will, K skirmish.
fn formation_keys(
    keys: Res<ButtonInput<KeyCode>>,
    selection: Res<crate::orders::Selection>,
    mut groups: ResMut<Groups>,
) {
    const KEYS: [(KeyCode, FormCmd); 5] = [
        (KeyCode::KeyF, FormCmd::Wall),
        (KeyCode::KeyL, FormCmd::Loose),
        (KeyCode::KeyB, FormCmd::Hold),
        (KeyCode::KeyT, FormCmd::FireAtWill),
        (KeyCode::KeyK, FormCmd::Skirmish),
    ];
    for (key, cmd) in KEYS {
        if keys.just_pressed(key) {
            apply_formation_cmd(cmd, &selection, &mut groups);
        }
    }
}

pub fn apply_formation_cmd(
    cmd: FormCmd,
    selection: &crate::orders::Selection,
    groups: &mut Groups,
) {
    if selection.count_units == 0 {
        return;
    }
    let picked: Vec<usize> = selection.picked_controllable(groups).collect();
    if picked.is_empty() {
        return;
    }

    // The F key is one key for the whole selection: the wall on the kinds
    // that form one, and sidearms out on the shooters that form no wall.
    if cmd == FormCmd::Wall {
        let sidearms: Vec<usize> = picked
            .iter()
            .copied()
            .filter(|&g| {
                let kind = groups.list[g].kind;
                crate::unit_types::has_sidearm(kind) && !crate::unit_types::can_wall(kind)
            })
            .collect();
        if !sidearms.is_empty() {
            toggle_archers(FormCmd::Melee, sidearms, groups);
        }
    }
    match cmd {
        FormCmd::Wall | FormCmd::Loose => toggle_spacing(cmd, &picked, groups),
        FormCmd::Hold => toggle_hold(&picked, groups),
        FormCmd::FireAtWill | FormCmd::Skirmish | FormCmd::Melee => toggle_archers(cmd, picked, groups),
    }
}

/// Wall or loose order on or off for the picked regiments.
#[inline]
fn toggle_spacing(cmd: FormCmd, picked: &[usize], groups: &mut Groups) {
    let wall = cmd == FormCmd::Wall;
    let want = if wall { FormSpacing::Wall } else { FormSpacing::Loose };
    let picked: Vec<usize> = picked
        .iter()
        .copied()
        .filter(|&g| {
            let kind = groups.list[g].kind;
            if wall { crate::unit_types::can_wall(kind) } else { crate::unit_types::can_loose(kind) }
        })
        .collect();
    if picked.is_empty() {
        return;
    }
    // Toggle as a set: if anyone is not yet in the mode, everyone
    // enters it; if all are, everyone falls back to close order.
    // An open regiment's spacing is the one it closes back to.
    let on = picked.iter().any(|&g| groups.list[g].chosen_spacing() != want);
    let mut shield = 0;
    let mut spear = 0;
    for &g in &picked {
        let gd = &mut groups.list[g];
        let spacing = if on { want } else { FormSpacing::Normal };
        if gd.spacing == FormSpacing::Open {
            gd.close_to = spacing;
        } else {
            gd.spacing = spacing;
        }
        gd.shape = FormShape::Rect;
        if gd.files == 0 {
            gd.files = default_files(gd.count);
        }
        gd.reform = true;
        match wall_kind(gd) {
            1 => shield += 1,
            2 => spear += 1,
            _ => {}
        }
    }
    if !on {
        info!("{} regiments back to close order", picked.len());
    } else if wall {
        info!("wall formed: {shield} shieldwall, {spear} spearwall regiments");
    } else {
        info!("{} regiments to LOOSE order", picked.len());
    }
}

/// Hold position on or off for the picked regiments.
#[inline]
fn toggle_hold(picked: &[usize], groups: &mut Groups) {
    // Hold position (defend) vs at ease: held regiments never chase
    // and never engage on their own — they fight what steps into
    // reach and nothing else.
    let on = picked.iter().any(|&g| !groups.list[g].hold);
    for &g in picked {
        groups.list[g].hold = on;
    }
    info!(
        "{} regiments {}",
        picked.len(),
        if on { "HOLD POSITION" } else { "AT EASE" }
    );
}

/// An archer toggle (fire at will, skirmish, swords out) for the picked
/// archer regiments.
#[inline]
fn toggle_archers(cmd: FormCmd, picked: Vec<usize>, groups: &mut Groups) {
    // Archer toggles; melee regiments in the selection ignore them.
    let archers: Vec<usize> = picked
        .into_iter()
        .filter(|&g| {
            let kind = groups.list[g].kind;
            if cmd == FormCmd::Melee {
                crate::unit_types::has_sidearm(kind)
            } else {
                crate::unit_types::has_missile(kind)
            }
        })
        .collect();
    if archers.is_empty() {
        return;
    }
    let on = archers.iter().any(|&g| {
        let gd = &groups.list[g];
        match cmd {
            FormCmd::FireAtWill => !gd.fire_at_will,
            FormCmd::Skirmish => !gd.skirmish.mode,
            _ => !gd.melee,
        }
    });
    for &g in &archers {
        let gd = &mut groups.list[g];
        match cmd {
            FormCmd::FireAtWill => gd.fire_at_will = on,
            FormCmd::Skirmish => {
                gd.skirmish.mode = on;
                // Switching skirmish off mid-run: the run ends
                // where the regiment stands and its own order
                // comes back.
                if !on && gd.skirmish.active {
                    crate::sim::job::end_skirmish(gd);
                }
            }
            _ => {
                gd.melee = on;
                // Swords out end a run the same way; the bows go
                // down with the toggle (sim/job.rs).
                if on && gd.skirmish.active {
                    crate::sim::job::end_skirmish(gd);
                }
            }
        }
    }
    info!(
        "{} archer regiments {} {}",
        archers.len(),
        match cmd {
            FormCmd::FireAtWill => "fire-at-will",
            FormCmd::Skirmish => "skirmish",
            _ => "swords out",
        },
        if on { "ON" } else { "OFF" }
    );
}

/// Consume `reform` requests and run the close-ranks check: a Rect
/// regiment that lost enough men since it last formed compacts its grid
/// (only out of contact — nobody dresses ranks mid-melee).
fn apply_reforms(
    mut units: ResMut<Units>,
    mut groups: ResMut<Groups>,
    clock: Res<crate::game_state::BattleClock>,
    mut tick: Local<crate::game_state::PerBattle<u32>>,
) {
    let _tick_log = crate::frame_log::tick::time(crate::frame_log::tick::Part::Reforms);
    let tick = tick.of(&clock);
    *tick = tick.wrapping_add(1);
    reform_regiments(&mut units, &mut groups, *tick);
}

/// One tick of `apply_reforms`, the `tick`th.
pub(crate) fn reform_regiments(units: &mut Units, groups: &mut Groups, tick: u32) {
    for g in 0..groups.list.len() {
        let gd = &mut groups.list[g];
        // An open regiment that gets an order, fights or breaks closes at
        // once; its order's own reform deals the closed slots.
        if gd.spacing == FormSpacing::Open && !holds_ground(gd) {
            info!("regiment {g} closes");
            close_order(gd);
        }
        if gd.count == 0 || gd.state.is_broken() {
            gd.reform = false;
            continue;
        }
        let mut do_reform = gd.reform;
        // No dressing while the men are still filing onto a lane: the
        // places are handed out as they arrive.
        if !do_reform
            && gd.shape == FormShape::Rect
            && !gd.engaged
            && gd.lane.fill.is_none()
            && tick.wrapping_add(g as u32).is_multiple_of(CLOSE_RANKS_PERIOD)
        {
            let lost = gd.count_at_reform.saturating_sub(gd.count);
            if lost >= 8.max((gd.count_at_reform as f32 * CLOSE_RANKS_FRAC) as usize) {
                do_reform = true;
                // The anchor stays put on purpose: for an attacker it is
                // the frozen destination (the press must not retreat to
                // wherever the block currently stands), for a defender
                // it is the ground he holds — men shoved off it lean
                // back toward their line.
                info!("regiment {g} closes ranks ({} men)", gd.count);
            }
        }
        if do_reform {
            let gd = &mut groups.list[g];
            assign_slots(units, g as u32, gd);
        }
    }
}

/// Whether a regiment's block is a lane's: it is ordered onto the lane,
/// holds on it, or was told to attack from it and its men still stand on
/// it (archers shooting from a wall).
pub(crate) fn stands_on_lane(gd: &GroupData, lane: &crate::town_layout::Lane) -> bool {
    gd.count > 0
        && gd.shape == FormShape::Rect
        && !gd.state.is_broken()
        && gd.garrison.is_none()
        && match gd.order {
            Some(crate::orders::Order::Move(p)) => lane.contains(p),
            Some(crate::orders::Order::Attack(_)) => gd.lane.active && lane.contains(gd.centroid),
            None => lane.contains(gd.anchor),
        }
}

/// Keeps each regiment's lane flag in step with its order
/// (`stands_on_lane`), re-dressing it when the flag changes. A regiment
/// coming onto a lane (orders.rs `lane_layout`) hands out its
/// places in arrival order: the man who steps onto the lane takes the
/// farthest place still held by a man behind him, and that man takes the
/// place he had. The men already standing then always hold the far
/// places, so nobody has to pass anybody along a walk too narrow to
/// pass on. Every tick the men of a regiment whose block is the lane's
/// who stand on the lane then share out the places they hold by the
/// order they stand in (`deal_lane_places`), until every living man of
/// it stands on his place (`LaneState::settled`): from then on each
/// keeps his, and a man pushed off it walks back to it, until its order's
/// point, its files or its living men change. One test per man still on
/// his way, one pass over the men and one sort of each regiment's men on
/// the lane per tick; a new order or a fight ends the arrivals. First the
/// garrisons' dead are replaced from their reserves (garrison.rs `refill`).
fn fill_lane_slots(mut units: ResMut<Units>, mut groups: ResMut<Groups>, terrain: Res<crate::terrain::Terrain>) {
    if !terrain.kind.has_wall() {
        return;
    }
    let lane = crate::town_layout::walk_lane(terrain.body_radius());
    crate::garrison::refill(&mut units, &mut groups);
    for g in 0..groups.list.len() {
        let gd = &mut groups.list[g];
        // Every order comes through here, whoever gave it, so a regiment
        // sent off the lane dresses back to its field pitch, and one that
        // comes onto it with no placement of its own (a march there) is
        // laid as a click there lays it, its ranks in the walk's free rows
        // (orders.rs `lane_fit`).
        let on = stands_on_lane(gd, &lane);
        let at = match gd.order {
            Some(crate::orders::Order::Move(p)) => p,
            _ => gd.anchor,
        };
        // A regiment standing in its spots whose point moved (a halt, an
        // arrival, a stand to shoot): within its own stretch it keeps its
        // spots, as does one told to attack from the walk; past it, out of
        // a march along the walk, it is laid again there. Its spacing
        // changed (a loose order), it is laid again too.
        let moved = walk_of(gd).is_some_and(|w| w.at != at);
        let respace = on && gd.lane.active && gd.spacing != FormSpacing::Open && gd.lane.walk.as_ref().is_some_and(|w| w.spacing != gd.spacing) && (gd.facing - walk_facing()).abs() < 1e-3;
        if moved && !gd.reform {
            let w = gd.lane.walk.as_ref().expect("walk_of");
            let (lo, hi) = w.stretch();
            let u = crate::town_layout::lane_u(at.x);
            let half = 0.5 * pitch_of(gd).x;
            let keep = matches!(gd.order, Some(crate::orders::Order::Attack(_))) || (u >= lo - half && u <= hi + half);
            if keep {
                let d = gd.lane.walk.as_mut().expect("walk_of").rebase(at);
                // Its living men's `home` moves with the spots' origin, so
                // its slots count as dealt again (`GroupData::slots_dealt`).
                let mut shifted = false;
                for i in 0..units.len() {
                    if units.group[i] == g as u32 && units.death_t[i] == 0 {
                        units.home[i] += d;
                        shifted = true;
                    }
                }
                if shifted && d != Vec2::ZERO {
                    gd.slots_dealt = gd.slots_dealt.wrapping_add(1);
                }
            }
        }
        let refit = respace || (moved && !gd.reform && walk_of(gd).is_some_and(|w| w.at != at));
        if on != gd.lane.active || refit {
            if on {
                if let Some((anchor, files, walk)) = crate::orders::lane_fit(&groups, &lane, g, at) {
                    let gd = &mut groups.list[g];
                    gd.files = files;
                    gd.facing = lane.facing();
                    gd.lane.walk = Some(walk);
                    match gd.order {
                        Some(crate::orders::Order::Move(_)) => gd.order = Some(crate::orders::Order::Move(anchor)),
                        _ => gd.anchor = anchor,
                    }
                } else {
                    // Too few free spots to lay it again: spots at another
                    // spacing do not serve, and its own stay its own.
                    let gd = &mut groups.list[g];
                    if respace {
                        gd.lane.walk = None;
                    } else if let Some(w) = gd.lane.walk.as_mut() {
                        w.rebase(at);
                    }
                }
            } else {
                groups.list[g].lane.clear();
            }
            let gd = &mut groups.list[g];
            gd.lane.active = on;
            gd.reform = true;
        }
        let gd = &mut groups.list[g];
        if gd.lane.fill.is_none() {
            continue;
        }
        if gd.count == 0 || gd.state.is_broken() || gd.engaged || gd.shape != FormShape::Rect {
            gd.lane.fill = None;
            continue;
        }
        if gd.lane.fill == Some(LaneFill::Fresh) {
            if gd.reform {
                continue;
            }
            let members: Vec<u32> = (0..units.len())
                .filter(|&i| units.group[i] == g as u32 && units.death_t[i] == 0)
                .map(|i| i as u32)
                .collect();
            gd.lane.fill = Some(LaneFill::Pending(members));
        }
        let at = match gd.order {
            Some(crate::orders::Order::Move(p)) => p,
            _ => gd.anchor,
        };
        let Some(LaneFill::Pending(pending)) = &mut gd.lane.fill else { continue };
        // Whether a place changed hands this tick: its slots are dealt
        // again (`GroupData::slots_dealt`), as by `assign_slots`.
        let mut dealt = false;
        let mut k = 0;
        while k < pending.len() {
            let i = pending[k] as usize;
            if units.death_t[i] != 0 {
                pending.swap_remove(k);
                continue;
            }
            let p = Vec2::new(units.pos[i].x, units.pos[i].z);
            if !lane.contains(p) {
                k += 1;
                continue;
            }
            // The farthest place a man still on his way holds, his own
            // among them.
            let far = pending
                .iter()
                .map(|&j| j as usize)
                .max_by(|&a, &b| {
                    let d = |j: usize| (at + units.home[j]).distance_squared(p);
                    d(a).total_cmp(&d(b))
                })
                .unwrap_or(i);
            if far != i {
                let (a, b) = (units.home[i], units.home[far]);
                units.home[i] = b;
                units.home[far] = a;
                dealt = true;
            }
            pending.swap_remove(k);
        }
        if dealt {
            gd.slots_dealt = gd.slots_dealt.wrapping_add(1);
        }
        if pending.is_empty() {
            info!("regiment {g}: its men have all taken their places on the lane");
            gd.lane.fill = None;
        }
    }
    // The living men on the lane of each regiment whose block is the
    // lane's, in one pass over the men.
    let dealing: Vec<bool> = groups
        .list
        .iter()
        .map(|gd| {
            gd.lane.active
                && !gd.reform
                && !gd.engaged
                && gd.count > 0
                && !gd.state.is_broken()
                && gd.shape == FormShape::Rect
                && gd.spacing != FormSpacing::Open
        })
        .collect();
    if !dealing.contains(&true) {
        return;
    }
    let towers = terrain.fine().map_or(&[][..], |f| f.towers());
    let point = |gd: &GroupData| match gd.order {
        Some(crate::orders::Order::Move(p)) => p,
        _ => gd.anchor,
    };
    // Its living men, and how many of them stand on their places (an
    // archer stepping to a battlement's gap beside his stands at his).
    let mut alive = vec![(0usize, 0usize); groups.list.len()];
    let mut on_lane: Vec<Vec<usize>> = vec![Vec::new(); groups.list.len()];
    for i in 0..units.len() {
        let g = units.group[i] as usize;
        if g < dealing.len() && dealing[g] && units.death_t[i] == 0 {
            let at = point(&groups.list[g]);
            let stands = if !units.bay[i].x.is_nan() { at + units.home[i] } else { units.pos[i].xz() };
            alive[g].0 += 1;
            alive[g].1 += usize::from(stands.distance_squared(at + units.home[i]) < crate::sim::soldier::HOLD_DEADZONE * crate::sim::soldier::HOLD_DEADZONE);
            if lane.contains(Vec2::new(units.pos[i].x, units.pos[i].z)) {
                on_lane[g].push(i);
            }
        }
    }
    for (g, men) in on_lane.iter_mut().enumerate() {
        if !dealing[g] {
            // A re-dress lays its places anew.
            if groups.list[g].reform {
                groups.list[g].lane.settled = None;
            }
            continue;
        }
        let gd = &mut groups.list[g];
        let key = (point(gd), alive[g].0, gd.files);
        if gd.lane.settled == Some(key) {
            continue;
        }
        gd.lane.settled = None;
        if alive[g].1 == alive[g].0 {
            gd.lane.settled = Some(key);
            info!("regiment {g}: all {} men stand on their places on the walk; each keeps his", alive[g].0);
            continue;
        }
        if men.len() < 2 {
            continue;
        }
        let pitch_x = pitch_of(gd).x;
        let u0 = walk_of(gd).map_or_else(
            || {
                let files = (gd.files.max(1) as usize).min(gd.count.max(1));
                crate::town_layout::lane_u(key.0.x) - (files - 1) as f32 * 0.5 * pitch_x
            },
            |w| w.file_u0,
        );
        if deal_lane_places(&mut units, men, key.0, pitch_x, u0, towers) {
            gd.slots_dealt = gd.slots_dealt.wrapping_add(1);
        }
    }
}

/// Shares out the places the men `men` of one regiment on a lane hold
/// among them by the order they stand in. The places go file by file
/// along the lane (x), a file being the places of one column of its grid
/// (files `pitch_x` apart in the lane's measure, file 0's middle at `u0`;
/// every other rank's shift is a quarter of a file either way, so it keeps
/// to its file), and the men go by how far along the lane they stand: the
/// first file's k places go to the k men farthest back, and so on, and
/// in each file the men take its places in the order they stand across
/// the lane. So the man farthest along holds the farthest place, men side
/// by side hold places side by side, a man who lags takes a nearer place
/// than the men ahead of him, and a man beside an empty place farther on
/// takes it. The files hold fixed numbers of places, so the same men
/// fall into each file whichever end the count starts from. An archer at
/// a battlement's gap beside his place, stepping to it or back from it
/// (units.rs `bay`), stands in this order at his place, which stays his: the step
/// to the gap and back is no move along the lane. `at` is the regiment's
/// point. A man inside one of the drums `towers` walking to the side of
/// it his place is on keeps his place when the order would give him one
/// on the other side, and the others are dealt round it: a hall is no
/// walk, and men passing him in it both ways would move his rank across
/// the boundary between the two sides with each passing and turn him
/// round again and again. A man walking the other way, or standing, is
/// dealt as anyone (the men carried past their places into a hall take
/// the places beyond it, and the men behind the nearer ones). Whether any
/// place changed hands.
fn deal_lane_places(units: &mut Units, men: &mut [usize], at: Vec2, pitch_x: f32, u0: f32, towers: &[crate::town_layout::DrumTower]) -> bool {
    let side = |t: &crate::town_layout::DrumTower, h: Vec2| at.x + h.x > t.centre.x;
    let stepping = 0.5 * crate::sim::soldier::STEP_PACE;
    let mut kept: Vec<usize> = Vec::new();
    loop {
        let mut dealing: Vec<usize> = men.iter().copied().filter(|i| !kept.contains(i)).collect();
        let deal = lane_order(units, &mut dealing, at, pitch_x, u0);
        // A man in a drum's hall walking to the side his place is on, whom
        // the order would give a place on the other side.
        let turned: Vec<usize> = deal
            .iter()
            .filter(|&&(i, h)| {
                let p = units.pos[i].xz();
                let v = units.vel[i].x;
                v.abs() > stepping
                    && towers.iter().find(|t| t.holds(p)).is_some_and(|t| {
                        let held = side(t, units.home[i]);
                        side(t, h) != held && (v > 0.0) == held
                    })
            })
            .map(|&(i, _)| i)
            .collect();
        if turned.is_empty() {
            let mut dealt = false;
            for (i, h) in deal {
                if units.home[i] != h {
                    units.home[i] = h;
                    dealt = true;
                }
            }
            return dealt;
        }
        kept.extend(turned);
    }
}

/// The places `men` hold, dealt by the order they stand in
/// (`deal_lane_places`): each man with the place he gets.
fn lane_order(units: &Units, men: &mut [usize], at: Vec2, pitch_x: f32, u0: f32) -> Vec<(usize, Vec2)> {
    // The file by the lane's measure, the drums the places skip left out
    // (town_layout.rs `lane_u`).
    let file_of = |h: Vec2| ((crate::town_layout::lane_u(at.x + h.x) - u0) / pitch_x).round() as i32;
    let mut places: Vec<Vec2> = men.iter().map(|&i| units.home[i]).collect();
    places.sort_unstable_by(|a, b| file_of(*a).cmp(&file_of(*b)).then(a.y.total_cmp(&b.y)));
    let stands = |i: usize| if !units.bay[i].x.is_nan() { at + units.home[i] } else { units.pos[i].xz() };
    men.sort_unstable_by(|&a, &b| stands(a).x.total_cmp(&stands(b).x));
    let mut out = Vec::with_capacity(men.len());
    let mut k = 0;
    while k < places.len() {
        let f = file_of(places[k]);
        let end = k + places[k..].iter().take_while(|h| file_of(**h) == f).count();
        let file_men = &mut men[k..end];
        file_men.sort_unstable_by(|&a, &b| stands(a).y.total_cmp(&stands(b).y));
        out.extend(file_men.iter().zip(&places[k..end]).map(|(&i, &h)| (i, h)));
        k = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lane's measure of file 0's middle in a block `files` wide about
    /// `at` (`deal_lane_places`).
    fn file_u0(at: Vec2, pitch_x: f32, files: usize) -> f32 {
        crate::town_layout::lane_u(at.x) - (files - 1) as f32 * 0.5 * pitch_x
    }

    /// A regiment of archers on the walk at `at`, man k holding `homes[k]`
    /// and standing at `stands[k]` (offsets from `at`). The tests stand it
    /// at x = 60, on the curtain between the gatehouse and the tower at
    /// x = 80, where no drum's stretch interrupts the lane.
    fn on_walk(at: Vec2, homes: &[Vec2], stands: &[Vec2]) -> Units {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let mut units = Units::default();
        for (k, p) in stands.iter().enumerate() {
            let p = at + *p;
            crate::units::push_unit(&mut units, &terrain, k as u32, 0, crate::unit_types::KIND_ARCHER, 0, p.x, p.y, at);
        }
        for (k, h) in homes.iter().enumerate() {
            units.home[k] = *h;
        }
        units
    }

    /// The places the men on the walk hold, dealt by the order they stand
    /// in: men on their places keep them, with the rank shift or without
    /// it and with a short last rank, and two men of one file two ranks
    /// apart who stand at each other's places each take the one he stands
    /// at.
    #[test]
    fn men_on_a_lane_take_the_places_in_the_order_they_stand() {
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let stagger = lane_stagger(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        for (n, files, stagger) in [(24, 4, stagger), (22, 4, stagger), (22, 4, 0.0), (21, 6, 0.0)] {
            let slots = slot_offsets(n, files, pitch, stagger);
            let mut units = on_walk(at, &slots, &slots);
            let mut men: Vec<usize> = (0..n).collect();
            assert!(!deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, files), &[]), "{n} in {files} files on their places");
            assert!((0..n).all(|k| units.home[k] == slots[k]));
        }
        // Files run along the ranks: in 4 files, man 1 stands in the front
        // rank and man 9 two ranks behind him in the same file.
        let slots = slot_offsets(24, 4, pitch, stagger);
        let mut homes = slots.clone();
        homes.swap(1, 9);
        let mut units = on_walk(at, &homes, &slots);
        let mut men: Vec<usize> = (0..24).collect();
        assert!(deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, 4), &[]));
        assert!((0..24).all(|k| units.home[k] == slots[k]), "each takes the place he stands at");
    }

    /// A unit standing in its spots on the walk that lost men closes up
    /// onto its frontmost spots, in the order they were taken, and keeps
    /// none of the rest.
    #[test]
    fn a_unit_on_the_walk_closes_up_onto_its_frontmost_spots() {
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let stagger = lane_stagger(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let slots = slot_offsets(24, 8, pitch, stagger);
        let u0 = crate::town_layout::lane_u(at.x) - 3.5 * pitch.x;
        let mut units = on_walk(at, &slots[4..], &slots[4..]);
        let mut gd = GroupData::new(0, crate::unit_types::KIND_ARCHER, at, 20);
        (gd.shape, gd.files, gd.lane.active, gd.facing) = (FormShape::Rect, 8, true, walk_facing());
        gd.lane.walk = Some(WalkSpots::new(at, slots.clone(), u0, FormSpacing::Normal, crate::unit_types::KIND_ARCHER));
        assign_slots(&mut units, 0, &mut gd);
        let w = gd.lane.walk.as_ref().expect("spots");
        assert_eq!(w.offs, slots[..20].to_vec());
        assert_eq!((gd.files, w.rows), (8, 3));
        let mut homes: Vec<Vec2> = (0..20).map(|i| units.home[i]).collect();
        homes.sort_by(|a, b| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)));
        let mut want = slots[..20].to_vec();
        want.sort_by(|a, b| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)));
        assert_eq!(homes, want);
    }

    /// One rank on the walk: the man holding the farthest place lags
    /// behind the others, so they take the farther places, each one on,
    /// and he the nearest.
    #[test]
    fn a_man_who_lags_takes_a_nearer_place() {
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let slots = slot_offsets(4, 4, pitch, 0.0);
        // Man 0 holds the farthest place and stands a file behind the
        // nearest; men 1 to 3 stand at the three nearer places they hold.
        let homes = [slots[3], slots[0], slots[1], slots[2]];
        let stands = [slots[0] - Vec2::new(pitch.x, 0.0), slots[0], slots[1], slots[2]];
        let mut units = on_walk(at, &homes, &stands);
        let mut men: Vec<usize> = (0..4).collect();
        assert!(deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, 4), &[]));
        assert_eq!([units.home[0], units.home[1], units.home[2], units.home[3]], [slots[0], slots[1], slots[2], slots[3]]);
    }

    /// An archer stepping to a battlement's gap beside his place (units.rs
    /// `bay`) stands in the deal's order at his place: one rank of four,
    /// man 1 a little past man 2's place on his way to a gap keeps his own
    /// place, and so does everyone; without the step he and man 2 trade.
    #[test]
    fn a_man_at_a_gap_keeps_his_place_in_the_deal() {
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let slots = slot_offsets(4, 4, pitch, 0.0);
        let mut stands = slots.clone();
        stands[1] = slots[2] + Vec2::new(0.1, 0.0);
        stands[2] = slots[2] - Vec2::new(0.05, 0.0);
        let mut units = on_walk(at, &slots, &stands);
        units.bay[1] = at + stands[1];
        let mut men: Vec<usize> = (0..4).collect();
        assert!(!deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, 4), &[]));
        units.bay[1] = Vec2::NAN;
        let mut men: Vec<usize> = (0..4).collect();
        assert!(deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, 4), &[]));
        assert_eq!((units.home[1], units.home[2]), (slots[2], slots[1]));
    }

    /// Two men in tower 80's hall, one holding a place west of it and one
    /// east, standing in the other order: the man walking west to his place
    /// keeps it and the other keeps his; walking east, carried past, he
    /// takes the place beyond and the other the nearer one.
    #[test]
    fn a_man_walking_through_a_hall_to_his_side_keeps_his_place() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let towers = terrain.fine().expect("the wall's stone").towers();
        let at = Vec2::new(80.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let homes = [Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0)];
        let stands = [Vec2::new(0.5, 0.0), Vec2::new(-0.5, 0.0)];
        for (v, swaps) in [(-1.0, false), (1.0, true)] {
            let mut units = on_walk(at, &homes, &stands);
            units.vel[0] = Vec3::new(v, 0.0, 0.0);
            let mut men: Vec<usize> = vec![0, 1];
            assert_eq!(deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, 2), towers), swaps, "walking {v}");
            let want = if swaps { [homes[1], homes[0]] } else { homes };
            assert_eq!([units.home[0], units.home[1]], want, "walking {v}");
        }
    }

    /// Three files by two ranks with the rank shift: the man holding the
    /// far file's rear place stands behind the block, so the man beside
    /// that empty place, at the middle file's rear, takes it, the man at
    /// the near file's rear takes his, and the man behind the block the
    /// near file's rear; the front rank keeps its places.
    #[test]
    fn a_man_beside_an_empty_place_farther_on_takes_it() {
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let stagger = lane_stagger(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        // Front rank 0, 1, 2; rear rank 3, 4, 5, from the near end.
        let slots = slot_offsets(6, 3, pitch, stagger);
        let mut stands = slots.clone();
        stands[5] = slots[3] - Vec2::new(pitch.x, 0.0);
        let mut units = on_walk(at, &slots, &stands);
        let mut men: Vec<usize> = (0..6).collect();
        assert!(deal_lane_places(&mut units, &mut men, at, pitch.x, file_u0(at, pitch.x, 3), &[]));
        let homes: Vec<Vec2> = (0..6).map(|k| units.home[k]).collect();
        assert_eq!(homes, vec![slots[0], slots[1], slots[2], slots[4], slots[5], slots[3]]);
    }

    /// 200 archers in 50 files by 4 ranks, closed, facing +z.
    fn holder() -> GroupData {
        let mut gd = GroupData::new(0, crate::unit_types::KIND_ARCHER, Vec2::ZERO, 200);
        gd.shape = FormShape::Rect;
        gd.files = 50;
        gd.facing = facing_of(Vec2::Y);
        gd
    }

    /// No room or too little gives no plan; just enough gives the layout
    /// with the least growth, split as the room is.
    #[test]
    fn choose_open_needs_room_for_its_least_growth() {
        let gd = holder();
        let least = least_open_growth(&gd, false, false).expect("a layout with a lane");
        // Three files to a group: five ranks of 1.4 m where four stood.
        assert!((least - 1.4).abs() < 1e-4, "the least growth is {least}");
        let m = OPEN_ROOM_MARGIN;
        assert!(choose_open(&gd, false, false, 0.0, 0.0).is_none());
        assert!(choose_open(&gd, false, false, m + least * 0.75 - 0.01, m + least * 0.25).is_none());
        let (front, back) = (least * 0.75 + 0.01, least * 0.25);
        let o = choose_open(&gd, false, false, m + front, m + back).expect("a plan");
        assert_eq!(o.files, 3);
        assert!((o.front + o.back - least).abs() < 1e-4);
        assert!((o.front - least * front / (front + back)).abs() < 1e-4);
    }

    /// On the wall's walk a regiment in normal order stands at the rest
    /// distance of men at ease, every other rank shifted half a file, six
    /// ranks on the walk; ordered off the walk it is back at its field
    /// pitch.
    #[test]
    fn a_regiment_stands_tighter_on_a_lane_and_only_there() {
        let lane = crate::town_layout::walk_lane(0.5 * crate::sim::soldier::ready_body());
        let on_walk = Vec2::new(20.0, crate::town_layout::WALL_Z);
        let mut gd = holder();
        gd.order = Some(crate::orders::Order::Move(on_walk));
        assert!(stands_on_lane(&gd, &lane));
        gd.lane.active = true;
        let tight = crate::sim::soldier::sep_ease();
        let pitch = pitch_of(&gd);
        assert_eq!(pitch.x, tight);
        assert_eq!(grid(&gd).2, pitch);
        assert_eq!(stagger_of(&gd), 0.5 * tight);
        // A man and either of the two men ahead of him: the rest distance.
        assert!((Vec2::new(0.5 * tight, pitch.y).length() - tight).abs() < 1e-5);
        // Five ranks: the floor at the back of the walk holds no place.
        assert!(((lane.across.1 - lane.across.0) / pitch.y + 1e-4).floor() as u32 + 1 == 5, "ranks the walk holds");
        // Holding there, and told to shoot from there with its men on it.
        gd.order = None;
        gd.anchor = on_walk;
        assert!(stands_on_lane(&gd, &lane));
        gd.order = Some(crate::orders::Order::Attack(1));
        gd.centroid = on_walk;
        assert!(stands_on_lane(&gd, &lane));
        // Sent to the ground behind the wall.
        gd.order = Some(crate::orders::Order::Move(on_walk - Vec2::new(0.0, 40.0)));
        assert!(!stands_on_lane(&gd, &lane));
        gd.lane.active = false;
        assert_eq!(pitch_of(&gd), Vec2::splat(gap(gd.kind)));
        // The other spacings keep their own pitch on the lane.
        gd.lane.active = true;
        gd.spacing = FormSpacing::Wall;
        assert_eq!(pitch_of(&gd), FormSpacing::Wall.pitch(gd.kind));
        assert_eq!(stagger_of(&gd), 0.0);
    }

    /// The lane's grid with its rank shift: every pair of places at least
    /// the rest distance apart, the partial last rank too, and the block
    /// centred.
    #[test]
    fn the_shifted_ranks_keep_every_man_at_the_rest_distance() {
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let stagger = lane_stagger(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        for (n, files) in [(500, 84), (60, 10), (61, 10), (67, 10), (7, 4), (5, 5)] {
            let slots = slot_offsets(n, files, pitch, stagger);
            assert_eq!(slots.len(), n);
            for (i, a) in slots.iter().enumerate() {
                for b in &slots[i + 1..] {
                    assert!(a.distance(*b) >= pitch.x - 1e-4, "{n} in {files} files: {a} and {b}");
                }
            }
            let (lo, hi) = slots.iter().fold((f32::MAX, f32::MIN), |(lo, hi), s| (lo.min(s.x), hi.max(s.x)));
            if n >= 2 * files {
                assert!((lo + hi).abs() < 1e-4, "{n} in {files} files centred: {lo} to {hi}");
            }
        }
    }

    /// A block that opens 3.9 m behind and nothing ahead moves its anchor
    /// 1.95 m back, but it still holds where it stood closed: a route that
    /// ended there still ends where the regiment holds.
    #[test]
    fn an_open_regiment_holds_where_it_stood_closed() {
        let mut gd = holder();
        gd.anchor = Vec2::new(20.9, -129.7);
        let route_end = gd.anchor;
        assert_eq!(hold_point(&gd), route_end);
        let o = choose_open(&gd, false, true, OPEN_ROOM_MARGIN, OPEN_ROOM_MAX).expect("a plan across");
        assert!(o.front.abs() < 1e-4 && (o.back - 3.9).abs() < 0.05, "grows {} ahead, {} behind", o.front, o.back);
        open_order(&mut gd, o);
        assert!((route_end.distance(gd.anchor) - 1.95).abs() < 0.03);
        assert_eq!(hold_point(&gd), route_end);
        // An order since it opened sets a new anchor, and it holds there.
        let elsewhere = Vec2::new(60.0, -129.7);
        gd.anchor = elsewhere;
        assert_eq!(hold_point(&gd), elsewhere);
        // Closed again where it opened, it holds at its closed anchor.
        gd.anchor = open_anchor(&gd);
        close_order(&mut gd);
        assert_eq!(gd.anchor, route_end);
        assert_eq!(hold_point(&gd), route_end);
    }

    /// Lanes across the facing of a block four ranks deep: all four ranks
    /// in one group would stand shallower than the closed block and fit
    /// in no room at all, but they leave no lane. The least a layout with
    /// a lane adds is two groups of two ranks.
    #[test]
    fn a_layout_of_one_group_is_no_open_order() {
        let gd = holder();
        let least = least_open_growth(&gd, false, true).expect("a layout with a lane");
        assert!(least > 0.0, "the least growth across is {least}");
        let m = OPEN_ROOM_MARGIN;
        assert!(choose_open(&gd, false, true, 0.0, 0.0).is_none());
        assert!(choose_open(&gd, false, true, m, m + least - 0.01).is_none());
        let o = choose_open(&gd, false, true, m, m + least + 0.01).expect("a plan across");
        assert_eq!(o.files, 2);
        assert!(o.across);
        assert!(o.front.abs() < 1e-4 && (o.back - least).abs() < 1e-4);
        // A block one rank deep has no ranks to part.
        let mut line = holder();
        line.files = 200;
        assert!(least_open_growth(&line, false, true).is_none());
        assert!(choose_open(&line, false, true, OPEN_ROOM_MAX, OPEN_ROOM_MAX).is_none());
    }
    /// A unit standing in its spots on the walk whose point moves within
    /// its own stretch keeps its spots: they are measured from the new
    /// point, each man's `home` with them, and its slots count as dealt
    /// again. With the point where it was, nothing is dealt.
    #[test]
    fn spots_measured_from_a_new_point_count_as_slots_dealt_again() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let at = Vec2::new(60.0, crate::town_layout::WALL_Z);
        let pitch = lane_pitch(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let stagger = lane_stagger(FormSpacing::Normal, crate::unit_types::KIND_ARCHER);
        let slots = slot_offsets(24, 8, pitch, stagger);
        let u0 = crate::town_layout::lane_u(at.x) - 3.5 * pitch.x;
        let units = on_walk(at, &slots, &slots);
        let mut gd = GroupData::new(0, crate::unit_types::KIND_ARCHER, at, 24);
        (gd.shape, gd.files, gd.lane.active, gd.facing) = (FormShape::Rect, 8, true, walk_facing());
        gd.lane.walk = Some(WalkSpots::new(at, slots.clone(), u0, FormSpacing::Normal, crate::unit_types::KIND_ARCHER));
        // A halt half a file along the walk from the spots' origin.
        let to = at + Vec2::new(0.5 * pitch.x, 0.0);
        (gd.anchor, gd.centroid) = (to, to);

        let mut world = World::new();
        world.insert_resource(units);
        world.insert_resource(Groups { list: vec![gd] });
        world.insert_resource(terrain);
        let mut system = IntoSystem::into_system(fill_lane_slots);
        system.initialize(&mut world);
        system.run((), &mut world).expect("the lane system runs");
        {
            let gd = &world.resource::<Groups>().list[0];
            assert_eq!(gd.lane.walk.as_ref().expect("spots").at, to);
            assert_eq!(gd.slots_dealt, 1);
            assert!(!gd.reform, "its spots are kept, not laid again");
            let units = world.resource::<Units>();
            assert!((0..24).all(|k| units.home[k] == slots[k] + (at - to)), "every place stays where it is on the walk");
        }
        system.run((), &mut world).expect("the lane system runs");
        assert_eq!(world.resource::<Groups>().list[0].slots_dealt, 1);
    }
}
