//! Chunked deformable heightmap terrain. Heights live in one big vertex grid;
//! chunks are 32x32-cell mesh entities rebuilt when a crater dirties them.
//! Smooth indexed chunks share heightfield normals and blend pasture materials.

use bevy::asset::RenderAssetUsages;
use bevy::camera::primitives::{Aabb, MeshAabb};
use bevy::image::{
    CompressedImageFormats, ImageAddressMode, ImageLoaderSettings, ImageSampler,
    ImageSamplerDescriptor, ImageType,
};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, Extent3d, TextureDimension, TextureFormat};
use bevy::shader::ShaderRef;
use bevy::window::PrimaryWindow;
use std::time::Instant;

use crate::units::hash01;

pub const CELL: f32 = 2.0;
pub const CHUNK_CELLS: usize = 32;
/// How far under his body's radius a man's room (`Terrain::room_on`) may
/// read and his body still fit (m): the room read between cells and a
/// set-off off the stone land a fraction of a millimetre either side of it.
pub const ROOM_EPS: f32 = 1e-3;
/// How deep over blocked ground a round body may stand before the ground
/// moves it off (m), `Terrain::body_step`: a body that slides along a face
/// touches it within the arithmetic's error, and is not moved for that.
const BODY_SKIN: f32 = 1e-3;
/// The short step by which `Terrain::body_free` reads whether a heading
/// takes a body further over blocked ground (m).
const BODY_PROBE: f32 = 0.01;
/// How many times `Terrain::body_overlap` moves a body off the blocked
/// ground it is deepest over: one for a face, two for a corner between two
/// faces, the rest for a notch.
const BODY_ROUNDS: usize = 4;
/// The most parts `Terrain::body_step` takes a step in. A part is half a
/// body's radius at most, so with a 0.45 m radius eight cover 1.8 m in a
/// tick, 54 m/s.
const BODY_PARTS: usize = 8;
/// How far `Terrain::way_off` looks for open ground round a centre inside
/// blocked ground (m).
const WAY_OFF_REACH: f32 = 8.0;

/// The battlefields in the menu's Map row. At launch a setup's map wins
/// (an `FL_SETUP` file, or the Demo's with `FL_DEMO=1`), then
/// `FL_MAP=big_grassland`, `hill`, `big_hill`, `walled_town`, `wall_debug`,
/// `line_debug`, `classic`, `river`, `sandbox`, `obstacles` or `town`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum MapKind {
    /// Broad pasture shoulders around an open lowland: the default.
    #[default]
    Grassland,
    /// A 2048 m square pasture with an open centre and low outer hills.
    BigGrassland,
    /// An open approach to a broad ridge, 1024 by 768 m.
    Hill,
    /// The hill layout at twice the ground dimensions and height.
    BigHill,
    /// The hill's ground with a stone wall across the plateau and a town
    /// behind it (town_layout.rs).
    WalledTown,
    /// The walled town's wall on the same ground, with no houses: a field
    /// for watching units on the wall, its stairs and its walk.
    WallDebug,
    /// The grassland again, where both armies deploy each rank of
    /// regiments with no gap between them (regiments.rs), a field for
    /// watching two unbroken lines meet.
    LineDebug,
    /// The 0.1.0 heightfield: rolling noise with ridged peaks, no river.
    Classic,
    /// Experimental: the same noise with terraces, a river and a bridge.
    River,
    /// The grassland's heights and ground again, as a scratch field for
    /// scenery and vegetation experiments that must not touch Grassland.
    Sandbox,
    /// Flat ground with giant raised blocks, the pathfinding test field
    /// (obstacle_map.rs). Launch-only, not in the menu.
    Obstacles,
    /// Big Grassland with a walled town of streets and houses across its
    /// middle (obstacle_map.rs `town_blocks`), the pathfinding cost test.
    /// Launch-only, not in the menu.
    Town,
}

impl MapKind {
    pub fn from_env() -> Self {
        if let Some(setup) = crate::battle_setup::from_env() {
            return setup.map;
        }
        std::env::var("FL_MAP").ok().and_then(|n| Self::named(&n)).unwrap_or(Self::Grassland)
    }

    /// The map of a launch name (`FL_MAP=wall_debug`), None for an unknown
    /// one.
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "grassland" => Self::Grassland,
            "big_grassland" => Self::BigGrassland,
            "hill" => Self::Hill,
            "big_hill" => Self::BigHill,
            "walled_town" => Self::WalledTown,
            "wall_debug" => Self::WallDebug,
            "line_debug" => Self::LineDebug,
            "river" => Self::River,
            "classic" => Self::Classic,
            "sandbox" => Self::Sandbox,
            "obstacles" => Self::Obstacles,
            "town" => Self::Town,
            _ => return None,
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Grassland => "Grassland",
            Self::BigGrassland => "Big Grassland",
            Self::Hill => "Hill",
            Self::BigHill => "Big Hill",
            Self::WalledTown => "Walled Town",
            Self::WallDebug => "Wall Debug",
            Self::LineDebug => "Line Debug",
            Self::Classic => "Classic",
            Self::River => "River",
            Self::Sandbox => "Sandbox",
            Self::Obstacles => "Obstacles",
            Self::Town => "Town",
        }
    }

    /// Maps with a 2048 m width and the larger camera range.
    pub const fn is_large(self) -> bool {
        matches!(self, Self::BigGrassland | Self::BigHill | Self::Town)
    }

    /// Maps whose steep faces are impassable: the river map's terraces and
    /// gorges, the obstacle and town maps' blocks and walls, and the stone
    /// wall's pieces. The others never block.
    pub const fn has_blocked_ground(self) -> bool {
        matches!(self, Self::River | Self::Obstacles | Self::Town) || self.has_wall()
    }

    /// Maps with the stone wall of town_layout.rs across the hill's
    /// plateau: its pieces make the sim's ground, its walk is a lane for
    /// orders and the defenders stand behind it.
    pub const fn has_wall(self) -> bool {
        matches!(self, Self::WalledTown | Self::WallDebug)
    }

    /// Maps on the hill's heightmap.
    const fn on_hill(self) -> bool {
        matches!(self, Self::Hill | Self::BigHill) || self.has_wall()
    }

    /// Every map, in the menu's order.
    pub const ALL: [Self; 10] = [
        Self::Grassland,
        Self::BigGrassland,
        Self::Hill,
        Self::BigHill,
        Self::WalledTown,
        Self::WallDebug,
        Self::LineDebug,
        Self::Classic,
        Self::River,
        Self::Sandbox,
    ];

    const fn chunk_counts(self) -> (usize, usize) {
        match self {
            Self::BigGrassland | Self::Town => (32, 32),
            Self::BigHill => (32, 24),
            _ => (16, 12),
        }
    }

    const fn grid_verts(self) -> (usize, usize) {
        let (x, z) = self.chunk_counts();
        (x * CHUNK_CELLS + 1, z * CHUNK_CELLS + 1)
    }

    /// Half the playable width and depth in metres, centred on the origin.
    pub const fn half_extents(self) -> Vec2 {
        let (x, z) = self.grid_verts();
        Vec2::new((x - 1) as f32 * CELL * 0.5, (z - 1) as f32 * CELL * 0.5)
    }
}

/// Sent by the menu when the Map row changes. The terrain regenerates
/// and the river scenery respawns in the same frame.
#[derive(Message, Clone, Copy)]
pub struct MapChanged(pub MapKind);

/// The map rebuild runs in this set; the river scenery respawns after it.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct MapRebuild;

#[derive(Resource, Clone)]
pub struct Terrain {
    /// Vertex heights, row-major [z][x]: what the sim walks on, shoots
    /// over and plans on.
    heights: Vec<f32>,
    /// The drawn ground where it differs from `heights`: on the maps with
    /// the wall (`MapKind::has_wall`) the ground under the wall and the
    /// houses, which the sim's copy raises by the pieces. None on every
    /// other map.
    ground: Option<Vec<f32>>,
    verts_x: usize,
    verts_z: usize,
    /// Impassable vertices (terrace risers, gorge walls, crater lips),
    /// same grid as `heights`. All-false unless the map has blocked
    /// ground (`MapKind::has_blocked_ground`).
    blocked: Vec<bool>,
    /// Vertices whose open or blocked state a structure decides instead
    /// of the step rule: the wall's and the houses' pieces (town_layout.rs
    /// `sim_ground`). None on the maps without the wall, and None per
    /// vertex where the step rule holds.
    open: Option<Vec<Option<bool>>>,
    /// The ground over the wall's and the houses' pieces on a quarter-metre
    /// grid (town_layout.rs `FineGround`): where a man stands and at what
    /// height, read before the vertex grid. None on the maps without the
    /// wall.
    fine: Option<std::sync::Arc<crate::town_layout::FineGround>>,
    /// How far craters' rims have raised the ground anywhere since the map
    /// was built, at most (m).
    ground_risen: f32,
    pub kind: MapKind,
    /// True on maps without a river:
    /// skips the river carve, terraces, ground variety, and every
    /// river-dependent system (water, bridge, wade).
    pub classic: bool,
    /// World-space min corner.
    pub origin: Vec2,
    dirty: Vec<bool>,
    /// A crater was carved since the map was built.
    deformed: bool,
    /// Goes up each time the same map is built again in place of a
    /// deformed one (`rebuilt`), so the chunks know to follow.
    generation: u64,
}

impl Terrain {
    /// Vertex counts of this height field along x and z.
    pub fn grid_verts(&self) -> (usize, usize) {
        (self.verts_x, self.verts_z)
    }

    fn chunk_counts(&self) -> (usize, usize) {
        (
            (self.verts_x - 1) / CHUNK_CELLS,
            (self.verts_z - 1) / CHUNK_CELLS,
        )
    }

    /// Whether a crater was carved since the map was built.
    pub fn is_deformed(&self) -> bool {
        self.deformed
    }

    /// The same map as it was built, in place of this one.
    pub(crate) fn rebuilt(&self) -> Terrain {
        let mut terrain = build_terrain(self.kind);
        terrain.generation = self.generation + 1;
        terrain
    }

    /// The vertex heights, row-major [z][x] (`grid_verts` wide and deep):
    /// what the selection rings sample on the GPU.
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// The fine ground over the wall's pieces, None on the maps without
    /// the wall.
    pub fn fine(&self) -> Option<&std::sync::Arc<crate::town_layout::FineGround>> {
        self.fine.as_ref()
    }

    /// How far craters' rims have raised the ground anywhere since the map
    /// was built, at most (m).
    #[inline]
    pub fn ground_risen(&self) -> f32 {
        self.ground_risen
    }

    /// The drawn ground's vertex heights, laid out as `heights`.
    pub fn ground_heights(&self) -> &[f32] {
        self.ground.as_deref().unwrap_or(&self.heights)
    }

    pub fn min(&self) -> Vec2 {
        self.origin
    }

    pub fn max(&self) -> Vec2 {
        self.origin
            + Vec2::new((self.verts_x - 1) as f32 * CELL, (self.verts_z - 1) as f32 * CELL)
    }

    #[inline]
    fn h(&self, x: usize, z: usize) -> f32 {
        self.heights[z * self.verts_x + x]
    }

    /// The drawn ground's height at a vertex.
    #[inline]
    fn g(&self, x: usize, z: usize) -> f32 {
        self.ground_heights()[z * self.verts_x + x]
    }

    /// Bilinear sample of the drawn ground: where the town's models stand.
    pub fn ground_at(&self, x: f32, z: f32) -> f32 {
        let g = (Vec2::new(x, z) - self.origin) / CELL;
        let gx = g.x.clamp(0.0, (self.verts_x - 2) as f32);
        let gz = g.y.clamp(0.0, (self.verts_z - 2) as f32);
        let (x0, z0) = (gx as usize, gz as usize);
        let (fx, fz) = (gx - x0 as f32, gz - z0 as f32);
        let a = self.g(x0, z0) + (self.g(x0 + 1, z0) - self.g(x0, z0)) * fx;
        let b = self.g(x0, z0 + 1) + (self.g(x0 + 1, z0 + 1) - self.g(x0, z0 + 1)) * fx;
        a + (b - a) * fz
    }

    /// Bilinear height sample, clamped to the field. The bridge deck
    /// overrides the carved channel so units walk ON the bridge.
    ///
    /// On maps with blocked ground a cell can span a cliff: a wall's face,
    /// a terrace riser, the side of a stair. A point stands on the level
    /// of its nearest vertex (the vertex `blocked_at` reads), so a corner
    /// a cliff's height (`SLOPE_BLOCK` over one cell) above or below that
    /// vertex counts at the vertex's own height. Cliffs are then vertical
    /// at the cell's middle instead of a ramp across it that a soldier
    /// beside a wall would be drawn halfway up.
    ///
    /// Over the wall's pieces the fine ground answers instead
    /// (town_layout.rs `FineGround`): the drawn ground plus the piece's own
    /// height at the point, so a stair is one slope and a face is where
    /// the model's face is.
    #[inline]
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        if let Some(r) = self.fine.as_ref().and_then(|f| f.raise(x, z)) {
            return self.ground_at(x, z) + r;
        }
        self.height_on(x, z, None)
    }

    /// The height of the nearest vertex: the level a man at `(x, z)`
    /// stands on.
    #[inline]
    fn level_at(&self, x: f32, z: f32) -> f32 {
        let g = (Vec2::new(x, z) - self.origin) / CELL;
        let gx = (g.x.round() as usize).min(self.verts_x - 1);
        let gz = (g.y.round() as usize).min(self.verts_z - 1);
        self.h(gx, gz)
    }

    /// `height_at` on a given level: corners a cliff above or below
    /// `level` count at `level`. None takes the nearest vertex's own.
    #[inline]
    fn height_on(&self, x: f32, z: f32, level: Option<f32>) -> f32 {
        if !self.classic && bridge_deck_contains(x, z) {
            return river_water_level(z) + BRIDGE_DECK_LIFT;
        }
        let g = (Vec2::new(x, z) - self.origin) / CELL;
        let gx = g.x.clamp(0.0, (self.verts_x - 2) as f32);
        let gz = g.y.clamp(0.0, (self.verts_z - 2) as f32);
        let x0 = gx as usize;
        let z0 = gz as usize;
        let fx = gx - x0 as f32;
        let fz = gz - z0 as f32;
        let mut h00 = self.h(x0, z0);
        let mut h10 = self.h(x0 + 1, z0);
        let mut h01 = self.h(x0, z0 + 1);
        let mut h11 = self.h(x0 + 1, z0 + 1);
        if self.kind.has_blocked_ground() {
            let level = level.unwrap_or(match (fx >= 0.5, fz >= 0.5) {
                (false, false) => h00,
                (true, false) => h10,
                (false, true) => h01,
                (true, true) => h11,
            });
            for h in [&mut h00, &mut h10, &mut h01, &mut h11] {
                if (*h - level).abs() >= SLOPE_BLOCK * CELL {
                    *h = level;
                }
            }
        }
        h00 * (1.0 - fx) * (1.0 - fz)
            + h10 * fx * (1.0 - fz)
            + h01 * (1.0 - fx) * fz
            + h11 * fx * fz
    }

    /// |gradient| of the height field (rise per meter). Sampled on the
    /// level of `(x, z)` itself: a cliff a metre ahead is blocked ground
    /// (`blocked_at`), not a slope to climb, so a man beside a wall, a
    /// house or the foot of a stair walks at his flat pace.
    /// Over the wall's pieces, the drawn ground's slope plus the piece
    /// floor's own (town_layout.rs `FineGround::rise`).
    #[inline]
    pub fn slope_at(&self, x: f32, z: f32) -> f32 {
        const E: f32 = 1.0;
        if let Some(rise) = self.fine.as_ref().and_then(|f| f.rise(x, z)) {
            let g = self.ground_at(x, z);
            let d = Vec2::new(self.ground_at(x + E, z) - g, self.ground_at(x, z + E) - g) / E;
            return (d + rise).length();
        }
        let level = self.kind.has_blocked_ground().then(|| self.level_at(x, z));
        let h = self.height_on(x, z, level);
        let dx = (self.height_on(x + E, z, level) - h) / E;
        let dz = (self.height_on(x, z + E, level) - h) / E;
        (dx * dx + dz * dz).sqrt()
    }

    /// Impassable ground (nearest-vertex mask lookup). Steep ground
    /// only: the river is wadeable and never in the mask. On the river
    /// map the bridge deck rectangle is exempt so the deck stays walkable
    /// even if a mask rule ever covers the channel again.
    ///
    /// Over the wall's pieces the fine ground answers (town_layout.rs
    /// `FineGround`); the planner reads the vertex grid alone
    /// (`vertex_blocked_at`).
    #[inline]
    pub fn blocked_at(&self, x: f32, z: f32) -> bool {
        if let Some(b) = self.fine.as_ref().and_then(|f| f.blocked(x, z)) {
            return b;
        }
        self.vertex_blocked_at(x, z)
    }

    /// The vertex grid's mask at the vertex nearest `(x, z)`: the 2 m
    /// cells the route planner walks (nav.rs).
    #[inline]
    pub fn vertex_blocked_at(&self, x: f32, z: f32) -> bool {
        if !self.classic && bridge_deck_contains(x, z) {
            return false;
        }
        let g = (Vec2::new(x, z) - self.origin) / CELL;
        let gx = (g.x.round() as usize).min(self.verts_x - 1);
        let gz = (g.y.round() as usize).min(self.verts_z - 1);
        self.blocked[gz * self.verts_x + gx]
    }

    /// A body of radius `r` at `(x, z)` heading `(dx, dz)` stands with its
    /// centre on open ground, and a short step that way (`BODY_PROBE`)
    /// takes it no further over blocked ground than it is (`body_touch`):
    /// it stops with its edge, not its centre, at a wall, a kerb or a
    /// stair's rail, walks along one it touches, and can always move away
    /// from one. The body is round, so it stops the same distance off a
    /// face, a corner and a rail's end. With no heading, or a radius of
    /// zero, it is the centre alone, one mask read: the maps with no
    /// blocked ground pass that.
    #[inline]
    pub fn body_free(&self, x: f32, z: f32, r: f32, dx: f32, dz: f32) -> bool {
        if self.blocked_at(x, z) {
            return false;
        }
        let c = Vec2::new(x, z);
        let dir = Vec2::new(dx, dz).normalize_or_zero();
        if r == 0.0 || dir == Vec2::ZERO {
            return true;
        }
        match self.touch(c + dir * BODY_PROBE, r, None) {
            None => true,
            Some((deep, _)) => deep <= BODY_SKIN || self.touch(c, r, None).is_some_and(|(here, _)| deep <= here + 0.1 * BODY_SKIN),
        }
    }

    /// The drum floor cell holding `(x, z)` (town_fill.rs `Floor`): the
    /// fine ground and the cell's floors. None on every other cell and on
    /// the maps without the wall, where the floor reads below answer as
    /// the reads without a man's feet do.
    #[inline]
    fn floor_cell(&self, x: f32, z: f32) -> Option<(&crate::town_layout::FineGround, &[crate::town_fill::Floor; 2])> {
        let f = self.fine.as_deref()?;
        Some((f, f.floors(x, z)?))
    }

    /// The floor a man whose feet are at `feet` stands on at `(x, z)`, and
    /// its distance to stone, each between the four cells' centres around
    /// the point on his floor, so he rises smoothly up a stair: a corner
    /// with no floor within a step of his own takes his cell's. None off
    /// the drums' floor cells.
    fn floor_read(&self, x: f32, z: f32, feet: f32) -> Option<(f32, f32, crate::town_fill::Floor)> {
        use crate::town_fill::{pick, steps};
        let (f, here) = self.floor_cell(x, z)?;
        let own = *pick(here, feet).or_else(|| here.iter().find(|fl| fl.is_some()))?;
        let g = (Vec2::new(x, z) - f.origin()) / crate::town_layout::FINE - 0.5;
        let (i0, k0) = (g.x.floor(), g.y.floor());
        let (fx, fz) = (g.x - i0, g.y - k0);
        let (nx, nz) = f.dims();
        let corner = |di: f32, dk: f32| -> (f32, f32) {
            let (i, k) = (i0 + di, k0 + dk);
            if i < 0.0 || k < 0.0 || i as usize >= nx || k as usize >= nz {
                return (own.h, own.sdf);
            }
            let (i, k) = (i as usize, k as usize);
            match f.cell_floors(i, k) {
                Some(cf) => match pick(cf, feet) {
                    Some(c) if steps(c.h, own.h) && c.flags & crate::town_fill::FL_LEDGE == 0 => (c.h, c.sdf),
                    _ => (own.h, own.sdf),
                },
                None => {
                    let c = f.cell_centre(i, k);
                    let h = self.height_at(c.x, c.y);
                    if steps(h, own.h) && !f.solid(c.x, c.y) { (h, own.sdf) } else { (own.h, own.sdf) }
                }
            }
        };
        let (a, b, c, d) = (corner(0.0, 0.0), corner(1.0, 0.0), corner(0.0, 1.0), corner(1.0, 1.0));
        let lerp = |a: f32, b: f32, c: f32, d: f32| {
            let top = a + (b - a) * fx;
            let bottom = c + (d - c) * fx;
            top + (bottom - top) * fz
        };
        Some((lerp(a.0, b.0, c.0, d.0), lerp(a.1, b.1, c.1, d.1), own))
    }

    /// The height a man whose feet are at `feet` stands at, at `(x, z)`:
    /// on a drum's floor cell the floor of his own (town_fill.rs `pick`),
    /// between the cells around him; elsewhere `height_at`.
    #[inline]
    pub fn floor_at(&self, x: f32, z: f32, feet: f32) -> f32 {
        self.floor_read(x, z, feet).map_or_else(|| self.height_at(x, z), |r| r.0)
    }

    /// No man whose feet are at `feet` may stand at `(x, z)`: on a drum's
    /// floor cell, his floor there is missing, too low under its ceiling
    /// or beside a drop; elsewhere `blocked_at`.
    #[inline]
    pub fn blocked_on(&self, x: f32, z: f32, feet: f32) -> bool {
        match self.fine.as_ref().and_then(|f| f.blocked_on(x, z, feet)) {
            Some(b) => b,
            None => self.vertex_blocked_at(x, z),
        }
    }

    /// The room a man whose feet are at `feet` has at `(x, z)` on a drum's
    /// floor: how far his body of radius `r` (`body_radius_of`) is from the
    /// stone and drops he meets there (`body_touch_on`), the body's radius
    /// where it meets none. None off the drums' floor cells.
    #[inline]
    pub fn room_on_r(&self, x: f32, z: f32, feet: f32, r: f32) -> Option<f32> {
        self.floor_cell(x, z)?;
        Some(self.touch(Vec2::new(x, z), r, Some(feet)).map_or(r, |(deep, _)| r - deep))
    }

    /// The way a man of body radius `r` whose feet are at `feet` at
    /// `(x, z)` gets more room on his floor (`room_on_r`): the way his body
    /// is moved off the stone and drops he meets (`body_touch_on`). Zero
    /// where it meets none.
    #[inline]
    pub fn room_way_r(&self, x: f32, z: f32, feet: f32, r: f32) -> Vec2 {
        self.touch(Vec2::new(x, z), r, Some(feet)).map_or(Vec2::ZERO, |(_, out)| out)
    }

    /// `slope_at` for a man whose feet are at `feet`: on a drum's floor
    /// cell the rise per metre of his floor (`floor_at`) across a cell
    /// either side, where a side with no floor of his there (stone, a
    /// drop) reads as his own floor: a wall beside him is no slope under
    /// his feet. Elsewhere `slope_at`.
    #[inline]
    pub fn slope_on(&self, x: f32, z: f32, feet: f32) -> f32 {
        let Some((own, _, _)) = self.floor_read(x, z, feet) else {
            return self.slope_at(x, z);
        };
        const E: f32 = crate::town_layout::FINE;
        let h = |dx: f32, dz: f32| match self.floor_read(x + dx, z + dz, feet) {
            Some((f, _, _)) if crate::town_fill::steps(f, own) => f,
            _ => own,
        };
        (Vec2::new(h(E, 0.0) - h(-E, 0.0), h(0.0, E) - h(0.0, -E)) / (2.0 * E)).length()
    }

    /// Where a man placed at `(x, z)` stands, his feet's height: on a
    /// drum's floor cell the open floor at the walk's height, else its
    /// lowest open floor; elsewhere `height_at`.
    pub fn place_height(&self, x: f32, z: f32) -> f32 {
        let Some((_, fl)) = self.floor_cell(x, z) else { return self.height_at(x, z) };
        let walk = self.ground_at(x, z) + crate::town_layout::WALK;
        let open = || fl.iter().filter(|f| f.open());
        open()
            .find(|f| crate::town_fill::steps(f.h, walk))
            .or_else(|| open().next())
            .map_or_else(|| self.height_at(x, z), |f| f.h)
    }

    /// Where a man placed at `p` for a regiment standing at `from` stands:
    /// `p` where he may stand there; else, near the town's pieces, the
    /// nearest point within `max_r` on the floor `from` stands on (its
    /// height within a step of `from`'s, `place_height`) that he may stand
    /// on and walks to straight from `from` on that floor, never a floor
    /// below or above; elsewhere `nearest_open`. A spot a quarter metre
    /// apart, nearest first.
    pub fn nearest_on_floor(&self, p: Vec2, from: Vec2, max_r: f32) -> Option<Vec2> {
        use crate::town_fill::steps;
        let Some(fine) = self.fine.as_deref() else { return self.nearest_open(p, max_r) };
        if !fine.by_a_piece(p.x, p.y) && !fine.by_a_piece(from.x, from.y) {
            return self.nearest_open(p, max_r);
        }
        let floor = self.place_height(from.x, from.y);
        let stands = |q: Vec2| {
            let feet = self.place_height(q.x, q.y);
            steps(feet, floor) && !self.blocked_on(q.x, q.y, feet)
        };
        if stands(p) {
            return Some(p);
        }
        // A straight walk on the floor from `from`: every quarter metre a
        // spot he stands on, a step at most from the one before.
        let walks = |q: Vec2| {
            let n = (from.distance(q) / crate::town_layout::FINE).ceil().max(1.0) as usize;
            let mut last = floor;
            (0..=n).all(|k| {
                let s = from.lerp(q, k as f32 / n as f32);
                let feet = self.place_height(s.x, s.y);
                let ok = steps(feet, last) && !self.blocked_on(s.x, s.y, feet);
                last = feet;
                ok
            })
        };
        let step = crate::town_layout::FINE;
        let reach = (max_r / step).ceil() as i32;
        let mut spots: Vec<(f32, Vec2)> = Vec::new();
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                let q = p + Vec2::new(dx as f32, dz as f32) * step;
                let d = q.distance_squared(p);
                if d <= max_r * max_r && stands(q) {
                    spots.push((d, q));
                }
            }
        }
        spots.sort_by(|a, b| a.0.total_cmp(&b.0));
        spots.iter().find(|s| walks(s.1)).or(spots.first()).map(|s| s.1)
    }

    /// The blocked cells that reach into the square of half-side `r` round
    /// `c`, each given to `f` as its two corners and whether it is a drum's
    /// floor cell read at `feet`: a fine cell over the wall's pieces
    /// (town_layout.rs `FineGround::blocked_cells`, a drum's floor cell read
    /// at `feet` where given), else a blocked vertex's 2 m square, at most
    /// four of them for a body narrower than a cell.
    #[inline]
    fn blocked_cells(&self, c: Vec2, r: f32, feet: Option<f32>, mut f: impl FnMut(Vec2, Vec2, bool)) {
        let (lo, hi) = (c - Vec2::splat(r), c + Vec2::splat(r));
        if let Some(fine) = self.fine.as_deref()
            && fine.meets(lo, hi)
        {
            fine.blocked_cells(c, r, feet, |p| self.vertex_blocked_at(p.x, p.y), f);
            return;
        }
        let (a, b) = (((lo - self.origin) / CELL).round(), ((hi - self.origin) / CELL).round());
        let (x0, x1) = ((a.x as usize).min(self.verts_x - 1), (b.x as usize).min(self.verts_x - 1));
        let (z0, z1) = ((a.y as usize).min(self.verts_z - 1), (b.y as usize).min(self.verts_z - 1));
        for gz in z0..=z1 {
            for gx in x0..=x1 {
                if self.blocked[gz * self.verts_x + gx] {
                    let v = self.origin + Vec2::new(gx as f32, gz as f32) * CELL;
                    f(v - Vec2::splat(0.5 * CELL), v + Vec2::splat(0.5 * CELL), false);
                }
            }
        }
    }

    /// The blocked ground a round body of radius `r` at `c` is deepest
    /// over: how deep (m), and the unit way that takes it off, along the
    /// line from the nearest blocked point to its centre. None where it is
    /// over none. With its centre on a blocked cell it is at least its
    /// radius deep, and the way off is to the nearest open ground
    /// (`way_off`). The river map's bridge deck is open whatever the mask
    /// holds (`blocked_at`).
    ///
    /// The distance to the nearest blocked point changes by no more than
    /// the body moves, so a body that was clear is never deeper than the
    /// step that took it there, past a face, a corner or a rail's end
    /// alike.
    #[cfg(test)]
    pub fn body_touch(&self, c: Vec2, r: f32) -> Option<(f32, Vec2)> {
        self.touch(c, r, None)
    }

    /// `body_touch` for a man whose feet are at `feet`, on the floor he
    /// stands on. Near a drum's floor cells (any within his radius and a
    /// cell), his room is one read, the same on the drum's cells and off
    /// them (`touch_floors`), so it does not jump at a door's line; with
    /// his centre where he may not stand (`blocked_on`) he is at least `r`
    /// deep. Elsewhere `body_touch` to the bit.
    #[cfg(test)]
    pub fn body_touch_on(&self, c: Vec2, r: f32, feet: f32) -> Option<(f32, Vec2)> {
        self.touch(c, r, Some(feet))
    }

    /// `body_touch` and `body_touch_on`.
    #[inline]
    fn touch(&self, c: Vec2, r: f32, feet: Option<f32>) -> Option<(f32, Vec2)> {
        if let Some(feet) = feet
            && let Some(fine) = self.fine.as_deref()
            && fine.floors_in(c - Vec2::splat(r + crate::town_layout::FINE), c + Vec2::splat(r + crate::town_layout::FINE))
        {
            return self.touch_floors(fine, c, r, feet);
        }
        let deck = !self.classic;
        let mut near2 = r * r;
        let mut at = None;
        self.blocked_cells(c, r, feet, |lo, hi, _| {
            let q = c.clamp(lo, hi);
            let d2 = c.distance_squared(q);
            if d2 < near2 && !(deck && bridge_deck_contains(q.x, q.y)) {
                near2 = d2;
                at = Some((q, lo, hi));
            }
        });
        let (q, lo, hi) = at?;
        if near2 > 0.0 {
            let d = near2.sqrt();
            return Some((r - d, (c - q) / d));
        }
        let (far, out) = self.way_off(c, lo, hi, feet);
        Some((r + far, out))
    }

    /// `body_touch_on` near a drum's floor cells: his room is the distance
    /// to stone and drops at the cells' centres round him, between them
    /// (as his height is, `floor_at`), and he is as deep as it lacks of
    /// `r`, along the way it grows. Each centre is read the same wherever
    /// he stands:
    /// - a drum cell with a floor of his (`FineGround::floor_of`) closed
    ///   by nothing but its nearness to stone, or open: that floor's
    ///   distance to stone or a drop (`Floor::sdf`), which reads the
    ///   model's stone finer than a cell and the next treads of a spiral as
    ///   footing;
    /// - any other drum cell (no floor of his there: a drop, a riser too
    ///   high, stone; or his floor closed by a drop beside it or a low
    ///   ceiling) and a blocked cell off the drums: minus half a cell, the
    ///   stone or drop at its centre, so a face along the cells' lines
    ///   reads as it does off the drums;
    /// - an open cell off the drums (the walk beside a door): the floors'
    ///   distance carried out to it from their cells
    ///   (`FineGround::floor_cone`), or its distance to a blocked cell off
    ///   the drums, whichever is less.
    ///
    /// Both are capped a body and a cell's diagonal out, past which they do
    /// not change his room.
    fn touch_floors(&self, fine: &crate::town_layout::FineGround, c: Vec2, r: f32, feet: f32) -> Option<(f32, Vec2)> {
        use crate::town_layout::FINE;
        if self.blocked_on(c.x, c.y, feet) {
            let o = fine.origin();
            let lo = o + ((c - o) / FINE).floor() * FINE;
            let (far, out) = self.way_off(c, lo, lo + Vec2::splat(FINE), Some(feet));
            return Some((r + far, out));
        }
        let cap = r + FINE * std::f32::consts::SQRT_2;
        let (nx, nz) = fine.dims();
        let at = |i: f32, k: f32| -> f32 {
            if i < 0.0 || k < 0.0 || i as usize >= nx || k as usize >= nz {
                return cap;
            }
            let (i, k) = (i as usize, k as usize);
            let p = fine.cell_centre(i, k);
            if fine.floors(p.x, p.y).is_some() {
                return match fine.floor_of(i, k, feet) {
                    Some(fl) if fl.open() || fl.sdf < 0.5 * FINE => fl.sdf.min(cap),
                    _ => -0.5 * FINE,
                };
            }
            if fine.blocked(p.x, p.y) == Some(true) {
                return -0.5 * FINE;
            }
            let mut d = fine.floor_cone(p, feet, cap);
            fine.blocked_cells(p, d, Some(feet), |q| self.vertex_blocked_at(q.x, q.y), |lo, hi, floor| {
                if !floor {
                    d = d.min(p.distance(p.clamp(lo, hi)));
                }
            });
            d
        };
        let g = (c - fine.origin()) / FINE - 0.5;
        let (i0, k0) = (g.x.floor(), g.y.floor());
        let (fx, fz) = (g.x - i0, g.y - k0);
        let (a, b, cc, d) = (at(i0, k0), at(i0 + 1.0, k0), at(i0, k0 + 1.0), at(i0 + 1.0, k0 + 1.0));
        let room = (1.0 - fz) * (a + (b - a) * fx) + fz * (cc + (d - cc) * fx);
        if room >= r {
            return None;
        }
        let grow = Vec2::new((1.0 - fz) * (b - a) + fz * (d - cc), (1.0 - fx) * (cc - a) + fx * (d - b)) / FINE;
        let rise = grow.length();
        Some(((r - room) / rise.max(1.0), grow.normalize_or_zero()))
    }

    /// From a centre `c` on the blocked cell from `lo` to `hi`: how far the
    /// nearest open ground is (m) and the unit way to it, the ground read
    /// at `feet` where given (`blocked_on`).
    /// - The nearest of the cell's four edges with open ground past it: a
    ///   rail's, a kerb's or a face's own edge.
    /// - With none (the cells round it are blocked too, inside a wall or a
    ///   rock), the nearest open point of a grid round `c`, a fine cell
    ///   apart on the maps with the wall and a metre elsewhere, out to
    ///   `WAY_OFF_REACH`.
    /// - With none there either, the cell's nearest edge.
    ///
    /// Read only for a body whose centre is on blocked ground: one placed
    /// there, or one the ground closed under (`carve_crater`).
    #[cold]
    fn way_off(&self, c: Vec2, lo: Vec2, hi: Vec2, feet: Option<f32>) -> (f32, Vec2) {
        let blocked = |p: Vec2| match feet {
            Some(feet) => self.blocked_on(p.x, p.y, feet),
            None => self.blocked_at(p.x, p.y),
        };
        let mut edges = [(c.x - lo.x, Vec2::NEG_X), (hi.x - c.x, Vec2::X), (c.y - lo.y, Vec2::NEG_Y), (hi.y - c.y, Vec2::Y)];
        edges.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (far, out) in edges {
            if !blocked(c + out * (far + BODY_PROBE)) {
                return (far, out);
            }
        }
        let h = if self.fine.is_some() { crate::town_layout::FINE } else { 0.5 * CELL };
        let mut best: Option<(f32, Vec2)> = None;
        for ring in 1..=(WAY_OFF_REACH / h) as i32 {
            // Nothing on this ring or a later one is nearer than the ring's
            // own distance.
            if best.is_some_and(|(d2, _)| d2 <= (ring as f32 * h).powi(2)) {
                break;
            }
            for k in -ring..=ring {
                for i in -ring..=ring {
                    if i.abs().max(k.abs()) != ring {
                        continue;
                    }
                    let to = Vec2::new(i as f32, k as f32) * h;
                    let d2 = to.length_squared();
                    if best.is_none_or(|(b, _)| d2 < b) && !blocked(c + to) {
                        best = Some((d2, to));
                    }
                }
            }
        }
        match best {
            Some((d2, to)) => (d2.sqrt(), to / d2.sqrt()),
            None => edges[0],
        }
    }

    /// How far a round body of radius `r` at `(x, z)` is over blocked
    /// ground, as the shift that takes it off: off the blocked ground it
    /// is deepest over, then off what it is over there (`body_touch`),
    /// `BODY_ROUNDS` times at most, which settles it in a corner between
    /// two faces. Zero where it is over none.
    #[cfg(test)]
    pub fn body_overlap(&self, x: f32, z: f32, r: f32) -> Vec2 {
        self.overlap(Vec2::new(x, z), r, None)
    }

    /// `body_overlap` for a man whose feet are at `feet`, on the floor he
    /// stands on (`body_touch_on`).
    #[cfg(test)]
    pub fn body_overlap_on(&self, x: f32, z: f32, feet: f32, r: f32) -> Vec2 {
        self.overlap(Vec2::new(x, z), r, Some(feet))
    }

    /// `body_overlap` and `body_overlap_on`.
    #[inline]
    fn overlap(&self, from: Vec2, r: f32, feet: Option<f32>) -> Vec2 {
        let mut c = from;
        for _ in 0..BODY_ROUNDS {
            match self.touch(c, r, feet) {
                Some((deep, out)) if deep > 0.1 * BODY_SKIN => c += out * deep,
                _ => break,
            }
        }
        c - from
    }

    /// Where a round body of radius `r` ends a step from `from` to `to`:
    /// the step as far as open ground lets it go. `to` itself, to the bit,
    /// where the ground changes nothing.
    /// - A step longer than half its radius is taken in parts that long at
    ///   most (`BODY_PARTS` of them at most), each settled before the next,
    ///   so it is turned along a face and round a corner, and its centre
    ///   never gets past a rail thinner than itself.
    /// - Over blocked ground at a part's end (`body_touch`, deeper than
    ///   `BODY_SKIN`) it is moved off it (`body_overlap`). From clear
    ///   ground that is no further than the part itself took it in, so the
    ///   ground only ever takes from a step what went into it, and never
    ///   throws a body.
    /// - A body that began the part over blocked ground (it was placed
    ///   there, or the ground closed under it) is not thrown off it either:
    ///   it ends the part no deeper than it began, less its share of `ease`
    ///   (m a step), so it steps off at that pace whatever pushes it.
    /// - A part that would end with its centre on blocked ground is not
    ///   taken.
    #[inline]
    pub fn body_step(&self, from: Vec2, to: Vec2, r: f32, ease: f32) -> Vec2 {
        self.step(from, to, r, ease, None)
    }

    /// `body_step` for a man whose feet are at `feet`, on the floor he
    /// stands on: in a drum's hall, on its stair and its roof, his floor's
    /// stone and drops (`body_touch_on`).
    #[inline]
    pub fn body_step_on(&self, from: Vec2, to: Vec2, r: f32, ease: f32, feet: f32) -> Vec2 {
        self.step(from, to, r, ease, Some(feet))
    }

    /// `body_step` and `body_step_on`.
    #[inline]
    fn step(&self, from: Vec2, to: Vec2, r: f32, ease: f32, feet: Option<f32>) -> Vec2 {
        if r == 0.0 {
            return to;
        }
        let step = to - from;
        let parts = ((step.length() / (0.5 * r)).ceil() as usize).clamp(1, BODY_PARTS);
        let (part, ease) = (step / parts as f32, ease / parts as f32);
        let mut c = from;
        let mut turned = false;
        for k in 1..=parts {
            let mut end = if k == parts && !turned { to } else { c + part };
            if let Some(feet) = feet
                && (self.near_floors(c, r) || self.near_floors(end, r))
            {
                let on = self.floor_slide(c, end, r, ease, feet);
                turned |= on != end;
                c = on;
                continue;
            }
            let mut touch = self.touch(end, r, feet);
            // Not onto blocked ground with its centre: the part is not taken.
            let held = touch.is_some_and(|(deep, _)| deep >= r);
            if held {
                end = c;
                touch = self.touch(c, r, feet);
            }
            let Some((deep, _)) = touch.filter(|&(deep, _)| deep > BODY_SKIN) else {
                turned |= held;
                c = end;
                continue;
            };
            turned = true;
            let before = if held { deep } else { self.touch(c, r, feet).map_or(0.0, |(d, _)| d) };
            let allowed = if before > BODY_SKIN { (before - ease).max(0.0) } else { 0.0 };
            c = if deep > allowed {
                end + self.overlap(end, r, feet) * ((deep - allowed) / deep)
            } else {
                end
            };
        }
        c
    }

    /// Whether a body of radius `r` at `c` reads its room from the drums'
    /// floors (`touch_floors`): a drum's floor cell lies within its radius
    /// and a cell.
    #[inline]
    fn near_floors(&self, c: Vec2, r: f32) -> bool {
        let reach = Vec2::splat(r + crate::town_layout::FINE);
        self.fine.as_deref().is_some_and(|f| f.floors_in(c - reach, c + reach))
    }

    /// One part of `body_step_on` from `c` to `end` near a drum's floors,
    /// for a body of radius `r` whose feet are at `feet`, `ease` its share
    /// of the step off stone. The floors' room is read between the cells'
    /// centres, so the way it grows at the part's end need not be the way
    /// it fell along the part, and a push off along it can go sideways.
    /// So the stone stops the part where it first takes the body in, and
    /// the rest of the part goes along the stone there:
    /// - over stone at `c`, he first steps off it by `ease` along the way
    ///   his room grows, and from there no part takes him deeper;
    /// - the part's end, where the body there is no deeper than allowed;
    /// - else the farthest point along the part that allows the body, then
    ///   the rest of the part less its share into the stone there, set off
    ///   the stone by what an arc round a curve leaves it short, or as far
    ///   along as the stone allows.
    ///
    /// Every point it ends on allows the body, and none is further from
    /// where he stepped from than the part is long (and a twentieth for an
    /// arc).
    fn floor_slide(&self, c: Vec2, end: Vec2, r: f32, ease: f32, feet: f32) -> Vec2 {
        let deep = |q: Vec2| self.touch(q, r, Some(feet)).map_or(0.0, |(d, _)| d);
        let here = self.touch(c, r, Some(feet));
        let before = here.map_or(0.0, |(d, _)| d);
        // Over stone he first steps off it by `ease` along the way his room
        // grows; from there the part may take him no deeper.
        let (from, allowed) = match here {
            Some((d, n)) if d > BODY_SKIN => {
                let off = c + n * ease.min(d);
                let left = deep(off);
                if left >= before {
                    return c;
                }
                (off, left)
            }
            _ => (c, 0.0),
        };
        let fits = |q: Vec2| deep(q) <= allowed + BODY_SKIN;
        let end = end + (from - c);
        if fits(end) {
            return end;
        }
        // The farthest of `a + way * t` for t in [0, 1] that allows the
        // body, `a` allowing it, and the nearest past it that does not.
        let farthest = |a: Vec2, way: Vec2| {
            let (mut lo, mut hi) = (0.0f32, 1.0f32);
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                if fits(a + way * mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (a + way * lo, a + way * hi)
        };
        let part = end - from;
        let (q, past) = farthest(from, part);
        let Some((_, n)) = self.touch(past, r, Some(feet)) else { return q };
        let rest = end - q;
        let along = rest - n * rest.dot(n).min(0.0);
        let slid = q + along;
        if fits(slid) {
            return slid;
        }
        // Round a curve the rest along the stone leaves the body a little
        // over it: set off by that, where that keeps to the part's length.
        let set = slid + self.overlap(slid, r, Some(feet));
        if set.distance(from) <= 1.05 * part.length() + 2e-3 && fits(set) {
            return set;
        }
        farthest(q, along).0
    }

    /// The nearest open vertex to `p` within `max_r` metres, `p` itself
    /// when its own vertex is open; None with no open vertex that near.
    /// A man placed on blocked ground (a spawn or a deployment whose
    /// block overlaps a wall's foot) stands there instead, since a man
    /// whose centre is on a blocked vertex could never move again.
    pub fn nearest_open(&self, p: Vec2, max_r: f32) -> Option<Vec2> {
        if !self.blocked_at(p.x, p.y) {
            return Some(p);
        }
        let g = ((p - self.origin) / CELL).round();
        let (cx, cz) = (g.x as i64, g.y as i64);
        let reach = (max_r / CELL).ceil() as i64;
        let mut best: Option<(f32, Vec2)> = None;
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                let (x, z) = (cx + dx, cz + dz);
                if x < 0 || z < 0 || x >= self.verts_x as i64 || z >= self.verts_z as i64 {
                    continue;
                }
                let v = self.origin + Vec2::new(x as f32, z as f32) * CELL;
                if self.blocked[z as usize * self.verts_x + x as usize] || self.blocked_at(v.x, v.y) {
                    continue;
                }
                let d = v.distance_squared(p);
                if d <= max_r * max_r && best.is_none_or(|b| d < b.0) {
                    best = Some((d, v));
                }
            }
        }
        best.map(|b| b.1)
    }

    /// The radius a soldier's body keeps off blocked ground on this map
    /// (`body_free`): half the body the contact between two soldiers uses
    /// (sim/soldier/body.rs `ready_body`, 0.9 m under the friction
    /// contact), so stone stops a man where another man would, or nothing
    /// where no ground blocks.
    #[inline]
    pub fn body_radius(&self) -> f32 {
        if self.kind.has_blocked_ground() { crate::sim::soldier::ready_body() * 0.5 } else { 0.0 }
    }

    /// `body_radius` for a soldier of `kind`: the radius his own body keeps
    /// off blocked ground (unit_types.rs `body_radius`). The regiment's
    /// lanes and places on a walk are laid out with `body_radius`.
    #[inline]
    pub fn body_radius_of(&self, kind: u8) -> f32 {
        if self.kind.has_blocked_ground() { crate::sim::soldier::stone_radius(kind as usize) } else { 0.0 }
    }

    /// Wading slow multiplier: WADE_SLOW inside the channel, 1.0 on
    /// land — and on the bridge deck, which stays dry. Applied next to
    /// the slope penalty in the movement pass.
    #[inline]
    pub fn wade_mult(&self, x: f32, z: f32) -> f32 {
        if self.classic {
            return 1.0;
        }
        let d = (x - river_center_x(z)).abs();
        if d < river_half_width(z) && !bridge_deck_contains(x, z) {
            WADE_SLOW
        } else {
            1.0
        }
    }

    /// Whether the ground at vertex `(x, z)` carries the town's stone: a
    /// cell at the vertex reaches into a block of the wall's pieces
    /// (town_layout.rs `FineGround::by_a_piece`). The pieces, their floors
    /// and their stone columns stand at fixed heights over the drawn ground
    /// (`ground_at`), which reads the four vertices of a cell. A cell is no
    /// wider than a block, so a cell that reaches into a block has a corner
    /// in it: the vertex or one of its eight neighbours.
    fn holds_stone(&self, x: usize, z: usize) -> bool {
        let Some(fine) = self.fine.as_ref() else {
            return false;
        };
        let (x1, z1) = ((x + 1).min(self.verts_x - 1), (z + 1).min(self.verts_z - 1));
        (z.saturating_sub(1)..=z1).any(|vz| {
            (x.saturating_sub(1)..=x1).any(|vx| {
                let p = self.origin + Vec2::new(vx as f32, vz as f32) * CELL;
                fine.by_a_piece(p.x, p.y)
            })
        })
    }

    /// Carve a crater: smooth depression + small raised rim. Marks chunks
    /// dirty. A vertex whose ground carries the town's stone
    /// (`holds_stone`) keeps its height, so the stone stays on its ground,
    /// and a crater that moves no vertex leaves the terrain as it was.
    pub fn carve_crater(&mut self, center: Vec2, radius: f32, depth: f32) {
        let rim_r = radius * 1.35;
        let gmin = ((center - rim_r - self.origin) / CELL).floor();
        let gmax = ((center + rim_r - self.origin) / CELL).ceil();
        let x0 = (gmin.x.max(0.0)) as usize;
        let z0 = (gmin.y.max(0.0)) as usize;
        let x1 = (gmax.x as usize).min(self.verts_x - 1);
        let z1 = (gmax.y as usize).min(self.verts_z - 1);
        let mut risen = 0.0f32;
        let mut any_changed = false;
        for z in z0..=z1 {
            for x in x0..=x1 {
                let p = self.origin + Vec2::new(x as f32, z as f32) * CELL;
                let d = p.distance(center);
                let dh = if d < radius {
                    let t = 1.0 - (d / radius) * (d / radius);
                    -depth * t * t
                } else if d < rim_r {
                    let t = (d - radius) / (rim_r - radius);
                    depth * 0.12 * (1.0 - t * t)
                } else {
                    continue;
                };
                if self.holds_stone(x, z) {
                    continue;
                }
                any_changed = true;
                self.heights[z * self.verts_x + x] += dh;
                risen = risen.max(dh);
                if let Some(ground) = &mut self.ground {
                    ground[z * self.verts_x + x] += dh;
                }
            }
        }
        if !any_changed {
            return;
        }
        self.deformed = true;
        self.ground_risen += risen;
        // Refresh the blocked mask over the touched area (one vertex of
        // margin: the slope rule reads 4-neighbors). Maps without
        // blocked ground never block.
        if self.kind.has_blocked_ground() {
            let bx0 = x0.saturating_sub(1);
            let bz0 = z0.saturating_sub(1);
            let bx1 = (x1 + 1).min(self.verts_x - 1);
            let bz1 = (z1 + 1).min(self.verts_z - 1);
            for z in bz0..=bz1 {
                for x in bx0..=bx1 {
                    self.blocked[z * self.verts_x + x] =
                        blocked_vertex(&self.heights, self.open.as_deref(), self.grid_verts(), x, z);
                }
            }
        }
        // Normals read one neighbor beyond each vertex. Include both copies
        // of boundary vertices whose stencil touches the deformed region.
        let (chunks_x, chunks_z) = self.chunk_counts();
        let cx0 = x0.saturating_sub(2) / CHUNK_CELLS;
        let cz0 = z0.saturating_sub(2) / CHUNK_CELLS;
        let cx1 = ((x1 + 1) / CHUNK_CELLS).min(chunks_x - 1);
        let cz1 = ((z1 + 1) / CHUNK_CELLS).min(chunks_z - 1);
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                self.dirty[cz * chunks_x + cx] = true;
            }
        }
    }

    /// `raycast` with the town models' stone: the ray's first point in a
    /// stone column near the pieces (town_layout.rs `FineGround::column`,
    /// slices over the drawn ground) before it meets the surface, else the
    /// surface's hit. Steps a tenth of a metre near the pieces, a metre
    /// elsewhere (a piece's block is 4 m).
    pub fn raycast_stone(&self, ray: Ray3d) -> Option<Vec3> {
        let hit = self.raycast(ray);
        let Some(fine) = self.fine.as_ref() else { return hit };
        let dir = ray.direction.as_vec3();
        let end = hit.map_or(2000.0, |h| (h - ray.origin).length());
        let mut t = 0.0f32;
        while t < end {
            let p = ray.origin + dir * t;
            if fine.by_a_piece(p.x, p.z) {
                let col = fine.column(p.x, p.z);
                let s = ((p.y - self.ground_at(p.x, p.z)) / crate::town_fill::SLICE).floor();
                if col != 0 && (0.0..crate::town_fill::SLICES as f32).contains(&s) && (col >> s as u32) & 1 == 1 {
                    return Some(p);
                }
                t += 0.1;
            } else {
                t += 1.0;
            }
        }
        hit
    }

    /// March a ray to the surface. Returns the hit point.
    pub fn raycast(&self, ray: Ray3d) -> Option<Vec3> {
        let mut t = 0.0f32;
        let mut prev_t = 0.0f32;
        let dir = ray.direction.as_vec3();
        // The overview can see across the large field from beyond its edge.
        // Keep the same step and bisection accuracy at that longer distance.
        let steps = if self.kind.is_large() {
            4000
        } else {
            1500
        };
        for _ in 0..steps {
            let p = ray.origin + dir * t;
            if p.y < self.height_at(p.x, p.z) {
                // Bisect between prev_t and t.
                let (mut lo, mut hi) = (prev_t, t);
                for _ in 0..10 {
                    let mid = 0.5 * (lo + hi);
                    let q = ray.origin + dir * mid;
                    if q.y < self.height_at(q.x, q.z) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(ray.origin + dir * (0.5 * (lo + hi)));
            }
            prev_t = t;
            t += 1.5;
        }
        None
    }
}

/// Mask rule per vertex: what a structure decides where one does
/// (`open`), else the step rule.
fn blocked_vertex(
    heights: &[f32],
    open: Option<&[Option<bool>]>,
    dims: (usize, usize),
    x: usize,
    z: usize,
) -> bool {
    match open.and_then(|o| o[z * dims.0 + x]) {
        Some(open) => !open,
        None => vertex_blocked(heights, dims, x, z),
    }
}

/// The step rule per vertex: a face steeper than SLOPE_BLOCK against any
/// 4-neighbor (terrace risers, gorge walls, crater lips). The river
/// itself is wadeable and never blocks.
pub(crate) fn vertex_blocked(heights: &[f32], (verts_x, verts_z): (usize, usize), x: usize, z: usize) -> bool {
    let h = heights[z * verts_x + x];
    let mut max_d = 0.0f32;
    if x > 0 {
        max_d = max_d.max((h - heights[z * verts_x + x - 1]).abs());
    }
    if x + 1 < verts_x {
        max_d = max_d.max((h - heights[z * verts_x + x + 1]).abs());
    }
    if z > 0 {
        max_d = max_d.max((h - heights[(z - 1) * verts_x + x]).abs());
    }
    if z + 1 < verts_z {
        max_d = max_d.max((h - heights[(z + 1) * verts_x + x]).abs());
    }
    max_d / CELL >= SLOPE_BLOCK
}

/// Original heights identify exposed crater soil without changing the sim surface.
#[derive(Resource, Default)]
pub(crate) struct TerrainChunks {
    meshes: Vec<Handle<Mesh>>,
    original_heights: Vec<f32>,
    material: Option<Handle<GroundMaterial>>,
    band_material: Option<Handle<StandardMaterial>>,
    /// Every map's textures, held so a map switch finds them loaded.
    warm: Vec<Handle<Image>>,
    /// The map the chunks show and its `Terrain::generation`; the chunks
    /// are rebuilt when the terrain becomes another, or the same map
    /// built again.
    built_for: Option<(MapKind, u64)>,
}

const GROUND_TEXTURES: [&str; 9] = [
    "terrain/pasture_natural_color.ktx2",
    "terrain/pasture_color.ktx2",
    "terrain/pasture_normal_roughness.ktx2",
    "terrain/earth_color.ktx2",
    "terrain/earth_normal_roughness.ktx2",
    "terrain/stony_soil_color.ktx2",
    "terrain/stony_soil_normal_roughness.ktx2",
    "terrain/grassland_layout_color.ktx2",
    "terrain/hill_layout_color.ktx2",
];

type GroundMaterial = ExtendedMaterial<StandardMaterial, GroundLayers>;

/// One terrain chunk entity.
#[derive(Component)]
struct GroundChunk;

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
struct GroundLayers {
    #[texture(100)]
    #[sampler(101)]
    pasture: Handle<Image>,
    #[texture(102)]
    pasture_normal: Handle<Image>,
    #[texture(103)]
    stone: Handle<Image>,
    #[texture(104)]
    stone_normal: Handle<Image>,
    #[texture(105)]
    earth: Handle<Image>,
    #[texture(106)]
    earth_normal: Handle<Image>,
    #[texture(107)]
    #[sampler(108)]
    coverage: Handle<Image>,
    #[uniform(109)]
    coverage_bounds: Vec4,
    #[uniform(110)]
    natural_ground: u32,
}

impl MaterialExtension for GroundLayers {
    fn fragment_shader() -> ShaderRef {
        "shaders/terrain.wgsl".into()
    }
}

pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<TerrainChunks>()
            .add_plugins(MaterialPlugin::<GroundMaterial>::default())
            .add_systems(Startup, spawn_chunks)
            .add_systems(
                Update,
                (rebuild_chunks.after(MapRebuild), crater_tool, remesh_dirty, decide_terrain_casting).chain(),
            );
    }
}

/// Every ground texture is loaded, and the ground has its material.
pub(crate) fn ground_loaded(chunks: &TerrainChunks, assets: &AssetServer) -> bool {
    chunks.material.is_some() && chunks.warm.iter().all(|h| assets.is_loaded_with_dependencies(h.id()))
}

/// The terrain the sim walks on: built at launch from the chosen map and
/// built again when the map changes (`MapRebuild`). The ground's meshes
/// are `TerrainPlugin`'s.
pub struct TerrainDataPlugin;

impl Plugin for TerrainDataPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<MapChanged>()
            .add_systems(PreStartup, generate_terrain)
            .add_systems(Update, rebuild_terrain.in_set(MapRebuild));
    }
}

pub(crate) fn fbm(p: Vec2) -> f32 {
    fn lattice(xi: i32, zi: i32) -> f32 {
        let ux = xi as u32;
        let uz = zi as u32;
        hash01(ux.wrapping_mul(0x9E37_79B1) ^ uz.wrapping_mul(0x85EB_CA77))
    }
    fn value_noise(p: Vec2) -> f32 {
        let x0 = p.x.floor();
        let z0 = p.y.floor();
        let fx = p.x - x0;
        let fz = p.y - z0;
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sz = fz * fz * (3.0 - 2.0 * fz);
        let (xi, zi) = (x0 as i32, z0 as i32);
        let v00 = lattice(xi, zi);
        let v10 = lattice(xi + 1, zi);
        let v01 = lattice(xi, zi + 1);
        let v11 = lattice(xi + 1, zi + 1);
        let a = v00 + (v10 - v00) * sx;
        let b = v01 + (v11 - v01) * sx;
        (a + (b - a) * sz) * 2.0 - 1.0
    }
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    for _ in 0..4 {
        sum += value_noise(p * freq) * amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum
}

// ---- River -------------------------------------------------------------
// A shallow, fordable river meandering north-south through the midfield.
// Purely visual for now: the bed is carved into the heightfield and the
// water surface (water.rs) follows the same three functions.

/// River centerline: x as a function of z.
pub fn river_center_x(z: f32) -> f32 {
    110.0 * (z * 0.0055 + 0.9).sin() + 55.0 * (z * 0.0017 + 2.6).sin()
}

/// Channel half-width (to the shoreline), varies along the course.
pub fn river_half_width(z: f32) -> f32 {
    14.0 + 4.0 * (z * 0.011 + 0.5).sin()
}

/// Water surface height, gently falling from north to south.
pub fn river_water_level(z: f32) -> f32 {
    0.5 + z * 0.008
}

/// Max bed depth below the water surface (channel center): wading
/// depth — the whole river is fordable, just slow (M2TW shallows).
pub const RIVER_DEPTH: f32 = 0.6;
/// Bank rise per unit t (t = distance / half-width) past the shoreline.
pub(crate) const RIVER_BANK: f32 = 3.0;
/// River-shaped corridor half-width in units of t (beyond: untouched).
pub const RIVER_CORRIDOR: f32 = 2.3;

// ---- Bridge -------------------------------------------------------------
// One stone bridge (south half): a solid deck over the channel. Not a
// required crossing — the river is wadeable everywhere — but units on
// the deck stay dry and keep full speed, so it emerges as the fast
// route with zero pathfinding.

/// z of the bridge crossing (south half).
pub const BRIDGE_Z: f32 = 130.0;
/// Half-width of the bridge deck along z (the walkable band).
pub const BRIDGE_HALF_SPAN: f32 = 6.0;
/// Deck height above the local water level.
pub const BRIDGE_DECK_LIFT: f32 = 1.5;

/// Slope (rise per meter) at which ground becomes impassable: terrace
/// risers, gorge walls, crater lips. Below this the slope penalty only.
pub const SLOPE_BLOCK: f32 = 1.0;
/// Speed multiplier while wading the channel.
pub const WADE_SLOW: f32 = 0.55;

/// Deck half-length across the channel: it lands where the carved
/// bank profile reaches deck height (wl + (t−1)·BANK = wl + LIFT).
pub fn bridge_deck_half_len(z: f32) -> f32 {
    (1.0 + BRIDGE_DECK_LIFT / RIVER_BANK) * river_half_width(z)
}

/// The bridge deck rectangle (x across the channel, z along it).
/// Units inside it walk at deck height and are never "in the water".
pub fn bridge_deck_contains(x: f32, z: f32) -> bool {
    (z - BRIDGE_Z).abs() < BRIDGE_HALF_SPAN
        && (x - river_center_x(z)).abs() < bridge_deck_half_len(z)
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Riverbed depth below the water at normalized distance t (0 at shore).
pub fn river_bed_depth(t: f32) -> f32 {
    RIVER_DEPTH * (1.0 - t * t).max(0.0).powf(0.75)
}

/// Broad asymmetric shoulders frame an open lowland. Analytic falloffs avoid
/// ridge cusps and circular slope breaks through the deployment area.
fn classic_height(p: Vec2) -> f32 {
    fn shoulder(p: Vec2, center: Vec2, radii: Vec2, angle: f32, height: f32) -> f32 {
        let q = Mat2::from_angle(angle) * (p - center) / radii;
        height * (-q.length_squared()).exp()
    }
    let west = shoulder(
        p,
        Vec2::new(-390.0, -100.0),
        Vec2::new(190.0, 430.0),
        0.2,
        17.0,
    );
    let east = shoulder(
        p,
        Vec2::new(380.0, 160.0),
        Vec2::new(230.0, 410.0),
        -0.45,
        13.0,
    );
    let north = shoulder(
        p,
        Vec2::new(-60.0, -390.0),
        Vec2::new(450.0, 170.0),
        0.15,
        8.0,
    );
    let south = shoulder(
        p,
        Vec2::new(80.0, 430.0),
        Vec2::new(420.0, 240.0),
        -0.2,
        4.0,
    );
    let valley = (p.x - 0.18 * p.y - 30.0 * (p.y / 240.0).sin()) / 155.0;
    let detail = fbm(Mat2::from_angle(0.61) * p / 190.0 + Vec2::new(11.8, 46.2)) * 0.65;
    5.0 + p.x * 0.002 - p.y * 0.003 + west + east + north + south - 3.0 * (-valley * valley).exp()
        + detail
}

/// Gentle rolls through the open 1700 m square, with hills outside it.
/// Cosines along z give both deployment sides the same central relief.
fn big_grassland_height(p: Vec2) -> f32 {
    let rolls = 1.5 * (p.x / 340.0).cos() * (p.y / 420.0).cos()
        + 0.7 * (p.x / 210.0).sin() * (p.y / 300.0).cos();
    let west = 23.0 * smoothstep(850.0, 950.0, -p.x)
        * (-((p.x + 950.0) / 145.0).powi(2) - ((p.y + 350.0) / 460.0).powi(2)).exp();
    let east = 14.0 * smoothstep(850.0, 970.0, p.x)
        * (-((p.x - 970.0) / 165.0).powi(2) - ((p.y - 200.0) / 520.0).powi(2)).exp();
    let north = 6.0 * smoothstep(850.0, 1000.0, -p.y)
        * (-((p.x + 350.0) / 650.0).powi(2)).exp();
    let south = 4.0 * smoothstep(850.0, 1000.0, p.y)
        * (-((p.x - 300.0) / 700.0).powi(2)).exp();
    5.0 + rolls + west + east + north + south
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct HeightMapConfig {
    heightmap: String,
    height_scale_m: f32,
}

/// Linear 16-bit samples in metres, row-major from the negative-z edge.
struct FileHeightMap {
    width: usize,
    height: usize,
    samples: Vec<f32>,
}

impl FileHeightMap {
    fn load(path: &std::path::Path) -> Result<Self, String> {
        let json = crate::game_files::read(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let config: HeightMapConfig = serde_json::from_slice(&json)
            .map_err(|e| format!("invalid {}: {e}", path.display()))?;
        let image_path = path.parent().unwrap().join(&config.heightmap);
        let bytes = crate::game_files::read(&image_path)
            .map_err(|e| format!("cannot read {}: {e}", image_path.display()))?;
        Self::decode(&bytes, config.height_scale_m)
            .map_err(|e| format!("{}: {e}", image_path.display()))
    }

    fn decode(bytes: &[u8], height_scale_m: f32) -> Result<Self, String> {
        if !height_scale_m.is_finite() || height_scale_m <= 0.0 {
            return Err("height_scale_m must be finite and positive".into());
        }
        let image = Image::from_buffer(
            bytes,
            ImageType::Extension("png"),
            CompressedImageFormats::NONE,
            false,
            ImageSampler::Default,
            RenderAssetUsages::MAIN_WORLD,
        )
        .map_err(|e| format!("cannot decode heightmap: {e}"))?;
        if image.texture_descriptor.format != TextureFormat::R16Uint {
            return Err("heightmap must be a 16-bit greyscale PNG without alpha".into());
        }
        let (width, height) = (image.width() as usize, image.height() as usize);
        if width < 2 || height < 2 {
            return Err("heightmap needs at least two vertices on each axis".into());
        }
        let data = image.data.ok_or("heightmap has no sample data")?;
        if data.len() != width * height * 2 {
            return Err("heightmap sample count does not match its dimensions".into());
        }
        // Bevy decodes 16-bit PNG samples to native-endian u16 bytes.
        let samples = data
            .chunks_exact(2)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f32 / 65535.0 * height_scale_m)
            .collect();
        Ok(Self {
            width,
            height,
            samples,
        })
    }

    /// Bilinear interpolation in source pixel coordinates, including both edges.
    fn sample(&self, x: f32, z: f32) -> f32 {
        let x = x.clamp(0.0, (self.width - 1) as f32);
        let z = z.clamp(0.0, (self.height - 1) as f32);
        let (x0, z0) = (x as usize, z as usize);
        let (x1, z1) = ((x0 + 1).min(self.width - 1), (z0 + 1).min(self.height - 1));
        let a = self.samples[z0 * self.width + x0];
        let b = self.samples[z0 * self.width + x1];
        let c = self.samples[z1 * self.width + x0];
        let d = self.samples[z1 * self.width + x1];
        let upper = a + (b - a) * (x - x0 as f32);
        let lower = c + (d - c) * (x - x0 as f32);
        upper + (lower - upper) * (z - z0 as f32)
    }
}

fn generate_terrain(mut commands: Commands) {
    commands.insert_resource(build_terrain(MapKind::from_env()));
}

/// The heightfield and blocked mask of one map. Hill maps read a shared
/// image; the other maps use analytic heights. River carves its channel
/// and terraces, while the town and obstacle maps add their raised blocks.
pub(crate) fn build_terrain(kind: MapKind) -> Terrain {
    let (verts_x, verts_z) = kind.grid_verts();
    let (chunks_x, chunks_z) = kind.chunk_counts();
    let classic = kind != MapKind::River;
    let origin = Vec2::new(
        -(verts_x as f32 - 1.0) * CELL * 0.5,
        -(verts_z as f32 - 1.0) * CELL * 0.5,
    );
    let hill = if kind.on_hill() {
        let path = crate::util::game_root().join("assets/terrain/hill.json");
        let source = FileHeightMap::load(&path).unwrap_or_else(|e| panic!("hill terrain: {e}"));
        assert_eq!((source.width, source.height), MapKind::Hill.grid_verts(),
                   "hill terrain: expected a 513 by 385 vertex heightmap");
        Some(source)
    } else {
        None
    };
    let mut heights = vec![0.0f32; verts_x * verts_z];
    let obstacle_blocks = if kind == MapKind::Obstacles {
        crate::obstacle_map::blocks()
    } else {
        Vec::new()
    };
    for z in 0..verts_z {
        for x in 0..verts_x {
            let p = origin + Vec2::new(x as f32, z as f32) * CELL;
            if kind == MapKind::Obstacles {
                heights[z * verts_x + x] = crate::obstacle_map::height(p, &obstacle_blocks);
                continue;
            }
            if let Some(source) = &hill {
                let scale = if kind == MapKind::BigHill { 2.0 } else { 1.0 };
                heights[z * verts_x + x] = source.sample(x as f32 / scale, z as f32 / scale) * scale;
                continue;
            }
            if matches!(kind, MapKind::BigGrassland | MapKind::Town) {
                heights[z * verts_x + x] = big_grassland_height(p);
                continue;
            }
            if matches!(kind, MapKind::Grassland | MapKind::Sandbox | MapKind::LineDebug) {
                heights[z * verts_x + x] = classic_height(p);
                continue;
            }
            // Experimental river base: rolling landforms and ridged peaks.
            let base = fbm(p / 320.0) * 22.0;
            let detail = fbm(p / 90.0 + Vec2::splat(37.7)) * 4.5;
            let r = 1.0 - fbm(p / 260.0 + Vec2::splat(91.3)).abs().min(1.0);
            let ridged = r * r * 16.0;
            let mut h = base + detail + ridged;
            // Soften (not flatten) the central battlefield: rolling and
            // readable in the middle, dramatic on the outskirts.
            let center_dist = (p.length() - 140.0).max(0.0) / 260.0;
            h *= 0.35 + 0.65 * center_dist.min(1.0);
            // Bias up so the battlefield sits in the grass bands; dirt only
            // in real hollows and crater floors.
            h += 2.6;
            if !classic {
                // Terraced highlands: partially quantize the TALL ground
                // into 3.5 m steps — flat shading turns the risers into
                // angled plateau faces, and the blocked mask makes those
                // massifs impassable (M2TW mountains framing the field).
                // Mid-height hills stay smooth and traversable.
                let ts = smoothstep(15.0, 26.0, h);
                if ts > 0.0 {
                    const STEP: f32 = 3.5;
                    let hq = (h / STEP).round() * STEP;
                    h += (hq - h) * ts * 0.8;
                }
                // River channel: exact bed profile inside the shoreline,
                // banks blended out to t = RIVER_CORRIDOR. Carving after
                // everything else so the river always wins; at the mountainous
                // map edges this cuts a gorge.
                let d = (p.x - river_center_x(p.y)).abs();
                let t = d / river_half_width(p.y);
                if t < RIVER_CORRIDOR {
                    let wl = river_water_level(p.y);
                    let prof = if t <= 1.0 {
                        wl - river_bed_depth(t)
                    } else {
                        wl + (t - 1.0) * RIVER_BANK
                    };
                    let s = smoothstep(1.0, RIVER_CORRIDOR, t);
                    h = prof + (h - prof) * s;
                }
            }
            heights[z * verts_x + x] = h;
        }
    }
    if kind == MapKind::Town {
        crate::obstacle_map::raise_blocks(&mut heights, origin, (verts_x, verts_z), &crate::obstacle_map::town_blocks());
    }
    let (ground, open) = if kind.has_wall() {
        let pieces = crate::town_layout::pieces(kind);
        let level = crate::town_layout::level_ground(&mut heights, origin, (verts_x, verts_z), &pieces);
        info!("terrain: the {} map's wall stands at {level:.2} m", kind.label());
        let sim = crate::town_layout::sim_ground(&heights, origin, (verts_x, verts_z), &pieces, &crate::town_fill::models());
        (Some(std::mem::replace(&mut heights, sim.heights)), Some(sim.open))
    } else {
        (None, None)
    };
    let mut blocked = vec![false; verts_x * verts_z];
    if kind.has_blocked_ground() {
        for z in 0..verts_z {
            for x in 0..verts_x {
                blocked[z * verts_x + x] = blocked_vertex(&heights, open.as_deref(), (verts_x, verts_z), x, z);
            }
        }
    }
    info!(
        "terrain: {} map, {:.0} x {:.0} m, {verts_x} x {verts_z} vertices, {} chunks, {} triangles",
        kind.label(),
        (verts_x - 1) as f32 * CELL,
        (verts_z - 1) as f32 * CELL,
        chunks_x * chunks_z,
        (verts_x - 1) * (verts_z - 1) * 2,
    );
    let mut terrain = Terrain {
        heights,
        ground,
        verts_x,
        verts_z,
        blocked,
        open,
        fine: None,
        ground_risen: 0.0,
        kind,
        classic,
        origin,
        dirty: vec![false; chunks_x * chunks_z],
        deformed: false,
        generation: 0,
    };
    if kind.has_wall() {
        let t = &terrain;
        let natural = |p: Vec2| {
            let g = ((p - t.origin) / CELL).round();
            let (x, z) = ((g.x.max(0.0) as usize).min(t.verts_x - 1), (g.y.max(0.0) as usize).min(t.verts_z - 1));
            vertex_blocked(t.ground_heights(), (t.verts_x, t.verts_z), x, z)
        };
        let pieces = crate::town_layout::pieces(kind);
        let models = crate::town_fill::models();
        let fine = crate::town_layout::fine_ground(&pieces, &models, |p| t.ground_at(p.x, p.y), natural);
        terrain.fine = Some(std::sync::Arc::new(fine));
    }
    terrain
}

fn ground_texture(assets: &AssetServer, path: &'static str) -> Handle<Image> {
    assets
        .load_builder()
        .with_settings(move |settings: &mut ImageLoaderSettings| {
            settings.is_srgb = path.ends_with("_color.ktx2");
            let address_mode = if path == "terrain/grassland_layout_color.ktx2" {
                ImageAddressMode::ClampToEdge
            } else {
                ImageAddressMode::Repeat
            };
            settings.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
                address_mode_u: address_mode,
                address_mode_v: address_mode,
                anisotropy_clamp: ground_anisotropy(),
                ..ImageSamplerDescriptor::linear()
            });
        })
        .load(path)
}

/// The ground textures' anisotropy clamp: 8, or `FL_GROUND_ANISO` from 1
/// to 16, for measuring. Read once.
fn ground_anisotropy() -> u16 {
    static N: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::util::env_or("FL_GROUND_ANISO", 8_u16).clamp(1, 16))
}

fn ground_base() -> StandardMaterial {
    StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.95,
        reflectance: 0.05,
        ..default()
    }
}

/// Pasture maps use authored colour layouts and natural grass detail.
/// The other maps derive coverage from their relief and stony slopes.
fn ground_layers(assets: &AssetServer, images: &mut Assets<Image>, terrain: &Terrain) -> GroundLayers {
    let hill = terrain.kind.on_hill();
    let authored = hill
        || matches!(terrain.kind, MapKind::Grassland | MapKind::BigGrassland | MapKind::Sandbox | MapKind::LineDebug | MapKind::Town);
    GroundLayers {
        pasture: ground_texture(
            assets,
            if authored {
                "terrain/pasture_natural_color.ktx2"
            } else {
                "terrain/pasture_color.ktx2"
            },
        ),
        pasture_normal: ground_texture(assets, "terrain/pasture_normal_roughness.ktx2"),
        stone: ground_texture(
            assets,
            if authored {
                "terrain/earth_color.ktx2"
            } else {
                "terrain/stony_soil_color.ktx2"
            },
        ),
        stone_normal: ground_texture(
            assets,
            if authored {
                "terrain/earth_normal_roughness.ktx2"
            } else {
                "terrain/stony_soil_normal_roughness.ktx2"
            },
        ),
        earth: ground_texture(assets, "terrain/earth_color.ktx2"),
        earth_normal: ground_texture(assets, "terrain/earth_normal_roughness.ktx2"),
        coverage: if hill {
            ground_texture(assets, "terrain/hill_layout_color.ktx2")
        } else if authored {
            ground_texture(assets, "terrain/grassland_layout_color.ktx2")
        } else {
            images.add(ground_coverage(terrain))
        },
        coverage_bounds: if authored {
            Vec4::new(
                terrain.origin.x,
                terrain.origin.y,
                (terrain.verts_x - 1) as f32 * CELL,
                (terrain.verts_z - 1) as f32 * CELL,
            )
        } else {
            Vec4::new(
                terrain.origin.x - CELL * 0.5,
                terrain.origin.y - CELL * 0.5,
                terrain.verts_x as f32 * CELL,
                terrain.verts_z as f32 * CELL,
            )
        },
        // Mode 1 includes the grassland artwork's eastern meadow blend.
        natural_ground: if hill { 2 } else { u32::from(authored) },
    }
}

/// A map change builds the new map's field. The ground's chunks follow it
/// (`rebuild_chunks`), so switching map sizes leaves neither missing
/// ground nor chunks from the previous field.
fn rebuild_terrain(mut changes: MessageReader<MapChanged>, mut terrain: ResMut<Terrain>) {
    let Some(MapChanged(kind)) = changes.read().last().copied() else {
        return;
    };
    if kind == terrain.kind {
        return;
    }
    let t0 = Instant::now();
    *terrain = build_terrain(kind);
    debug!("terrain rebuilt as {} in {:.2} ms", kind.label(), t0.elapsed().as_secs_f32() * 1000.0);
}

/// The ground's chunks for a terrain that became another map.
#[allow(clippy::too_many_arguments)]
fn rebuild_chunks(
    terrain: Res<Terrain>,
    mut chunks: ResMut<TerrainChunks>,
    mut materials: ResMut<Assets<GroundMaterial>>,
    assets: Res<AssetServer>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
    chunk_entities: Query<Entity, With<GroundChunk>>,
) {
    if chunks.built_for == Some((terrain.kind, terrain.generation)) {
        return;
    }
    let kind = terrain.kind;
    let t0 = Instant::now();
    chunks.built_for = Some((kind, terrain.generation));
    chunks.original_heights = terrain.ground_heights().to_vec();
    let material = materials.add(GroundMaterial {
        base: ground_base(),
        extension: ground_layers(&assets, &mut images, &terrain),
    });
    for e in &chunk_entities {
        commands.entity(e).despawn();
    }
    chunks.meshes.clear();
    chunks.material = Some(material);
    spawn_chunk_meshes(&mut commands, &terrain, &mut meshes, &mut chunks);
    debug!(
        "ground rebuilt as {} in {:.2} ms",
        kind.label(),
        t0.elapsed().as_secs_f32() * 1000.0
    );
}

#[allow(clippy::too_many_arguments)]
fn spawn_chunks(
    mut commands: Commands,
    terrain: Res<Terrain>,
    assets: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GroundMaterial>>,
    mut standard: ResMut<Assets<StandardMaterial>>,
    mut chunks: ResMut<TerrainChunks>,
    mut images: ResMut<Assets<Image>>,
) {
    let material = materials.add(GroundMaterial {
        base: ground_base(),
        extension: ground_layers(&assets, &mut images, &terrain),
    });
    chunks.material = Some(material);
    let band_material = standard.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 1.0,
        reflectance: 0.05,
        ..default()
    });
    chunks.band_material = Some(band_material);
    // Otherwise a switch in the menu drops the ground for the frames the
    // new map's textures take to load.
    chunks.warm = GROUND_TEXTURES
        .iter()
        .copied()
        .map(|path| ground_texture(&assets, path))
        .collect();
    chunks.original_heights = terrain.ground_heights().to_vec();
    chunks.built_for = Some((terrain.kind, terrain.generation));
    spawn_chunk_meshes(&mut commands, &terrain, &mut meshes, &mut chunks);
}

fn spawn_chunk_meshes(
    commands: &mut Commands,
    terrain: &Terrain,
    meshes: &mut Assets<Mesh>,
    chunks: &mut TerrainChunks,
) {
    let (chunks_x, chunks_z) = terrain.chunk_counts();
    for cz in 0..chunks_z {
        for cx in 0..chunks_x {
            let mesh = build_chunk_mesh(terrain, &chunks.original_heights, cx, cz);
            let aabb = mesh.compute_aabb();
            let handle = meshes.add(mesh);
            chunks.meshes.push(handle.clone());
            let mut e = commands.spawn((Mesh3d(handle), GroundChunk));
            if terrain.kind == MapKind::Classic {
                e.insert(MeshMaterial3d(
                    chunks.band_material.as_ref().expect("band material").clone(),
                ));
            } else {
                e.insert(MeshMaterial3d(
                    chunks.material.as_ref().expect("ground material").clone(),
                ));
            }
            if let Some(aabb) = aabb {
                e.insert(aabb);
            }
            if terrain_shadow_switch() == Some(false) {
                e.insert(bevy::light::NotShadowCaster);
            }
        }
    }
}

/// `FL_TERRAIN_SHADOW`: unset, the ground casts the sun's shadow only where
/// it can shadow anything (`decide_terrain_casting`); `1` always, `0`
/// never, for measuring. The ground receives every shadow either way. Read
/// once.
fn terrain_shadow_switch() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FL_TERRAIN_SHADOW").ok().and_then(|v| v.parse::<u32>().ok()).map(|v| v != 0))
}

/// The steepest rise of any triangle toward the sun: over a step `d` along
/// the ground toward the sun (`toward_sun` without its height, unit
/// length), how much the triangle's plane climbs. A face standing upright
/// rises without bound. A point of the ground, or anything standing on it,
/// is in the ground's shadow only if somewhere the ground climbs toward the
/// sun faster than the sun's ray does, `toward_sun.y` over its horizontal
/// length.
fn steepest_rise_toward(positions: &[[f32; 3]], indices: &[u32], toward_sun: Vec3) -> f32 {
    let d = Vec2::new(toward_sun.x, toward_sun.z).normalize_or_zero();
    let mut steepest = f32::NEG_INFINITY;
    for t in indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(positions[i as usize]));
        let mut n = (b - a).cross(c - a);
        if n.y < 0.0 {
            n = -n;
        }
        let across = Vec2::new(n.x, n.z);
        if across == Vec2::ZERO {
            steepest = steepest.max(0.0);
            continue;
        }
        if n.y <= 1e-6 * n.length() {
            return f32::INFINITY;
        }
        // The plane's height is (k - n_xz . p) / n_y, so its slope along d
        // is -(n_xz . d) / n_y.
        steepest = steepest.max(-across.dot(d) / n.y);
    }
    steepest
}

/// The ground casts the sun's shadow only where it can shadow anything:
/// on a map where no triangle rises toward the sun as steeply as 0.98 of
/// the sun's own slope, the sun's rays to every point on or above the
/// ground stay clear of it, and the chunks skip the shadow maps. Decided
/// again when a chunk is spawned or remeshed or the sun turns.
fn decide_terrain_casting(
    mut commands: Commands,
    chunks: Res<TerrainChunks>,
    meshes: Res<Assets<Mesh>>,
    mut mesh_events: MessageReader<AssetEvent<Mesh>>,
    added: Query<(), Added<GroundChunk>>,
    sun: Query<Ref<Transform>, With<DirectionalLight>>,
    ground: Query<Entity, With<GroundChunk>>,
) {
    let remeshed = mesh_events.read().any(|e| match e {
        AssetEvent::Modified { id } => chunks.meshes.iter().any(|h| h.id() == *id),
        _ => false,
    });
    if terrain_shadow_switch().is_some() {
        return;
    }
    let Ok(sun) = sun.single() else { return };
    if !(remeshed || !added.is_empty() || sun.is_changed()) || ground.is_empty() {
        return;
    }
    let toward_sun = sun.back().as_vec3();
    let limit = 0.98 * toward_sun.y / Vec2::new(toward_sun.x, toward_sun.z).length();
    let mut steepest = f32::NEG_INFINITY;
    for handle in &chunks.meshes {
        let Some(mesh) = meshes.get(handle) else { return };
        let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            continue;
        };
        let indices: Vec<u32> = match mesh.indices() {
            Some(indices) => indices.iter().map(|i| i as u32).collect(),
            None => (0..positions.len() as u32).collect(),
        };
        steepest = steepest.max(steepest_rise_toward(positions, &indices, toward_sun));
    }
    let casts = steepest >= limit;
    info!(
        "terrain shadow: steepest rise toward the sun {steepest:.3} against the limit {limit:.3}, the ground {}",
        if casts { "casts" } else { "casts no shadow" }
    );
    for e in &ground {
        if casts {
            commands.entity(e).remove::<bevy::light::NotShadowCaster>();
        } else {
            commands.entity(e).insert(bevy::light::NotShadowCaster);
        }
    }
}

/// Central differences use the global grid, including across chunk boundaries.
fn ground_normal(terrain: &Terrain, x: usize, z: usize) -> Vec3 {
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(terrain.verts_x - 1);
    let zm = z.saturating_sub(1);
    let zp = (z + 1).min(terrain.verts_z - 1);
    let dx = (terrain.g(xp, z) - terrain.g(xm, z)) / ((xp - xm) as f32 * CELL);
    let dz = (terrain.g(x, zp) - terrain.g(x, zm)) / ((zp - zm) as f32 * CELL);
    Vec3::new(-dx, 1.0, -dz).normalize()
}

/// Smooth gradient noise for rendering only; does not draw from simulation RNGs.
fn cover_noise(p: Vec2) -> f32 {
    fn gradient(x: i32, y: i32) -> Vec2 {
        let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        let a = h as f32 * (std::f32::consts::TAU / u32::MAX as f32);
        Vec2::new(a.cos(), a.sin())
    }
    let base = p.floor();
    let f = p - base;
    let u = f * f * f * (f * (f * 6.0 - Vec2::splat(15.0)) + Vec2::splat(10.0));
    let x = base.x as i32;
    let y = base.y as i32;
    let a = gradient(x, y).dot(f);
    let b = gradient(x + 1, y).dot(f - Vec2::X);
    let c = gradient(x, y + 1).dot(f - Vec2::Y);
    let d = gradient(x + 1, y + 1).dot(f - Vec2::ONE);
    ((a + (b - a) * u.x) * (1.0 - u.y) + (c + (d - c) * u.x) * u.y) * 1.5
}

/// One clamped field spans the battlefield. Warped coordinates break lattice
/// alignment; relative relief keeps hollows greener than nearby shoulders.
fn ground_coverage(terrain: &Terrain) -> Image {
    let mut pixels = Vec::with_capacity(terrain.verts_x * terrain.verts_z * 4);
    for z in 0..terrain.verts_z {
        for x in 0..terrain.verts_x {
            let p = terrain.origin + Vec2::new(x as f32, z as f32) * CELL;
            let warp = Vec2::new(
                cover_noise(p / 170.0 + Vec2::new(17.2, 81.7)),
                cover_noise(p / 170.0 + Vec2::new(53.6, 11.3)),
            ) * 65.0;
            let q = Mat2::from_angle(0.57) * (p + warp);
            let broad = cover_noise(q / Vec2::new(145.0, 85.0) + Vec2::splat(7.3));
            let patches = cover_noise(q / 31.0 + Vec2::splat(37.8));
            let flecks = cover_noise(q / 7.0 + Vec2::splat(91.1));
            let neighbors = terrain.g(x.saturating_sub(48), z)
                + terrain.g((x + 48).min(terrain.verts_x - 1), z)
                + terrain.g(x, z.saturating_sub(48))
                + terrain.g(x, (z + 48).min(terrain.verts_z - 1));
            let relief = terrain.g(x, z) - neighbors * 0.25;
            let dry = (0.52 + broad * 0.28 + patches * 0.08 + relief * 0.07).clamp(0.0, 1.0);
            let soil = smoothstep(0.52, 0.82, dry + patches * 0.16) * 0.5;
            let variation = (0.5 + flecks * 0.08 + patches * 0.06).clamp(0.0, 1.0);
            for value in [dry, soil, variation, 1.0] {
                pixels.push((value * 255.0).round() as u8);
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: terrain.verts_x as u32,
            height: terrain.verts_z as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::linear());
    image
}

/// RGBA carries an unused channel, crater exposure, stone and bank dampness.
fn ground_weights(terrain: &Terrain, original: &[f32], x: usize, z: usize, n: Vec3) -> [f32; 4] {
    let p = terrain.origin + Vec2::new(x as f32, z as f32) * CELL;
    let h = terrain.g(x, z);
    let slope = n.xz().length() / n.y.max(0.001);
    let disturbed = smoothstep(0.03, 0.65, (h - original[z * terrain.verts_x + x]).abs());
    let mut soil = disturbed;
    let stone = smoothstep(0.45, 0.95, slope) * (1.0 - disturbed * 0.8);
    let mut damp = 0.0;
    if !terrain.classic {
        let bank_distance = (p.x - river_center_x(p.y)).abs() - river_half_width(p.y);
        damp = 1.0 - smoothstep(0.0, 10.0, bank_distance);
        soil = soil.max(damp * 0.8);
    }
    [0.0, soil, stone, damp]
}

fn band_color(h: f32, slope: f32, p: Vec2, classic: bool) -> [f32; 4] {
    let mut c = if slope > 0.75 {
        Color::srgb(0.46, 0.42, 0.36) // scree on steep faces
    } else if h < -2.5 {
        Color::srgb(0.33, 0.25, 0.17) // crater floor / deep dirt
    } else if h < 0.0 {
        Color::srgb(0.43, 0.34, 0.22) // dirt
    } else if h < 5.0 {
        Color::srgb(0.34, 0.43, 0.22) // low grass
    } else if h < 11.0 {
        Color::srgb(0.42, 0.50, 0.26) // grass
    } else if h < 17.0 {
        Color::srgb(0.52, 0.52, 0.33) // dry highland
    } else if h < 24.0 {
        Color::srgb(0.52, 0.48, 0.42) // rock
    } else {
        Color::srgb(0.78, 0.79, 0.82) // snowcap
    };
    // Grass-band variety: golden wheat patches and a subtle per-triangle
    // tone wobble so the open field doesn't read as flat plastic.
    // (New map only — the classic map keeps the flat bands.)
    if !classic && slope <= 0.75 && (0.0..11.0).contains(&h) {
        let patch = fbm(p / 70.0 + Vec2::splat(47.1));
        if patch > 0.62 {
            c = Color::srgb(0.62, 0.53, 0.24); // wheat field
        } else {
            let k = 0.94 + 0.12 * fbm(p / 45.0 + Vec2::splat(13.7));
            let l = c.to_linear();
            c = Color::linear_rgb(l.red * k, l.green * k, l.blue * k);
        }
    }
    c.to_linear().to_f32_array()
}

/// One chunk's mesh as unindexed triangles, 2 per cell, each with its face
/// normal and one hard-banded color. World coords baked in.
fn build_band_mesh(terrain: &Terrain, cx: usize, cz: usize) -> Mesh {
    let n_tris = CHUNK_CELLS * CHUNK_CELLS * 2;
    let mut positions = Vec::with_capacity(n_tris * 3);
    let mut normals = Vec::with_capacity(n_tris * 3);
    let mut colors = Vec::with_capacity(n_tris * 3);

    let vx0 = cx * CHUNK_CELLS;
    let vz0 = cz * CHUNK_CELLS;
    for dz in 0..CHUNK_CELLS {
        for dx in 0..CHUNK_CELLS {
            let (x, z) = (vx0 + dx, vz0 + dz);
            let wp = |xx: usize, zz: usize| -> Vec3 {
                let w = terrain.origin + Vec2::new(xx as f32, zz as f32) * CELL;
                Vec3::new(w.x, terrain.g(xx, zz), w.y)
            };
            let p00 = wp(x, z);
            let p10 = wp(x + 1, z);
            let p01 = wp(x, z + 1);
            let p11 = wp(x + 1, z + 1);
            // Alternate the quad split diagonal for a less regular look.
            let tris = if (x + z) % 2 == 0 {
                [[p00, p01, p11], [p00, p11, p10]]
            } else {
                [[p00, p01, p10], [p10, p01, p11]]
            };
            for tri in tris {
                let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
                let hc = (tri[0].y + tri[1].y + tri[2].y) / 3.0;
                let slope = (1.0 - n.y * n.y).sqrt() / n.y.max(0.1);
                let pc = Vec2::new(
                    (tri[0].x + tri[1].x + tri[2].x) / 3.0,
                    (tri[0].z + tri[1].z + tri[2].z) / 3.0,
                );
                let col = band_color(hc, slope, pc, true);
                for v in tri {
                    positions.push(v);
                    normals.push(n);
                    colors.push(col);
                }
            }
        }
    }

    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
}

/// The classic map keeps its 0.1.0 look: flat shading and height bands.
fn build_chunk_mesh(terrain: &Terrain, original: &[f32], cx: usize, cz: usize) -> Mesh {
    if terrain.kind == MapKind::Classic {
        return build_band_mesh(terrain, cx, cz);
    }
    let side = CHUNK_CELLS + 1;
    let mut positions = Vec::with_capacity(side * side);
    let mut normals = Vec::with_capacity(side * side);
    let mut weights = Vec::with_capacity(side * side);
    let mut indices = Vec::with_capacity(CHUNK_CELLS * CHUNK_CELLS * 6);
    let vx0 = cx * CHUNK_CELLS;
    let vz0 = cz * CHUNK_CELLS;
    for dz in 0..side {
        for dx in 0..side {
            let (x, z) = (vx0 + dx, vz0 + dz);
            let p = terrain.origin + Vec2::new(x as f32, z as f32) * CELL;
            let n = ground_normal(terrain, x, z);
            positions.push([p.x, terrain.g(x, z), p.y]);
            normals.push(n.to_array());
            weights.push(ground_weights(terrain, original, x, z, n));
        }
    }
    for dz in 0..CHUNK_CELLS {
        for dx in 0..CHUNK_CELLS {
            let a = (dz * side + dx) as u32;
            let b = a + 1;
            let c = a + side as u32;
            let d = c + 1;
            // Preserve the heightfield's alternating triangle split.
            if (vx0 + dx + vz0 + dz).is_multiple_of(2) {
                indices.extend_from_slice(&[a, c, d, a, d, b]);
            } else {
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, weights)
    .with_inserted_indices(Indices::U32(indices))
}

fn remesh_dirty(
    mut terrain: ResMut<Terrain>,
    chunks: Res<TerrainChunks>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut chunk_entities: Query<(&Mesh3d, &mut Aabb)>,
) {
    if !terrain.dirty.iter().any(|d| *d) {
        return;
    }
    let t0 = Instant::now();
    let mut rebuilt = 0;
    let (chunks_x, chunks_z) = terrain.chunk_counts();
    for cz in 0..chunks_z {
        for cx in 0..chunks_x {
            let ci = cz * chunks_x + cx;
            if !terrain.dirty[ci] {
                continue;
            }
            let mesh = build_chunk_mesh(&terrain, &chunks.original_heights, cx, cz);
            let aabb = mesh.compute_aabb();
            let _ = meshes.insert(&chunks.meshes[ci], mesh);
            if let Some(new_aabb) = aabb {
                for (m, mut old) in &mut chunk_entities {
                    if m.0 == chunks.meshes[ci] {
                        *old = new_aabb;
                    }
                }
            }
            rebuilt += 1;
        }
    }
    terrain.dirty.fill(false);
    debug!(
        "remeshed {rebuilt} chunks in {:.2} ms",
        t0.elapsed().as_secs_f32() * 1000.0
    );
}

/// Debug tool: X carves a crater under the cursor, only with the debug
/// overlay on (F3) so a stray key never digs up a normal battle.
fn crater_tool(
    settings: Res<crate::settings::Settings>,
    keys: Res<ButtonInput<KeyCode>>,
    mut terrain: ResMut<Terrain>,
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform)>,
    time: Res<Time>,
    mut cooldown: Local<f32>,
) {
    *cooldown -= time.delta_secs();
    if !settings.interface.debug_overlay() || !keys.pressed(KeyCode::KeyX) || *cooldown > 0.0 {
        return;
    }
    let Ok(window) = window.single() else { return };
    let Some(cursor) = window.cursor_position() else {
        return;
    };
    let Ok((camera, cam_tf)) = camera.single() else {
        return;
    };
    let Ok(ray) = camera.viewport_to_world(cam_tf, cursor) else {
        return;
    };
    if let Some(hit) = terrain.raycast(ray) {
        terrain.carve_crater(Vec2::new(hit.x, hit.z), 11.0, 5.0);
        *cooldown = 0.15;
        info!("crater at ({:.0}, {:.0})", hit.x, hit.z);
    }
}

/// FL_TEST_CRATERS=1: carve a crater near the field center every 2 s of
/// the battle (screenshot/perf verification without input injection). It
/// runs on the sim tick (scenes/mod.rs registers it), so the next tick's
/// terrain snapshot carries the crater.
pub(crate) fn auto_test_craters(
    mut terrain: ResMut<Terrain>,
    clock: Res<crate::game_state::BattleClock>,
    mut state: Local<crate::game_state::PerBattle<(f32, u32)>>,
) {
    if std::env::var("FL_TEST_CRATERS").is_err() {
        return;
    }
    // The next crater's time and the craters carved this battle.
    let (next, n) = state.of(&clock);
    let t = clock.secs();
    if t < *next {
        return;
    }
    *next = t + 2.0;
    *n += 1;
    let a = hash01(*n * 7 + 1) * std::f32::consts::TAU;
    let r = hash01(*n * 7 + 2).sqrt() * 140.0;
    let center = Vec2::new(a.cos(), a.sin()) * r;
    let radius = 8.0 + hash01(*n * 7 + 3) * 6.0;
    terrain.carve_crater(center, radius, radius * 0.45);
    info!(
        "test crater #{} at ({:.0}, {:.0}) r={radius:.1}",
        *n, center.x, center.y
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::mesh::VertexAttributeValues;

    /// A ramp climbing toward the sun more steeply than the sun stands
    /// rises past the limit, and the same ramp falling toward the sun
    /// does not, under the scene's sun.
    #[test]
    fn a_ramp_casts_only_when_it_climbs_toward_the_sun() {
        let toward_sun = crate::sun_rotation() * Vec3::Z;
        assert!(toward_sun.y > 0.0, "the sun stands above the ground");
        let along = Vec2::new(toward_sun.x, toward_sun.z);
        let sun_slope = toward_sun.y / along.length();
        let d = along.normalize();
        let side = Vec2::new(-d.y, d.x);
        // A 1 m square ramp whose height climbs `slope` per metre along d.
        let ramp = |slope: f32| -> Vec<[f32; 3]> {
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                .map(|(u, v)| {
                    let p = d * u + side * v;
                    [p.x, slope * u, p.y]
                })
                .to_vec()
        };
        let quad = [0, 1, 2, 0, 2, 3];
        let limit = 0.98 * sun_slope;
        let up = steepest_rise_toward(&ramp(1.5 * sun_slope), &quad, toward_sun);
        assert!(up >= limit, "{up} against {limit}");
        assert!((up - 1.5 * sun_slope).abs() < 1e-4);
        let down = steepest_rise_toward(&ramp(-1.5 * sun_slope), &quad, toward_sun);
        assert!(down < limit, "{down} against {limit}");
        // A gentle climb toward the sun stays under the limit.
        assert!(steepest_rise_toward(&ramp(0.5 * sun_slope), &quad, toward_sun) < limit);
        // An upright face rises without bound.
        let wall = vec![[0.0, 0.0, 0.0], [side.x, 0.0, side.y], [side.x, 1.0, side.y]];
        assert_eq!(steepest_rise_toward(&wall, &[0, 1, 2], toward_sun), f32::INFINITY);
    }

    const CHUNKS_X: usize = 16;
    const CHUNKS_Z: usize = 12;
    const VERTS_X: usize = CHUNKS_X * CHUNK_CELLS + 1;
    const VERTS_Z: usize = CHUNKS_Z * CHUNK_CELLS + 1;

    #[test]
    fn classic_landforms_keep_gentle_slopes_without_sharp_cell_ridges() {
        let mut min_height = f32::INFINITY;
        let mut max_height = f32::NEG_INFINITY;
        let mut max_slope = 0.0_f32;
        let mut max_bend = 0.0_f32;
        for z in 1..VERTS_Z - 1 {
            for x in 1..VERTS_X - 1 {
                let p = Vec2::new(
                    x as f32 - (VERTS_X - 1) as f32 * 0.5,
                    z as f32 - (VERTS_Z - 1) as f32 * 0.5,
                ) * CELL;
                let h = classic_height(p);
                min_height = min_height.min(h);
                max_height = max_height.max(h);
                let dx = (classic_height(p + Vec2::X * CELL) - classic_height(p - Vec2::X * CELL))
                    / (2.0 * CELL);
                let dz = (classic_height(p + Vec2::Y * CELL) - classic_height(p - Vec2::Y * CELL))
                    / (2.0 * CELL);
                max_slope = max_slope.max(Vec2::new(dx, dz).length());
                for axis in [Vec2::X, Vec2::Y] {
                    let bend =
                        classic_height(p + axis * CELL) - 2.0 * h + classic_height(p - axis * CELL);
                    max_bend = max_bend.max(bend.abs());
                }
            }
        }
        println!(
            "classic heights {min_height:.2}..{max_height:.2} m, max slope {max_slope:.4}, max cell bend {max_bend:.4} m"
        );
        assert!(min_height.is_finite() && max_height.is_finite());
        assert!(max_height - min_height > 10.0);
        assert!(max_slope < 0.2, "plain slopes exceed a 20% grade");
        assert!(max_bend < 0.1, "adjacent cells form a sharp ridge");
    }

    fn sloped_field() -> Terrain {
        let mut heights = vec![0.0; VERTS_X * VERTS_Z];
        for z in 0..VERTS_Z {
            for x in 0..VERTS_X {
                heights[z * VERTS_X + x] = (x as f32 * 0.125 + z as f32 * 0.25) * CELL;
            }
        }
        Terrain {
            heights,
            ground: None,
            verts_x: VERTS_X,
            verts_z: VERTS_Z,
            blocked: vec![false; VERTS_X * VERTS_Z],
            open: None,
            fine: None,
            ground_risen: 0.0,
            kind: MapKind::Grassland,
            classic: true,
            origin: Vec2::ZERO,
            dirty: vec![false; CHUNKS_X * CHUNKS_Z],
            deformed: false,
            generation: 0,
        }
    }

    /// A flat field with the given vertices blocked: each blocks the 2 m
    /// square round it.
    fn blocked_field(verts: &[(usize, usize)]) -> Terrain {
        let mut t = sloped_field();
        t.heights.fill(0.0);
        t.kind = MapKind::Obstacles;
        for &(x, z) in verts {
            t.blocked[z * VERTS_X + x] = true;
        }
        t
    }

    /// A round body is as far over a blocked square's face as its edge is
    /// past the face, and as far over a corner as its edge is past the
    /// corner's point, with the way off straight out from each. Past the
    /// corner by more than its radius on the slant it touches nothing.
    #[test]
    fn a_round_body_touches_a_face_and_a_corner_at_its_radius() {
        // The square from 19 to 21 m on both axes.
        let t = blocked_field(&[(10, 10)]);
        let r = 0.6;
        let (deep, out) = t.body_touch(Vec2::new(21.5, 20.0), r).unwrap();
        assert!((deep - 0.1).abs() < 1e-5 && (out - Vec2::X).length() < 1e-5, "face: {deep} {out}");
        let (deep, out) = t.body_touch(Vec2::new(21.3, 21.4), r).unwrap();
        assert!((deep - 0.1).abs() < 1e-5 && (out - Vec2::new(0.6, 0.8)).length() < 1e-5, "corner: {deep} {out}");
        assert!(t.body_touch(Vec2::new(21.5, 21.5), r).is_none(), "0.71 m off the corner's point");
        assert!(t.body_touch(Vec2::new(21.61, 20.0), r).is_none());
        // The same over two squares side by side: the face runs on.
        let t = blocked_field(&[(10, 10), (10, 11)]);
        let (deep, out) = t.body_touch(Vec2::new(21.5, 21.0), r).unwrap();
        assert!((deep - 0.1).abs() < 1e-5 && (out - Vec2::X).length() < 1e-5, "{deep} {out}");
    }

    /// `body_free` by heading: free where a step that way takes the body
    /// no further over the blocked square, at a face, along it and away
    /// from it; never with the centre on it.
    #[test]
    fn a_round_body_is_free_along_a_face_and_away_from_it() {
        let t = blocked_field(&[(10, 10)]);
        let r = 0.6;
        let free = |x: f32, z: f32, dx: f32, dz: f32| t.body_free(x, z, r, dx, dz);
        assert!(free(21.7, 20.0, -1.0, 0.0), "short of the face");
        assert!(!free(21.55, 20.0, -1.0, 0.0), "into the face");
        assert!(free(21.55, 20.0, 0.0, 1.0) && free(21.55, 20.0, 1.0, 0.0), "along the face and away");
        assert!(!free(21.55, 20.0, -1.0, 1.0), "on a slant into the face");
        assert!(free(21.6, 20.0, 0.0, 1.0), "touching the face");
        assert!(!free(20.5, 20.0, 1.0, 0.0), "the centre on the square");
        // Past a corner on the slant the body is over the corner's point,
        // and not free into it.
        assert!(!free(21.4, 21.4, -1.0, -1.0));
        assert!(free(21.4, 21.4, 1.0, 1.0));
    }

    /// From clear ground no step ends further from its start than it was
    /// long, whatever the ground does to it: into a face, on a slant, into
    /// the corner between two squares, at any speed to 24 m/s. Round a
    /// corner's point it is turned along an arc, which adds a twentieth at
    /// most. It ends clear of the blocked ground, and where the ground had
    /// nothing to do (a step of one part that ends clear), at the step's
    /// own end to the bit.
    #[test]
    fn the_ground_never_moves_a_body_further_than_it_stepped() {
        // An L of squares, and one more a square's gap off it.
        let t = blocked_field(&[(10, 10), (11, 10), (10, 11), (13, 12)]);
        let (r, ease) = (0.6, 0.8 / 30.0);
        let (mut turned, mut left) = (0, 0);
        let mut z = 16.0f32;
        while z < 28.0 {
            let mut x = 16.0f32;
            while x < 30.0 {
                let from = Vec2::new(x, z);
                x += 0.07;
                if t.body_touch(from, r).is_some() {
                    continue;
                }
                for k in 0..16 {
                    let a = k as f32 * std::f32::consts::TAU / 16.0;
                    for len in [0.03f32, 0.12, 0.3, 0.8] {
                        let to = from + Vec2::new(a.cos(), a.sin()) * len;
                        let on = t.body_step(from, to, r, ease);
                        if len < 0.5 * r && t.body_touch(to, r).is_none() {
                            assert_eq!(on, to, "from {from}: a clear step is moved");
                        }
                        if on == to {
                            left += 1;
                            continue;
                        }
                        turned += 1;
                        assert!(on.distance(from) <= 1.05 * len + 2e-3, "from {from} to {to}: ends at {on}, {} m off", on.distance(from));
                        assert!(!t.blocked_at(on.x, on.y), "from {from} to {to}: ends on blocked ground at {on}");
                        assert!(t.body_touch(on, r).is_none_or(|(deep, _)| deep <= 2e-3), "from {from} to {to}: ends over blocked ground at {on}");
                    }
                }
            }
            z += 0.07;
        }
        assert!(turned > 1000 && left > 1000, "{turned} steps turned, {left} left");
    }

    /// A long step at a blocked square's face does not come out its far
    /// side, and one along a face goes its whole length.
    #[test]
    fn a_long_step_stops_at_a_face_and_runs_along_one() {
        let t = blocked_field(&[(10, 10)]);
        let (r, ease) = (0.6, 0.8 / 30.0);
        let on = t.body_step(Vec2::new(17.0, 20.0), Vec2::new(23.0, 20.0), r, ease);
        assert!((on - Vec2::new(18.4, 20.0)).length() < 2e-3, "{on}");
        let on = t.body_step(Vec2::new(18.4, 17.0), Vec2::new(18.4, 19.0), r, ease);
        assert!((on - Vec2::new(18.4, 19.0)).length() < 2e-3, "{on}");
        // On a slant into the face it keeps the part along it.
        let on = t.body_step(Vec2::new(18.4, 19.5), Vec2::new(18.6, 19.8), r, ease);
        assert!((on - Vec2::new(18.4, 19.8)).length() < 2e-3, "{on}");
    }

    /// A body whose centre is on blocked ground steps off it toward the
    /// nearest open ground at the pace given, and no faster whatever
    /// pushes it: over a square's edge from inside it, and from the middle
    /// of a block of nine.
    #[test]
    fn a_body_on_blocked_ground_steps_off_at_the_pace_given() {
        let (r, ease) = (0.6, 0.8 / 30.0);
        let t = blocked_field(&[(10, 10)]);
        let from = Vec2::new(20.7, 20.1);
        let (deep, out) = t.body_touch(from, r).unwrap();
        assert!((deep - (r + 0.3)).abs() < 1e-5 && out == Vec2::X, "{deep} {out}");
        for push in [Vec2::ZERO, Vec2::new(-0.3, 0.0), Vec2::new(0.0, 0.4), Vec2::new(0.5, 0.0)] {
            let on = t.body_step(from, from + push, r, ease);
            assert!((on - (from + Vec2::X * ease)).length() < 1e-4, "pushed by {push}: {on}");
        }
        // Step by step it comes clear, never faster than the pace.
        let mut c = from;
        let mut ticks = 0;
        while t.body_touch(c, r).is_some_and(|(deep, _)| deep > 2e-3) {
            let on = t.body_step(c, c, r, ease);
            assert!(on.distance(c) <= ease + 1e-4 && on.x > c.x, "{c} to {on}");
            c = on;
            ticks += 1;
            assert!(ticks < 100, "still over the square at {c}");
        }
        assert!((c - Vec2::new(21.6, 20.1)).length() < 3e-3 && (30..=36).contains(&ticks), "{c} after {ticks} ticks");
        // Inside a block: the squares round its own are blocked too, so
        // the way off is to the nearest open ground past them.
        let block: Vec<_> = (9..=11).flat_map(|z| (9..=11).map(move |x| (x, z))).collect();
        let t = blocked_field(&block);
        let (deep, out) = t.body_touch(Vec2::new(20.6, 20.2), r).unwrap();
        assert!(out.x > 0.9 && deep > r + 2.0 && deep < r + 3.5, "{deep} {out}");
    }

    fn vec3_attribute(mesh: &Mesh, attribute: bevy::mesh::MeshVertexAttribute) -> &Vec<[f32; 3]> {
        let Some(VertexAttributeValues::Float32x3(values)) = mesh.attribute(attribute) else {
            panic!("expected a three-component vertex attribute");
        };
        values
    }

    #[test]
    fn indexed_ground_preserves_heights_winding_and_chunk_seams() {
        let terrain = sloped_field();
        let left = build_chunk_mesh(&terrain, &terrain.heights, 0, 0);
        let right = build_chunk_mesh(&terrain, &terrain.heights, 1, 0);
        let positions = vec3_attribute(&left, Mesh::ATTRIBUTE_POSITION);
        let normals = vec3_attribute(&left, Mesh::ATTRIBUTE_NORMAL);
        let right_positions = vec3_attribute(&right, Mesh::ATTRIBUTE_POSITION);
        let right_normals = vec3_attribute(&right, Mesh::ATTRIBUTE_NORMAL);
        assert_eq!(positions.len(), 1089);
        assert_eq!(left.indices().unwrap().len(), 6144);
        let expected_normal = Vec3::new(-0.125, 1.0, -0.25).normalize();
        for (i, position) in positions.iter().enumerate() {
            let x = i % 33;
            let z = i / 33;
            assert_eq!(position[1], terrain.h(x, z));
            assert!(Vec3::from_array(normals[i]).distance(expected_normal) < 1e-6);
        }
        let indices: Vec<_> = left.indices().unwrap().iter().collect();
        for tri in indices.chunks_exact(3) {
            let a = Vec3::from_array(positions[tri[0]]);
            let b = Vec3::from_array(positions[tri[1]]);
            let c = Vec3::from_array(positions[tri[2]]);
            assert!((b - a).cross(c - a).y > 0.0);
        }
        for z in 0..33 {
            assert_eq!(positions[z * 33 + 32], right_positions[z * 33]);
            assert_eq!(normals[z * 33 + 32], right_normals[z * 33]);
        }
    }

    /// A crater on the curtain wall carves the grass beside it and leaves
    /// the ground the wall's stone stands on as it was: every vertex in a
    /// block of the pieces keeps its height, and so does the drawn ground
    /// under every cell of those blocks. A crater that lies on the stone
    /// alone changes nothing and marks nothing.
    #[test]
    fn a_crater_leaves_the_ground_under_the_stone() {
        let mut terrain = build_terrain(MapKind::WallDebug);
        let fine = terrain.fine().expect("the map has the wall's pieces").clone();
        let center = Vec2::new(0.0, crate::town_layout::WALL_Z);
        let (radius, depth) = (10.0f32, 2.0f32);
        let rim_r = radius * 1.35;
        let (heights, ground) = (terrain.heights.clone(), terrain.ground_heights().to_vec());
        let (nx, nz) = fine.dims();
        let under_stone: Vec<(Vec2, f32)> = (0..nz)
            .flat_map(|k| (0..nx).map(move |i| (i, k)))
            .map(|(i, k)| fine.cell_centre(i, k))
            .filter(|c| fine.by_a_piece(c.x, c.y) && c.distance(center) < 2.0 * radius)
            .map(|c| (c, terrain.ground_at(c.x, c.y)))
            .collect();
        assert!(!under_stone.is_empty(), "the crater is on the wall");

        terrain.carve_crater(center, radius, depth);
        let (mut kept, mut carved) = (0, 0);
        for z in 0..terrain.verts_z {
            for x in 0..terrain.verts_x {
                let idx = z * terrain.verts_x + x;
                let p = terrain.origin + Vec2::new(x as f32, z as f32) * CELL;
                let d = p.distance(center);
                let moved = (terrain.heights[idx] - heights[idx], terrain.ground_heights()[idx] - ground[idx]);
                if fine.by_a_piece(p.x, p.y) {
                    assert_eq!(moved, (0.0, 0.0), "the vertex at {p} is by a piece");
                    kept += usize::from(d < radius);
                } else if !terrain.holds_stone(x, z) && d < rim_r {
                    // Open grass goes down by the bowl's depth there, or
                    // up by the rim's rise.
                    let dh = if d < radius {
                        let t = 1.0 - (d / radius) * (d / radius);
                        -depth * t * t
                    } else {
                        let t = (d - radius) / (rim_r - radius);
                        depth * 0.12 * (1.0 - t * t)
                    };
                    assert_eq!(terrain.heights[idx], heights[idx] + dh, "the vertex at {p} is open grass");
                    assert_eq!(moved.0, moved.1);
                    carved += usize::from(dh != 0.0);
                }
            }
        }
        assert!(kept > 0 && carved > 0, "{kept} vertices by a piece in the bowl and {carved} on open grass in the crater");
        for (c, was) in under_stone {
            assert_eq!(terrain.ground_at(c.x, c.y), was, "the drawn ground under the stone at {c}");
        }
        assert!(terrain.is_deformed());
        assert!(terrain.dirty.iter().any(|&d| d));

        let mut terrain = build_terrain(MapKind::WallDebug);
        terrain.carve_crater(center, 1.5, depth);
        assert!(!terrain.is_deformed(), "a crater on the stone alone carves nothing");
        assert_eq!(terrain.heights, heights);
        assert_eq!(terrain.ground_risen(), 0.0);
        assert!(terrain.dirty.iter().all(|&d| !d));
    }

    #[test]
    fn crater_exposes_soil_and_invalidates_every_changed_normal() {
        let mut terrain = sloped_field();
        let before = terrain.clone();
        terrain.carve_crater(Vec2::new(66.0, 66.0), 5.0, 2.0);
        for cz in 0..2 {
            for cx in 0..2 {
                for z in cz * CHUNK_CELLS..=(cz + 1) * CHUNK_CELLS {
                    for x in cx * CHUNK_CELLS..=(cx + 1) * CHUNK_CELLS {
                        if ground_normal(&terrain, x, z) != ground_normal(&before, x, z) {
                            assert!(terrain.dirty[cz * CHUNKS_X + cx]);
                        }
                    }
                }
            }
        }
        let weights = ground_weights(
            &terrain,
            &before.heights,
            33,
            33,
            ground_normal(&terrain, 33, 33),
        );
        assert_eq!(weights[1], 1.0);
        assert_eq!(
            terrain.height_at(66.0, 66.0),
            before.height_at(66.0, 66.0) - 2.0
        );
        assert!(terrain.blocked.iter().all(|blocked| !blocked));
    }

    #[test]
    fn map_sizes_keep_the_existing_fields_and_include_the_large_rectangle() {
        for kind in MapKind::ALL {
            let terrain = build_terrain(kind);
            let (size, vertices, chunks) = match kind {
                MapKind::BigGrassland => (Vec2::splat(2048.0), (1025, 1025), 1024),
                MapKind::BigHill => (Vec2::new(2048.0, 1536.0), (1025, 769), 768),
                _ => (Vec2::new(1024.0, 768.0), (513, 385), 192),
            };
            assert_eq!(terrain.max() - terrain.min(), size);
            assert_eq!(terrain.min(), -kind.half_extents());
            assert_eq!(terrain.grid_verts(), vertices);
            assert_eq!(terrain.heights.len(), vertices.0 * vertices.1);
            assert_eq!(terrain.blocked.len(), terrain.heights.len());
            assert_eq!(terrain.dirty.len(), chunks);
            for (x, z) in [
                (1, 1),
                (vertices.0 - 2, 1),
                (1, vertices.1 - 2),
                (vertices.0 - 2, vertices.1 - 2),
            ] {
                let p = terrain.origin + Vec2::new(x as f32, z as f32) * CELL;
                assert_eq!(terrain.height_at(p.x, p.y), terrain.h(x, z));
                assert_eq!(
                    terrain.blocked_at(p.x, p.y),
                    terrain.blocked[z * vertices.0 + x]
                );
            }
        }
    }

    #[test]
    fn heightmap_preserves_16_bit_values_axes_and_interpolation() {
        let png: &[u8] = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2,
            16, 0, 0, 0, 0, 7, 77, 142, 187, 0, 0, 0, 18, 73, 68, 65, 84, 120, 156, 99, 96, 96,
            100, 100, 100, 104, 96, 248, 255, 31, 0, 5, 28, 2, 130, 49, 37, 51, 14, 0, 0, 0, 0, 73,
            69, 78, 68, 174, 66, 96, 130,
        ];
        let source = FileHeightMap::decode(png, 65535.0).unwrap();
        assert_eq!((source.width, source.height), (2, 2));
        assert_eq!(source.samples, vec![1.0, 257.0, 32768.0, 65535.0]);
        assert_eq!(source.sample(0.5, 0.0), 129.0);
        assert_eq!(source.sample(0.5, 0.5), 24640.25);
        assert_eq!(source.sample(1.0, 1.0), 65535.0);
        assert!(FileHeightMap::decode(png, 0.0).is_err());
        assert!(FileHeightMap::decode(png, f32::NAN).is_err());
        assert!(
            FileHeightMap::decode(
                &[
                    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0,
                    0, 2, 8, 0, 0, 0, 0, 87, 221, 82, 248, 0, 0, 0, 14, 73, 68, 65, 84, 120, 156,
                    99, 96, 96, 100, 104, 248, 15, 0, 2, 9, 1, 129, 132, 12, 100, 10, 0, 0, 0, 0,
                    73, 69, 78, 68, 174, 66, 96, 130
                ],
                36.0
            )
            .is_err()
        );
        assert!(FileHeightMap::decode(b"not a PNG", 36.0).is_err());
    }

    #[test]
    fn hill_variants_share_heights_and_grade_with_a_double_scale() {
        let hill = build_terrain(MapKind::Hill);
        let big = build_terrain(MapKind::BigHill);
        assert_eq!(hill.height_at(0.0, -160.0), 36.0);
        assert_eq!(hill.height_at(0.0, 280.0), 0.0);
        for z in 0..hill.verts_z {
            for x in 0..hill.verts_x {
                assert_eq!(big.h(x * 2, z * 2), hill.h(x, z) * 2.0);
                if x + 1 < hill.verts_x {
                    let grade = (hill.h(x + 1, z) - hill.h(x, z)) / CELL;
                    let big_grade = (big.h(x * 2 + 2, z * 2) - big.h(x * 2, z * 2)) / (CELL * 2.0);
                    assert_eq!(grade, big_grade);
                }
            }
        }
        assert!(hill.blocked.iter().all(|b| !b));
        assert!(big.blocked.iter().all(|b| !b));
        for terrain in [&hill, &big] {
            let corner = terrain.max() - Vec2::splat(4.0);
            let ground = Vec3::new(corner.x, terrain.height_at(corner.x, corner.y), corner.y);
            let distance = if terrain.kind.is_large() {
                2800.0
            } else {
                900.0
            };
            let offset = Vec3::new(0.0, 1.0, 1.0).normalize() * distance;
            let hit = terrain
                .raycast(Ray3d::new(ground + offset, Dir3::new(-offset).unwrap()))
                .unwrap();
            assert!(hit.distance(ground) < 0.01);
        }
    }

    #[test]
    fn hill_climb_has_depth_and_a_rounded_crest() {
        for (kind, scale) in [(MapKind::Hill, 1.0), (MapKind::BigHill, 2.0)] {
            let terrain = build_terrain(kind);
            let angle_at = |z: f32| {
                let z = z * scale;
                let dx = (terrain.height_at(2.0, z) - terrain.height_at(-2.0, z)) / 4.0;
                let dz = (terrain.height_at(0.0, z + 2.0) - terrain.height_at(0.0, z - 2.0)) / 4.0;
                dx.hypot(dz).atan().to_degrees()
            };
            // Substantial height halfway up the approach prevents a short bank.
            assert!(terrain.height_at(0.0, -80.0 * scale) > 28.0 * scale);
            assert!(terrain.height_at(0.0, -40.0 * scale) > 20.0 * scale);
            assert!((12.0..15.0).contains(&angle_at(-40.0)));
            assert!(angle_at(-140.0) < 2.0);
            assert!(angle_at(-150.0) < 1.0);
            for z in (-160..=280).step_by(2) {
                assert!(angle_at(z as f32) < 15.0, "{kind:?}: cliff at z={z}");
            }
        }
    }

    #[test]
    fn big_grassland_keeps_the_open_ground_gentle_and_pickable_from_the_overview() {
        let terrain = build_terrain(MapKind::BigGrassland);
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        let mut slope = 0.0_f32;
        for z in (-850..=850).step_by(2) {
            for x in (-850..=850).step_by(2) {
                let (x, z) = (x as f32, z as f32);
                let h = terrain.height_at(x, z);
                low = low.min(h);
                high = high.max(h);
                slope = slope.max(terrain.slope_at(x, z));
                assert!(!terrain.blocked_at(x, z));
            }
        }
        println!("Big Grassland open ground: {low:.3}..{high:.3} m, maximum grade {slope:.5}");
        assert!((3.0..=6.0).contains(&(high - low)));
        assert!(slope < 0.03);
        for target in [
            Vec2::ZERO,
            Vec2::new(-950.0, -350.0),
            Vec2::new(1000.0, 1000.0),
        ] {
            let ground = Vec3::new(target.x, terrain.height_at(target.x, target.y), target.y);
            for pitch in [0.25_f32, 1.45] {
                let offset = Vec3::new(0.0, pitch.sin(), pitch.cos()) * 2800.0;
                let ray = Ray3d::new(ground + offset, Dir3::new(-offset).unwrap());
                let hit = terrain.raycast(ray).expect("overview must reach the field");
                assert!(hit.distance(ground) < 0.01, "{hit:?} instead of {ground:?}");
            }
        }
    }

    #[test]
    fn large_field_craters_update_the_far_chunks_and_their_seams() {
        let mut terrain = build_terrain(MapKind::BigGrassland);
        let original = terrain.heights.clone();
        let center = Vec2::splat(898.0);
        let old_height = terrain.height_at(center.x, center.y);
        terrain.carve_crater(center, 5.0, 2.0);
        assert_eq!(terrain.height_at(center.x, center.y), old_height - 2.0);
        assert_eq!(terrain.dirty.iter().filter(|&&dirty| dirty).count(), 4);
        for z in 29..=30 {
            for x in 29..=30 {
                assert!(terrain.dirty[z * 32 + x]);
            }
        }
        let left = build_chunk_mesh(&terrain, &original, 29, 30);
        let right = build_chunk_mesh(&terrain, &original, 30, 30);
        for attribute in [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL] {
            let a = vec3_attribute(&left, attribute);
            let b = vec3_attribute(&right, attribute);
            for z in 0..33 {
                assert_eq!(a[z * 33 + 32], b[z * 33]);
            }
        }
    }

    #[test]
    fn switching_map_sizes_replaces_every_chunk_and_keeps_craters_working() {
        use bevy::asset::{AssetApp, AssetPlugin};

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Mesh>()
            .init_asset::<Image>()
            .init_asset::<GroundMaterial>()
            .init_asset::<StandardMaterial>()
            .init_resource::<TerrainChunks>()
            .insert_resource(build_terrain(MapKind::Grassland))
            .add_message::<MapChanged>()
            .add_systems(Startup, spawn_chunks)
            .add_systems(Update, (rebuild_terrain, rebuild_chunks, remesh_dirty).chain());
        app.update();
        for kind in [
            MapKind::BigGrassland,
            MapKind::Hill,
            MapKind::BigHill,
            MapKind::Classic,
            MapKind::BigGrassland,
            MapKind::River,
            MapKind::Sandbox,
            MapKind::LineDebug,
            MapKind::Grassland,
        ] {
            app.world_mut().write_message(MapChanged(kind));
            app.update();
            let count = match kind {
                MapKind::BigGrassland => 1024,
                MapKind::BigHill => 768,
                _ => 192,
            };
            let world = app.world_mut();
            assert_eq!(
                world
                    .query_filtered::<Entity, With<GroundChunk>>()
                    .iter(world)
                    .count(),
                count
            );
            let chunks = world.resource::<TerrainChunks>();
            let terrain = world.resource::<Terrain>();
            assert_eq!(chunks.meshes.len(), count);
            assert_eq!(chunks.original_heights, terrain.ground_heights());
            let last = world
                .resource::<Assets<Mesh>>()
                .get(chunks.meshes.last().unwrap())
                .unwrap();
            let positions = vec3_attribute(last, Mesh::ATTRIBUTE_POSITION);
            let max = terrain.max();
            assert!(positions.iter().any(|p| p[0] == max.x && p[2] == max.y));
            world
                .resource_mut::<Terrain>()
                .carve_crater(Vec2::ZERO, 5.0, 2.0);
            app.update();
            assert!(
                app.world()
                    .resource::<Terrain>()
                    .dirty
                    .iter()
                    .all(|&dirty| !dirty)
            );
        }
    }
}
