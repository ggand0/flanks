//! A small field for the stage tests: a map, a few soldiers placed by
//! hand and their regiments' per-tick inputs at rest, from which a test
//! builds the `Field` and one soldier's row and runs single stages.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use super::{DrumMen, Field};
use crate::spatial::SpatialGrid;
use crate::terrain::{build_terrain, MapKind, Terrain};
use crate::units::Units;

/// One soldier to place: his team, kind and regiment, and where his feet
/// stand.
pub(crate) struct Man {
    pub team: u8,
    pub kind: u8,
    pub group: u32,
    pub feet: Vec3,
}

/// The field's inputs, owned. A test changes any of them before it
/// takes the `Field`.
pub(crate) struct Bed {
    pub terrain: Terrain,
    pub nav: Option<crate::nav::NavGrid>,
    pub grid: SpatialGrid,
    pub units: Units,
    pub orders: Vec<Option<Vec2>>,
    pub anchors: Vec<Vec2>,
    pub flags: Vec<bool>,
    pub engaged: Vec<bool>,
    pub hold: Vec<bool>,
    pub fight_point: Vec<Option<Vec2>>,
    pub tick: u32,
    stance: Vec<u8>,
    focus: Vec<Option<u32>>,
    fight_line: Vec<f32>,
    melee_ticks: Vec<u32>,
    assault: Vec<u16>,
    drum_men: Vec<DrumMen>,
    zeros: Vec<Vec2>,
    wall: Vec<u8>,
    run_goal: Vec<Option<Vec2>>,
    ones: Vec<f32>,
    shoot_at: Vec<Option<crate::sim::job::ShootAt>>,
    members: Vec<Vec<u32>>,
    other_blocks: Vec<Vec<(u32, Vec2)>>,
    sidearm: Vec<crate::sim::job::Sidearm>,
    blocks: [Vec<crate::arrows::LoftBlock>; 2],
    routes: Vec<Option<crate::sim::route::RouteView>>,
}

impl Bed {
    /// The map `map` with `men` on it, every man standing at his place
    /// and ready, in `groups` regiments anchored at the origin with no
    /// order.
    pub fn new(map: MapKind, groups: usize, men: &[Man]) -> Self {
        let terrain = build_terrain(map);
        let nav = crate::nav::NavGrid::build(&terrain);
        let mut units = Units::default();
        for (k, m) in men.iter().enumerate() {
            crate::units::push_unit(&mut units, &terrain, k as u32, m.team, m.kind, m.group, m.feet.x, m.feet.z, Vec2::ZERO);
            let p = m.feet + Vec3::Y * crate::unit_types::half_height(m.kind as usize);
            units.pos[k] = p;
            units.pos_prev[k] = p;
            units.home[k] = m.feet.xz();
            units.swing[k] = crate::units::SWING_READY;
            units.swing_t[k] = 0;
        }
        let mut bed = Bed {
            terrain,
            nav,
            grid: SpatialGrid::default(),
            units,
            orders: vec![None; groups],
            anchors: vec![Vec2::ZERO; groups],
            flags: vec![false; groups],
            engaged: vec![false; groups],
            hold: vec![false; groups],
            fight_point: vec![None; groups],
            tick: 0,
            stance: vec![super::STANCE_EASE; groups],
            focus: vec![None; groups],
            fight_line: vec![f32::NAN; groups],
            melee_ticks: vec![0; groups],
            assault: vec![u16::MAX; groups],
            drum_men: Vec::new(),
            zeros: vec![Vec2::ZERO; groups],
            wall: vec![0; groups],
            run_goal: vec![None; groups],
            ones: vec![1.0; groups],
            shoot_at: (0..groups).map(|_| None).collect(),
            members: vec![Vec::new(); groups],
            other_blocks: vec![Vec::new(); groups],
            sidearm: vec![Default::default(); groups],
            blocks: [Vec::new(), Vec::new()],
            routes: vec![None; groups],
        };
        bed.regrid();
        bed
    }

    /// Rebuilds the grid after a test moved or killed somebody.
    pub fn regrid(&mut self) {
        let u = &self.units;
        self.grid.rebuild(&u.pos_prev, &u.vel, &u.team, &u.kind, &u.group, &u.death_t, &u.pose, &u.stood, &self.flags);
        self.drum_men = super::drum_men(&self.grid, self.nav.as_ref(), &self.assault, &u.pos_prev, &u.team, &u.kind);
    }

    pub fn field(&self) -> Field<'_> {
        let u = &self.units;
        Field {
            grid: &self.grid,
            terrain: &self.terrain,
            walled: self.terrain.fine().is_some(),
            pos_prev: &u.pos_prev,
            speed: &u.speed,
            team: &u.team,
            kind: &u.kind,
            group: &u.group,
            home: &u.home,
            place: &u.place,
            bay: &u.bay,
            yaw_snap: &u.yaw,
            orders: &self.orders,
            anchors: &self.anchors,
            broken: &self.flags,
            press: &self.flags,
            passing: &self.flags,
            moving: &self.flags,
            stance: &self.stance,
            focus: &self.focus,
            engaged: &self.engaged,
            contact: &self.flags,
            fight_point: &self.fight_point,
            fight_line: &self.fight_line,
            melee_ticks: &self.melee_ticks,
            hold: &self.hold,
            wall_archers: &self.flags,
            assault: &self.assault,
            drum_men: &self.drum_men,
            threat: &self.zeros,
            form_face: &self.zeros,
            wall: &self.wall,
            charging: &self.flags,
            run_goal: &self.run_goal,
            fat_speed: &self.ones,
            fat_nocharge: &self.flags,
            shoot_at: &self.shoot_at,
            target_members: &self.members,
            clear_members: &self.members,
            search_blocks: &self.members,
            other_blocks: &self.other_blocks,
            sidearm: &self.sidearm,
            death_snap: &u.death_t,
            out_form: &u.out_form,
            blocks: &self.blocks,
            faces_spearwall: [false; 2],
            engage_near: false,
            dt: 1.0 / 30.0,
            tick_seed: 0,
            tick: self.tick,
            bounds_min: self.terrain.min(),
            bounds_max: self.terrain.max(),
            paths: crate::sim::route::KernelRoutes { routes: &self.routes, nav: self.nav.as_ref() },
        }
    }
}
