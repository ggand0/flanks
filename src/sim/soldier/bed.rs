//! A small field for the stage tests: a map, a few soldiers placed by
//! hand and their regiments' per-tick inputs at rest, from which a test
//! builds the `Field` and one soldier's row and runs single stages.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;

use super::{DrumMen, Field, Soldier};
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
    pub tick_seed: u32,
    stance: Vec<u8>,
    focus: Vec<Option<u32>>,
    fight_line: Vec<f32>,
    fight_span: Vec<Vec2>,
    melee_ticks: Vec<u32>,
    assault: Vec<u16>,
    drum_men: Vec<DrumMen>,
    zeros: Vec<Vec2>,
    wall: Vec<u8>,
    run_goal: Vec<Option<Vec2>>,
    run_block: Vec<Option<super::motion::RunBlock>>,
    ones: Vec<f32>,
    pub shoot_at: Vec<Option<crate::sim::job::ShootAt>>,
    pub target_members: Vec<Vec<u32>>,
    pub clear_members: Vec<Vec<u32>>,
    pub clear_blocks: Vec<Vec<crate::sim::job::ClearBlock>>,
    pub search_blocks: Vec<Vec<u32>>,
    pub blind_fire: bool,
    pub other_blocks: Vec<Vec<(u32, Vec2)>>,
    sidearm: Vec<crate::sim::job::Sidearm>,
    pub blocks: [Vec<crate::arrows::LoftBlock>; 2],
    routes: Vec<Option<crate::sim::route::RouteView>>,
}

impl Bed {
    /// The map `map` with `men` on it, every man standing at his place
    /// and ready, in `groups` regiments anchored at the origin with no
    /// order.
    pub fn new(map: MapKind, groups: usize, men: &[Man]) -> Self {
        bevy::tasks::ComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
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
            tick_seed: 0,
            stance: vec![super::STANCE_EASE; groups],
            focus: vec![None; groups],
            fight_line: vec![f32::NAN; groups],
            fight_span: vec![Vec2::new(0.0, f32::INFINITY); groups],
            melee_ticks: vec![0; groups],
            assault: vec![u16::MAX; groups],
            drum_men: Vec::new(),
            zeros: vec![Vec2::ZERO; groups],
            wall: vec![0; groups],
            run_goal: vec![None; groups],
            run_block: vec![None; groups],
            ones: vec![1.0; groups],
            shoot_at: (0..groups).map(|_| None).collect(),
            target_members: vec![Vec::new(); groups],
            clear_members: vec![Vec::new(); groups],
            clear_blocks: vec![Vec::new(); groups],
            search_blocks: vec![Vec::new(); groups],
            blind_fire: true,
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
            fight_span: &self.fight_span,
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
            run_block: &self.run_block,
            fat_speed: &self.ones,
            fat_nocharge: &self.flags,
            shoot_at: &self.shoot_at,
            target_members: &self.target_members,
            clear_members: &self.clear_members,
            clear_blocks: &self.clear_blocks,
            search_blocks: &self.search_blocks,
            other_blocks: &self.other_blocks,
            sidearm: &self.sidearm,
            death_snap: &u.death_t,
            out_form: &u.out_form,
            blocks: &self.blocks,
            faces_spearwall: [false; 2],
            engage_near: false,
            blind_fire: self.blind_fire,
            dt: 1.0 / 30.0,
            tick_seed: self.tick_seed,
            tick: self.tick,
            bounds_min: self.terrain.min(),
            bounds_max: self.terrain.max(),
            paths: crate::sim::route::KernelRoutes { routes: &self.routes, nav: self.nav.as_ref() },
        }
    }
}
/// One soldier's own row, owned, as the columns hold it.
pub(crate) struct Row {
    pub i: usize,
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub yaw_prev: f32,
    pub target: u32,
    pub swing: u8,
    pub swing_t: u8,
    pub flash: u8,
    pub death_t: u8,
    pub ammo: u8,
    pub out_form: bool,
    pub sight: u16,
    pub way: Vec2,
    pub chain: u8,
    pub pose: u8,
    pub quarry: u32,
    pub stuck: u16,
    pub aim: Vec2,
    pub imposed: Vec2,
    pub stood: bool,
    pub bay: Vec2,
    pub run_in: bool,
}

impl Row {
    /// Soldier `i`'s row out of the bed's columns.
    pub fn of(bed: &Bed, i: usize) -> Self {
        let u = &bed.units;
        Row {
            i,
            pos: u.pos[i],
            vel: u.vel[i],
            yaw: u.yaw[i],
            yaw_prev: u.yaw_prev[i],
            target: u.target[i],
            swing: u.swing[i],
            swing_t: u.swing_t[i],
            flash: u.flash[i],
            death_t: u.death_t[i],
            ammo: u.ammo[i],
            out_form: u.out_form[i],
            sight: u.sight[i],
            way: u.way[i],
            chain: u.chain[i],
            pose: u.pose[i],
            quarry: u.quarry[i],
            stuck: u.stuck[i],
            aim: u.aim[i],
            imposed: u.imposed[i],
            stood: u.stood[i],
            bay: u.bay[i],
            run_in: u.run_in[i],
        }
    }

    pub fn soldier(&mut self) -> Soldier<'_> {
        Soldier {
            i: self.i,
            pos: &mut self.pos,
            vel: &mut self.vel,
            yaw: &mut self.yaw,
            yaw_prev: &mut self.yaw_prev,
            target: &mut self.target,
            swing: &mut self.swing,
            swing_t: &mut self.swing_t,
            flash: &mut self.flash,
            death_t: &mut self.death_t,
            ammo: &mut self.ammo,
            out_form: &mut self.out_form,
            sight: &mut self.sight,
            way: &mut self.way,
            chain: &mut self.chain,
            pose: &mut self.pose,
            quarry: &mut self.quarry,
            stuck: &mut self.stuck,
            aim: &mut self.aim,
            imposed: &mut self.imposed,
            stood: &mut self.stood,
            bay: &mut self.bay,
            run_in: &mut self.run_in,
        }
    }
}
