//! The drum towers' own garrisons: on a map with drum towers each drum is
//! manned from the battle's start by a small unit of archers of the wall's
//! defender, set straight on its places. A garrison holds its tower for
//! the whole battle: it takes no order, never routs, and shoots at will.
//! Its posts are the cover spots behind the merlons beside the roof's
//! battlement's gaps and the loops, one man each; its reserve stands on the roof and takes the post of a
//! man who dies there (`refill`).

use bevy::prelude::*;

use crate::orders::{GroupData, Groups};
use crate::units::Units;

/// The team that holds the wall and deploys on it (orders.rs
/// `deploy_zone`): its towers' garrisons are its own.
pub const DEFENDER: u8 = 0;

/// How many men of a garrison stand in reserve on its roof.
pub const RESERVE: usize = 6;

/// A garrison man's arrows, as a share of a field archer's
/// (`unit_types::missile::AMMO`): he shoots from cover all battle long.
pub const AMMO_FACTOR: u8 = 5;

/// A drum tower's garrison (`spawn`), its unit's hold on the tower for the
/// whole battle: the drum (an index into `FineGround::towers`) and the
/// point its men's homes are taken from; its posts, the places its men
/// keep manned, at the roof's battlement's gaps and at the loops; and the
/// places of its reserve on the roof. A reserve place a man left for a
/// post stays empty.
#[derive(Clone, PartialEq, Debug)]
pub struct Garrison {
    pub drum: u16,
    pub at: Vec2,
    /// The mouths of the drum's two doors on the walk, a body out from
    /// each: where a regiment ordered to attack this one goes (orders.rs
    /// `Groups::goal`).
    pub mouths: [Vec2; 2],
    pub posts: Vec<Vec3>,
    pub reserve: Vec<Vec3>,
}

/// The places of a garrison of drum `t`, as (posts, reserve): its posts
/// (for each gap of its battlement with a roof place at it,
/// `DrumTower::gaps`, the gap's cover spot behind its merlon,
/// `Gap::cover`, where its man reloads and from where he steps to the gap
/// to shoot, or the roof place at the gap where it has none; then each
/// loop's) and its reserve (the `RESERVE` roof places at no gap, off the
/// parapet's ring, `Place::ring`, and a body clear of every cover spot,
/// nearest the stair's head on foot: the roof's places run that way). A
/// gap with no roof place at it has no post.
pub fn places(t: &crate::town_layout::DrumTower) -> (Vec<Vec3>, Vec<Vec3>) {
    let manned: Vec<(usize, &crate::town_layout::Gap)> = t.gaps.iter().filter_map(|g| Some((t.roof_place_at(g.at.xz())?, g))).collect();
    let at_gap: Vec<usize> = manned.iter().map(|&(r, _)| r).collect();
    let covers: Vec<Vec3> = manned.iter().map(|&(_, g)| g.cover).filter(|c| c.x.is_finite()).collect();
    let body = crate::sim::soldier::ready_body();
    let posts = manned.iter().map(|&(r, g)| if g.cover.x.is_finite() { g.cover } else { t.roof_places[r].at }).chain(t.loops.iter().copied()).collect();
    let reserve = (0..t.roof_places.len())
        .filter(|r| !at_gap.contains(r) && !t.roof_places[*r].ring && covers.iter().all(|c| c.xz().distance(t.roof_places[*r].at.xz()) >= body))
        .take(RESERVE)
        .map(|r| t.roof_places[r].at)
        .collect();
    (posts, reserve)
}

/// Whether a battle of `scenario` has garrisons in its towers: a battle
/// the player fights (the menu's, a saved set-up's, the demo), not a
/// scripted scene.
pub fn in_battle(config: &crate::game_state::BattleConfig) -> bool {
    matches!(config.scenario, crate::game_state::Scenario::Normal | crate::game_state::Scenario::Demo) && !config.scripts_active()
}

/// One garrison unit for every drum tower of the map, after the battle's
/// own units (`spawn_drum`): each man set straight on his place, its hold
/// on the drum (`Garrison`) at the door's point, facing out over the wall. Its men carry `AMMO_FACTOR` times the archers' arrows.
pub fn spawn(units: &mut Units, terrain: &crate::terrain::Terrain, groups: &mut Groups) {
    let Some(fine) = terrain.fine() else { return };
    for d in 0..fine.towers().len() {
        spawn_drum(units, terrain, &mut groups.list, d);
    }
}

/// The garrison of drum `d` alone (`spawn`), its unit the next of `list`.
pub fn spawn_drum(units: &mut Units, terrain: &crate::terrain::Terrain, list: &mut Vec<GroupData>, d: usize) {
    let Some(t) = terrain.fine().and_then(|f| f.towers().get(d)) else { return };
    let kind = crate::unit_types::KIND_ARCHER;
    let hh = crate::unit_types::half_height(kind as usize);
    let ammo = crate::unit_types::missile::AMMO * AMMO_FACTOR;
    let (posts, reserve) = places(t);
    let gaps = posts.len() - t.loops.len();
    info!(
        "[garrison] drum {d} at ({:.1}, {:.1}): {} battlement gaps with {gaps} roof places at them, {} loops, {} reserve places: {} men",
        t.centre.x,
        t.centre.y,
        t.gaps.len(),
        t.loops.len(),
        reserve.len(),
        posts.len() + reserve.len()
    );
    let at = t.doors[0].xz();
    let g = list.len() as u32;
    let n = posts.len() + reserve.len();
    let mut gd = GroupData::new(DEFENDER, kind, at, n);
    for (k, &p) in posts.iter().chain(reserve.iter()).enumerate() {
        let seed = crate::units::spawn_seed((DEFENDER as u32) << 30 | g << 16 | k as u32);
        crate::units::push_unit(units, terrain, seed, DEFENDER, kind, g, p.x, p.z, at);
        let i = units.len() - 1;
        units.home[i] = p.xz() - at;
        units.place[i] = p;
        units.pos[i] = p + Vec3::Y * hh;
        units.pos_prev[i] = units.pos[i];
        units.ammo[i] = ammo;
    }
    gd.shape = crate::formation::FormShape::Rect;
    gd.files = crate::formation::default_files(n);
    gd.facing = crate::formation::facing_of(Vec2::Y);
    gd.hold = true;
    gd.steadfast = true;
    gd.skirmish.mode = false;
    gd.fire_at_will = true;
    gd.ammo_left = n as u32 * ammo as u32;
    gd.centroid = posts.iter().chain(reserve.iter()).map(|p| p.xz()).sum::<Vec2>() / n.max(1) as f32;
    gd.garrison = Some(Garrison {
        drum: d as u16,
        at,
        mouths: [0, 1].map(|k| {
            let q = t.doors[k].xz();
            q + (q - t.centre).normalize_or_zero() * crate::sim::soldier::ready_body()
        }),
        posts,
        reserve,
    });
    list.push(gd);
}

/// Each garrison's posts whose man has died: the nearest living man of
/// that garrison on a reserve place takes the post, and it is his from
/// then on (`refill_posts`).
pub(crate) fn refill(units: &mut Units, groups: &mut Groups) {
    if groups.list.iter().all(|gd| gd.garrison.is_none()) {
        return;
    }
    // Each garrison's living men, in one pass over the men.
    let mut men: Vec<Vec<usize>> = vec![Vec::new(); groups.list.len()];
    for i in 0..units.len() {
        let g = units.group[i] as usize;
        if units.death_t[i] == 0 && groups.list[g].garrison.is_some() {
            men[g].push(i);
        }
    }
    for (g, gd) in groups.list.iter_mut().enumerate() {
        let Some(gar) = &gd.garrison else { continue };
        let taken = refill_posts(units, &men[g], gar);
        for &(i, post) in &taken {
            info!("[garrison] g{g} drum {}: man {i} from the reserve takes the post at ({:.2}, {:.2}, {:.2})", gar.drum, post.x, post.y, post.z);
        }
        if !taken.is_empty() {
            gd.slots_dealt = gd.slots_dealt.wrapping_add(1);
        }
    }
}

/// Each post of garrison `gar` that no man of `men` (its living men)
/// holds, its man dead, is taken by the nearest of them on a reserve
/// place; it is his from then on, and his reserve place nobody's. The men
/// who took a post and their posts.
fn refill_posts(units: &mut Units, men: &[usize], gar: &Garrison) -> Vec<(usize, Vec3)> {
    let mut taken = Vec::new();
    for &lp in &gar.posts {
        if men.iter().any(|&i| units.place[i].distance_squared(lp) < 1e-4) {
            continue;
        }
        let reserve = |i: usize| gar.reserve.iter().any(|r| r.distance_squared(units.place[i]) < 1e-4);
        let nearest = men.iter().copied().filter(|&i| reserve(i)).min_by(|&a, &b| units.pos[a].distance_squared(lp).total_cmp(&units.pos[b].distance_squared(lp)));
        if let Some(i) = nearest {
            units.place[i] = lp;
            units.home[i] = lp.xz() - gar.at;
            taken.push((i, lp));
        }
    }
    taken
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two posts one over the other (a roof's cover spot over a hall's
    /// loop): the man of the lower one lives, the man of the upper one is
    /// dead, and the reserve man takes the upper post.
    #[test]
    fn a_post_over_a_manned_post_is_refilled() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::Grassland);
        let mut units = Units::default();
        let (low, high, spare) = (Vec3::new(10.0, 2.0, 5.0), Vec3::new(10.0, 8.0, 5.0), Vec3::new(12.0, 8.0, 7.0));
        for (k, p) in [low, high, spare].into_iter().enumerate() {
            crate::units::push_unit(&mut units, &terrain, k as u32, DEFENDER, crate::unit_types::KIND_ARCHER, 0, p.x, p.z, Vec2::ZERO);
            units.place[k] = p;
            units.pos[k] = p;
        }
        let gar = Garrison { drum: 0, at: Vec2::ZERO, mouths: [Vec2::ZERO; 2], posts: vec![low, high], reserve: vec![spare] };
        // Man 1, at the upper post, is dead: only men 0 and 2 live.
        let taken = refill_posts(&mut units, &[0, 2], &gar);
        assert_eq!(taken, vec![(2, high)]);
        assert_eq!(units.place[2], high);
        assert_eq!(units.place[0], low);
    }
}
