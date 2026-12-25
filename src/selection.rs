//! Regiment selection: the LMB lasso stroke (line or enclosing loop),
//! hover picking, and control groups. Split out of orders.rs (which keeps
//! order state + issuing) — the 0029 refactor note, forced by the drag-
//! order machinery landing there.

use bevy::math::Vec3Swizzles;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;

use crate::sim::DebugViz;
use crate::orders::{Groups, PLAYER_TEAM};
use crate::terrain::Terrain;
use crate::units::Units;

const SELECT_RADIUS: f32 = 14.0;

/// Selected regiments (player team only) + cached unit total.
#[derive(Resource, Default)]
pub struct Selection {
    pub regiments: Vec<bool>,
    pub count_units: usize,
}

impl Selection {
    /// Recompute `count_units` from the mask (player team only). Every
    /// mask mutation site calls this instead of maintaining the
    /// invariant by hand.
    pub fn recount(&mut self, groups: &Groups) {
        self.count_units = self
            .regiments
            .iter()
            .enumerate()
            .filter(|(g, s)| **s && groups.list[*g].commanded())
            .map(|(g, _)| groups.list[g].count)
            .sum();
    }

    /// Selected regiments that are alive and controllable — the set
    /// every selection command acts on (and the HUD previews).
    pub fn picked_controllable<'a>(
        &'a self,
        groups: &'a Groups,
    ) -> impl Iterator<Item = usize> + 'a {
        self.regiments.iter().enumerate().filter_map(move |(g, s)| {
            (*s && {
                let gd = &groups.list[g];
                gd.count > 0 && !gd.state.is_broken() && gd.commanded()
            })
            .then_some(g)
        })
    }
}

/// In-progress drag: the points of the selection line where the cursor's
/// ray met the map, stone included (`cursor_hit`), or in box mode the box
/// on the screen from the press to the cursor.
#[derive(Resource, Default)]
pub struct DragLine {
    points: Vec<Vec3>,
    active: bool,
    /// Box mode only: cursor position at the press, in window coords.
    screen_start: Option<Vec2>,
    /// Box mode only: the cursor's last position, in window coords.
    screen_cur: Option<Vec2>,
}

/// The box a box-mode drag draws: a flat rectangle on the screen from the
/// press to the cursor (`DragLine`), a thin border and no fill, above the
/// map and below the HUD's cards.
#[derive(Component)]
struct MarqueeBox;

/// The marquee's border colour and width (logical pixels).
const MARQUEE_COL: Color = Color::srgb(0.95, 0.95, 0.4);
const MARQUEE_BORDER: f32 = 1.0;

/// Ctrl+1..9 stores the current selection mask; 1..9 recalls it.
#[derive(Resource, Default)]
pub struct ControlGroups(pub Vec<Vec<bool>>);

/// Regiments under the cursor this frame. `enemy` doubles as the
/// attack-order preview: it is what a right-click would target (same
/// pick logic), so the render tint and the inspect panel key off it.
#[derive(Resource, Default)]
pub struct Hover {
    pub enemy: Option<u32>,
    pub own: Option<u32>,
}

pub struct SelectionPlugin;

impl Plugin for SelectionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<DragLine>()
            .init_resource::<Hover>()
            .init_resource::<ControlGroups>()
            .add_systems(
                Update,
                (
                    (
                        drag_select,
                        update_hover,
                        control_group_keys,
                        select_class_keys,
                        clear_selection_key,
                    )
                        .in_set(crate::game_state::MapInputSet),
                    draw_selection_gizmos,
                    draw_marquee,
                ),
            )
            .add_systems(
                OnEnter(crate::game_state::GameState::Battle),
                (select_all_on_start.after(crate::game_state::setup_battle), spawn_marquee),
            );
    }
}

/// FL_SELECT_ALL=1: the player's army starts selected, as after Ctrl+A,
/// so the selection rings can be checked in screenshots without input.
fn select_all_on_start(groups: Res<Groups>, mut selection: ResMut<Selection>) {
    if std::env::var("FL_SELECT_ALL").is_err() {
        return;
    }
    selection.regiments.clear();
    selection
        .regiments
        .extend(groups.list.iter().map(|gd| gd.commanded() && gd.count > 0));
    selection.recount(&groups);
    info!("FL_SELECT_ALL: {} units selected", selection.count_units);
}

/// The marquee's node, hidden until a box-mode drag draws it
/// (`draw_marquee`). Its z index is under the card bar's.
fn spawn_marquee(mut commands: Commands) {
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            display: Display::None,
            border: UiRect::all(Val::Px(MARQUEE_BORDER)),
            ..default()
        },
        BorderColor::all(MARQUEE_COL),
        GlobalZIndex(4),
        bevy::ui::FocusPolicy::Pass,
        bevy::picking::Pickable::IGNORE,
        DespawnOnExit(crate::game_state::GameState::Battle),
        MarqueeBox,
    ));
}

/// The marquee on the screen while a box-mode drag is held: the rectangle
/// from the press to the cursor, in the window's logical pixels as the UI
/// lays them.
fn draw_marquee(drag: Res<DragLine>, mut node: Query<&mut Node, With<MarqueeBox>>) {
    let Ok(mut node) = node.single_mut() else { return };
    let rect = match (drag.active, drag.screen_start, drag.screen_cur) {
        (true, Some(a), Some(b)) if a.distance(b) >= 1.0 => Some(Rect::from_corners(a, b)),
        _ => None,
    };
    let Some(r) = rect else {
        if node.display != Display::None {
            node.display = Display::None;
        }
        return;
    };
    node.display = Display::Flex;
    node.left = Val::Px(r.min.x);
    node.top = Val::Px(r.min.y);
    node.width = Val::Px(r.width());
    node.height = Val::Px(r.height());
}

/// Where the cursor's ray first meets the map, the town models' stone
/// counted (terrain.rs `raycast_stone`).
pub fn cursor_hit(window: &Window, camera: &Camera, cam_tf: &GlobalTransform, terrain: &Terrain) -> Option<Vec3> {
    let cursor = window.cursor_position()?;
    let ray = camera.viewport_to_world(cam_tf, cursor).ok()?;
    terrain.raycast_stone(ray)
}

pub fn cursor_ground_point(
    window: &Window,
    camera: &Camera,
    cam_tf: &GlobalTransform,
    terrain: &Terrain,
) -> Option<Vec2> {
    let cursor = window.cursor_position()?;
    let ray = camera.viewport_to_world(cam_tf, cursor).ok()?;
    terrain.raycast(ray).map(|hit| Vec2::new(hit.x, hit.z))
}

#[allow(clippy::too_many_arguments)] // bevy system params
fn drag_select(
    buttons: Res<ButtonInput<MouseButton>>,
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform)>,
    terrain: Res<Terrain>,
    units: Res<Units>,
    groups: Res<Groups>,
    mut drag: ResMut<DragLine>,
    mut selection: ResMut<Selection>,
    mut cues: MessageWriter<crate::audio::UiCue>,
    settings: Res<crate::settings::Settings>,
    ui: Query<&Interaction>,
) {
    let Ok(window) = window.single() else { return };
    let Ok((camera, cam_tf)) = camera.single() else {
        return;
    };

    // A stroke must start on the map: clicking a unit card or a control
    // button never doubles as a (selection-clearing) lasso on the
    // terrain behind the HUD.
    if buttons.just_pressed(MouseButton::Left)
        && !crate::unit_cards::pointer_over_ui(ui.iter())
    {
        drag.points.clear();
        drag.active = true;
        drag.screen_start = settings
            .controls
            .box_select
            .then(|| window.cursor_position())
            .flatten();
        drag.screen_cur = drag.screen_start;
    }
    if drag.active && buttons.pressed(MouseButton::Left) {
        if drag.screen_start.is_some() {
            // Box mode: the box is the screen's, from the press to the
            // cursor (`draw_marquee`).
            if let Some(cur) = window.cursor_position() {
                drag.screen_cur = Some(cur);
            }
        } else if let Some(p) = cursor_hit(window, camera, cam_tf, &terrain)
            && drag.points.last().is_none_or(|l| l.xz().distance(p.xz()) > 3.0)
        {
            drag.points.push(p);
        }
    }

    if drag.active && buttons.just_released(MouseButton::Left) {
        drag.active = false;
        let start = drag.screen_start.take();
        let cur = drag.screen_cur.take();
        match (start, window.cursor_position().or(cur)) {
            // Box mode, moved: every man whose body the box holds on the
            // screen, wherever he stands (on the walk or the ground).
            (Some(s0), Some(cur)) if s0.distance(cur) >= 6.0 => {
                let rect = Rect::from_corners(s0, cur);
                let on_screen = |p: Vec3| camera.world_to_viewport(cam_tf, p).ok();
                select_in_screen_rect(rect, on_screen, &units, &groups, &mut selection);
            }
            (start, _) => {
                if start.is_some() {
                    // A stationary click picks like the lasso's point tap.
                    drag.points.clear();
                    if let Some(p) = cursor_hit(window, camera, cam_tf, &terrain) {
                        drag.points.push(p);
                    }
                }
                if drag.points.is_empty() {
                    return;
                }
                select_along_line(&drag.points, &terrain, &units, &groups, &mut selection);
            }
        }
        if selection.count_units > 0 {
            cues.write(crate::audio::UiCue::Select);
        }
        info!(
            "selected {} regiments ({} units)",
            selection.regiments.iter().filter(|s| **s).count(),
            selection.count_units
        );
    }
}

/// How far apart two heights over the drawn ground may be and count as
/// one level (m): under half the walk's height, over a battlement's or a
/// kerb's rise above the floor a man stands on.
const LEVEL_SLACK: f32 = 3.0;

/// How far `y` stands over the drawn ground at `at`, on a map with the
/// wall: about nothing for the ground, a slope included, the walk's
/// height for the walk, more for a drum's roof.
fn over_ground(terrain: &Terrain, at: Vec2, y: f32) -> f32 {
    (y - terrain.ground_at(at.x, at.y)).max(0.0)
}

/// Whether the point `hit`, where a ray met the map, and a floor at height
/// `floor` at `at` are on one level: both as far over the drawn ground
/// (`over_ground`), within LEVEL_SLACK. A hit on the walk, its battlement
/// or the top of the wall's face goes with the men on the walk and not
/// with those at the wall's foot; a hit on the ground the other way. On a
/// map without the wall the ground has one level, whatever its slope.
pub fn same_level_at(terrain: &Terrain, hit: Vec3, at: Vec2, floor: f32) -> bool {
    terrain.fine().is_none() || (over_ground(terrain, hit.xz(), hit.y) - over_ground(terrain, at, floor)).abs() <= LEVEL_SLACK
}

/// A stroke whose endpoints nearly meet is treated as a closed loop.
fn stroke_is_closed(line: &[Vec2]) -> bool {
    if line.len() < 3 {
        return false;
    }
    let path_len: f32 = line.windows(2).map(|w| w[0].distance(w[1])).sum();
    line[0].distance(*line.last().unwrap()) < (path_len * 0.15).clamp(10.0, 40.0)
}

/// Even-odd crossing test against the stroke polygon (closing edge implied).
fn point_in_poly(p: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > p.y) != (b.y > p.y) {
            let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if p.x < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Per-unit stroke hits, promoted to whole regiments: a regiment is
/// selected when enough of its units are near the stroke (a sloppy lasso
/// edge shouldn't grab a neighboring regiment). A stroke whose endpoints
/// nearly meet closes itself and selects what it encloses too.
///
/// The stroke's points are where the cursor's ray met the map
/// (`cursor_hit`). On a map with the wall a man is near the stroke only
/// on its level there (`same_level_at`): a stroke along the walk takes
/// the men on the walk and none at the wall's foot, one on the ground
/// the other way. A closed stroke encloses the men on the level most of
/// it was drawn on, the mean of its points' heights over the ground.
pub fn select_along_line(
    line: &[Vec3],
    terrain: &Terrain,
    units: &Units,
    groups: &Groups,
    selection: &mut Selection,
) {
    let plan: Vec<Vec2> = line.iter().map(|p| p.xz()).collect();
    let walled = terrain.fine().is_some();
    let loop_over = if walled && !line.is_empty() {
        let mut overs: Vec<f32> = line.iter().map(|p| over_ground(terrain, p.xz(), p.y)).collect();
        overs.sort_by(f32::total_cmp);
        overs[overs.len() / 2]
    } else {
        0.0
    };
    selection.regiments.clear();
    selection.regiments.resize(groups.list.len(), false);
    selection.count_units = 0;
    let mut hits = vec![0usize; groups.list.len()];

    // Bounding box early-out around the whole stroke.
    let mut lo = Vec2::splat(f32::MAX);
    let mut hi = Vec2::splat(f32::MIN);
    for p in &plan {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    lo -= SELECT_RADIUS;
    hi += SELECT_RADIUS;

    // War-of-Dots style: an enclosing stroke selects everything inside the
    // loop, in addition to units near the stroke itself.
    let closed = stroke_is_closed(&plan);
    let r2 = SELECT_RADIUS * SELECT_RADIUS;
    for i in 0..units.len() {
        if units.team[i] != PLAYER_TEAM || units.death_t[i] > 0 {
            continue;
        }
        let p = Vec2::new(units.pos[i].x, units.pos[i].z);
        if p.x < lo.x || p.x > hi.x || p.y < lo.y || p.y > hi.y {
            continue;
        }
        // His feet's height, read only where the levels are.
        let feet = if walled { units.pos[i].y - crate::unit_types::half_height(units.kind[i] as usize) } else { 0.0 };
        let mut hit = closed
            && point_in_poly(p, &plan)
            && (!walled || (over_ground(terrain, p, feet) - loop_over).abs() <= LEVEL_SLACK);
        if !hit {
            if line.len() == 1 {
                hit = p.distance_squared(plan[0]) < r2 && same_level_at(terrain, line[0], p, feet);
            } else {
                for w in line.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    let ab = b.xz() - a.xz();
                    let t = ((p - a.xz()).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
                    if p.distance_squared(a.xz() + ab * t) < r2 && same_level_at(terrain, a.lerp(b, t), p, feet) {
                        hit = true;
                        break;
                    }
                }
            }
        }
        if hit {
            hits[units.group[i] as usize] += 1;
        }
    }

    promote_hits(&hits, groups, selection);
}

/// The box-mode selection: the men of the player's team whose positions
/// `on_screen` puts inside `rect` (window coords), promoted to whole
/// regiments as a stroke's hits are (`promote_hits`). What the box holds
/// on the screen is what it selects, a man on the walk or a roof as one
/// on the ground.
pub fn select_in_screen_rect(rect: Rect, on_screen: impl Fn(Vec3) -> Option<Vec2>, units: &Units, groups: &Groups, selection: &mut Selection) {
    selection.regiments.clear();
    selection.regiments.resize(groups.list.len(), false);
    selection.count_units = 0;
    let mut hits = vec![0usize; groups.list.len()];
    for i in 0..units.len() {
        if units.team[i] != PLAYER_TEAM || units.death_t[i] > 0 {
            continue;
        }
        if on_screen(units.pos[i]).is_some_and(|p| rect.contains(p)) {
            hits[units.group[i] as usize] += 1;
        }
    }
    promote_hits(&hits, groups, selection);
}

/// Unit hits promoted to whole regiments: a regiment is selected when
/// enough of its units are hit (a sloppy edge shouldn't grab a
/// neighbouring regiment).
fn promote_hits(hits: &[usize], groups: &Groups, selection: &mut Selection) {
    for (g, group) in groups.list.iter().enumerate() {
        if !group.commanded() || group.count == 0 {
            continue;
        }
        let threshold = 8.max(group.count * 3 / 100);
        if hits[g] >= threshold.min(group.count) {
            selection.regiments[g] = true;
            selection.count_units += group.count;
        }
    }
}

/// The regiment at `hit`, a point where a ray met the map (`cursor_hit`),
/// if any: the nearest live regiment of the wanted side (on the player's,
/// one he commands) whose centroid is within the pick radius of it in
/// plan and whose floor is on the hit's level (`same_level_at`), so a hit
/// on the walk means the regiment on the walk and one on the ground the
/// regiment at the wall's foot. An enemy garrison is also meant by a hit
/// on its drum's roof or face (`orders::tower_pick`): its men stand on
/// several floors, and the drum is what is seen of it.
pub fn regiment_at_hit(groups: &Groups, terrain: &Terrain, hit: Vec3, enemy: bool) -> Option<u32> {
    let drum = if enemy { crate::orders::tower_pick(terrain, hit) } else { None };
    groups
        .list
        .iter()
        .enumerate()
        .filter(|(_, g)| if enemy { g.team != PLAYER_TEAM } else { g.commanded() })
        .filter(|(_, g)| g.count > 0)
        .filter(|(_, g)| {
            same_level_at(terrain, hit, g.centroid, g.floor)
                || g.garrison.as_ref().is_some_and(|hold| drum == Some(hold.drum as usize))
        })
        .map(|(g, gd)| (g, gd.centroid.distance(hit.xz())))
        .filter(|(_, d)| *d < crate::orders::ATTACK_PICK_RADIUS)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(g, _)| g as u32)
}

fn update_hover(
    window: Query<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform)>,
    terrain: Res<Terrain>,
    groups: Res<Groups>,
    mut hover: ResMut<Hover>,
) {
    hover.enemy = None;
    hover.own = None;
    let Ok(window) = window.single() else { return };
    let Ok((camera, cam_tf)) = camera.single() else {
        return;
    };
    let Some(hit) = cursor_hit(window, camera, cam_tf, &terrain) else {
        return;
    };
    hover.enemy = regiment_at_hit(&groups, &terrain, hit, true);
    hover.own = regiment_at_hit(&groups, &terrain, hit, false);
}

/// Enter clears the selection. Gated off during deployment, where
/// Enter is the Begin Battle key.
fn clear_selection_key(
    keys: Res<ButtonInput<KeyCode>>,
    deploy: Res<crate::game_state::Deployment>,
    mut selection: ResMut<Selection>,
) {
    if deploy.active || !keys.just_pressed(KeyCode::Enter) {
        return;
    }
    if selection.count_units > 0 {
        selection.regiments.fill(false);
        selection.count_units = 0;
        info!("selection cleared");
    }
}

/// M2TW class-select hotkeys: Ctrl+A selects every regiment, Ctrl+I
/// the infantry (heavy, light, spear), Ctrl+M the missile troops.
fn select_class_keys(
    keys: Res<ButtonInput<KeyCode>>,
    groups: Res<Groups>,
    mut selection: ResMut<Selection>,
    mut cues: MessageWriter<crate::audio::UiCue>,
) {
    if !keys.pressed(KeyCode::ControlLeft) && !keys.pressed(KeyCode::ControlRight) {
        return;
    }
    let wanted: &[u8] = if keys.just_pressed(KeyCode::KeyA) {
        &[
            crate::unit_types::KIND_HEAVY,
            crate::unit_types::KIND_LIGHT,
            crate::unit_types::KIND_SPEAR,
            crate::unit_types::KIND_ARCHER,
        ]
    } else if keys.just_pressed(KeyCode::KeyI) {
        &[
            crate::unit_types::KIND_HEAVY,
            crate::unit_types::KIND_LIGHT,
            crate::unit_types::KIND_SPEAR,
        ]
    } else if keys.just_pressed(KeyCode::KeyM) {
        &[crate::unit_types::KIND_ARCHER]
    } else {
        return;
    };
    selection.regiments.clear();
    selection.regiments.resize(groups.list.len(), false);
    for (g, gd) in groups.list.iter().enumerate() {
        if gd.commanded() && gd.count > 0 && wanted.contains(&gd.kind) {
            selection.regiments[g] = true;
        }
    }
    selection.recount(&groups);
    if selection.count_units > 0 {
        cues.write(crate::audio::UiCue::Select);
    }
    info!(
        "class select: {} regiments ({} units)",
        selection.regiments.iter().filter(|s| **s).count(),
        selection.count_units
    );
}

/// Ctrl+digit assigns the current selection to a slot; a bare digit
/// recalls it (dead regiments drop out naturally via count checks).
fn control_group_keys(
    keys: Res<ButtonInput<KeyCode>>,
    groups: Res<Groups>,
    mut cg: ResMut<ControlGroups>,
    mut selection: ResMut<Selection>,
    mut cues: MessageWriter<crate::audio::UiCue>,
) {
    const DIGITS: [KeyCode; 9] = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    let Some(slot) = DIGITS.iter().position(|k| keys.just_pressed(*k)) else {
        return;
    };
    cg.0.resize(9, Vec::new());
    let ctrl =
        keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
    if ctrl {
        if selection.count_units > 0 {
            cg.0[slot] = selection.regiments.clone();
            info!("control group {} assigned", slot + 1);
        }
    } else if !cg.0[slot].is_empty() {
        selection.regiments = cg.0[slot].clone();
        selection.regiments.resize(groups.list.len(), false);
        selection.recount(&groups);
        if selection.count_units > 0 {
            cues.write(crate::audio::UiCue::Select);
        }
        info!(
            "control group {} recalled ({} units)",
            slot + 1,
            selection.count_units
        );
    }
}

/// The lasso stroke's feedback, debug-viz gated like the other order
/// gizmos. The box marquee is player-facing UI on the screen
/// (`draw_marquee`).
fn draw_selection_gizmos(
    viz: Res<DebugViz>,
    drag: Res<DragLine>,
    mut gizmos: Gizmos,
) {
    if !viz.0 || drag.screen_start.is_some() {
        return;
    }
    // Selection line being drawn; when the stroke would close into a loop,
    // show the implied closing edge.
    if drag.active && drag.points.len() > 1 {
        // A metre over where the stroke met the map, the walk included.
        let lift = |p: &Vec3| *p + Vec3::Y;
        let pts: Vec<Vec3> = drag.points.iter().map(lift).collect();
        gizmos.linestrip(pts, Color::srgb(0.95, 0.95, 0.4));
        let plan: Vec<Vec2> = drag.points.iter().map(|p| p.xz()).collect();
        if stroke_is_closed(&plan) {
            gizmos.line(
                lift(drag.points.last().unwrap()),
                lift(&drag.points[0]),
                Color::srgb(0.5, 1.0, 0.5),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The box selects by where the men stand on the screen: with a camera
    /// that draws a point 8 m up 8 m further back, a unit on the walk is
    /// selected by a box drawn over its men, and one on the ground below it
    /// by a box over theirs, each alone.
    #[test]
    fn the_box_selects_what_it_holds_on_the_screen() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::Grassland);
        let mut units = Units::default();
        let mut groups = Groups::default();
        for g in 0..2u32 {
            let mut gd = crate::orders::GroupData::new(0, 0, Vec2::ZERO, 20);
            gd.count = 20;
            groups.list.push(gd);
            for k in 0..20 {
                crate::units::push_unit(&mut units, &terrain, k, 0, 0, g, k as f32, 0.0, Vec2::ZERO);
            }
        }
        // Unit 0 stands 8 m up, unit 1 on the ground under it.
        for i in 0..20 {
            units.pos[i].y += 8.0;
        }
        let ground = |i: usize| units.pos[i].y;
        let base = ground(20);
        let on_screen = |p: Vec3| Some(Vec2::new(p.x, -p.z + (p.y - base)));
        let mut selection = Selection::default();
        select_in_screen_rect(Rect::new(-1.0, 6.0, 20.0, 10.0), on_screen, &units, &groups, &mut selection);
        assert_eq!(selection.regiments, vec![true, false]);
        select_in_screen_rect(Rect::new(-1.0, -2.0, 20.0, 2.0), on_screen, &units, &groups, &mut selection);
        assert_eq!(selection.regiments, vec![false, true]);
    }

    /// Two regiments of `team` on the wall map, one over the other in
    /// plan: regiment 0 on the wall's walk and regiment 1 on the ground
    /// under it, 20 men each in a row along the wall, and the point of the
    /// walk and of the ground at their middle.
    fn one_over_the_other(team: u8) -> (Terrain, Units, Groups, Vec3, Vec3) {
        use crate::town_layout::{WALK, WALL_Z};
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::WallDebug);
        let at = Vec2::new(-110.0, WALL_Z);
        let ground = terrain.ground_at(at.x, at.y);
        let mut units = Units::default();
        let mut groups = Groups::default();
        for (g, up) in [WALK, 0.0].into_iter().enumerate() {
            let mut gd = crate::orders::GroupData::new(team, 0, at, 20);
            gd.centroid = at;
            gd.floor = ground + up;
            groups.list.push(gd);
            for k in 0..20 {
                let x = at.x + k as f32 - 9.5;
                crate::units::push_unit(&mut units, &terrain, k, team, 0, g as u32, x, at.y, at);
                let i = units.len() - 1;
                units.pos[i] = Vec3::new(x, terrain.ground_at(x, at.y) + up + crate::unit_types::half_height(0), at.y);
            }
        }
        let point = |up: f32| Vec3::new(at.x, ground + up, at.y);
        (terrain, units, groups, point(WALK), point(0.0))
    }

    /// A hit on the walk means the regiment on the walk and a hit on the
    /// ground the one at the wall's foot, though both stand at one place
    /// in plan; so does a hit on the battlement, a metre and a half over
    /// the walk.
    #[test]
    fn a_hit_picks_the_regiment_on_its_level() {
        let (terrain, _, groups, walk, ground) = one_over_the_other(1);
        assert_eq!(regiment_at_hit(&groups, &terrain, walk, true), Some(0));
        assert_eq!(regiment_at_hit(&groups, &terrain, walk + Vec3::Y * 1.5, true), Some(0));
        assert_eq!(regiment_at_hit(&groups, &terrain, ground, true), Some(1));
        assert_eq!(regiment_at_hit(&groups, &terrain, walk, false), None, "an enemy is none of the player's");
        // A ray from 40 m out and 40 m up, aimed at the walk and at the
        // ground 20 m out from the wall: what it meets in the wall's stone
        // is on the walk's level, what it meets on the plain is not.
        let eye = walk + Vec3::new(0.0, 40.0, 40.0);
        let meets = |aim: Vec3| terrain.raycast_stone(Ray3d::new(eye, Dir3::new(aim - eye).expect("a direction"))).expect("the ray meets the map");
        assert_eq!(regiment_at_hit(&groups, &terrain, meets(walk), true), Some(0), "the ray at the walk met {}", meets(walk));
        let plain = meets(ground + Vec3::Z * 20.0);
        assert!(!same_level_at(&terrain, plain, walk.xz(), walk.y) && same_level_at(&terrain, plain, ground.xz(), ground.y), "the ray at the plain met {plain}");
    }

    /// A tap or a stroke on the walk selects the regiment on the walk
    /// alone, and one on the ground the regiment under it alone.
    #[test]
    fn a_stroke_selects_the_men_on_its_level() {
        let (terrain, units, groups, walk, ground) = one_over_the_other(PLAYER_TEAM);
        let mut selection = Selection::default();
        let along = Vec3::X * 6.0;
        for (at, want) in [(walk, vec![true, false]), (ground, vec![false, true])] {
            select_along_line(&[at], &terrain, &units, &groups, &mut selection);
            assert_eq!(selection.regiments, want, "a tap at {at}");
            select_along_line(&[at - along, at + along], &terrain, &units, &groups, &mut selection);
            assert_eq!(selection.regiments, want, "a stroke about {at}");
        }
    }

    /// On the hill map the ground has one level whatever its slope: a hit
    /// 15 m up the slope from a regiment's centre, metres above it, picks
    /// that regiment.
    #[test]
    fn a_slope_is_one_level() {
        let terrain = crate::terrain::build_terrain(crate::terrain::MapKind::Hill);
        // The steepest 15 m of ground along x, of a point every 10 m.
        let (lo, hi) = (terrain.min() + 40.0, terrain.max() - 40.0);
        let rise = |p: Vec2| (terrain.height_at(p.x + 15.0, p.y) - terrain.height_at(p.x, p.y)).abs();
        let steps = |a: f32, b: f32| (0..=((b - a) / 10.0) as usize).map(move |k| a + k as f32 * 10.0);
        let at = steps(lo.x, hi.x)
            .flat_map(|x| steps(lo.y, hi.y).map(move |z| Vec2::new(x, z)))
            .max_by(|a, b| rise(*a).total_cmp(&rise(*b)))
            .expect("a point on the map");
        assert!(rise(at) > 1.5, "the hill rises {} m over 15 m", rise(at));
        let mut gd = crate::orders::GroupData::new(1, 0, at, 20);
        gd.centroid = at;
        gd.floor = terrain.height_at(at.x, at.y);
        let groups = Groups { list: vec![gd] };
        let hit = Vec3::new(at.x + 15.0, terrain.height_at(at.x + 15.0, at.y), at.y);
        assert_eq!(regiment_at_hit(&groups, &terrain, hit, true), Some(0));
        assert!(same_level_at(&terrain, hit, at, groups.list[0].floor));
    }
}
