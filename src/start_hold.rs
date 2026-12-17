//! The start of a run that takes pictures (`--shots`, `--video`): the
//! battle's first tick waits until a frame of the battle has been drawn
//! complete, so the first picture shows the ground, the soldiers and
//! everything else on the field. Bevy builds a render pipeline on a
//! background thread the first time something needs it and skips what it
//! draws until then, and the textures load from disk in the same way, so
//! without the hold the first frames of a run can show no soldiers, or no
//! ground at all.
//!
//! A frame counts as complete when the render world's pipeline cache has
//! no pipeline left to build and the unit renderer has everything else
//! the soldiers' draw needs (render_units.rs `UnitDrawReady`), and that
//! frame shows the world as it was after the last change the picture must
//! show: the battle set up, the ground's textures loaded, the last mesh
//! spawned or changed. The hold only keeps the sim's whole set from
//! running, so no sim system knows of it, and the battle clock counts
//! from the first tick, so the wait moves no tick. A run without pictures
//! has no hold.

use std::sync::atomic::{AtomicU32, Ordering};

use bevy::diagnostic::FrameCount;
use bevy::prelude::*;
use bevy::render::{Render, RenderApp, RenderSystems, render_resource::PipelineCache};

use crate::game_state::{GameState, SimSet};

/// While this resource exists the battle's first tick waits.
#[derive(Resource)]
pub struct StartHold;

/// The number of the latest frame the render world drew complete, as the
/// main world counted it when the frame was handed over (`FrameCount`
/// after the frame's update); 0 before any.
static COMPLETE: AtomicU32 = AtomicU32::new(0);

/// The pipelines the render world was still building in its latest frame,
/// for the message of a hold that lasts.
static BUILDING: AtomicU32 = AtomicU32::new(0);

/// How long the hold waits before it logs what it waits for, and between
/// one message and the next. It goes on waiting after each.
const WARN_AFTER: std::time::Duration = std::time::Duration::from_secs(10);

pub struct StartHoldPlugin;

impl Plugin for StartHoldPlugin {
    fn build(&self, app: &mut App) {
        let args = crate::cli::args();
        if args.shots.is_none() && args.video.is_none() {
            return;
        }
        app.insert_resource(StartHold)
            .configure_sets(FixedUpdate, SimSet.run_if(not(resource_exists::<StartHold>)))
            .add_systems(Update, release_start.run_if(resource_exists::<StartHold>));
        app.sub_app_mut(RenderApp)
            .add_systems(Render, note_complete_frame.in_set(RenderSystems::Cleanup));
    }
}

/// Render world, after the frame's draw: whether the frame drew everything
/// it holds. The pipeline cache processes its queue just before the draw,
/// so a pipeline that is still waiting here was missing from this frame.
fn note_complete_frame(
    frame: Res<FrameCount>,
    pipeline_cache: Res<PipelineCache>,
    units: Res<crate::render_units::UnitDrawReady>,
) {
    let building = pipeline_cache.waiting_pipelines().count();
    BUILDING.store(building as u32, Ordering::Relaxed);
    if building == 0 && units.0 {
        COMPLETE.fetch_max(frame.0, Ordering::Release);
    }
}

/// Main world: lets the first tick run once a frame showing the battle as
/// it stands now has been drawn complete. `changed` is the last frame on
/// which something the picture shows changed: the state, the ground's
/// loading or a mesh; the frame handed over at its end is numbered one
/// more, and the hold waits for that one or a later one to be complete.
#[allow(clippy::too_many_arguments)] // bevy system params
fn release_start(
    mut commands: Commands,
    frame: Res<FrameCount>,
    state: Res<State<GameState>>,
    chunks: Res<crate::terrain::TerrainChunks>,
    assets: Res<AssetServer>,
    meshes: Query<(), Changed<Mesh3d>>,
    mut changed: Local<u32>,
    mut since: Local<Option<std::time::Instant>>,
    mut warned: Local<Option<std::time::Instant>>,
) {
    let started = *since.get_or_insert_with(std::time::Instant::now);
    let ground = crate::terrain::ground_loaded(&chunks, &assets);
    let battle = *state.get() == GameState::Battle;
    if !battle || state.is_changed() || !ground || !meshes.is_empty() {
        *changed = frame.0;
    }
    let complete = COMPLETE.load(Ordering::Acquire);
    if battle && complete > *changed {
        commands.remove_resource::<StartHold>();
        info!(
            "picture complete: the first tick runs, {:.2} s after the first frame",
            started.elapsed().as_secs_f32()
        );
        return;
    }
    if warned.unwrap_or(started).elapsed() > WARN_AFTER {
        *warned = Some(std::time::Instant::now());
        warn!(
            "the first tick still waits: battle {battle}, ground loaded {ground}, {} pipelines building, \
             latest complete frame {complete}, picture changed on frame {}",
            BUILDING.load(Ordering::Relaxed),
            *changed
        );
    }
}
