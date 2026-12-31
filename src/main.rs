// A Windows GUI program, so opening the game does not also open an empty
// console window. Debug builds keep the console for their log.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod ai;
mod arrows;
mod audio;
mod balance;
mod banners;
mod battle_setup;
mod camera;
mod cli;
mod combat;
mod fatigue;
mod formation;
mod frame_log;
mod gait;
mod garrison;
mod frontline;
mod game_files;
mod game_state;
mod mixer;
mod morale;
mod nav;
mod obstacle_map;
mod orders;
mod overlay;
mod picker;
mod play_log;
mod pose_log;
mod regiments;
mod render_units;
mod render_units_gpu;
mod render_units_occlusion;
mod render_units_phase;
mod render_units_shadow;
mod scenes;
mod selection;
mod selection_rings;
mod settings;
mod shells;
mod shots;
mod sim;
mod spatial;
mod sprite_bake;
mod start_hold;
mod terrain;
mod town;
mod town_fill;
mod town_layout;
mod unit_cards;
mod unit_glb;
mod unit_meshes;
mod unit_types;
mod units;
mod util;
mod vegetation;
mod video;
mod water;
mod window_icon;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::settings::{InstanceFlags, WgpuSettings};

/// Bevy's defaults minus wgpu's GPU-side validation of indirect draws.
/// Bevy strips that flag only when DX12 is not among the enabled
/// backends, and the default backend set names every backend, so on
/// Linux the check stays on. It injects a validation compute pass with a
/// fresh staging buffer into every render pass that draws indirectly,
/// and on the dev box that pinned the frame to the display refresh:
/// 60 fps with 20k soldiers on the GPU path, 300 fps without the check.
/// The unit draw arguments come from our own compute shader, from
/// counters bounded by the buffer layout. `WGPU_VALIDATION_INDIRECT_CALL=1`
/// turns the check back on for debugging.
fn wgpu_settings() -> WgpuSettings {
    let mut settings = WgpuSettings::default();
    settings.instance_flags.remove(InstanceFlags::VALIDATION_INDIRECT_CALL);
    settings.instance_flags = settings.instance_flags.with_env();
    settings
}

/// Bevy's task pools. The sim's parallel passes run on the async compute
/// pool (util.rs `sim_scope`), which takes half the hardware threads, the
/// file loading pool takes up to two and the compute pool, where every
/// system of the frame runs, the rest: 12, 2 and 10 of 24. Together they
/// hold as many threads as the hardware has. `FL_SIM_ASYNC=0` keeps Bevy's
/// default sizes (16 compute, 4 async compute, 4 file loading of 24).
/// `FL_THREADS` sets the total either way.
fn task_pool_options() -> bevy::app::TaskPoolOptions {
    let mut options = bevy::app::TaskPoolOptions::default();
    let threads = crate::util::env_or("FL_THREADS", 0_usize);
    if threads > 0 {
        options.min_total_threads = threads;
        options.max_total_threads = threads;
    }
    if crate::util::sim_on_async_pool() {
        options.io.max_threads = 2;
        options.io.percent = 0.1;
        options.async_compute.max_threads = usize::MAX;
        options.async_compute.percent = 0.5;
    }
    options
}

/// `FL_WINDOW=2560x1360` opens the window with that client size in
/// physical pixels whatever the display's scale, so runs on differently
/// scaled displays draw the same frame. The interface then draws at scale 1.
/// Without it Bevy opens 1280x720 logical, times the display's scale.
fn window_resolution() -> bevy::window::WindowResolution {
    let size = std::env::var("FL_WINDOW").ok().and_then(|v| {
        let (w, h) = v.split_once('x')?;
        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
    });
    match size {
        Some((w, h)) => bevy::window::WindowResolution::new(w, h).with_scale_factor_override(1.0),
        None => default(),
    }
}

/// `FL_WINDOW_AT=x,y` opens the window at that desktop position in
/// physical pixels, so a scripted run lands on the monitor meant for
/// it instead of where the desktop puts it. Without it the desktop
/// places the window.
fn window_position() -> bevy::window::WindowPosition {
    let at = std::env::var("FL_WINDOW_AT").ok().and_then(|v| {
        let (x, y) = v.split_once(',')?;
        Some(IVec2::new(x.trim().parse().ok()?, y.trim().parse().ok()?))
    });
    match at {
        Some(p) => bevy::window::WindowPosition::At(p),
        None => default(),
    }
}

fn main() -> AppExit {
    cli::init();
    let mut app = App::new();
    let args = cli::args();
    if !args.draws() {
        shells::headless(&mut app, task_pool_options());
        app.add_systems(Startup, log_task_pools);
    } else {
        // The windowed game, or with --headless --shots or --video the
        // same game drawing into an image with no window.
        if !args.headless {
            play_log::in_window();
        }
        with_view(&mut app, !args.headless);
        if args.headless {
            shells::headless_render(&mut app);
        }
    }
    let exit = app.run();
    shells::remove_status();
    // Once the app has quit, the video's file is written out before the
    // process ends.
    if let Err(e) = video::finish() {
        error!("--video: {e}");
        return AppExit::from_code(1);
    }
    exit
}

/// The sim and the view on bevy's default plugins: the windowed game, or
/// with `window` false the same plugins with no window and no window
/// event loop (the headless renderer, shells.rs `headless_render`).
fn with_view(app: &mut App, window: bool) {
    // Load before the App so the window opens with the saved video
    // settings instead of switching modes one frame in.
    let (user_settings, settings_store) = settings::Settings::load();
    let mut defaults = DefaultPlugins
        .set(TaskPoolPlugin {
            task_pool_options: task_pool_options(),
        })
        .set(WindowPlugin {
            primary_window: window.then(|| Window {
                title: "flanks".into(),
                // The app name (X11 WM_CLASS, Wayland app id) a
                // desktop entry matches with StartupWMClass.
                name: Some("flanks".into()),
                // Default vsync off: the FPS overlay should
                // show real headroom.
                present_mode: settings::present_mode(&user_settings),
                mode: settings::window_mode(&user_settings),
                resolution: window_resolution(),
                position: window_position(),
                ..default()
            }),
            // With no window the run ends by AppExit alone.
            exit_condition: if window {
                bevy::window::ExitCondition::OnPrimaryClosed
            } else {
                bevy::window::ExitCondition::DontExit
            },
            ..default()
        })
        // Resolve assets/ regardless of how the binary is launched
        // (packaged, cargo run or ./target/...). An embed_assets
        // build serves them from memory instead (GameFilesPlugin).
        .set(AssetPlugin {
            file_path: util::game_root().join("assets").to_string_lossy().into_owned(),
            ..default()
        })
        .set(RenderPlugin {
            render_creation: wgpu_settings().into(),
            ..default()
        });
    if !window {
        defaults = defaults.disable::<bevy::winit::WinitPlugin>();
    }
    app.add_plugins(game_files::GameFilesPlugin)
        .add_plugins(defaults)
        .insert_resource(user_settings)
        .insert_resource(settings_store)
        .add_plugins(shells::SimPlugins)
        .add_plugins(shells::ViewPlugins)
        .add_plugins(shells::StatusFilePlugin)
        .insert_resource(shells::fixed_time())
        // A frame that overruns makes the fixed clock owe catch-up sim
        // ticks, which Bevy runs back to back the next frame (default
        // max_delta 250 ms = up to 7 ticks at 30 Hz). Every tick after
        // the first in a frame has to wait for its job in full, so the
        // burst overruns the frame it lands in and one slow frame
        // snowballs into a felt lag spike. Clamping virtual time to
        // FL_CATCHUP tick periods (default 2) caps the burst. Time past
        // the clamp is dropped: a stall plays as a moment of slow motion.
        .insert_resource(Time::<Virtual>::from_max_delta(
            std::time::Duration::from_secs_f64(
                crate::util::env_or("FL_CATCHUP", 2_u32).max(1) as f64 / 30.0,
            ),
        ))
        .insert_resource(ClearColor(Color::srgb(0.62, 0.70, 0.78)))
        // Bevy's default drops an unfocused window to 60 updates a
        // second. That silently caps every fps and frame-time reading
        // the moment the desktop gets a click, so the loop runs
        // continuously either way: a measurement reads frames generated,
        // and a battle keeps going behind another window.
        .insert_resource(bevy::winit::WinitSettings {
            focused_mode: bevy::winit::UpdateMode::Continuous,
            unfocused_mode: bevy::winit::UpdateMode::Continuous,
        })
        .add_systems(Startup, (setup_world, log_task_pools, cli::apply_speed))
        .add_systems(Update, fit_sun_shadows.after(terrain::MapRebuild));
}

fn log_task_pools() {
    use bevy::tasks::{AsyncComputeTaskPool, ComputeTaskPool, IoTaskPool};
    info!(
        "task pools: compute {}, async compute {} (the sim{}), file loading {}",
        ComputeTaskPool::get().thread_num(),
        AsyncComputeTaskPool::get().thread_num(),
        if crate::util::sim_on_async_pool() { "" } else { " runs on the compute pool" },
        IoTaskPool::get().thread_num(),
    );
}

/// The sun's rotation: it shines along its -Z, so toward the sun is its +Z.
pub(crate) fn sun_rotation() -> Quat {
    Quat::from_euler(EulerRot::YXZ, 0.7, -0.75, 0.0)
}

/// Sun; terrain chunks come from TerrainPlugin. The map is set before
/// Startup (`terrain::generate_terrain`), so the sun starts with that
/// map's cascades.
fn setup_world(
    mut commands: Commands,
    settings: Res<settings::Settings>,
    terrain: Option<Res<terrain::Terrain>>,
) {
    let wall = terrain.is_some_and(|t| t.kind.has_wall());
    commands.spawn((
        DirectionalLight {
            illuminance: 8_000.0,
            // The Shadows setting, or FL_SHADOWS=0, turns every sun
            // shadow off, units included: without shadow maps the light
            // has no cascade views for the unit draw to cast into, and
            // the unit shader skips the lookup on the light's flag.
            shadow_maps_enabled: settings::shadows_on(&settings),
            ..default()
        },
        // Lowish sun: flat-shaded relief needs directional contrast.
        Transform::from_rotation(sun_rotation()),
        sun_cascades(wall),
    ));
}

/// The sun's shadow cascades: three, ending at 40, 106 and 280 m, and on
/// a map with a wall (`wall`) a fourth ending at 800 m. The first covers
/// the close-up, where a soldier's shadow at his feet needs the finest
/// texels. Soldiers stop casting at about 100 m, where the camera draws
/// them at L2, so the third holds trees and terrain: it gives trees their
/// ground shadow and shaded canopy to mid distance, where without it they
/// read pale. The fourth carries the shadows of the wall and its towers
/// seen from a camera farther off: with nothing past 280 m the wall casts
/// none and a drum's shadow ends in a straight line. The near three end
/// at the same distances with or without it, so the near shadows are the
/// same on every map. Every cascade is one more view Bevy walks every
/// mesh for each frame, plus a pass, about 0.2 ms of render thread
/// whatever it holds. FL_SHADOW_CASCADES and FL_SHADOW_DIST, given at
/// launch, set them instead on every map, the one left unset taking the
/// map's count or distance (FL_SHADOW_CASCADES=2 FL_SHADOW_DIST=110 keeps
/// only the first two).
fn sun_cascades(wall: bool) -> bevy::light::CascadeShadowConfig {
    let (cascades, dist): (usize, f32) = if wall { (4, 800.0) } else { (3, 280.0) };
    if std::env::var("FL_SHADOW_CASCADES").is_err() && std::env::var("FL_SHADOW_DIST").is_err() {
        let mut bounds = vec![40.0, 106.0, 280.0];
        if wall {
            bounds.push(800.0);
        }
        return bevy::light::CascadeShadowConfig {
            bounds,
            ..bevy::light::CascadeShadowConfigBuilder::default().build()
        };
    }
    bevy::light::CascadeShadowConfigBuilder {
        num_cascades: crate::util::env_or("FL_SHADOW_CASCADES", cascades).clamp(1, 4),
        first_cascade_far_bound: 40.0,
        maximum_distance: crate::util::env_or("FL_SHADOW_DIST", dist).max(41.0),
        ..default()
    }
    .build()
}

/// The sun's cascades follow the map (`sun_cascades`): checked whenever
/// the terrain changes, which a map picked in the menu does in
/// `MapRebuild`, and written only when the map needs other bounds, so a
/// crater dug in the ground leaves them alone.
fn fit_sun_shadows(
    terrain: Option<Res<terrain::Terrain>>,
    mut sun: Query<&mut bevy::light::CascadeShadowConfig, With<DirectionalLight>>,
) {
    let Some(terrain) = terrain else { return };
    if !terrain.is_changed() {
        return;
    }
    let wanted = sun_cascades(terrain.kind.has_wall());
    for mut config in &mut sun {
        if config.bounds != wanted.bounds {
            *config = wanted.clone();
        }
    }
}
