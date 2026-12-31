//! Persistent user settings + the settings modal.
//!
//! Settings live in a plain `Settings` resource, saved as YAML to the
//! platform config dir (Linux: ~/.config/flanks/settings.yaml).
//! Saving is debounced off resource change detection, so every edit
//! path (sliders, toggles, future ones) persists without remembering
//! to call save. Consumers (audio, camera, window) read the resource
//! live; nothing else touches the file.
//!
//! The modal opens from the main menu and from the ESC pause overlay
//! (any button tagged `OpenSettingsButton`). While it is open the
//! shell input systems are gated off via `settings_closed`, so ESC
//! closes the modal instead of toggling pause and clicks cannot fall
//! through to the screen behind. It has three tabs: General (audio,
//! camera, video), Interface (what the battle screen shows) and
//! Controls (drag select and the list of keys).
//!
//! F1 to F4 flip the Interface settings in battle, so a key and its
//! Settings row are the same saved state.
//!
//! Environment flags set what a scripted or measured run shows, whatever
//! the player saved. Each holds for that run only:
//!
//! - `FL_SETTINGS=0`: start from the default settings. settings.yaml is
//!   neither read nor written.
//! - `FL_HUD=0|1`: the battle HUD (F1).
//! - `FL_UNIT_PANEL=0|1`: the unit panel (F2).
//! - `FL_OVERLAY=off|stats|full`: the overlay at the top left (F3).
//! - `FL_HOVER_RINGS=0|1`: the hover rings (F4).
//! - `FL_HIT_FLASH=0|1`: soldiers flash white when hit.
//! - `FL_FRONT_LINE=0|1`: the front line.
//! - `FL_CONTACT_VIZ=0|1`: the contact overlay (F5, sim/contact_viz.rs).
//! - `FL_DEBUG_VIZ=0|1`: the banners and map lines (G, `sim::DebugViz`).
//!
//! A value outside the allowed ones logs a warning and is ignored. A run
//! started with any of these flags leaves settings.yaml as it is: no
//! flag's value, F key or menu change of that run is saved
//! (`SettingsStore`).

use bevy::ecs::hierarchy::ChildSpawnerCommands;
use bevy::input::mouse::{AccumulatedMouseScroll, MouseScrollUnit};
use bevy::prelude::*;
use bevy::ui::FocusPolicy;
use bevy::window::{MonitorSelection, PresentMode, PrimaryWindow, VideoModeSelection, WindowMode};
use serde::{Deserialize, Serialize};

use crate::game_state::{BTN_NORMAL, DIM_TEXT_COLOR, GameState, TEXT_COLOR};

// ── Data + persistence ──

#[derive(Resource, Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct Settings {
    pub audio: AudioSettings,
    pub camera: CameraSettings,
    pub controls: ControlsSettings,
    pub video: VideoSettings,
    pub interface: InterfaceSettings,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct AudioSettings {
    /// All linear 0..1. Master scales everything; battle covers beds,
    /// combat one-shots, vox and horns; ui covers the HUD clicks.
    pub master: f32,
    pub battle: f32,
    pub ui: f32,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct CameraSettings {
    /// Multiplier on the pan speed (keys and screen edge), 0.3..2.0.
    pub pan_speed: f32,
    pub edge_pan: bool,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct ControlsSettings {
    /// Drag-select shape: false = the freehand lasso stroke, true = a
    /// screen-space selection box (classic RTS marquee).
    pub box_select: bool,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct VideoSettings {
    /// Default off: the FPS overlay should show real headroom.
    pub vsync: bool,
    /// Older settings files carry the bool `fullscreen` instead, true
    /// for borderless.
    #[serde(alias = "fullscreen", deserialize_with = "window_kind_or_bool")]
    pub window: WindowKind,
    /// The sun's shadow maps. Off buys frames on a slow machine: the
    /// shadow pass and two extra views per frame (devlog 0147).
    pub shadows: bool,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
#[serde(default)]
pub struct InterfaceSettings {
    /// F1: the battle HUD, meaning the unit card bar with its control
    /// panel and the balance of power bar. `FL_HUD=0|1` for one run.
    pub hud: bool,
    /// F2: the unit panel (bottom right) for the hovered or selected
    /// regiment. `FL_UNIT_PANEL=0|1` for one run.
    pub unit_panel: bool,
    /// F3 cycles it: nothing, the one-line stats readout, or the full
    /// debug overlay, all top left. The periodic log runs either way.
    /// `FL_OVERLAY=off|stats|full` for one run.
    pub overlay: Overlay,
    /// F4: rings under the soldiers of the regiment under the cursor or
    /// its card, green for the player's, red for the enemy's. Selection
    /// rings show either way. `FL_HOVER_RINGS=0|1` for one run.
    pub hover_rings: bool,
    /// Soldiers flash white when hit. `FL_HIT_FLASH=0|1` for one run.
    pub hit_flash: bool,
    /// The front line drawn along the fighting. G hides it too.
    /// `FL_FRONT_LINE=0|1` for one run.
    pub front_line: bool,
}

impl InterfaceSettings {
    /// The full debug overlay is up. It also unlocks the debug tools: the
    /// morale breakdown in the unit panel and the X crater tool.
    pub fn debug_overlay(&self) -> bool {
        self.overlay == Overlay::Full
    }
}

/// What F3 shows at the top left of the battle.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Overlay {
    #[default]
    Off,
    /// One line: fps, soldiers alive, sim tick.
    Stats,
    /// Every readout, and the debug tools.
    Full,
}

impl Overlay {
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Stats,
            Self::Stats => Self::Full,
            Self::Full => Self::Off,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Stats => "Stats",
            Self::Full => "Full",
        }
    }
}

/// How the game window takes the screen.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum WindowKind {
    #[default]
    Windowed,
    /// A borderless window covering the current monitor.
    Borderless,
    /// Exclusive fullscreen on the primary monitor at its current
    /// resolution and refresh rate.
    Fullscreen,
}

impl WindowKind {
    fn next(self) -> Self {
        match self {
            Self::Windowed => Self::Borderless,
            Self::Borderless => Self::Fullscreen,
            Self::Fullscreen => Self::Windowed,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Windowed => "Windowed",
            Self::Borderless => "Borderless",
            Self::Fullscreen => "Fullscreen",
        }
    }
}

/// `window` as the game saves it, or the bool `fullscreen` of older
/// settings files.
fn window_kind_or_bool<'de, D: serde::Deserializer<'de>>(d: D) -> Result<WindowKind, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Saved {
        Kind(WindowKind),
        Fullscreen(bool),
    }
    Ok(match Saved::deserialize(d)? {
        Saved::Kind(kind) => kind,
        Saved::Fullscreen(true) => WindowKind::Borderless,
        Saved::Fullscreen(false) => WindowKind::Windowed,
    })
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            audio: AudioSettings { master: 1.0, battle: 1.0, ui: 1.0 },
            camera: CameraSettings { pan_speed: 1.0, edge_pan: true },
            controls: ControlsSettings { box_select: true },
            video: VideoSettings { vsync: false, window: WindowKind::Windowed, shadows: true },
            interface: InterfaceSettings {
                hud: true,
                unit_panel: true,
                overlay: Overlay::Off,
                hover_rings: true,
                hit_flash: true,
                front_line: false,
            },
        }
    }
}

impl Default for AudioSettings {
    fn default() -> Self { Settings::default().audio }
}
impl Default for CameraSettings {
    fn default() -> Self { Settings::default().camera }
}
impl Default for ControlsSettings {
    fn default() -> Self { Settings::default().controls }
}
impl Default for VideoSettings {
    fn default() -> Self { Settings::default().video }
}
impl Default for InterfaceSettings {
    fn default() -> Self { Settings::default().interface }
}

fn settings_path() -> Option<std::path::PathBuf> {
    Some(dirs::config_dir()?.join("flanks").join("settings.yaml"))
}

/// The interface flags, each with its setting and the values it takes.
/// The F5 and G flags set views that are never saved (`env_switch`); they
/// are listed so that they too make a run leave the file alone.
const INTERFACE_FLAGS: [&str; 8] = [
    "FL_HUD",
    "FL_UNIT_PANEL",
    "FL_OVERLAY",
    "FL_HOVER_RINGS",
    "FL_HIT_FLASH",
    "FL_FRONT_LINE",
    "FL_CONTACT_VIZ",
    "FL_DEBUG_VIZ",
];

/// What the environment flags did to a run's settings.
#[derive(Default, Debug)]
pub struct EnvFlags {
    /// Every flag that was set, as `NAME=value`, a bad value included.
    /// Not empty: the run is session only.
    pub given: Vec<String>,
    /// One line per value outside the allowed ones; that flag is ignored.
    pub warnings: Vec<String>,
}

/// A 0|1 flag through `lookup`: its value, or None when unset. A value
/// other than 0 or 1 adds a warning and reads as unset.
fn switch_from(
    lookup: &impl Fn(&str) -> Option<String>,
    name: &str,
    flags: &mut EnvFlags,
) -> Option<bool> {
    let v = lookup(name)?;
    flags.given.push(format!("{name}={v}"));
    match v.as_str() {
        "0" => Some(false),
        "1" => Some(true),
        _ => {
            flags.warnings.push(format!("{name}={v} is not one of 0, 1; ignored"));
            None
        }
    }
}

/// Set the interface settings from their flags (the module docs), read
/// through `lookup` so a test never touches the process environment.
/// Returns the flags that were set and any bad value.
pub fn apply_env_flags(s: &mut Settings, lookup: impl Fn(&str) -> Option<String>) -> EnvFlags {
    let mut flags = EnvFlags::default();
    let ui = &mut s.interface;
    if let Some(on) = switch_from(&lookup, "FL_HUD", &mut flags) {
        ui.hud = on;
    }
    if let Some(on) = switch_from(&lookup, "FL_UNIT_PANEL", &mut flags) {
        ui.unit_panel = on;
    }
    if let Some(v) = lookup("FL_OVERLAY") {
        flags.given.push(format!("FL_OVERLAY={v}"));
        match v.as_str() {
            "off" => ui.overlay = Overlay::Off,
            "stats" => ui.overlay = Overlay::Stats,
            "full" => ui.overlay = Overlay::Full,
            _ => flags
                .warnings
                .push(format!("FL_OVERLAY={v} is not one of off, stats, full; ignored")),
        }
    }
    if let Some(on) = switch_from(&lookup, "FL_HOVER_RINGS", &mut flags) {
        ui.hover_rings = on;
    }
    if let Some(on) = switch_from(&lookup, "FL_HIT_FLASH", &mut flags) {
        ui.hit_flash = on;
    }
    if let Some(on) = switch_from(&lookup, "FL_FRONT_LINE", &mut flags) {
        ui.front_line = on;
    }
    // The F5 and G views take their flags where they are made; here they
    // only count as set. Their warnings come from `env_switch`.
    for name in &INTERFACE_FLAGS[6..] {
        if let Some(v) = lookup(name) {
            flags.given.push(format!("{name}={v}"));
        }
    }
    flags
}

/// A view's 0|1 flag from the environment, or `default` when unset. A
/// value other than 0 or 1 logs a warning and gives `default`. For the
/// views that are not saved settings: the contact overlay (F5) and the
/// banners and map lines (G).
pub fn env_switch(name: &str, default: bool) -> bool {
    let mut flags = EnvFlags::default();
    let on = switch_from(&|k: &str| std::env::var(k).ok(), name, &mut flags);
    for w in &flags.warnings {
        warn!("{w}");
    }
    on.unwrap_or(default)
}

/// Where the settings are saved, and whether this run may write there.
/// Inserted beside `Settings` by `Settings::load`. The default saves
/// nowhere.
#[derive(Resource, Default)]
pub struct SettingsStore {
    path: Option<std::path::PathBuf>,
    /// The flags that make this run session only, as `NAME=value`. Empty:
    /// the run saves as usual.
    session_only: Vec<String>,
    /// Lines for the log once logging is up: the flags' bad values and the
    /// session only notice. `load` runs before the log exists.
    notes: Vec<(bool, String)>,
    /// Tracks whether the skip-save notice has already been logged.
    told: bool,
}

impl SettingsStore {
    /// The run leaves the file as it is.
    pub fn session_only(&self) -> bool {
        !self.session_only.is_empty()
    }

    /// Save `s` to the file, unless the run is session only. Then the
    /// first call logs why, and every call writes nothing.
    pub fn save(&mut self, s: &Settings) {
        if self.session_only() {
            if !self.told {
                self.told = true;
                info!(
                    "settings: settings.yaml is left as it is: the run was started with {}",
                    self.session_only.join(" ")
                );
            }
            return;
        }
        let Some(path) = &self.path else {
            warn!("settings: no config dir on this platform, not saving");
            return;
        };
        match s.save_to(path) {
            Ok(()) => info!("settings: saved {}", path.display()),
            Err(e) => warn!("settings: failed to save {}: {e}", path.display()),
        }
    }
}

impl Settings {
    /// The settings for this run: the file's, or the defaults with
    /// `FL_SETTINGS=0`, then the interface flags over them. See `load_from`.
    pub fn load() -> (Self, SettingsStore) {
        Self::load_from(settings_path(), |k| std::env::var(k).ok())
    }

    /// Load from `path`; any failure (no path, missing file, bad YAML)
    /// falls back to defaults. Unknown fields are ignored, missing ones
    /// default, so the file survives schema growth in both directions.
    /// `FL_SETTINGS=0` skips the file, and the interface flags go over
    /// whatever was loaded, both read through `lookup`. The store saves
    /// to `path`, or nowhere when a flag was set.
    pub fn load_from(
        path: Option<std::path::PathBuf>,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> (Self, SettingsStore) {
        let mut store = SettingsStore { path, ..default() };
        let fresh = match lookup("FL_SETTINGS") {
            None => false,
            Some(v) => {
                if v != "1" {
                    store.session_only.push(format!("FL_SETTINGS={v}"));
                }
                match v.as_str() {
                    "0" => true,
                    "1" => false,
                    _ => {
                        store
                            .notes
                            .push((true, format!("FL_SETTINGS={v} is not one of 0, 1; ignored")));
                        false
                    }
                }
            }
        };
        let mut s = match (&store.path, fresh) {
            (Some(path), false) => Self::read(path, &mut store.notes),
            _ => Self::default(),
        };
        let flags = apply_env_flags(&mut s, &lookup);
        store.notes.extend(flags.warnings.into_iter().map(|w| (true, w)));
        store.session_only.extend(flags.given);
        if store.session_only() {
            store.notes.push((
                false,
                format!(
                    "settings: started with {}, settings.yaml is {} and not saved",
                    store.session_only.join(" "),
                    if fresh { "not read" } else { "read" },
                ),
            ));
        }
        (s, store)
    }

    fn read(path: &std::path::Path, notes: &mut Vec<(bool, String)>) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => match serde_yaml_ng::from_str::<Self>(&text) {
                Ok(mut s) => {
                    s.sanitize();
                    s
                }
                Err(e) => {
                    notes.push((true, format!("settings: failed to parse {}: {e}", path.display())));
                    Self::default()
                }
            },
            Err(_) => Self::default(),
        }
    }

    /// Write to `path`, whatever the run's flags (`SettingsStore::save`
    /// asks them).
    pub fn save_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let yaml =
            serde_yaml_ng::to_string(self).map_err(|e| std::io::Error::other(e.to_string()))?;
        // Write-then-rename so a crash mid-write can't truncate the
        // existing file.
        let tmp = path.with_extension("yaml.tmp");
        std::fs::write(&tmp, yaml)?;
        std::fs::rename(&tmp, path)
    }

    /// Clamp file-loaded values into sane ranges.
    fn sanitize(&mut self) {
        self.audio.master = self.audio.master.clamp(0.0, 1.0);
        self.audio.battle = self.audio.battle.clamp(0.0, 1.0);
        self.audio.ui = self.audio.ui.clamp(0.0, 1.0);
        self.camera.pan_speed = self.camera.pan_speed.clamp(PAN_SPEED_MIN, PAN_SPEED_MAX);
    }
}

const PAN_SPEED_MIN: f32 = 0.3;
const PAN_SPEED_MAX: f32 = 2.0;

// ── Plugin ──

/// Tag for any button (menu, pause overlay) that opens the modal.
#[derive(Component)]
pub struct OpenSettingsButton;

/// Run condition for shell input systems that must yield to the modal.
pub fn settings_closed(open: Query<(), With<SettingsRoot>>) -> bool {
    open.is_empty()
}

#[derive(Component)]
pub struct SettingsRoot;

#[derive(Component, Clone, Copy, PartialEq)]
enum Slider {
    Master,
    Battle,
    Ui,
    PanSpeed,
}

#[derive(Component, Clone, Copy)]
enum Toggle {
    EdgePan,
    BoxSelect,
    VSync,
    Window,
    Shadows,
    Hud,
    UnitPanel,
    DebugOverlay,
    HoverRings,
    HitFlash,
    FrontLine,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Tab {
    #[default]
    General,
    Interface,
    Controls,
}

impl Tab {
    const ALL: [Tab; 3] = [Tab::General, Tab::Interface, Tab::Controls];

    fn label(self) -> &'static str {
        match self {
            Tab::General => "General",
            Tab::Interface => "Interface",
            Tab::Controls => "Controls",
        }
    }
}

/// The tab the modal shows, kept across openings.
#[derive(Resource, Default)]
struct ActiveTab(Tab);

#[derive(Component)]
struct TabButton(Tab);

#[derive(Component)]
struct TabBody(Tab);

/// The scrolling node inside a tab body.
#[derive(Component)]
struct TabScroll;

/// A tab body's scroll thumb, and the scrolling node it tracks.
#[derive(Component)]
struct ScrollThumb(Entity);

/// On the slider track button; fill bar and value text are looked up
/// by their own `Slider`-carrying marker components.
#[derive(Component)]
struct SliderTrack;

#[derive(Component)]
struct SliderFill;

#[derive(Component)]
struct SliderValue;

/// Track entity being dragged; cleared on mouse release. Kept as a
/// resource so the drag survives the cursor leaving the track node.
#[derive(Resource, Default)]
struct SliderDrag(Option<(Entity, Slider)>);

/// Volume-slider release feedback: play the UI click at the new volume.
#[derive(Resource)]
struct ClickSound(Handle<AudioSource>);

pub struct SettingsPlugin;

impl Plugin for SettingsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SliderDrag>()
            .init_resource::<ActiveTab>()
            .init_resource::<SettingsStore>()
            .add_systems(Startup, (load_click_sound, log_store_notes))
            .add_systems(
                Update,
                (
                    open_buttons,
                    close_input,
                    slider_drag,
                    toggle_buttons,
                    tab_buttons,
                    sync_tabs,
                    scroll_tab,
                    sync_scroll_thumbs,
                    interface_keys.run_if(in_state(GameState::Battle)),
                    sync_widgets,
                    apply_video,
                    apply_shadows,
                    save_debounced,
                )
                    .chain(),
            )
            .add_systems(OnExit(GameState::Menu), close_on_state_change)
            .add_systems(OnExit(GameState::Battle), close_on_state_change);
    }
}

fn load_click_sound(mut commands: Commands, assets: Res<AssetServer>) {
    commands.insert_resource(ClickSound(assets.load("sfx_new/ui_select1.mp3")));
}

/// What `Settings::load` had to say, logged once the log is up.
fn log_store_notes(mut store: ResMut<SettingsStore>) {
    for (warning, line) in std::mem::take(&mut store.notes) {
        if warning {
            warn!("{line}");
        } else {
            info!("{line}");
        }
    }
}

// ── Modal UI ──

const PANEL_BG: Color = Color::srgba(0.07, 0.08, 0.10, 0.97);
const BACKDROP: Color = Color::srgba(0.01, 0.02, 0.03, 0.6);
const TRACK_BG: Color = Color::srgb(0.20, 0.21, 0.25);
const FILL_BG: Color = Color::srgb(0.55, 0.58, 0.66);
const TAB_ACTIVE: Color = Color::srgba(0.22, 0.38, 0.62, 0.95);
const TRACK_WIDTH: f32 = 220.0;
const LABEL_WIDTH: f32 = 160.0;
const VALUE_WIDTH: f32 = 52.0;
/// The tab body's size: the largest tab, so switching never resizes the
/// panel under the cursor.
const BODY_WIDTH: f32 = 560.0;
const BODY_HEIGHT: f32 = 400.0;
const THUMB_WIDTH: f32 = 4.0;
/// Logical pixels one wheel notch scrolls a tab.
const SCROLL_LINE: f32 = 32.0;

impl Slider {
    /// Current position as a 0..1 fraction of the track.
    fn frac(self, s: &Settings) -> f32 {
        match self {
            Self::Master => s.audio.master,
            Self::Battle => s.audio.battle,
            Self::Ui => s.audio.ui,
            Self::PanSpeed => {
                (s.camera.pan_speed - PAN_SPEED_MIN) / (PAN_SPEED_MAX - PAN_SPEED_MIN)
            }
        }
    }

    fn set_frac(self, s: &mut Settings, f: f32) {
        let f = f.clamp(0.0, 1.0);
        match self {
            Self::Master => s.audio.master = f,
            Self::Battle => s.audio.battle = f,
            Self::Ui => s.audio.ui = f,
            Self::PanSpeed => {
                // Snap to 0.05 steps so the label reads clean.
                let v = PAN_SPEED_MIN + f * (PAN_SPEED_MAX - PAN_SPEED_MIN);
                s.camera.pan_speed = (v / 0.05).round() * 0.05;
            }
        }
    }

    fn value_label(self, s: &Settings) -> String {
        match self {
            Self::Master => format!("{:.0}%", s.audio.master * 100.0),
            Self::Battle => format!("{:.0}%", s.audio.battle * 100.0),
            Self::Ui => format!("{:.0}%", s.audio.ui * 100.0),
            Self::PanSpeed => format!("{:.2}x", s.camera.pan_speed),
        }
    }
}

impl Toggle {
    fn get(self, s: &Settings) -> bool {
        match self {
            Self::EdgePan => s.camera.edge_pan,
            Self::BoxSelect => s.controls.box_select,
            Self::VSync => s.video.vsync,
            Self::Window => s.video.window != WindowKind::Windowed,
            Self::Shadows => s.video.shadows,
            Self::Hud => s.interface.hud,
            Self::UnitPanel => s.interface.unit_panel,
            Self::DebugOverlay => s.interface.overlay != Overlay::Off,
            Self::HoverRings => s.interface.hover_rings,
            Self::HitFlash => s.interface.hit_flash,
            Self::FrontLine => s.interface.front_line,
        }
    }

    fn flip(self, s: &mut Settings) {
        match self {
            Self::EdgePan => s.camera.edge_pan = !s.camera.edge_pan,
            Self::BoxSelect => s.controls.box_select = !s.controls.box_select,
            Self::VSync => s.video.vsync = !s.video.vsync,
            Self::Window => s.video.window = s.video.window.next(),
            Self::Shadows => s.video.shadows = !s.video.shadows,
            Self::Hud => s.interface.hud = !s.interface.hud,
            Self::UnitPanel => s.interface.unit_panel = !s.interface.unit_panel,
            Self::DebugOverlay => s.interface.overlay = s.interface.overlay.next(),
            Self::HoverRings => s.interface.hover_rings = !s.interface.hover_rings,
            Self::HitFlash => s.interface.hit_flash = !s.interface.hit_flash,
            Self::FrontLine => s.interface.front_line = !s.interface.front_line,
        }
    }

    fn label(self, s: &Settings) -> &'static str {
        let on = self.get(s);
        match self {
            Self::Window => s.video.window.label(),
            Self::BoxSelect => {
                if on { "Box" } else { "Lasso" }
            }
            Self::DebugOverlay => s.interface.overlay.label(),
            _ => {
                if on { "On" } else { "Off" }
            }
        }
    }
}

fn section_header(p: &mut ChildSpawnerCommands, label: &str) {
    p.spawn((
        Text::new(label),
        TextFont { font_size: FontSize::Px(13.0), ..default() },
        TextColor(DIM_TEXT_COLOR),
        Node {
            margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(14.0), Val::Px(6.0)),
            ..default()
        },
    ));
}

fn row_label(row: &mut ChildSpawnerCommands, label: &str) {
    row.spawn((
        Text::new(label),
        TextFont { font_size: FontSize::Px(15.0), ..default() },
        TextColor(TEXT_COLOR),
        Node { width: Val::Px(LABEL_WIDTH), ..default() },
    ));
}

fn slider_row(p: &mut ChildSpawnerCommands, label: &str, slider: Slider, s: &Settings) {
    p.spawn(Node {
        flex_direction: FlexDirection::Row,
        align_items: AlignItems::Center,
        margin: UiRect::vertical(Val::Px(5.0)),
        ..default()
    })
    .with_children(|row| {
        row_label(row, label);
        // The track button is taller than the visible bar for a
        // forgiving hit area; the bar and fill are non-interactive
        // children.
        row.spawn((
            Button,
            Node {
                width: Val::Px(TRACK_WIDTH),
                height: Val::Px(22.0),
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::NONE),
            crate::game_state::CustomStyled,
            SliderTrack,
            slider,
        ))
        .with_children(|track| {
            track.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(6.0),
                    ..default()
                },
                BackgroundColor(TRACK_BG),
            ))
            .with_children(|bar| {
                bar.spawn((
                    Node {
                        width: Val::Percent(slider.frac(s) * 100.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(FILL_BG),
                    SliderFill,
                    slider,
                ));
            });
        });
        row.spawn((
            Text::new(slider.value_label(s)),
            TextFont { font_size: FontSize::Px(14.0), ..default() },
            TextColor(TEXT_COLOR),
            Node {
                width: Val::Px(VALUE_WIDTH),
                margin: UiRect::left(Val::Px(12.0)),
                ..default()
            },
            SliderValue,
            slider,
        ));
    });
}

fn toggle_row(p: &mut ChildSpawnerCommands, label: &str, toggle: Toggle, s: &Settings) {
    p.spawn(Node {
        flex_direction: FlexDirection::Row,
        align_items: AlignItems::Center,
        margin: UiRect::vertical(Val::Px(5.0)),
        ..default()
    })
    .with_children(|row| {
        row_label(row, label);
        row.spawn((
            Button,
            Node {
                padding: UiRect::axes(Val::Px(16.0), Val::Px(5.0)),
                min_width: Val::Px(110.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(BTN_NORMAL),
            toggle,
        ))
        .with_children(|b| {
            b.spawn((
                Text::new(toggle.label(s)),
                TextFont { font_size: FontSize::Px(14.0), ..default() },
                TextColor(TEXT_COLOR),
            ));
        });
    });
}

/// The Controls tab: every binding by area. It mirrors the input code
/// (camera.rs, selection.rs, unit_cards.rs, orders.rs, formation.rs,
/// the F keys below), so a changed binding changes here too. Two
/// columns, split between Selection and Orders.
const CONTROLS: [(&str, &[(&str, &str)]); 4] = [
    (
        "Camera",
        &[
            ("W A S D", "Pan"),
            ("Screen edge", "Pan"),
            ("Shift, left Alt + pan", "Pan faster, slower"),
            ("Mouse wheel", "Zoom"),
            ("Middle drag", "Rotate"),
        ],
    ),
    (
        "Selection",
        &[
            ("Left click, drag", "Select"),
            ("Card click", "Select a unit"),
            ("Shift + card", "Select a range"),
            ("Ctrl + card", "Add or remove"),
            ("Ctrl + A / I / M", "All, infantry, missile"),
            ("Ctrl + 1 to 9", "Assign a group"),
            ("1 to 9", "Recall a group"),
            ("Enter", "Clear the selection"),
        ],
    ),
    (
        "Orders",
        &[
            ("Right click", "Move, or attack"),
            ("Right drag", "Form a line"),
            ("Ctrl + right drag", "Form a line with no gaps"),
            ("Backspace", "Halt"),
            ("F", "Shield or spear wall"),
            ("L", "Loose formation"),
            ("B", "Hold position"),
            ("T", "Fire at will"),
            ("K", "Skirmish"),
        ],
    ),
    (
        "Interface",
        &[
            ("Esc", "Pause"),
            ("F1", "Battle HUD"),
            ("F2", "Unit panel"),
            ("F3", "Stats line, debug overlay"),
            ("F4", "Hover rings"),
            ("F5", "Contact overlay (debug, heavy)"),
            ("G", "Banners and map lines"),
            ("X, in the full F3 overlay", "Dig a crater"),
        ],
    ),
];

fn controls_column(p: &mut ChildSpawnerCommands, sections: &[(&str, &[(&str, &str)])]) {
    p.spawn(Node {
        flex_direction: FlexDirection::Column,
        width: Val::Percent(50.0),
        ..default()
    })
    .with_children(|col| {
        for (header, rows) in sections {
            section_header(col, header);
            for (key, action) in *rows {
                col.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    margin: UiRect::vertical(Val::Px(2.0)),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Text::new(*key),
                        TextFont { font_size: FontSize::Px(14.0), ..default() },
                        TextColor(TEXT_COLOR),
                        Node { width: Val::Px(128.0), ..default() },
                    ));
                    row.spawn((
                        Text::new(*action),
                        TextFont { font_size: FontSize::Px(14.0), ..default() },
                        TextColor(DIM_TEXT_COLOR),
                    ));
                });
            }
        }
    });
}

/// A tab's body: a fixed-size area whose content scrolls with the mouse
/// wheel when it is taller, with a thin thumb on the right showing where
/// the view is.
fn tab_body(
    p: &mut ChildSpawnerCommands,
    tab: Tab,
    active: Tab,
    content: impl FnOnce(&mut ChildSpawnerCommands),
) {
    p.spawn((
        Node {
            display: if tab == active { Display::Flex } else { Display::None },
            width: Val::Px(BODY_WIDTH),
            height: Val::Px(BODY_HEIGHT),
            ..default()
        },
        TabBody(tab),
    ))
    .with_children(|body| {
        let scroll = body
            .spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    overflow: Overflow::scroll_y(),
                    padding: UiRect::right(Val::Px(THUMB_WIDTH + 8.0)),
                    ..default()
                },
                ScrollPosition::default(),
                TabScroll,
            ))
            .with_children(content)
            .id();
        body.spawn((
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(0.0),
                width: Val::Px(THUMB_WIDTH),
                ..default()
            },
            BackgroundColor(TRACK_BG),
            Visibility::Hidden,
            ScrollThumb(scroll),
        ));
    });
}

fn spawn_modal(commands: &mut Commands, s: &Settings, active: Tab) {
    commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(BACKDROP),
            // Swallow clicks so nothing behind the modal reacts.
            FocusPolicy::Block,
            Interaction::None,
            GlobalZIndex(40),
            SettingsRoot,
        ))
        .with_children(|p| {
            p.spawn((
                Node {
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::axes(Val::Px(36.0), Val::Px(24.0)),
                    ..default()
                },
                BackgroundColor(PANEL_BG),
            ))
            .with_children(|panel| {
                panel.spawn((
                    Text::new("SETTINGS"),
                    TextFont { font_size: FontSize::Px(30.0), ..default() },
                    TextColor(TEXT_COLOR),
                    Node {
                        margin: UiRect::bottom(Val::Px(12.0)),
                        align_self: AlignSelf::Center,
                        ..default()
                    },
                ));

                panel
                    .spawn(Node {
                        flex_direction: FlexDirection::Row,
                        column_gap: Val::Px(4.0),
                        margin: UiRect::bottom(Val::Px(4.0)),
                        ..default()
                    })
                    .with_children(|tabs| {
                        for tab in Tab::ALL {
                            tabs.spawn((
                                Button,
                                Node {
                                    padding: UiRect::axes(Val::Px(18.0), Val::Px(6.0)),
                                    ..default()
                                },
                                BackgroundColor(if tab == active { TAB_ACTIVE } else { BTN_NORMAL }),
                                crate::game_state::CustomStyled,
                                TabButton(tab),
                            ))
                            .with_children(|b| {
                                b.spawn((
                                    Text::new(tab.label()),
                                    TextFont { font_size: FontSize::Px(15.0), ..default() },
                                    TextColor(TEXT_COLOR),
                                ));
                            });
                        }
                    });

                tab_body(panel, Tab::General, active, |body| {
                    section_header(body, "Audio");
                    slider_row(body, "Master", Slider::Master, s);
                    slider_row(body, "Battle", Slider::Battle, s);
                    slider_row(body, "Interface", Slider::Ui, s);

                    section_header(body, "Camera");
                    slider_row(body, "Pan speed", Slider::PanSpeed, s);
                    toggle_row(body, "Edge pan", Toggle::EdgePan, s);

                    section_header(body, "Video");
                    toggle_row(body, "Window", Toggle::Window, s);
                    toggle_row(body, "VSync", Toggle::VSync, s);
                    toggle_row(body, "Shadows", Toggle::Shadows, s);
                });

                tab_body(panel, Tab::Interface, active, |body| {
                    section_header(body, "Screen");
                    toggle_row(body, "Battle HUD (F1)", Toggle::Hud, s);
                    toggle_row(body, "Unit panel (F2)", Toggle::UnitPanel, s);
                    toggle_row(body, "Overlay (F3)", Toggle::DebugOverlay, s);
                    toggle_row(body, "Hover rings (F4)", Toggle::HoverRings, s);

                    section_header(body, "Battlefield");
                    toggle_row(body, "Hit flash", Toggle::HitFlash, s);
                    toggle_row(body, "Front line", Toggle::FrontLine, s);
                });

                tab_body(panel, Tab::Controls, active, |body| {
                    toggle_row(body, "Drag select", Toggle::BoxSelect, s);
                    body.spawn(Node {
                        flex_direction: FlexDirection::Row,
                        ..default()
                    })
                    .with_children(|cols| {
                        controls_column(cols, &CONTROLS[..2]);
                        controls_column(cols, &CONTROLS[2..]);
                    });
                });

                panel
                    .spawn((
                        Button,
                        Node {
                            padding: UiRect::axes(Val::Px(32.0), Val::Px(10.0)),
                            margin: UiRect::top(Val::Px(18.0)),
                            align_self: AlignSelf::Center,
                            ..default()
                        },
                        BackgroundColor(BTN_NORMAL),
                        CloseButton,
                    ))
                    .with_children(|b| {
                        b.spawn((
                            Text::new("Back"),
                            TextFont { font_size: FontSize::Px(18.0), ..default() },
                            TextColor(TEXT_COLOR),
                        ));
                    });
            });
        });
}

#[derive(Component)]
struct CloseButton;

// ── Systems ──

fn open_buttons(
    mut commands: Commands,
    query: Query<&Interaction, (Changed<Interaction>, With<OpenSettingsButton>)>,
    open: Query<(), With<SettingsRoot>>,
    settings: Res<Settings>,
    active: Res<ActiveTab>,
) {
    for interaction in &query {
        if *interaction == Interaction::Pressed && open.is_empty() {
            spawn_modal(&mut commands, &settings, active.0);
        }
    }
}

fn tab_buttons(
    query: Query<(&Interaction, &TabButton), Changed<Interaction>>,
    mut active: ResMut<ActiveTab>,
) {
    for (interaction, tab) in &query {
        if *interaction == Interaction::Pressed && active.0 != tab.0 {
            active.0 = tab.0;
        }
    }
}

/// Show the active tab's body and paint the tab buttons: the active one
/// in the accent, the others with the usual hover shades.
fn sync_tabs(
    active: Res<ActiveTab>,
    mut bodies: Query<(&mut Node, &TabBody)>,
    mut buttons: Query<(&Interaction, &TabButton, &mut BackgroundColor)>,
) {
    for (interaction, tab, mut bg) in &mut buttons {
        let want = if tab.0 == active.0 {
            TAB_ACTIVE
        } else {
            match interaction {
                Interaction::Pressed => crate::game_state::BTN_PRESSED,
                Interaction::Hovered => crate::game_state::BTN_HOVER,
                Interaction::None => BTN_NORMAL,
            }
        };
        if bg.0 != want {
            bg.0 = want;
        }
    }
    if !active.is_changed() {
        return;
    }
    for (mut node, body) in &mut bodies {
        let display = if body.0 == active.0 { Display::Flex } else { Display::None };
        if node.display != display {
            node.display = display;
        }
    }
}

/// The mouse wheel scrolls the open tab while the modal is up (the camera
/// takes no wheel input under the modal).
fn scroll_tab(
    scroll: Res<AccumulatedMouseScroll>,
    active: Res<ActiveTab>,
    bodies: Query<(&TabBody, &Children)>,
    mut scrolls: Query<(&mut ScrollPosition, &ComputedNode), With<TabScroll>>,
) {
    let lines = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y,
        MouseScrollUnit::Pixel => scroll.delta.y / SCROLL_LINE,
    };
    if lines == 0.0 {
        return;
    }
    for (body, children) in &bodies {
        if body.0 != active.0 {
            continue;
        }
        for child in children.iter() {
            let Ok((mut pos, node)) = scrolls.get_mut(child) else { continue };
            let max = ((node.content_size().y - node.size().y) * node.inverse_scale_factor()).max(0.0);
            pos.y = (pos.y - lines * SCROLL_LINE).clamp(0.0, max);
        }
    }
}

/// Each thumb spans the visible share of its tab's content, at the scroll
/// position. Hidden while everything fits.
fn sync_scroll_thumbs(
    scrolls: Query<&ComputedNode, With<TabScroll>>,
    mut thumbs: Query<(&ScrollThumb, &mut Node, &mut Visibility)>,
) {
    for (thumb, mut node, mut vis) in &mut thumbs {
        let Ok(scroll) = scrolls.get(thumb.0) else { continue };
        let content = scroll.content_size().y;
        let view = scroll.size().y;
        if content <= view + 1.0 {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        }
        vis.set_if_neq(Visibility::Inherited);
        let top = Val::Percent(scroll.scroll_position.y / content * 100.0);
        let height = Val::Percent(view / content * 100.0);
        if node.top != top || node.height != height {
            node.top = top;
            node.height = height;
        }
    }
}

/// F1 to F4 flip the Interface settings in battle (paused too): the
/// battle HUD, the unit panel, the debug overlay and the hover rings.
fn interface_keys(keys: Res<ButtonInput<KeyCode>>, mut settings: ResMut<Settings>) {
    if keys.just_pressed(KeyCode::F1) {
        settings.interface.hud = !settings.interface.hud;
    }
    if keys.just_pressed(KeyCode::F2) {
        settings.interface.unit_panel = !settings.interface.unit_panel;
    }
    if keys.just_pressed(KeyCode::F3) {
        settings.interface.overlay = settings.interface.overlay.next();
    }
    if keys.just_pressed(KeyCode::F4) {
        settings.interface.hover_rings = !settings.interface.hover_rings;
    }
}

/// ESC or the Back button closes the modal. `toggle_pause` is gated on
/// `settings_closed`, and the despawn command lands after this frame's
/// condition checks, so the same ESC press never also toggles pause.
fn close_input(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    back: Query<&Interaction, (Changed<Interaction>, With<CloseButton>)>,
    open: Query<Entity, With<SettingsRoot>>,
    settings: Res<Settings>,
    mut store: ResMut<SettingsStore>,
    mut drag: ResMut<SliderDrag>,
) {
    if open.is_empty() {
        return;
    }
    let clicked = back.iter().any(|i| *i == Interaction::Pressed);
    if clicked || keys.just_pressed(KeyCode::Escape) {
        for e in &open {
            commands.entity(e).despawn();
        }
        drag.0 = None;
        // Immediate save on close; the debounce also covers this, but
        // closing is the natural commit point.
        store.save(&settings);
    }
}

fn close_on_state_change(
    mut commands: Commands,
    open: Query<Entity, With<SettingsRoot>>,
    mut drag: ResMut<SliderDrag>,
) {
    for e in &open {
        commands.entity(e).despawn();
    }
    drag.0 = None;
}

/// Press on a track starts a drag; the value tracks the cursor's
/// fraction along the track until the button is released, even if the
/// cursor leaves the node. Geometry comes from the track's computed
/// layout (physical px) against the physical cursor position.
#[allow(clippy::too_many_arguments, clippy::type_complexity)] // bevy system params
fn slider_drag(
    mut commands: Commands,
    buttons: Res<ButtonInput<MouseButton>>,
    started: Query<(Entity, &Interaction, &Slider), (Changed<Interaction>, With<SliderTrack>)>,
    tracks: Query<(&ComputedNode, &UiGlobalTransform), With<SliderTrack>>,
    window: Query<&Window, With<PrimaryWindow>>,
    mut drag: ResMut<SliderDrag>,
    mut settings: ResMut<Settings>,
    click: Option<Res<ClickSound>>,
) {
    for (entity, interaction, slider) in &started {
        if *interaction == Interaction::Pressed {
            drag.0 = Some((entity, *slider));
        }
    }
    let Some((entity, slider)) = drag.0 else { return };

    if !buttons.pressed(MouseButton::Left) {
        drag.0 = None;
        // Release feedback for the volume sliders: hear the new level.
        if slider != Slider::PanSpeed
            && let Some(click) = click
        {
            let vol = settings.audio.master
                * settings.audio.ui
                * crate::audio::env_master();
            commands.spawn((
                AudioPlayer::new(click.0.clone()),
                PlaybackSettings {
                    volume: bevy::audio::Volume::Linear(0.5 * vol),
                    ..PlaybackSettings::DESPAWN
                },
            ));
        }
        return;
    }

    let Ok((node, transform)) = tracks.get(entity) else {
        drag.0 = None;
        return;
    };
    let Ok(win) = window.single() else { return };
    let Some(cursor) = win.cursor_position() else { return };
    let cursor_px = cursor.x * win.scale_factor();
    let width = node.size().x;
    let left = transform.translation.x - width / 2.0;
    let frac = ((cursor_px - left) / width).clamp(0.0, 1.0);
    if (frac - slider.frac(&settings)).abs() > f32::EPSILON {
        slider.set_frac(&mut settings, frac);
    }
}

fn toggle_buttons(
    query: Query<(&Interaction, &Toggle), Changed<Interaction>>,
    mut settings: ResMut<Settings>,
) {
    for (interaction, toggle) in &query {
        if *interaction == Interaction::Pressed {
            toggle.flip(&mut settings);
        }
    }
}

/// Keep fills, value labels and toggle captions in sync with the
/// resource (covers drags, toggles, and any future programmatic edit).
#[allow(clippy::type_complexity)]
fn sync_widgets(
    settings: Res<Settings>,
    mut fills: Query<(&mut Node, &Slider), With<SliderFill>>,
    mut values: Query<(&mut Text, &Slider), (With<SliderValue>, Without<Toggle>)>,
    toggles: Query<(&Children, &Toggle)>,
    mut texts: Query<&mut Text, Without<SliderValue>>,
) {
    if !settings.is_changed() {
        return;
    }
    for (mut node, slider) in &mut fills {
        node.width = Val::Percent(slider.frac(&settings) * 100.0);
    }
    for (mut text, slider) in &mut values {
        text.0 = slider.value_label(&settings);
    }
    for (children, toggle) in &toggles {
        for child in children.iter() {
            if let Ok(mut text) = texts.get_mut(child) {
                text.0 = toggle.label(&settings).to_string();
            }
        }
    }
}

/// Push video settings into the window whenever they change (also fires
/// once on startup insert, which is harmless: it writes what main()
/// already configured).
fn apply_video(
    settings: Res<Settings>,
    mut window: Query<&mut Window, With<PrimaryWindow>>,
) {
    if !settings.is_changed() {
        return;
    }
    let Ok(mut win) = window.single_mut() else { return };
    let mode = window_mode(&settings);
    let present = present_mode(&settings);
    // Window is Changed-detected wholesale; only touch it on real edits.
    if win.mode != mode {
        win.mode = mode;
    }
    if win.present_mode != present {
        win.present_mode = present;
    }
}

/// Whether the sun casts shadow maps: the setting, and `FL_SHADOWS=0`
/// over it for A/B runs.
pub fn shadows_on(s: &Settings) -> bool {
    s.video.shadows && crate::util::env_or("FL_SHADOWS", 1_u32) != 0
}

/// The shadow toggle reaches the sun: Bevy builds or drops the cascade
/// views from the light's flag, so nothing else needs to change.
fn apply_shadows(settings: Res<Settings>, mut lights: Query<&mut DirectionalLight>) {
    if !settings.is_changed() {
        return;
    }
    let on = shadows_on(&settings);
    for mut light in &mut lights {
        if light.shadow_maps_enabled != on {
            light.shadow_maps_enabled = on;
        }
    }
}

pub fn window_mode(s: &Settings) -> WindowMode {
    let borderless = WindowMode::BorderlessFullscreen(MonitorSelection::Current);
    match s.video.window {
        WindowKind::Windowed => WindowMode::Windowed,
        WindowKind::Borderless => borderless,
        // Wayland has no exclusive mode: winit ignores the request and
        // the window would stay windowed.
        WindowKind::Fullscreen if wayland() => borderless,
        // The primary monitor, not the current one: bevy_winit knows no
        // current monitor while it creates the window, and exclusive mode
        // panics without a monitor.
        WindowKind::Fullscreen => {
            WindowMode::Fullscreen(MonitorSelection::Primary, VideoModeSelection::Current)
        }
    }
}

/// winit runs on Wayland whenever the session offers it.
fn wayland() -> bool {
    cfg!(target_os = "linux") && std::env::var_os("WAYLAND_DISPLAY").is_some()
}

pub fn present_mode(s: &Settings) -> PresentMode {
    if s.video.vsync {
        PresentMode::AutoVsync
    } else {
        PresentMode::AutoNoVsync
    }
}

/// Debounced autosave: write 0.8 s after the last edit. Mid-drag frames
/// keep pushing the deadline, so a drag saves once, on release.
fn save_debounced(
    settings: Res<Settings>,
    mut store: ResMut<SettingsStore>,
    time: Res<Time<Real>>,
    mut pending: Local<Option<f32>>,
    mut seen_insert: Local<bool>,
) {
    if settings.is_changed() {
        // Skip the initial insert; only user edits schedule a save.
        if !*seen_insert {
            *seen_insert = true;
        } else {
            *pending = Some(0.8);
        }
    }
    if let Some(t) = pending.as_mut() {
        *t -= time.delta_secs();
        if *t <= 0.0 {
            *pending = None;
            store.save(&settings);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(yaml: &str) -> WindowKind {
        serde_yaml_ng::from_str::<VideoSettings>(yaml).unwrap().window
    }

    #[test]
    fn window_reads_the_old_fullscreen_bool() {
        assert_eq!(window("fullscreen: true"), WindowKind::Borderless);
        assert_eq!(window("fullscreen: false"), WindowKind::Windowed);
        assert_eq!(window("vsync: false"), WindowKind::Windowed);
    }

    #[test]
    fn window_round_trips() {
        for kind in [WindowKind::Windowed, WindowKind::Borderless, WindowKind::Fullscreen] {
            let mut s = Settings::default();
            s.video.window = kind;
            let yaml = serde_yaml_ng::to_string(&s).unwrap();
            let back: Settings = serde_yaml_ng::from_str(&yaml).unwrap();
            assert_eq!(back.video.window, kind, "{yaml}");
        }
    }

    /// A fresh directory under the temp dir, removed by `Dir`'s drop.
    struct Dir(std::path::PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("flanks-settings-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn file(&self) -> std::path::PathBuf {
            self.0.join("settings.yaml")
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A lookup that knows only `vars`.
    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    /// Settings far from the defaults, interface included.
    fn odd() -> Settings {
        let mut s = Settings::default();
        s.audio.master = 0.25;
        s.video.vsync = true;
        s.video.shadows = false;
        s.interface = InterfaceSettings {
            hud: false,
            unit_panel: false,
            overlay: Overlay::Stats,
            hover_rings: false,
            hit_flash: false,
            front_line: true,
        };
        s
    }

    fn write(dir: &Dir, s: &Settings) -> Vec<u8> {
        s.save_to(&dir.file()).unwrap();
        std::fs::read(dir.file()).unwrap()
    }

    #[test]
    fn no_file_and_no_flags_give_the_defaults() {
        let dir = Dir::new("nofile");
        let (s, store) = Settings::load_from(Some(dir.file()), env(&[]));
        assert!(s == Settings::default());
        assert!(!store.session_only());
        let (s, _) = Settings::load_from(None, env(&[]));
        assert!(s == Settings::default());
    }

    #[test]
    fn settings_0_ignores_the_file_and_never_writes_it() {
        let dir = Dir::new("fresh");
        let before = write(&dir, &odd());
        let (mut s, mut store) =
            Settings::load_from(Some(dir.file()), env(&[("FL_SETTINGS", "0")]));
        assert!(s == Settings::default());
        assert!(store.session_only());
        s.interface.hud = false;
        store.save(&s);
        store.save(&s);
        assert_eq!(std::fs::read(dir.file()).unwrap(), before);
    }

    #[test]
    fn settings_1_and_a_bad_value_read_the_file() {
        let dir = Dir::new("settings1");
        write(&dir, &odd());
        let (s, store) = Settings::load_from(Some(dir.file()), env(&[("FL_SETTINGS", "1")]));
        assert!(s == odd());
        assert!(!store.session_only());
        let (s, store) = Settings::load_from(Some(dir.file()), env(&[("FL_SETTINGS", "no")]));
        assert!(s == odd());
        assert!(store.session_only());
        assert!(store.notes.iter().any(|(w, l)| *w && l.contains("FL_SETTINGS=no")));
    }

    /// Reads one interface switch.
    type Get = fn(&InterfaceSettings) -> bool;

    /// Each 0|1 flag, its setting, against a file saying the opposite.
    const SWITCHES: [(&str, Get); 5] = [
        ("FL_HUD", |i| i.hud),
        ("FL_UNIT_PANEL", |i| i.unit_panel),
        ("FL_HOVER_RINGS", |i| i.hover_rings),
        ("FL_HIT_FLASH", |i| i.hit_flash),
        ("FL_FRONT_LINE", |i| i.front_line),
    ];

    #[test]
    fn each_switch_overrides_the_file() {
        let dir = Dir::new("switches");
        for (name, get) in SWITCHES {
            for (value, want) in [("0", false), ("1", true)] {
                let file = Settings {
                    interface: InterfaceSettings {
                        hud: !want,
                        unit_panel: !want,
                        overlay: Overlay::Stats,
                        hover_rings: !want,
                        hit_flash: !want,
                        front_line: !want,
                    },
                    ..Settings::default()
                };
                write(&dir, &file);
                let (s, store) = Settings::load_from(Some(dir.file()), env(&[(name, value)]));
                assert_eq!(get(&s.interface), want, "{name}={value}");
                assert!(store.session_only(), "{name}={value}");
                // The other settings stay the file's.
                let mut rest = s.clone();
                rest.interface = file.interface.clone();
                assert!(rest == file, "{name}={value}");
                assert!(store.notes.iter().all(|(w, _)| !w), "{name}={value}");
            }
            // A bad value warns and leaves the file's value.
            let mut file = Settings::default();
            file.interface.hud = false;
            file.interface.unit_panel = false;
            file.interface.hover_rings = false;
            file.interface.hit_flash = false;
            file.interface.front_line = false;
            write(&dir, &file);
            let (s, store) = Settings::load_from(Some(dir.file()), env(&[(name, "true")]));
            assert!(!get(&s.interface), "{name}=true");
            assert!(store.session_only());
            let warned = format!("{name}=true is not one of 0, 1; ignored");
            assert!(store.notes.iter().any(|(w, l)| *w && *l == warned), "{:?}", store.notes);
        }
    }

    #[test]
    fn overlay_takes_off_stats_and_full() {
        let dir = Dir::new("overlay");
        for (value, file_has, want) in [
            ("off", Overlay::Full, Overlay::Off),
            ("off", Overlay::Stats, Overlay::Off),
            ("stats", Overlay::Off, Overlay::Stats),
            ("full", Overlay::Off, Overlay::Full),
            ("Full", Overlay::Stats, Overlay::Stats),
            ("1", Overlay::Full, Overlay::Full),
        ] {
            let mut file = Settings::default();
            file.interface.overlay = file_has;
            write(&dir, &file);
            let (s, store) =
                Settings::load_from(Some(dir.file()), env(&[("FL_OVERLAY", value)]));
            assert_eq!(s.interface.overlay, want, "FL_OVERLAY={value}");
            assert!(store.session_only());
            let bad = want == file_has && value != "off";
            assert_eq!(store.notes.iter().any(|(w, _)| *w), bad, "FL_OVERLAY={value}");
        }
    }

    #[test]
    fn overlay_off_without_a_file() {
        let (s, _) = Settings::load_from(None, env(&[("FL_OVERLAY", "off")]));
        assert_eq!(s.interface.overlay, Overlay::Off);
        let mut d = Settings::default();
        d.interface.overlay = Overlay::Off;
        assert!(s == d);
    }

    #[test]
    fn any_flag_leaves_the_file_as_it_is() {
        let dir = Dir::new("session");
        for name in INTERFACE_FLAGS {
            let value = if name == "FL_OVERLAY" { "full" } else { "1" };
            let before = write(&dir, &odd());
            let (mut s, mut store) =
                Settings::load_from(Some(dir.file()), env(&[(name, value)]));
            assert!(store.session_only(), "{name}");
            s.audio.master = 0.75;
            s.interface.hud = !s.interface.hud;
            store.save(&s);
            store.save(&s);
            assert_eq!(std::fs::read(dir.file()).unwrap(), before, "{name}");
            assert!(store.told);
        }
    }

    #[test]
    fn no_flag_saves_as_before() {
        let dir = Dir::new("saves");
        write(&dir, &odd());
        let (mut s, mut store) = Settings::load_from(Some(dir.file()), env(&[]));
        assert!(s == odd());
        assert!(!store.session_only());
        assert!(store.notes.is_empty());
        s.interface.hud = true;
        s.audio.master = 0.5;
        store.save(&s);
        let (back, _) = Settings::load_from(Some(dir.file()), env(&[]));
        assert!(back.interface.hud);
        assert_eq!(back.audio.master, 0.5);
    }

    #[test]
    fn view_switches_read_0_and_1() {
        for (name, default) in [("FL_CONTACT_VIZ", false), ("FL_DEBUG_VIZ", true)] {
            for (value, want) in [("0", Some(false)), ("1", Some(true)), ("yes", None)] {
                let mut flags = EnvFlags::default();
                let got = switch_from(&env(&[(name, value)]), name, &mut flags);
                assert_eq!(got, want, "{name}={value}");
                assert_eq!(got.unwrap_or(default), want.unwrap_or(default));
                assert_eq!(flags.warnings.len(), usize::from(want.is_none()));
            }
            let mut flags = EnvFlags::default();
            assert_eq!(switch_from(&env(&[]), name, &mut flags), None);
            assert!(flags.given.is_empty());
            // Set, they count for the session only rule.
            let mut s = Settings::default();
            assert!(!apply_env_flags(&mut s, env(&[(name, "1")])).given.is_empty());
            assert!(s == Settings::default());
        }
    }

    #[test]
    fn old_file_keeps_its_other_settings() {
        let old = "video:\n  vsync: true\n  fullscreen: true\n  shadows: false\n";
        let s: Settings = serde_yaml_ng::from_str(old).unwrap();
        assert!(s.video.vsync);
        assert!(!s.video.shadows);
        assert_eq!(s.video.window, WindowKind::Borderless);
    }
}
