//! `--video FILE`: an mp4 of the battle from its first tick to the run's
//! end that plays at 1x game speed, however fast the run itself goes.
//! Each sim tick is drawn `--video-fps` / `SIM_HZ` times, the soldiers a
//! further share of the way from the tick before to this tick on each
//! draw, the last one where the tick left them. Until a tick's frames are
//! drawn no later tick runs: the same hold on the sim's whole set that
//! `--shots` uses (shots.rs), so no sim system knows a video is on. The
//! frames are read back off the GPU as raw RGBA and piped in tick order
//! into an ffmpeg child that encodes them to H.264. A writer thread feeds
//! ffmpeg through a bounded channel; when the encoder is behind, the
//! frame that hands it the next picture waits, so no frame is dropped.
//! The app quits only once every frame has been handed over, and `main`
//! then closes ffmpeg's input and waits for the file (`finish`).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::mpsc::SyncSender;

use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};

use crate::game_state::SimSet;

/// Frames the writer thread may hold before a frame waits for the encoder:
/// about 6 MB each at 1600x900.
const QUEUE: usize = 8;

/// The video's drawing of the latest tick, and the frames on their way
/// from the GPU to the encoder.
#[derive(Resource)]
pub struct Video {
    /// Frames drawn of each tick: the frame rate over the tick rate.
    per_tick: u32,
    /// Which of the latest tick's frames this frame draws, from 1 to
    /// `per_tick`; none on a frame the video does not take.
    step: Option<u32>,
    /// This frame's screenshot. The renderer takes one per image a frame,
    /// so a picture of the same frame (`--shots`) is saved from it.
    shot: Option<Entity>,
    /// The number of the next frame asked of the renderer.
    asked: u64,
    /// The number of the next frame the encoder takes.
    next: u64,
    /// Frames read back before one asked earlier, waiting for it.
    early: BTreeMap<u64, Image>,
    /// The encoder failed: frames go nowhere and the run is ending.
    failed: bool,
}

impl Video {
    /// The share of the way from the tick before to this tick that this
    /// frame draws, on a video frame.
    pub fn blend(video: Option<&Self>) -> Option<f32> {
        let v = video?;
        Some(v.step? as f32 / v.per_tick as f32)
    }

    /// This frame draws one of the latest tick's frames before its last,
    /// so a picture of the tick (`--shots`) waits for that last one.
    pub fn mid_tick(video: Option<&Self>) -> bool {
        video.is_some_and(|v| v.step.is_some_and(|j| j < v.per_tick))
    }

    /// This frame draws a later frame of a tick drawn on an earlier frame:
    /// no tick runs on it.
    pub fn held(video: Option<&Self>) -> bool {
        video.is_some_and(|v| v.step.is_some_and(|j| j > 1))
    }

    /// This frame's screenshot, once `ask_frame` has asked for it.
    pub fn shot(video: Option<&Self>) -> Option<Entity> {
        video?.shot
    }
}

/// Frames drawn of each tick: 1 without a video.
pub fn frames_per_tick() -> u32 {
    let args = crate::cli::args();
    if args.video.is_none() {
        return 1;
    }
    args.video_fps() / crate::cli::tick_rate()
}

/// What a video needs before the run starts: ffmpeg on PATH and a folder
/// for the file. A run without `--video` needs nothing.
pub fn check_launch(args: &crate::cli::Args) -> Result<(), String> {
    let Some(path) = &args.video else { return Ok(()) };
    if find_on_path("ffmpeg").is_none() {
        return Err("--video needs ffmpeg on PATH, and none was found".into());
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("--video: cannot make {}: {e}", dir.display()))?;
    }
    Ok(())
}

fn find_on_path(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    std::env::split_paths(&std::env::var_os("PATH")?).map(|dir| dir.join(&exe)).find(|p| runnable(p))
}

#[cfg(unix)]
fn runnable(path: &std::path::Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn runnable(path: &std::path::Path) -> bool {
    path.is_file()
}

pub struct VideoPlugin;

impl Plugin for VideoPlugin {
    fn build(&self, app: &mut App) {
        let args = crate::cli::args();
        let Some(path) = &args.video else { return };
        let per_tick = frames_per_tick();
        info!(
            "--video: {} at {} frames a second, each tick drawn {per_tick} times",
            path.display(),
            args.video_fps()
        );
        app.insert_resource(Video {
            per_tick,
            step: None,
            shot: None,
            asked: 0,
            next: 0,
            early: BTreeMap::new(),
            failed: false,
        })
        .configure_sets(FixedUpdate, SimSet.run_if(no_frame_waiting))
        .add_systems(
            FixedUpdate,
            tick_to_draw
                .after(crate::game_state::advance_battle_clock)
                .after(crate::cli::end_at_tick_limit)
                .in_set(SimSet),
        )
        .add_systems(PreUpdate, next_frame)
        .add_systems(PostUpdate, ask_frame);
    }
}

/// No tick runs while the latest tick has frames left to draw.
fn no_frame_waiting(video: Res<Video>) -> bool {
    video.step.is_none()
}

/// After each tick: this frame draws the tick's first frame.
fn tick_to_draw(mut video: ResMut<Video>) {
    video.step = Some(1);
}

/// Before the frame's ticks: the latest tick's next frame, or none once
/// its last is drawn, which lets the next tick run.
fn next_frame(mut video: ResMut<Video>) {
    video.shot = None;
    let per_tick = video.per_tick;
    video.step = video.step.and_then(|j| (j < per_tick).then_some(j + 1));
}

/// A video frame's picture: the primary window's, or the offscreen
/// image's when there is no window. The run waits for it to reach the
/// encoder.
pub fn ask_frame(
    mut commands: Commands,
    mut video: ResMut<Video>,
    mut run: ResMut<crate::cli::RunState>,
    window: Query<(), With<bevy::window::PrimaryWindow>>,
    offscreen: Option<Res<crate::shots::OffscreenTarget>>,
) {
    if video.step.is_none() || video.failed {
        return;
    }
    let shot = if !window.is_empty() {
        Screenshot::primary_window()
    } else if let Some(target) = offscreen {
        Screenshot::image(target.0.clone())
    } else {
        warn!("--video: no window and no offscreen image, frame not drawn");
        return;
    };
    let number = video.asked;
    video.asked += 1;
    run.holds += 1;
    let mut shot = commands.spawn(shot);
    video.shot = Some(shot.id());
    shot.observe(
        move |captured: On<ScreenshotCaptured>,
              mut video: ResMut<Video>,
              mut run: ResMut<crate::cli::RunState>,
              mut exit: MessageWriter<AppExit>| {
            // A copy: a picture's observer on the same screenshot may
            // read it after this one.
            video.early.insert(number, captured.image.clone());
            // The read-backs can finish out of order; the encoder takes
            // them in the order they were drawn.
            loop {
                let next = video.next;
                let Some(image) = video.early.remove(&next) else { break };
                video.next += 1;
                run.holds -= 1;
                if video.failed {
                    continue;
                }
                if let Err(e) = hand_over(image) {
                    error!("--video: {e}");
                    video.failed = true;
                    exit.write(AppExit::from_code(1));
                }
            }
        },
    );
}

/// The running encoder: the writer thread's frame queue and its end.
struct Encoder {
    frames: SyncSender<Vec<u8>>,
    writer: std::thread::JoinHandle<Result<(), String>>,
    size: UVec2,
    /// Frames given to the queue.
    sent: u64,
}

/// The encoder, started on the first frame, which gives the size and the
/// pixel order; taken by `finish`.
static ENCODER: Mutex<Option<Encoder>> = Mutex::new(None);

/// The reason the encoder failed during the run, for `finish` to report.
static FAILURE: Mutex<Option<String>> = Mutex::new(None);

/// Gives one frame to the encoder, starting it on the first. Waits while
/// the encoder's queue is full.
fn hand_over(mut image: Image) -> Result<(), String> {
    let size = image.size();
    let mut encoder = ENCODER.lock().expect("the encoder lock");
    if encoder.is_none() {
        *encoder = Some(start(size, image.texture_descriptor.format)?);
    }
    let enc = encoder.as_mut().expect("started above");
    let failed = if enc.size != size {
        Some(format!("a frame of {}x{} after frames of {}x{}; the size must not change", size.x, size.y, enc.size.x, enc.size.y))
    } else {
        let data = image.data.take().unwrap_or_default();
        // A closed queue means the writer has stopped: its reason comes out of `end` below.
        enc.sent += 1;
        enc.frames.send(data).err().map(|_| "the encoder stopped".to_string())
    };
    if let Some(e) = failed {
        let reason = encoder.take().map_or(e.clone(), |enc| end(enc).err().unwrap_or(e));
        *FAILURE.lock().expect("the failure lock") = Some(reason.clone());
        return Err(reason);
    }
    Ok(())
}

/// Starts ffmpeg reading raw frames of `size` from its input, and the
/// thread that writes them there.
fn start(size: UVec2, format: TextureFormat) -> Result<Encoder, String> {
    let pix = match format {
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => "rgba",
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => "bgra",
        other => return Err(format!("frames of {other:?}, which the video cannot encode")),
    };
    let args = crate::cli::args();
    let path = args.video.as_ref().expect("a video run");
    let fps = args.video_fps().to_string();
    let mut cmd = std::process::Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostats", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", pix, "-video_size", &format!("{}x{}", size.x, size.y)])
        .args(["-r", &fps, "-i", "pipe:0"]);
    // yuv420p stores colour per 2x2 block, so it needs an even width and
    // height: an odd one loses its last column or row.
    let even = UVec2::new(size.x & !1, size.y & !1);
    if even != size {
        info!("--video: frames of {}x{} cut to {}x{} for the encoder", size.x, size.y, even.x, even.y);
        cmd.args(["-vf", &format!("crop={}:{}:0:0", even.x, even.y)]);
    }
    cmd.args(["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", &fps])
        .arg(path)
        .stdin(std::process::Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("cannot start ffmpeg: {e}"))?;
    let mut input = child.stdin.take().expect("piped above");
    let (frames, queue) = std::sync::mpsc::sync_channel::<Vec<u8>>(QUEUE);
    let writer = std::thread::Builder::new()
        .name("video writer".into())
        .spawn(move || {
            use std::io::Write;
            let mut written = Ok(());
            for frame in queue {
                if let Err(e) = input.write_all(&frame) {
                    written = Err(format!("writing a frame to ffmpeg: {e}"));
                    break;
                }
            }
            // Closing ffmpeg's input ends the stream; it then writes the file out.
            drop(input);
            let status = child.wait().map_err(|e| format!("waiting for ffmpeg: {e}"))?;
            if !status.success() {
                return Err(format!("ffmpeg failed ({status})"));
            }
            written
        })
        .map_err(|e| format!("cannot start the video writer: {e}"))?;
    info!("--video: encoding {}x{} {pix} frames into {}", size.x, size.y, path.display());
    Ok(Encoder { frames, writer, size, sent: 0 })
}

/// Closes the encoder's queue and waits for ffmpeg to write the file.
fn end(enc: Encoder) -> Result<(), String> {
    drop(enc.frames);
    enc.writer.join().map_err(|_| "the video writer panicked".to_string())?
}

/// The run's end: the video is written out, and an encoder that failed,
/// now or during the run, is an error. Called by `main` once the app has
/// quit; nothing to do without `--video`.
pub fn finish() -> Result<(), String> {
    let Some(path) = &crate::cli::args().video else { return Ok(()) };
    if let Some(reason) = FAILURE.lock().expect("the failure lock").take() {
        return Err(reason);
    }
    let Some(enc) = ENCODER.lock().expect("the encoder lock").take() else {
        return Err(format!("no frame was drawn, so {} was not written", path.display()));
    };
    let sent = enc.sent;
    end(enc)?;
    info!("--video: {sent} frames written to {}", path.display());
    Ok(())
}
