//! Small shared helpers.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The folder that holds `assets/`. A packaged build has it next to the
/// executable (a zip or tarball), in `Contents/Resources` of a macOS app
/// bundle, or at the root of a running AppImage (`APPDIR`, set by the
/// AppImage runtime). A run from `target/` falls back to the repository
/// the binary was built from. Never the working directory, so any launch
/// path works.
pub fn game_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        let exe_dir = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf));
        packaged_root(exe_dir, std::env::var_os("APPDIR").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
    })
}

/// The first of the packaged layouts that has an `assets` folder: next to
/// the executable, a macOS bundle's `Contents/Resources` (the executable
/// is in `Contents/MacOS`), then the AppImage root.
fn packaged_root(exe_dir: Option<PathBuf>, appimage_root: Option<PathBuf>) -> Option<PathBuf> {
    let bundle_resources = exe_dir.as_ref().map(|dir| dir.join("../Resources"));
    [exe_dir, bundle_resources, appimage_root]
        .into_iter()
        .flatten()
        .find(|dir| dir.join("assets").is_dir())
}

/// Parse an env-var override, falling back to `default`. The FL_* knobs
/// (unit counts, combat scale, camera pose, ...) all go through here.
pub fn env_or<T: std::str::FromStr + Copy>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// `FL_PERF`: sets of switches that trade picture detail for frame time,
/// turned on with one variable. Each switch reads its own variable first;
/// only where that is unset does the chosen set give its value, so
/// `FL_PERF=2 FL_FLAT_LIGHT=23` is set 2 with set 1's flat light.
///
/// - `FL_PERF=1`: `FL_LOD_HIDDEN=1 FL_FALLEN_COARSE=1 FL_RECEIVE_LODS=1
///   FL_FLAT_LIGHT=23`
/// - `FL_PERF=2`: as 1 with `FL_FLAT_LIGHT=123` and the level thresholds
///   at soldier heights of 61.2, 27.2 and 5.1 px for every kind,
///   `FL_LOD_PX=61.2,27.2,5.1` (about 36, 16 and 3 px per metre for a
///   1.7 m soldier)
///
/// Unset or 0: none.
const PERF_SETS: [&[(&str, &str)]; 2] = [
    &[
        ("FL_LOD_HIDDEN", "1"),
        ("FL_FALLEN_COARSE", "1"),
        ("FL_RECEIVE_LODS", "1"),
        ("FL_FLAT_LIGHT", "23"),
    ],
    &[
        ("FL_LOD_HIDDEN", "1"),
        ("FL_FALLEN_COARSE", "1"),
        ("FL_RECEIVE_LODS", "1"),
        ("FL_FLAT_LIGHT", "123"),
        ("FL_LOD_PX", "61.2,27.2,5.1"),
    ],
];

/// The `FL_PERF` set in force, logged the first time it is asked for.
fn perf_set() -> &'static [(&'static str, &'static str)] {
    static SET: OnceLock<&'static [(&'static str, &'static str)]> = OnceLock::new();
    SET.get_or_init(|| {
        let n = env_or("FL_PERF", 0_usize);
        let Some(set) = n.checked_sub(1).and_then(|i| PERF_SETS.get(i)) else {
            return &[];
        };
        let on: Vec<String> = set
            .iter()
            .map(|(key, value)| match std::env::var(key) {
                Ok(own) => format!("{key}={own} (its own variable)"),
                Err(_) => format!("{key}={value}"),
            })
            .collect();
        bevy::log::info!("FL_PERF={n}: {}", on.join(" "));
        set
    })
}

/// A switch's variable, or else the value the `FL_PERF` set gives it.
pub fn perf_str(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .or_else(|| perf_set().iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string()))
}

/// As `env_or`, for a switch that `FL_PERF` can set: its own variable,
/// else the set's value, else `default`.
pub fn perf_or<T: std::str::FromStr + Copy>(key: &str, default: T) -> T {
    perf_str(key).and_then(|v| v.parse().ok()).unwrap_or(default)
}

thread_local! {
    static SIM_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Mark the calling thread as the sim tick worker (sim/mod.rs). Called
/// once, when that thread starts.
pub fn mark_sim_worker() {
    SIM_WORKER.with(|w| w.set(true));
}

/// Is this the sim tick worker thread? No bevy system may ever run there.
pub fn on_sim_worker() -> bool {
    SIM_WORKER.with(|w| w.get())
}

/// The sim's parallel passes run on Bevy's async compute pool, sized to
/// half the machine (main.rs `task_pool_options`). Read once:
/// `FL_SIM_ASYNC=0` runs them on the compute pool with Bevy's default pool
/// sizes, for A/B runs.
pub fn sim_on_async_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_or("FL_SIM_ASYNC", 1_u32) != 0)
}

/// The task pool scope for every sim kernel a tick job can reach (grid
/// rebuild, density field, integrate).
///
/// The scope runs on Bevy's async compute pool, never on the compute pool.
/// Bevy runs every system of the frame as a task on the compute pool, and
/// any thread waiting inside a pool scope (a parallel query, a system's own
/// scope) runs other queued tasks of that pool while it waits, up to a few
/// hundred before it looks at its own work again. Queued there, the hundred
/// 1 ms pieces of a 200k integrate would run inside the frame's systems,
/// and a frame that overlaps a tick would take up to 15 ms. The async pool
/// is an executor with threads of its own, which the frame's tasks never
/// wait on.
///
/// A plain `scope` lets the waiting thread tick the pool's executor, which
/// means it can pick up any queued task of that pool. On the tick worker
/// thread the scope waits without ticking it, so that thread runs nothing
/// but its job: a bevy system run there could block on the very job its
/// thread computes (a startup hang about one launch in two, caught with gdb).
pub fn sim_scope<'env, F, T>(f: F) -> Vec<T>
where
    F: for<'scope> FnOnce(&'scope bevy::tasks::Scope<'scope, 'env, T>),
    T: Send + 'static,
{
    let pool: &bevy::tasks::TaskPool = if sim_on_async_pool() {
        bevy::tasks::AsyncComputeTaskPool::get()
    } else {
        bevy::tasks::ComputeTaskPool::get()
    };
    pool.scope_with_executor(!on_sim_worker(), None, f)
}

/// A list that keeps its first `N` items in place and only the ones past
/// them on the heap, for a list built per soldier per tick that is nearly
/// always short. The items keep the order they were pushed in.
pub struct Few<T, const N: usize> {
    head: [T; N],
    len: usize,
    rest: Vec<T>,
}

impl<T: Copy, const N: usize> Few<T, N> {
    /// An empty list; `fill` is what the unused places hold.
    pub fn new(fill: T) -> Self {
        Few { head: [fill; N], len: 0, rest: Vec::new() }
    }

    pub fn push(&mut self, item: T) {
        if self.len < N {
            self.head[self.len] = item;
            self.len += 1;
        } else {
            self.rest.push(item);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> + Clone {
        self.head[..self.len].iter().chain(self.rest.iter())
    }
}

/// The indices `0..n` by their keys, smallest first and equal keys in
/// index order, as a stable sort by `f32::total_cmp` orders them; an index
/// whose key is None is left out. No list is built: each step reads every
/// key once, so it suits a handful of items of which the first few are
/// taken.
pub fn by_key(n: usize, key: impl Fn(usize) -> Option<f32>) -> impl Iterator<Item = usize> {
    let mut last: Option<(f32, usize)> = None;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let mut best: Option<(f32, usize)> = None;
        for j in 0..n {
            let Some(k) = key(j) else { continue };
            let after = last.is_none_or(|(lk, lj)| k.total_cmp(&lk).then(j.cmp(&lj)).is_gt());
            if after && best.is_none_or(|(bk, _)| k.total_cmp(&bk).is_lt()) {
                best = Some((k, j));
            }
        }
        last = best;
        done = best.is_none();
        best.map(|b| b.1)
    })
}

#[cfg(test)]
mod tests {
    use super::{by_key, packaged_root, Few};
    use std::path::{Path, PathBuf};

    /// A fresh folder under the system temp folder with the given
    /// subfolders created.
    fn layout(name: &str, dirs: &[&str]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("flanks-root-test-{name}-{}", std::process::id()));
        for dir in dirs {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        root
    }

    fn assets_of(found: Option<PathBuf>) -> Option<PathBuf> {
        found.map(|dir| dir.join("assets").canonicalize().unwrap())
    }

    fn canonical(path: &Path) -> Option<PathBuf> {
        Some(path.canonicalize().unwrap())
    }

    /// Each packaged layout finds its own `assets`, and a binary with none
    /// nearby finds nothing, so it falls back to the repository.
    #[test]
    fn packaged_builds_find_their_assets() {
        let zip = layout("zip", &["flanks/assets"]);
        assert_eq!(assets_of(packaged_root(Some(zip.join("flanks")), None)), canonical(&zip.join("flanks/assets")));

        let app = layout("app", &["FLANKS.app/Contents/MacOS", "FLANKS.app/Contents/Resources/assets"]);
        let macos = app.join("FLANKS.app/Contents/MacOS");
        let resources = app.join("FLANKS.app/Contents/Resources/assets");
        assert_eq!(assets_of(packaged_root(Some(macos), None)), canonical(&resources));

        let appdir = layout("appimage", &["mount/usr/bin", "mount/assets"]);
        let found = packaged_root(Some(appdir.join("mount/usr/bin")), Some(appdir.join("mount")));
        assert_eq!(assets_of(found), canonical(&appdir.join("mount/assets")));

        let bare = layout("bare", &["target/release"]);
        assert_eq!(packaged_root(Some(bare.join("target/release")), None), None);

        for dir in [zip, app, appdir, bare] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// `by_key` gives the order of a stable sort by `total_cmp`, with
    /// equal keys, both zeros and a NaN among them, and leaves out the
    /// indices with no key.
    #[test]
    fn by_key_is_the_stable_sort_order() {
        let keys = [3.0, 1.0, f32::NAN, 1.0, -0.0, 0.0, 7.5, 1.0, f32::NEG_INFINITY, 3.0];
        for skip in [usize::MAX, 0, 3, 9] {
            let key = |j: usize| (j != skip).then_some(keys[j]);
            let mut sorted: Vec<usize> = (0..keys.len()).filter(|&j| j != skip).collect();
            sorted.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
            assert_eq!(by_key(keys.len(), key).collect::<Vec<_>>(), sorted, "without {skip}");
        }
        assert_eq!(by_key(0, |_| Some(0.0)).count(), 0);
        assert_eq!(by_key(3, |_| None).count(), 0);
    }

    /// `Few` gives its items back in the order they were pushed, the ones
    /// past its `N` places too.
    #[test]
    fn few_keeps_the_push_order_past_its_places() {
        let mut few = Few::<u32, 4>::new(0);
        assert_eq!(few.iter().count(), 0);
        for k in 0..10 {
            few.push(k * 3);
            assert_eq!(few.iter().copied().collect::<Vec<_>>(), (0..=k).map(|j| j * 3).collect::<Vec<_>>());
        }
    }
}
