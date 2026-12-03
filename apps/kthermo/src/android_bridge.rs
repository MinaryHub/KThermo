//! Cross-platform hook for Android SAF file picker (wired via JNI in `kthermo-android`).

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

type OpenFn = Box<dyn Fn() + Send + Sync + 'static>;

static OPEN_HOOK: OnceLock<Mutex<Option<OpenFn>>> = OnceLock::new();
static PICKED_QUEUE: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();

pub fn register_open_picker(f: impl Fn() + Send + Sync + 'static) {
    let lock = OPEN_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Box::new(f));
    }
}

pub fn request_open_mesh_file() -> bool {
    let Some(lock) = OPEN_HOOK.get() else {
        return false;
    };
    if let Ok(guard) = lock.lock() {
        if let Some(ref f) = *guard {
            f();
            return true;
        }
    }
    false
}

pub fn push_picked_file(path: PathBuf) {
    let lock = PICKED_QUEUE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = lock.lock() {
        guard.push(path);
    }
}

pub fn take_picked_file() -> Option<PathBuf> {
    let lock = PICKED_QUEUE.get()?;
    let mut guard = lock.lock().ok()?;
    if guard.is_empty() {
        None
    } else {
        Some(guard.remove(0))
    }
}

/// Safe-area insets (in logical dp/pt) reported by Android WindowInsets (notch/status/nav bars).
#[derive(Clone, Copy, Debug, Default)]
pub struct SafeAreaInsets {
    pub top: f32,
    pub bottom: f32,
    pub left: f32,
    pub right: f32,
}

static SAFE_INSETS: OnceLock<Mutex<SafeAreaInsets>> = OnceLock::new();

pub fn set_safe_area_insets(top: f32, bottom: f32, left: f32, right: f32) {
    let lock = SAFE_INSETS.get_or_init(|| Mutex::new(SafeAreaInsets::default()));
    if let Ok(mut guard) = lock.lock() {
        *guard = SafeAreaInsets {
            top: top.clamp(0.0, 96.0),
            bottom: bottom.clamp(0.0, 96.0),
            left: left.clamp(0.0, 64.0),
            right: right.clamp(0.0, 64.0),
        };
    }
}

pub fn safe_area_insets() -> SafeAreaInsets {
    SAFE_INSETS
        .get()
        .and_then(|l| l.lock().ok().map(|g| *g))
        .unwrap_or_default()
}
