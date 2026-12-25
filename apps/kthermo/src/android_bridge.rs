//! Cross-platform hook for Android SAF file picker (wired via JNI in `kthermo-android`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

type OpenFn = Box<dyn Fn() + Send + Sync + 'static>;
type WakeFn = Box<dyn Fn() + Send + 'static>;

static OPEN_HOOK: OnceLock<Mutex<Option<OpenFn>>> = OnceLock::new();
static PICKED_QUEUE: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
static WAKER: Mutex<Option<WakeFn>> = Mutex::new(None);
static INSETS_CHANGED: AtomicBool = AtomicBool::new(false);

/// Registers how to wake the event loop when Java reports something, so it need not poll.
pub fn set_waker(f: impl Fn() + Send + 'static) {
    if let Ok(mut w) = WAKER.lock() {
        *w = Some(Box::new(f));
    }
}

fn wake() {
    if let Ok(w) = WAKER.lock() {
        if let Some(ref f) = *w {
            f();
        }
    }
}

/// The checksum if it is a complete SHA-256 in hex.
pub fn valid_sha256(sha: Option<&str>) -> Option<&str> {
    sha.map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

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
    wake();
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
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SafeAreaInsets {
    pub top: f32,
    pub bottom: f32,
    pub left: f32,
    pub right: f32,
}

static SAFE_INSETS: OnceLock<Mutex<SafeAreaInsets>> = OnceLock::new();

pub fn set_safe_area_insets(top: f32, bottom: f32, left: f32, right: f32) {
    let lock = SAFE_INSETS.get_or_init(|| Mutex::new(SafeAreaInsets::default()));
    let new = SafeAreaInsets {
        top: top.clamp(0.0, 96.0),
        bottom: bottom.clamp(0.0, 96.0),
        left: left.clamp(0.0, 64.0),
        right: right.clamp(0.0, 64.0),
    };
    let changed = lock
        .lock()
        .is_ok_and(|mut guard| std::mem::replace(&mut *guard, new) != new);
    if changed {
        INSETS_CHANGED.store(true, Ordering::Relaxed);
        wake();
    }
}

/// Whether the insets changed since the last call.
pub fn take_insets_changed() -> bool {
    INSETS_CHANGED.swap(false, Ordering::Relaxed)
}

pub fn safe_area_insets() -> SafeAreaInsets {
    SAFE_INSETS
        .get()
        .and_then(|l| l.lock().ok().map(|g| *g))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    #[test]
    fn only_a_complete_checksum_allows_an_install() {
        let sha = "0123456789abcdefABCDEF0123456789abcdefABCDEF0123456789abcdefABCD";
        assert_eq!(valid_sha256(Some(&format!(" {sha}\n"))), Some(sha));
        for bad in [
            None,
            Some(""),
            Some(&sha[1..]),
            Some(&sha.replace('0', "g")),
        ] {
            assert_eq!(valid_sha256(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn java_callbacks_wake_the_event_loop() {
        let n = Arc::new(AtomicUsize::new(0));
        let seen = n.clone();
        set_waker(move || {
            seen.fetch_add(1, Ordering::Relaxed);
        });
        push_picked_file(PathBuf::from("a.stl"));
        assert_eq!(n.load(Ordering::Relaxed), 1);
        assert_eq!(take_picked_file(), Some(PathBuf::from("a.stl")));
        set_safe_area_insets(24.0, 0.0, 0.0, 0.0);
        assert!(take_insets_changed());
        set_safe_area_insets(24.0, 0.0, 0.0, 0.0);
        assert!(!take_insets_changed());
        assert_eq!(n.load(Ordering::Relaxed), 2);
        set_safe_area_insets(0.0, 0.0, 0.0, 0.0);
    }
}
