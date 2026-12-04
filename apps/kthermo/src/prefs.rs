//! Persistent per-user UI preferences (language, beginner/expert mode, UI scale, colormap,
//! inspector visibility, last workspace tab) stored next to the updater settings as
//! `ui_prefs.json`. Missing / corrupt files silently fall back to defaults.

use serde::{Deserialize, Serialize};

use kthermo_core::ColormapKind;

use crate::i18n::{Lang, UxLevel, WorkspaceTab};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPrefs {
    pub lang: Lang,
    pub ux_level: UxLevel,
    pub ui_scale: f32,
    pub colormap: ColormapKind,
    pub show_inspector: bool,
    pub tab: WorkspaceTab,
    /// Global animation playback speed (transient / flow / EV runaway).
    pub playback_speed: f32,
    pub playback_loop: bool,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            lang: Lang::Ko,
            ux_level: UxLevel::Beginner,
            ui_scale: 1.0,
            colormap: ColormapKind::Ironbow,
            show_inspector: true,
            tab: WorkspaceTab::Thermal3D,
            playback_speed: crate::ui::DEFAULT_PLAYBACK_SPEED,
            playback_loop: true,
        }
    }
}

impl UiPrefs {
    /// Clamps values loaded from disk into supported ranges.
    pub fn sanitized(mut self) -> Self {
        if !self.ui_scale.is_finite() {
            self.ui_scale = 1.0;
        }
        self.ui_scale = self.ui_scale.clamp(0.8, 1.6);
        if !self.playback_speed.is_finite() {
            self.playback_speed = crate::ui::DEFAULT_PLAYBACK_SPEED;
        }
        self.playback_speed = self.playback_speed.clamp(0.02, 4.0);
        self
    }
}

fn prefs_path() -> std::path::PathBuf {
    kthermo_core::updater::settings_path().with_file_name("ui_prefs.json")
}

/// Loads preferences (defaults when absent or unreadable). Disabled under `cfg(test)` so unit
/// tests and headless renders are deterministic.
pub fn load() -> UiPrefs {
    if cfg!(test) || std::env::var_os("KTHERMO_NO_PREFS").is_some() {
        return UiPrefs::default();
    }
    std::fs::read_to_string(prefs_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<UiPrefs>(&raw).ok())
        .unwrap_or_default()
        .sanitized()
}

/// Best-effort save (errors are ignored: read-only home, sandboxed Android storage, ...).
pub fn save(prefs: &UiPrefs) {
    if cfg!(test) || std::env::var_os("KTHERMO_NO_PREFS").is_some() {
        return;
    }
    let path = prefs_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefs_roundtrip_and_sanitize() {
        let p = UiPrefs {
            lang: Lang::En,
            ux_level: UxLevel::Expert,
            ui_scale: 9.0,
            colormap: ColormapKind::Viridis,
            show_inspector: false,
            tab: WorkspaceTab::Cycles,
            playback_speed: 0.1,
            playback_loop: false,
        };
        let json = serde_json::to_string(&p).unwrap();
        let back: UiPrefs = serde_json::from_str::<UiPrefs>(&json).unwrap().sanitized();
        assert_eq!(back.lang, Lang::En);
        assert_eq!(back.ui_scale, 1.6);
        // Unknown / partial files fall back to defaults field-by-field
        let partial: UiPrefs = serde_json::from_str(r#"{"lang":"En"}"#).unwrap();
        assert_eq!(partial.ux_level, UxLevel::Beginner);
        assert!(partial.show_inspector);
        assert_eq!(partial.playback_speed, crate::ui::DEFAULT_PLAYBACK_SPEED);
        assert_eq!(back.playback_speed, 0.1);
    }
}
