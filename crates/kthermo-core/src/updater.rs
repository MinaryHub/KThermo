//! Cross-platform Auto-Updater for KThermo (Windows, macOS arm64/x86_64, Linux, Android).
//!
//! Features:
//! - GitHub Releases API check (supports stable & optional pre-releases, ETag/interval throttling)
//! - Mandatory pure-Rust FIPS 180-4 SHA-256 verification against `SHA256SUMS.txt`: a missing,
//!   unreachable, or ambiguous checksum aborts the update
//! - Atomic in-place self-replacement of `kthermo`, `kthermo-cli`, and `kthermo-mcp`
//!   (including macOS `.app` bundle layout and Windows rename-running-exe strategy)
//! - Automatic rollback on failure and startup cleanup of `.kthermo.bak` files
//! - Pluggable Android JNI hooks for HTTPS GET and browser/APK intent launching

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Current compiled KThermo version from `Cargo.toml`.
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default GitHub repository in `owner/repo` format.
pub const DEFAULT_GITHUB_REPO: &str = "MinaryHub/KThermo";

/// Backup suffix used during atomic binary replacement.
const BACKUP_SUFFIX: &str = ".kthermo.bak";

/// Lock file guarding an installation directory while its binaries are being swapped.
const UPDATE_LOCK_NAME: &str = ".kthermo-update.lock";

/// A lock older than this belongs to a crashed updater and may be taken over.
const UPDATE_LOCK_STALE: Duration = Duration::from_secs(15 * 60);

/// Upper bound for release metadata (`releases` JSON, `SHA256SUMS.txt`).
const MAX_METADATA_BYTES: u64 = 8 * 1024 * 1024;

/// Upper bound for a release archive when GitHub does not report its size.
const MAX_ASSET_BYTES: u64 = 1024 * 1024 * 1024;

/// Allowlisted KThermo executables eligible for self-replacement.
const ALLOWED_BINARIES: &[&str] = &[
    "kthermo",
    "kthermo.exe",
    "kthermo-cli",
    "kthermo-cli.exe",
    "kthermo-mcp",
    "kthermo-mcp.exe",
    "KThermo",
];

// ---------------------------------------------------------------------------
// Pluggable OS / Android Hooks
// ---------------------------------------------------------------------------

type HttpGetHook = Box<dyn Fn(&str) -> std::result::Result<String, String> + Send + Sync + 'static>;
type OpenUrlHook = Box<dyn Fn(&str) -> std::result::Result<(), String> + Send + Sync + 'static>;
type InstallApkHook =
    Box<dyn Fn(&str, Option<&str>) -> std::result::Result<(), String> + Send + Sync + 'static>;

static HTTP_GET_HOOK: OnceLock<Mutex<Option<HttpGetHook>>> = OnceLock::new();
static OPEN_URL_HOOK: OnceLock<Mutex<Option<OpenUrlHook>>> = OnceLock::new();
static INSTALL_APK_HOOK: OnceLock<Mutex<Option<InstallApkHook>>> = OnceLock::new();

/// Registers a platform HTTPS GET hook (used by `kthermo-android` via JNI `HttpURLConnection`).
pub fn register_http_get_hook(
    f: impl Fn(&str) -> std::result::Result<String, String> + Send + Sync + 'static,
) {
    let lock = HTTP_GET_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Box::new(f));
    }
}

/// Registers a platform URL opener hook (used by `kthermo-android` via JNI `Intent.ACTION_VIEW`).
pub fn register_open_url_hook(
    f: impl Fn(&str) -> std::result::Result<(), String> + Send + Sync + 'static,
) {
    let lock = OPEN_URL_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Box::new(f));
    }
}

/// Registers the native Android APK downloader + `PackageInstaller.Session` in-place updater hook.
pub fn register_install_apk_hook(
    f: impl Fn(&str, Option<&str>) -> std::result::Result<(), String> + Send + Sync + 'static,
) {
    let lock = INSTALL_APK_HOOK.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(Box::new(f));
    }
}

/// Returns `true` when the native Android in-place `PackageInstaller` hook is registered.
pub fn has_install_apk_hook() -> bool {
    INSTALL_APK_HOOK
        .get()
        .and_then(|l| l.lock().ok())
        .map(|g| g.is_some())
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Semantic Versioning (SemVer 2.0.0)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        let trimmed = trimmed.strip_prefix(['v', 'V']).unwrap_or(trimmed);
        let (rest, build) = match trimmed.split_once('+') {
            Some((r, b)) => (r, Some(b)),
            None => (trimmed, None),
        };
        let (core, pre) = match rest.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (rest, None),
        };
        // Tags reach file names and Info.plist, so the SemVer character set is enforced here.
        let valid_identifiers = |ids: &str| {
            ids.split('.').all(|id| {
                !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
        };
        if !pre.is_none_or(valid_identifiers) || !build.is_none_or(valid_identifiers) {
            bail!("invalid prerelease/build identifier in '{raw}'");
        }
        let mut nums = [0u64; 3];
        for (i, part) in core.split('.').enumerate() {
            let Some(slot) = nums.get_mut(i) else {
                bail!("invalid semver '{raw}': more than three version numbers");
            };
            if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                bail!("invalid version number in '{raw}'");
            }
            *slot = part
                .parse()
                .with_context(|| format!("invalid version number in '{raw}'"))?;
        }
        Ok(Self {
            major: nums[0],
            minor: nums[1],
            patch: nums[2],
            pre: pre.map(str::to_string),
        })
    }

    pub fn current() -> Self {
        Self::parse(CURRENT_VERSION).unwrap_or(Self {
            major: 0,
            minor: 8,
            patch: 0,
            pre: None,
        })
    }

    pub fn is_newer_than(&self, other: &Self) -> bool {
        self > other
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.pre {
            Some(pre) => write!(f, "{}.{}.{}-{}", self.major, self.minor, self.patch, pre),
            None => write!(f, "{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater, // stable > prerelease
                (Some(_), None) => Ordering::Less,
                (Some(a), Some(b)) => compare_prerelease(a, b),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn compare_prerelease(a: &str, b: &str) -> Ordering {
    // Digits-only identifiers compare numerically at any length (no u64 overflow fallback).
    let numeric = |id: &str| -> Option<(usize, String)> {
        id.bytes().all(|c| c.is_ascii_digit()).then(|| {
            let t = id.trim_start_matches('0');
            (t.len(), t.to_string())
        })
    };
    let mut ai = a.split('.');
    let mut bi = b.split('.');
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => {
                let ord = match (numeric(x), numeric(y)) {
                    (Some(nx), Some(ny)) => nx.cmp(&ny),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => x.cmp(y),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Target Platform & Release Metadata
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetPlatform {
    LinuxX86_64,
    WindowsX86_64,
    MacOsArm64,
    MacOsX86_64,
    AndroidArm64,
    Unsupported,
}

impl TargetPlatform {
    pub fn current() -> Self {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            Self::LinuxX86_64
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Self::WindowsX86_64
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Self::MacOsArm64
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        {
            Self::MacOsX86_64
        }
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        {
            Self::AndroidArm64
        }
        #[cfg(not(any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "macos", target_arch = "x86_64"),
            all(target_os = "android", target_arch = "aarch64"),
        )))]
        {
            Self::Unsupported
        }
    }

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::LinuxX86_64 => "Linux (x86_64)",
            Self::WindowsX86_64 => "Windows (x86_64)",
            Self::MacOsArm64 => "macOS (Apple Silicon)",
            Self::MacOsX86_64 => "macOS (Intel x86_64)",
            Self::AndroidArm64 => "Android (arm64-v8a)",
            Self::Unsupported => "기타 플랫폼",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::LinuxX86_64 => "Linux (x86_64)",
            Self::WindowsX86_64 => "Windows (x86_64)",
            Self::MacOsArm64 => "macOS (Apple Silicon)",
            Self::MacOsX86_64 => "macOS (Intel x86_64)",
            Self::AndroidArm64 => "Android (arm64-v8a)",
            Self::Unsupported => "Other Platform",
        }
    }

    pub fn supports_in_place_update(self) -> bool {
        match self {
            Self::LinuxX86_64 | Self::WindowsX86_64 | Self::MacOsArm64 | Self::MacOsX86_64 => true,
            Self::AndroidArm64 => has_install_apk_hook(),
            Self::Unsupported => false,
        }
    }

    /// Selects the primary archive asset for automatic self-update (or APK on Android).
    pub fn match_primary_asset(self, assets: &[ReleaseAsset]) -> Option<&ReleaseAsset> {
        match self {
            Self::LinuxX86_64 => assets
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("kthermo-linux-x86_64.tar.gz")),
            Self::WindowsX86_64 => assets
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("kthermo-windows-x86_64.zip")),
            Self::MacOsArm64 => assets
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("kthermo-macos-arm64.tar.gz")),
            Self::MacOsX86_64 => assets
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("kthermo-macos-x86_64.tar.gz")),
            Self::AndroidArm64 => assets.iter().find(|a| {
                let lower = a.name.to_ascii_lowercase();
                lower.starts_with("kthermo-") && lower.ends_with("-android-arm64.apk")
            }),
            Self::Unsupported => None,
        }
    }

    /// Selects an optional manual installer asset (`.dmg` on macOS, `-setup.exe` on Windows).
    pub fn match_manual_asset(self, assets: &[ReleaseAsset]) -> Option<&ReleaseAsset> {
        match self {
            Self::MacOsArm64 => assets
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("kthermo-macos-arm64.dmg")),
            Self::MacOsX86_64 => assets
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case("kthermo-macos-x86_64.dmg")),
            Self::WindowsX86_64 => assets.iter().find(|a| {
                a.name
                    .eq_ignore_ascii_case("kthermo-windows-x86_64-setup.exe")
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size: u64,
    pub content_type: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: SemVer,
    pub name: String,
    pub body: String,
    pub html_url: String,
    pub published_at: String,
    pub prerelease: bool,
    pub asset: Option<ReleaseAsset>,
    pub checksum_asset: Option<ReleaseAsset>,
    pub manual_asset: Option<ReleaseAsset>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub current_version: String,
    pub platform: TargetPlatform,
    pub latest: ReleaseInfo,
    pub update_available: bool,
    pub skipped: bool,
    pub checked_at_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateApplyReport {
    pub version: String,
    pub installed_dir: PathBuf,
    pub replaced_binaries: Vec<String>,
    pub checksum_verified: bool,
    pub sha256_hex: String,
    pub archive_path: Option<PathBuf>,
    pub needs_restart: bool,
    pub summary_ko: String,
    pub summary_en: String,
}

#[derive(Clone, Debug)]
pub struct UpdateProgress {
    pub progress_pct: Arc<AtomicU8>,
    pub bytes_downloaded: Arc<AtomicU64>,
    pub total_bytes: Arc<AtomicU64>,
    pub stage_text: Arc<Mutex<String>>,
    pub cancel_flag: Arc<AtomicBool>,
}

impl UpdateProgress {
    pub fn new(total_bytes: u64) -> Self {
        Self {
            progress_pct: Arc::new(AtomicU8::new(0)),
            bytes_downloaded: Arc::new(AtomicU64::new(0)),
            total_bytes: Arc::new(AtomicU64::new(total_bytes)),
            stage_text: Arc::new(Mutex::new("업데이트 준비 중...".to_string())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn set_stage(&self, pct: u8, text: impl Into<String>) {
        self.progress_pct
            .store(pct.min(100), AtomicOrdering::Relaxed);
        if let Ok(mut g) = self.stage_text.lock() {
            *g = text.into();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel_flag.load(AtomicOrdering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// Persistent Settings
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpdateSettings {
    pub auto_check_on_startup: bool,
    pub check_interval_hours: u64,
    pub include_prereleases: bool,
    pub skipped_version: Option<String>,
    pub last_checked_unix: u64,
    pub repo: String,
}

impl Default for UpdateSettings {
    fn default() -> Self {
        let repo = std::env::var("KTHERMO_UPDATE_REPO")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_GITHUB_REPO.to_string());
        Self {
            auto_check_on_startup: true,
            check_interval_hours: 12,
            include_prereleases: false,
            skipped_version: None,
            last_checked_unix: 0,
            repo,
        }
    }
}

impl UpdateSettings {
    pub fn should_auto_check(&self, now_unix: u64) -> bool {
        if !self.auto_check_on_startup {
            return false;
        }
        if std::env::var("KTHERMO_NO_AUTO_UPDATE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            return false;
        }
        if self.last_checked_unix > now_unix {
            // The clock was ahead at the last check; do not wait for that date to come around.
            return true;
        }
        let interval_secs = self.check_interval_hours.saturating_mul(3600);
        now_unix.saturating_sub(self.last_checked_unix) >= interval_secs
    }

    pub fn is_version_skipped(&self, version_str: &str) -> bool {
        self.skipped_version
            .as_deref()
            .map(|s| s.trim_start_matches(['v', 'V']) == version_str.trim_start_matches(['v', 'V']))
            .unwrap_or(false)
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn settings_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return PathBuf::from(appdata).join("kthermo").join("updater.json");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("kthermo")
                .join("updater.json");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("kthermo").join("updater.json");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".config")
            .join("kthermo")
            .join("updater.json");
    }
    std::env::temp_dir().join("kthermo_updater.json")
}

pub fn load_settings() -> UpdateSettings {
    let path = settings_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return UpdateSettings::default();
    };
    let mut cfg: UpdateSettings = serde_json::from_str(&raw).unwrap_or_default();
    if cfg.repo.trim().is_empty() || cfg.repo.trim().eq_ignore_ascii_case("knoxxr/KThermo") {
        cfg.repo = DEFAULT_GITHUB_REPO.to_string();
    }
    cfg
}

pub fn save_settings(settings: &UpdateSettings) -> Result<()> {
    let path = settings_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(settings)?;
    write_file_atomic(&path, json.as_bytes())
}

/// Writes through a sibling temp file + rename so a crash never leaves a truncated file behind.
fn write_file_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid file name: {}", path.display()))?;
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let result = fs::write(&tmp, contents).and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.with_context(|| format!("write {}", path.display()))
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256Hasher {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

/// Computes lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize_hex()
}

/// Streams a file through SHA-256 in 64 KiB chunks.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Parses standard `SHA256SUMS.txt` (`<hex>  <filename>` or `<hex> *<filename>`).
pub fn parse_sha256sums(text: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let Some(hash) = parts.next() else { continue };
        let Some(rest) = parts.next() else { continue };
        let hash_lower = hash.trim().to_ascii_lowercase();
        if hash_lower.len() != 64 || !hash_lower.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let fname = rest.trim().trim_start_matches('*');
        let base = Path::new(fname)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(fname);
        if !base.is_empty() {
            map.insert(base.to_string(), hash_lower);
        }
    }
    map
}

// ---------------------------------------------------------------------------
// GitHub Releases JSON Parsing
// ---------------------------------------------------------------------------

fn parse_release_value(v: &Value, platform: TargetPlatform) -> Result<ReleaseInfo> {
    let tag_name = v
        .get("tag_name")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("GitHub release JSON missing 'tag_name'"))?
        .to_string();
    let version = SemVer::parse(&tag_name)?;
    let name = v
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&tag_name)
        .to_string();
    let body = v
        .get("body")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let html_url = v
        .get("html_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let published_at = v
        .get("published_at")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let prerelease = v
        .get("prerelease")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut assets = Vec::new();
    if let Some(arr) = v.get("assets").and_then(Value::as_array) {
        for a in arr {
            let Some(aname) = a.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(url) = a.get("browser_download_url").and_then(Value::as_str) else {
                continue;
            };
            let size = a.get("size").and_then(Value::as_u64).unwrap_or(0);
            let content_type = a
                .get("content_type")
                .and_then(Value::as_str)
                .unwrap_or("application/octet-stream")
                .to_string();
            assets.push(ReleaseAsset {
                name: aname.to_string(),
                download_url: url.to_string(),
                size,
                content_type,
            });
        }
    }

    let asset = platform.match_primary_asset(&assets).cloned();
    let manual_asset = platform.match_manual_asset(&assets).cloned();
    let checksum_asset = assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
        .cloned();

    Ok(ReleaseInfo {
        tag_name,
        version,
        name,
        body,
        html_url,
        published_at,
        prerelease,
        asset,
        checksum_asset,
        manual_asset,
    })
}

/// Parses a single GitHub Release JSON object (`/releases/latest`).
pub fn parse_github_release_json(json_str: &str, platform: TargetPlatform) -> Result<ReleaseInfo> {
    let v: Value = serde_json::from_str(json_str).context("parse GitHub release JSON")?;
    if let Some(msg) = v.get("message").and_then(Value::as_str) {
        bail!("GitHub API error: {msg}");
    }
    parse_release_value(&v, platform)
}

/// Parses a GitHub Releases array JSON (`/releases?per_page=10`) selecting the highest eligible version.
pub fn parse_github_releases_list_json(
    json_str: &str,
    include_prereleases: bool,
    platform: TargetPlatform,
) -> Result<ReleaseInfo> {
    let v: Value = serde_json::from_str(json_str).context("parse GitHub releases list JSON")?;
    let arr = v
        .as_array()
        .ok_or_else(|| anyhow!("expected JSON array from GitHub /releases endpoint"))?;
    let mut best: Option<ReleaseInfo> = None;
    for item in arr {
        if item.get("draft").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        let is_pre = item
            .get("prerelease")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if is_pre && !include_prereleases {
            continue;
        }
        if let Ok(rel) = parse_release_value(item, platform) {
            let replace = match &best {
                None => true,
                Some(prev) => rel.version > prev.version,
            };
            if replace {
                best = Some(rel);
            }
        }
    }
    best.ok_or_else(|| anyhow!("no eligible GitHub release found"))
}

// ---------------------------------------------------------------------------
// Cross-Platform HTTPS Transport & URL Opener
// ---------------------------------------------------------------------------

fn validate_https_url(url: &str) -> Result<()> {
    let Some(rest) = url.strip_prefix("https://") else {
        bail!("refusing non-HTTPS URL: '{url}'");
    };
    if rest.is_empty() || rest.starts_with(['/', '?', '#']) {
        bail!("URL has no host");
    }
    // Printable ASCII only, minus everything RFC 3986 forbids or a shell could interpret
    // (PowerShell also accepts typographic quotes, hence no non-ASCII at all).
    if !url
        .bytes()
        .all(|b| b.is_ascii_graphic() && !b"\"'`;<>|^\\{}".contains(&b))
    {
        bail!("invalid characters in URL");
    }
    Ok(())
}

/// Release files may only come from GitHub itself; redirects stay on HTTPS (see [`curl_base_args`]).
fn validate_release_download_url(url: &str) -> Result<()> {
    validate_https_url(url)?;
    let authority = url["https://".len()..]
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if authority == "github.com"
        || authority == "api.github.com"
        || authority.ends_with(".githubusercontent.com")
    {
        return Ok(());
    }
    bail!("신뢰할 수 없는 다운로드 주소입니다 (GitHub 아님): '{authority}'")
}

/// `owner/repo` with GitHub's own character set, so the slug cannot alter the API path or query.
fn is_valid_repo_slug(repo: &str) -> bool {
    let ok = |part: &str| {
        !part.is_empty()
            && part.len() <= 100
            && part != "."
            && part != ".."
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    matches!(repo.split_once('/'), Some((o, r)) if ok(o) && ok(r))
}

/// Arguments shared by every curl call: fail on HTTP errors, never leave HTTPS (not even via a
/// redirect), no URL globbing, and a hard size cap.
fn curl_base_args(max_bytes: u64) -> Vec<String> {
    [
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "5",
        "--globoff",
        "--connect-timeout",
        "15",
        "--max-filesize",
    ]
    .iter()
    .map(|s| s.to_string())
    .chain([
        max_bytes.to_string(),
        "-H".to_string(),
        format!("User-Agent: KThermo/{CURRENT_VERSION}"),
    ])
    .collect()
}

fn http_get_string(url: &str) -> Result<String> {
    validate_https_url(url)?;

    if let Some(lock) = HTTP_GET_HOOK.get() {
        if let Ok(guard) = lock.lock() {
            if let Some(ref f) = *guard {
                return f(url).map_err(|e| anyhow!("{e}"));
            }
        }
    }

    let ua = format!("KThermo/{CURRENT_VERSION}");

    // 1. Try curl (present on macOS, Linux, Windows 10/11)
    let curl_cmd = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };
    if let Ok(out) = Command::new(curl_cmd)
        .args(curl_base_args(MAX_METADATA_BYTES))
        .args([
            "--max-time",
            "30",
            "-H",
            "Accept: application/vnd.github+json",
            url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
    {
        if out.status.success() {
            return String::from_utf8(out.stdout).context("decode UTF-8 response");
        }
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("HTTP 요청 실패 ({curl_cmd}): {}", err.trim());
    }

    // 2. Fallback: PowerShell on Windows or wget on Unix
    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "$ProgressPreference='SilentlyContinue'; (Invoke-WebRequest -UseBasicParsing -Headers @{{'User-Agent'='{ua}';'Accept'='application/vnd.github+json'}} -Uri '{url}').Content"
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .output()
            .context("spawn powershell for HTTPS GET")?;
        if out.status.success() {
            return String::from_utf8(out.stdout).context("decode UTF-8 response");
        }
        bail!(
            "PowerShell HTTP 요청 실패: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }

    #[cfg(not(target_os = "windows"))]
    {
        let out = Command::new("wget")
            .args([
                "-qO-",
                "--timeout=20",
                "--max-redirect=5",
                &format!("--user-agent={ua}"),
                "--header=Accept: application/vnd.github+json",
                url,
            ])
            .output()
            .context("neither curl nor wget is available for HTTPS requests")?;
        if out.status.success() {
            return String::from_utf8(out.stdout).context("decode UTF-8 response");
        }
        bail!(
            "wget HTTP 요청 실패: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
}

fn http_download_file(
    url: &str,
    dest: &Path,
    expected_bytes: u64,
    progress: Option<&UpdateProgress>,
) -> Result<()> {
    validate_release_download_url(url)?;
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let max_bytes = if expected_bytes > 0 {
        expected_bytes
    } else {
        MAX_ASSET_BYTES
    };
    let curl_cmd = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };

    let mut child = Command::new(curl_cmd)
        .args(curl_base_args(max_bytes))
        // Abort stalled transfers instead of capping total time, which cut off slow connections.
        .args(["--speed-limit", "1024", "--speed-time", "60"])
        .args(["--max-time", "7200", "-o"])
        .arg(dest)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {curl_cmd} for download"))?;

    loop {
        let on_disk = fs::metadata(dest).map(|m| m.len()).ok();
        if on_disk.is_some_and(|len| len > max_bytes) {
            // Servers that omit Content-Length bypass `--max-filesize` in older curl versions.
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(dest);
            bail!("다운로드가 예상 크기({max_bytes} B)를 초과하여 중단했습니다");
        }
        if let Some(p) = progress {
            if p.is_cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(dest);
                bail!("사용자가 업데이트 다운로드를 취소했습니다");
            }
            if let Some(cur) = on_disk {
                p.bytes_downloaded.store(cur, AtomicOrdering::Relaxed);
                if expected_bytes > 0 {
                    let pct = ((cur as f64 / expected_bytes as f64) * 75.0).clamp(2.0, 75.0) as u8;
                    p.set_stage(
                        pct,
                        format!(
                            "다운로드 중... {:.1} / {:.1} MB",
                            cur as f64 / 1_048_576.0,
                            expected_bytes as f64 / 1_048_576.0
                        ),
                    );
                } else {
                    p.set_stage(
                        35,
                        format!("다운로드 중... {:.1} MB", cur as f64 / 1_048_576.0),
                    );
                }
            }
        }
        match child.try_wait()? {
            Some(status) => {
                if status.success() {
                    return Ok(());
                }
                let mut err_msg = String::new();
                if let Some(mut stderr) = child.stderr.take() {
                    let _ = stderr.read_to_string(&mut err_msg);
                }
                let _ = fs::remove_file(dest);
                bail!("다운로드 실패 ({status}): {}", err_msg.trim());
            }
            None => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

/// Opens an HTTPS URL in the OS default browser (or Android `Intent.ACTION_VIEW`).
pub fn open_url_in_browser(url: &str) -> Result<()> {
    validate_https_url(url)?;

    if let Some(lock) = OPEN_URL_HOOK.get() {
        if let Ok(guard) = lock.lock() {
            if let Some(ref f) = *guard {
                return f(url).map_err(|e| anyhow!("{e}"));
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        // Not `cmd /C start`: cmd.exe would run whatever follows an `&` in the URL.
        Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", url])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("open URL on Windows")?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("open URL on macOS")?;
        Ok(())
    }

    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    {
        Command::new("xdg-open")
            .arg(url)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("open URL via xdg-open")?;
        Ok(())
    }

    #[cfg(target_os = "android")]
    {
        Err(anyhow!("Android URL opener hook is not registered"))
    }
}

/// Opens a local file or directory in the OS default viewer / file manager.
pub fn open_path_in_os(path: &std::path::Path) -> Result<()> {
    // Absolute, so a file name starting with `-` cannot be read as an option.
    let path = &std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // Quoted by hand: std only quotes arguments with spaces, so `R&D.html` would be split at
        // the `&` by cmd.exe. Windows file names cannot contain `"`.
        Command::new("cmd")
            .raw_arg(format!("/C start \"\" \"{}\"", path.display()))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("open path on Windows")?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("open path on macOS")?;
        Ok(())
    }

    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android")))]
    {
        Command::new("xdg-open")
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("open path via xdg-open")?;
        Ok(())
    }

    #[cfg(target_os = "android")]
    {
        let _ = path;
        Err(anyhow!("Android file viewer is not supported directly"))
    }
}

// ---------------------------------------------------------------------------
// Public Update Check API
// ---------------------------------------------------------------------------

/// Checks GitHub Releases for a newer KThermo version.
pub fn check_for_updates(settings: &UpdateSettings) -> Result<UpdateCheckResult> {
    let repo = settings.repo.trim();
    if !is_valid_repo_slug(repo) {
        bail!("invalid GitHub repository '{repo}'");
    }
    let platform = TargetPlatform::current();
    let latest = if settings.include_prereleases {
        let url = format!("https://api.github.com/repos/{repo}/releases?per_page=10");
        let raw = http_get_string(&url)?;
        parse_github_releases_list_json(&raw, true, platform)?
    } else {
        let url = format!("https://api.github.com/repos/{repo}/releases/latest");
        let raw = http_get_string(&url)?;
        parse_github_release_json(&raw, platform)?
    };

    let current = SemVer::current();
    let update_available = latest.version.is_newer_than(&current);
    let skipped = settings.is_version_skipped(&latest.tag_name);

    Ok(UpdateCheckResult {
        current_version: current.to_string(),
        platform,
        latest,
        update_available,
        skipped,
        checked_at_unix: now_unix_secs(),
    })
}

// ---------------------------------------------------------------------------
// Archive Extraction & Atomic Self-Replacement
// ---------------------------------------------------------------------------

/// Single-quotes `s` for PowerShell, which also treats typographic quotes as delimiters
/// (a user name such as `O'Brien` puts one into `%TEMP%`).
#[cfg(any(target_os = "windows", test))]
fn powershell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        if matches!(c, '\'' | '\u{2018}'..='\u{201B}') {
            out.push(c);
        }
        out.push(c);
    }
    out.push('\'');
    out
}

/// Freshly created private directory (0700 on Unix) that is removed again on drop.
///
/// The name is unpredictable and creation fails if it already exists, so another local user can
/// neither pre-create it nor swap the archive between checksum verification and extraction.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Result<Self> {
        use std::hash::{BuildHasher, Hasher};
        let base = std::env::temp_dir();
        for _ in 0..16 {
            let nonce = std::collections::hash_map::RandomState::new()
                .build_hasher()
                .finish();
            let dir = base.join(format!("kthermo-{tag}-{}-{nonce:016x}", std::process::id()));
            #[cfg(unix)]
            let created = {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new().mode(0o700).create(&dir)
            };
            #[cfg(not(unix))]
            let created = fs::create_dir(&dir);
            match created {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| format!("create {}", dir.display()));
                }
            }
        }
        bail!("임시 폴더를 만들 수 없습니다 ({})", base.display())
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn extract_archive(archive_path: &Path, extract_dir: &Path) -> Result<()> {
    fs::create_dir_all(extract_dir)?;
    let name_lower = archive_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if name_lower.ends_with(".tar.gz") || name_lower.ends_with(".tgz") {
        let status = Command::new("tar")
            .arg("-xzf")
            .arg(archive_path)
            .arg("-C")
            .arg(extract_dir)
            .status()
            .context("spawn tar to extract .tar.gz")?;
        if !status.success() {
            bail!("tar extraction failed with status {status}");
        }
        return Ok(());
    }

    if name_lower.ends_with(".zip") {
        // Windows 10/11 ships bsdtar (`tar.exe -xf`) which natively handles .zip;
        // fallback to PowerShell Expand-Archive or Unix `unzip`.
        #[cfg(target_os = "windows")]
        {
            if let Ok(status) = Command::new("tar.exe")
                .arg("-xf")
                .arg(archive_path)
                .arg("-C")
                .arg(extract_dir)
                .status()
            {
                if status.success() {
                    return Ok(());
                }
            }
            let status = Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    &format!(
                        "Expand-Archive -LiteralPath {} -DestinationPath {} -Force",
                        powershell_quote(&archive_path.display().to_string()),
                        powershell_quote(&extract_dir.display().to_string())
                    ),
                ])
                .status()
                .context("spawn PowerShell Expand-Archive")?;
            if !status.success() {
                bail!("ZIP extraction failed with status {status}");
            }
            return Ok(());
        }

        #[cfg(not(target_os = "windows"))]
        {
            let status = Command::new("unzip")
                .arg("-qo")
                .arg(archive_path)
                .arg("-d")
                .arg(extract_dir)
                .status()
                .context("spawn unzip to extract .zip")?;
            if !status.success() {
                bail!("unzip extraction failed with status {status}");
            }
            return Ok(());
        }
    }

    bail!("지원하지 않는 업데이트 아카이브 형식: {name_lower}");
}

/// Recursively collects allowlisted KThermo binaries inside `extract_dir` (max depth 2).
fn collect_extracted_binaries(extract_dir: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut found = BTreeMap::new();
    let mut dirs = vec![(extract_dir.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = dirs.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                // Security: never follow symlinks extracted from untrusted archives
                continue;
            }
            if ft.is_dir() && depth < 2 {
                dirs.push((path, depth + 1));
            } else if ft.is_file() {
                if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                    if ALLOWED_BINARIES.contains(&fname) {
                        found.insert(fname.to_string(), path);
                    }
                }
            }
        }
    }
    Ok(found)
}

#[cfg(unix)]
fn set_executable_permissions(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = fs::metadata(path)?.permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms)?;
    Ok(())
}

#[cfg(not(unix))]
fn set_executable_permissions(_path: &Path) -> Result<()> {
    Ok(())
}

/// Exclusive marker in the installation directory: keeps two updaters from interleaving and
/// tells [`cleanup_backups_in`] that present backups are still needed for a rollback.
struct UpdateLock(PathBuf);

impl UpdateLock {
    fn is_held(dir: &Path) -> bool {
        fs::metadata(dir.join(UPDATE_LOCK_NAME))
            .and_then(|m| m.modified())
            .is_ok_and(|t| {
                SystemTime::now()
                    .duration_since(t)
                    .is_ok_and(|age| age < UPDATE_LOCK_STALE)
            })
    }

    fn acquire(dir: &Path) -> Result<Self> {
        let path = dir.join(UPDATE_LOCK_NAME);
        if path.exists() && !Self::is_held(dir) {
            let _ = fs::remove_file(&path);
        }
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => Ok(Self(path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => bail!(
                "다른 KThermo 업데이트가 이미 진행 중입니다 ({})",
                path.display()
            ),
            Err(e) => Err(e).with_context(|| {
                format!(
                    "설치 폴더에 쓰기 권한이 없습니다 ({}). 관리자 권한으로 설치했거나 읽기 전용 경로입니다.",
                    dir.display()
                )
            }),
        }
    }
}

impl Drop for UpdateLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// One binary on its way into the installation directory.
struct PendingSwap {
    staged: PathBuf,
    dst: PathBuf,
    backup: PathBuf,
    /// `dst` existed and its previous content is in `backup`.
    backed_up: bool,
}

impl PendingSwap {
    /// Copies `src` next to `dst` without touching `dst` yet.
    fn stage(src: &Path, dst: &Path) -> Result<Self> {
        let file_name = dst
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid target binary name: {}", dst.display()))?;
        let staged = dst.with_file_name(format!(".{file_name}.new.{}", std::process::id()));

        let mut backup = dst.with_file_name(format!("{file_name}{BACKUP_SUFFIX}"));
        // A backup still executed by an old process cannot be deleted on Windows; use another name.
        let mut n = 0u32;
        while backup.exists() && fs::remove_file(&backup).is_err() && n < 100 {
            n += 1;
            backup = dst.with_file_name(format!("{file_name}~{n}{BACKUP_SUFFIX}"));
        }

        let swap = Self {
            staged,
            dst: dst.to_path_buf(),
            backup,
            backed_up: false,
        };
        let copy = || -> Result<()> {
            if fs::metadata(src)?.len() == 0 {
                bail!("업데이트 바이너리가 비어 있습니다: {}", src.display());
            }
            fs::copy(src, &swap.staged)?;
            set_executable_permissions(&swap.staged)?;
            // Flush before the rename: a crash must not leave an empty executable behind.
            File::options().write(true).open(&swap.staged)?.sync_all()?;
            Ok(())
        };
        if let Err(e) = copy() {
            let _ = fs::remove_file(&swap.staged);
            return Err(e).with_context(|| {
                format!(
                    "stage binary {} -> {}",
                    src.display(),
                    swap.staged.display()
                )
            });
        }
        Ok(swap)
    }

    fn commit(&mut self) -> Result<()> {
        if self.dst.is_dir() {
            bail!("교체 대상이 폴더입니다: {}", self.dst.display());
        }
        if self.dst.exists() {
            // Unix: keep `dst` in place (hard link / copy as backup) so the rename below replaces it
            // atomically. Windows: a running .exe cannot be overwritten, only renamed away.
            #[cfg(not(target_os = "windows"))]
            let saved = fs::hard_link(&self.dst, &self.backup)
                .or_else(|_| fs::copy(&self.dst, &self.backup).map(|_| ()));
            #[cfg(target_os = "windows")]
            let saved = fs::rename(&self.dst, &self.backup);
            saved.with_context(|| {
                format!(
                    "기존 바이너리 백업 실패 ({} -> {})",
                    self.dst.display(),
                    self.backup.display()
                )
            })?;
            self.backed_up = true;
        }
        fs::rename(&self.staged, &self.dst)
            .with_context(|| format!("바이너리 교체 실패 ({})", self.dst.display()))
    }

    fn roll_back(&self, committed: bool) {
        let _ = fs::remove_file(&self.staged);
        if self.backed_up {
            let _ = fs::rename(&self.backup, &self.dst);
        } else if committed {
            let _ = fs::remove_file(&self.dst);
        }
    }
}

/// Replaces every `(source, target)` pair or none: all files are staged first, then swapped, and
/// any failure restores the targets that were already replaced.
fn replace_binaries(jobs: &[(PathBuf, PathBuf)]) -> Result<()> {
    let mut swaps: Vec<PendingSwap> = Vec::with_capacity(jobs.len());
    for (src, dst) in jobs {
        match PendingSwap::stage(src, dst) {
            Ok(s) => swaps.push(s),
            Err(e) => {
                swaps.iter().for_each(|s| s.roll_back(false));
                return Err(e);
            }
        }
    }
    for i in 0..swaps.len() {
        if let Err(e) = swaps[i].commit() {
            for (k, s) in swaps.iter().enumerate().rev() {
                s.roll_back(k < i);
            }
            return Err(e);
        }
    }
    // On Windows the running exe is still mapped from the backup, so it stays until the next
    // startup (`cleanup_old_backups_near_current_exe`).
    #[cfg(not(target_os = "windows"))]
    for s in swaps.iter().filter(|s| s.backed_up) {
        let _ = fs::remove_file(&s.backup);
    }
    Ok(())
}

/// Chooses the archive member that corresponds to a (possibly renamed) running executable.
fn pick_archive_binary_for<'a>(
    current_name: &str,
    extracted: &'a BTreeMap<String, PathBuf>,
) -> Option<&'a PathBuf> {
    let cur = current_name.to_ascii_lowercase();
    extracted
        .iter()
        .filter(|(name, _)| {
            let stem = name.to_ascii_lowercase();
            cur.starts_with(stem.strip_suffix(".exe").unwrap_or(&stem))
        })
        .max_by_key(|(name, _)| name.len())
        .map(|(_, path)| path)
}

fn update_macos_info_plist_version(macos_dir: &Path, version: &str) {
    let plist = macos_dir.parent().map(|p| p.join("Info.plist"));
    let Some(plist_path) = plist else { return };
    let Ok(content) = fs::read_to_string(&plist_path) else {
        return;
    };
    // Only a well-formed version may be written into the plist XML
    let Ok(clean_ver) = SemVer::parse(version).map(|v| v.to_string()) else {
        return;
    };
    let mut out = String::with_capacity(content.len());
    let mut replace_next_string = false;
    for line in content.lines() {
        if replace_next_string && line.contains("<string>") && line.contains("</string>") {
            let indent = line.len() - line.trim_start().len();
            out.push_str(&" ".repeat(indent));
            out.push_str(&format!("<string>{clean_ver}</string>\n"));
            replace_next_string = false;
            continue;
        }
        if line.contains("<key>CFBundleShortVersionString</key>")
            || line.contains("<key>CFBundleVersion</key>")
        {
            if let (Some(s), Some(e)) = (line.find("<string>"), line.find("</string>")) {
                out.push_str(&line[..s + 8]);
                out.push_str(&clean_ver);
                out.push_str(&line[e..]);
                out.push('\n');
                continue;
            }
            replace_next_string = true;
        }
        out.push_str(line);
        out.push('\n');
    }
    let _ = write_file_atomic(&plist_path, out.as_bytes());
}

/// Verifies an archive against its published SHA-256, extracts allowlisted KThermo binaries,
/// and atomically replaces installed executables in `install_dir`.
///
/// `expected_sha256 = None` is refused: an archive that cannot be verified is never installed.
pub fn apply_update_from_archive(
    archive_path: &Path,
    install_dir: &Path,
    current_exe_name: Option<&str>,
    expected_sha256: Option<&str>,
    target_version: &str,
    is_macos_bundle: bool,
) -> Result<UpdateApplyReport> {
    let Some(expected) = expected_sha256.map(|e| e.trim().to_ascii_lowercase()) else {
        bail!("SHA-256 체크섬이 없어 업데이트 파일을 검증할 수 없습니다. 설치를 중단합니다.");
    };
    let actual_sha = sha256_file(archive_path)?;
    if actual_sha != expected {
        bail!(
            "SHA-256 무결성 검증 실패! 기대값={expected}, 실제값={actual_sha}. 업데이트를 중단합니다."
        );
    }

    let _lock = UpdateLock::acquire(install_dir)?;
    let extract_dir = ScratchDir::new("extract")?;
    extract_archive(archive_path, &extract_dir.0)?;
    let extracted = collect_extracted_binaries(&extract_dir.0)?;
    if extracted.is_empty() {
        bail!("압축 파일에서 KThermo 실행 바이너리를 찾지 못했습니다");
    }

    let mut jobs: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut replaced_binaries: Vec<String> = Vec::new();
    for (src_name, src_path) in &extracted {
        // Map `kthermo` -> `KThermo` when updating inside macOS `KThermo.app/Contents/MacOS`
        let dst_name: &str = if is_macos_bundle && src_name == "kthermo" {
            "KThermo"
        } else {
            src_name.as_str()
        };
        let dst_path = install_dir.join(dst_name);
        let is_current = current_exe_name.is_some_and(|cur| cur.eq_ignore_ascii_case(dst_name));
        if is_current || dst_path.exists() {
            jobs.push((src_path.clone(), dst_path));
            replaced_binaries.push(dst_name.to_string());
        }
    }

    // None matched an installed file (renamed executable): update it with the matching program
    if jobs.is_empty() {
        if let Some(cur) = current_exe_name {
            if let Some(src_path) = pick_archive_binary_for(cur, &extracted) {
                jobs.push((src_path.clone(), install_dir.join(cur)));
                replaced_binaries.push(cur.to_string());
            }
        }
    }
    if jobs.is_empty() {
        bail!("교체할 대상 바이너리를 찾지 못했습니다");
    }
    replace_binaries(&jobs)?;

    if is_macos_bundle {
        update_macos_info_plist_version(install_dir, target_version);
    }

    Ok(UpdateApplyReport {
        version: target_version.to_string(),
        installed_dir: install_dir.to_path_buf(),
        summary_ko: format!(
            "KThermo {} 업데이트 설치 완료 (SHA-256 무결성 검증 통과, 교체: {}). 앱을 재시작하면 새 버전이 적용됩니다.",
            target_version,
            replaced_binaries.join(", ")
        ),
        summary_en: format!(
            "Installed KThermo {} (SHA-256 verified, updated: {}). Restart to run the new version.",
            target_version,
            replaced_binaries.join(", ")
        ),
        replaced_binaries,
        checksum_verified: true,
        sha256_hex: actual_sha,
        archive_path: Some(archive_path.to_path_buf()),
        needs_restart: true,
    })
}

/// Looks up the published SHA-256 of `asset`. Every way of not getting exactly one digest is an
/// error: a blocked or incomplete `SHA256SUMS.txt` must not downgrade the update to "unverified".
fn require_expected_sha256(
    release: &ReleaseInfo,
    asset: &ReleaseAsset,
    fetch: impl Fn(&str) -> Result<String>,
) -> Result<String> {
    let sums = release.checksum_asset.as_ref().ok_or_else(|| {
        anyhow!(
            "릴리즈 {}에 SHA256SUMS.txt가 없어 무결성을 검증할 수 없습니다. 자동 설치를 중단합니다.",
            release.tag_name
        )
    })?;
    validate_release_download_url(&sums.download_url)?;
    let text = fetch(&sums.download_url)
        .context("SHA256SUMS.txt를 받지 못해 업데이트를 검증할 수 없습니다")?;
    let mut found: Option<String> = None;
    for line in text.lines() {
        if let Some(hash) = parse_sha256sums(line).remove(&asset.name) {
            if found.as_ref().is_some_and(|prev| *prev != hash) {
                bail!(
                    "SHA256SUMS.txt에 {}의 체크섬이 서로 다르게 두 번 있습니다",
                    asset.name
                );
            }
            found = Some(hash);
        }
    }
    found.ok_or_else(|| {
        anyhow!(
            "SHA256SUMS.txt에 {} 항목이 없습니다. 자동 설치를 중단합니다.",
            asset.name
        )
    })
}

/// Downloads the release asset for the current platform, verifies its SHA-256 against the
/// release's `SHA256SUMS.txt` (mandatory), and atomically replaces the installed binaries in place.
pub fn download_and_apply_update(
    release: &ReleaseInfo,
    progress: Option<&UpdateProgress>,
) -> Result<UpdateApplyReport> {
    let platform = TargetPlatform::current();
    if !platform.supports_in_place_update() {
        bail!(
            "{} 플랫폼에서는 인플레이스 자동 교체를 지원하지 않습니다. 릴리즈 페이지에서 설치 파일을 받아주세요.",
            platform.label_ko()
        );
    }

    let asset = release.asset.as_ref().ok_or_else(|| {
        anyhow!(
            "릴리즈 {}에 {}용 패키지가 없습니다",
            release.tag_name,
            platform.label_ko()
        )
    })?;

    if platform == TargetPlatform::AndroidArm64 {
        if let Some(p) = progress {
            p.total_bytes.store(asset.size, AtomicOrdering::Relaxed);
            p.set_stage(15, "SHA256SUMS.txt 무결성 정보 확인 중...");
        }
        validate_release_download_url(&asset.download_url)?;
        let expected_sha = require_expected_sha256(release, asset, http_get_string)?;
        if let Some(p) = progress {
            p.set_stage(
                45,
                format!(
                    "{} 다운로드 및 Android 업데이트 설치 준비 중...",
                    asset.name
                ),
            );
        }
        let hook_result = INSTALL_APK_HOOK
            .get()
            .and_then(|l| l.lock().ok())
            .and_then(|g| {
                g.as_ref()
                    .map(|f| f(&asset.download_url, Some(&expected_sha)))
            });
        match hook_result {
            Some(Ok(())) => {
                if let Some(p) = progress {
                    p.set_stage(100, "Android 시스템 업데이트 설치 창을 열었습니다");
                }
                return Ok(UpdateApplyReport {
                    version: release.tag_name.clone(),
                    installed_dir: PathBuf::new(),
                    replaced_binaries: vec![asset.name.clone()],
                    checksum_verified: true,
                    sha256_hex: expected_sha,
                    archive_path: None,
                    needs_restart: false,
                    summary_ko: format!(
                        "KThermo {} APK 검증 완료 — Android 시스템 업데이트 창에서 '업데이트'를 누르면 기존 데이터 그대로 덮어쓰기 설치됩니다.",
                        release.tag_name
                    ),
                    summary_en: format!(
                        "KThermo {} APK verified — tap Update in the Android installer prompt to upgrade in place while keeping your data.",
                        release.tag_name
                    ),
                });
            }
            Some(Err(e)) => bail!("{e}"),
            None => bail!("Android 네이티브 APK 설치 훅이 등록되지 않았습니다"),
        }
    }

    if let Some(p) = progress {
        p.total_bytes.store(asset.size, AtomicOrdering::Relaxed);
        p.set_stage(1, "SHA256SUMS.txt 무결성 정보 확인 중...");
    }
    let expected_sha = require_expected_sha256(release, asset, http_get_string)?;
    if let Some(p) = progress {
        p.set_stage(2, format!("{} 다운로드 시작...", asset.name));
    }

    // Removed again on every exit path, including errors and cancellation
    let stage_dir = ScratchDir::new("download")?;
    let file_name = Path::new(&asset.name)
        .file_name()
        .ok_or_else(|| anyhow!("invalid asset name '{}'", asset.name))?;
    let archive_path = stage_dir.0.join(file_name);

    http_download_file(&asset.download_url, &archive_path, asset.size, progress)?;

    if asset.size > 0 {
        let actual_size = fs::metadata(&archive_path)?.len();
        if actual_size != asset.size {
            bail!(
                "다운로드 크기 불일치 (기대={} B, 실제={} B)",
                asset.size,
                actual_size
            );
        }
    }
    if progress.is_some_and(|p| p.is_cancelled()) {
        bail!("사용자가 업데이트 다운로드를 취소했습니다");
    }

    if let Some(p) = progress {
        p.set_stage(88, "압축 해제 및 바이너리 원자적 교체 중...");
    }

    let current_exe = installed_exe_path().context("locate current executable")?;
    let current_exe = current_exe.canonicalize().unwrap_or(current_exe);
    let install_dir = current_exe
        .parent()
        .ok_or_else(|| anyhow!("cannot determine installation directory"))?
        .to_path_buf();
    let current_exe_name = current_exe
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    let is_macos_bundle = cfg!(target_os = "macos")
        && install_dir
            .to_string_lossy()
            .ends_with(".app/Contents/MacOS");

    let mut report = apply_update_from_archive(
        &archive_path,
        &install_dir,
        current_exe_name.as_deref(),
        Some(&expected_sha),
        &release.tag_name,
        is_macos_bundle,
    )?;

    // The downloaded archive is deleted together with `stage_dir`
    report.archive_path = None;

    if let Some(p) = progress {
        p.set_stage(100, "업데이트 설치 완료! 재시작 준비됨");
    }

    Ok(report)
}

/// Name of the binary a backup file belongs to (`kthermo~2.kthermo.bak` -> `kthermo`).
fn backup_original_name(name: &str) -> Option<&str> {
    let base = name.strip_suffix(BACKUP_SUFFIX)?;
    let original = match base.rsplit_once('~') {
        Some((n, k)) if !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()) => n,
        _ => base,
    };
    (!original.is_empty()).then_some(original)
}

/// Undoes what updating does to the path of a *running* executable: Linux reports the replaced
/// file as `kthermo (deleted)`, or under its backup name if that is what it was renamed to.
fn resolve_installed_exe(raw: &Path) -> PathBuf {
    let Some(name) = raw.file_name().and_then(|s| s.to_str()) else {
        return raw.to_path_buf();
    };
    let live = if raw.exists() {
        name
    } else {
        name.strip_suffix(" (deleted)").unwrap_or(name)
    };
    let live = backup_original_name(live).unwrap_or(live);
    let candidate = raw.with_file_name(live);
    if candidate.exists() {
        candidate
    } else {
        raw.to_path_buf()
    }
}

fn installed_exe_path() -> std::io::Result<PathBuf> {
    Ok(resolve_installed_exe(&std::env::current_exe()?))
}

/// Removes leftover `*.kthermo.bak` files next to the current executable from a prior update.
/// If an update was interrupted while the original was moved away, the backup is restored instead.
pub fn cleanup_old_backups_near_current_exe() {
    let Ok(exe) = installed_exe_path() else {
        return;
    };
    if let Some(dir) = exe.parent() {
        cleanup_backups_in(dir);
    }
}

fn cleanup_backups_in(dir: &Path) {
    if UpdateLock::is_held(dir) {
        return; // another process is updating right now and still needs its backups
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(original) = backup_original_name(name) {
            let original = dir.join(original);
            if original.exists() {
                let _ = fs::remove_file(&path);
            } else {
                let _ = fs::rename(&path, &original);
            }
        } else if let Some((binary, pid)) =
            name.strip_prefix('.').and_then(|n| n.rsplit_once(".new."))
        {
            if ALLOWED_BINARIES.contains(&binary) && pid.bytes().all(|b| b.is_ascii_digit()) {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

/// Spawns the newly updated executable so the user can restart seamlessly.
pub fn relaunch_current_executable() -> Result<()> {
    let exe = installed_exe_path().context("locate current executable for relaunch")?;
    let mut cmd = Command::new(&exe);
    // Preserve non-flag arguments only? Better: launch cleanly without stale one-shot flags.
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    cmd.spawn()
        .with_context(|| format!("relaunch {}", exe.display()))?;
    Ok(())
}

/// Helper to format byte size concisely (`8.8 MB`, `420 KB`).
pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parsing_and_ordering_follow_spec() {
        let v081 = SemVer::parse("v0.8.1").unwrap();
        let v082 = SemVer::parse("0.8.2").unwrap();
        let v082_rc1 = SemVer::parse("v0.8.2-rc.1").unwrap();
        let v082_rc2 = SemVer::parse("v0.8.2-rc.2").unwrap();
        let v100 = SemVer::parse("v1.0.0+build42").unwrap();

        assert!(v082.is_newer_than(&v081));
        assert!(v082_rc1.is_newer_than(&v081));
        assert!(v082_rc2.is_newer_than(&v082_rc1));
        assert!(v082.is_newer_than(&v082_rc2)); // stable > prerelease
        assert!(v100.is_newer_than(&v082));
        assert!(!v081.is_newer_than(&v081));
    }

    #[test]
    fn sha256_matches_nist_test_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn parse_github_release_matches_all_five_platforms_and_checksums() {
        let sample = r###"{
            "tag_name": "v0.9.0",
            "name": "KThermo v0.9.0",
            "body": "## What's New\n- Auto-update support",
            "html_url": "https://github.com/MinaryHub/KThermo/releases/tag/v0.9.0",
            "published_at": "2026-12-03T10:00:00Z",
            "prerelease": false,
            "assets": [
                {"name": "kthermo-linux-x86_64.tar.gz", "browser_download_url": "https://example.com/linux.tar.gz", "size": 34000000},
                {"name": "kthermo-windows-x86_64.zip", "browser_download_url": "https://example.com/win.zip", "size": 9000000},
                {"name": "kthermo-macos-arm64.tar.gz", "browser_download_url": "https://example.com/mac-arm.tar.gz", "size": 8100000},
                {"name": "kthermo-macos-arm64.dmg", "browser_download_url": "https://example.com/mac-arm.dmg", "size": 8900000},
                {"name": "kthermo-macos-x86_64.tar.gz", "browser_download_url": "https://example.com/mac-x64.tar.gz", "size": 8500000},
                {"name": "kthermo-0.9.0-android-arm64.apk", "browser_download_url": "https://example.com/app.apk", "size": 23000000},
                {"name": "SHA256SUMS.txt", "browser_download_url": "https://example.com/SHA256SUMS.txt", "size": 512}
            ]
        }"###;

        let r_linux = parse_github_release_json(sample, TargetPlatform::LinuxX86_64).unwrap();
        assert_eq!(r_linux.asset.unwrap().name, "kthermo-linux-x86_64.tar.gz");
        assert_eq!(r_linux.checksum_asset.unwrap().name, "SHA256SUMS.txt");

        let r_win = parse_github_release_json(sample, TargetPlatform::WindowsX86_64).unwrap();
        assert_eq!(r_win.asset.unwrap().name, "kthermo-windows-x86_64.zip");

        let r_mac = parse_github_release_json(sample, TargetPlatform::MacOsArm64).unwrap();
        assert_eq!(r_mac.asset.unwrap().name, "kthermo-macos-arm64.tar.gz");
        assert_eq!(r_mac.manual_asset.unwrap().name, "kthermo-macos-arm64.dmg");

        let r_android = parse_github_release_json(sample, TargetPlatform::AndroidArm64).unwrap();
        assert_eq!(
            r_android.asset.unwrap().name,
            "kthermo-0.9.0-android-arm64.apk"
        );
    }

    #[test]
    fn parse_sha256sums_handles_gnu_and_bsd_formats() {
        let txt = "\
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  kthermo-linux-x86_64.tar.gz
ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad *dist/kthermo-windows-x86_64.zip
";
        let m = parse_sha256sums(txt);
        assert_eq!(
            m.get("kthermo-linux-x86_64.tar.gz").map(String::as_str),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert_eq!(
            m.get("kthermo-windows-x86_64.zip").map(String::as_str),
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
    }

    #[cfg(unix)]
    #[test]
    fn atomic_archive_update_verifies_sha256_and_replaces_binaries() {
        let root = std::env::temp_dir().join(format!("kthermo-upd-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let install_dir = root.join("install");
        let pkg_root = root.join("pkg");
        let pkg_sub = pkg_root.join("kthermo-linux-x86_64");
        fs::create_dir_all(&install_dir).unwrap();
        fs::create_dir_all(&pkg_sub).unwrap();

        // Simulate existing v0.8.1 binaries
        fs::write(install_dir.join("kthermo"), b"old-gui-0.8.1").unwrap();
        fs::write(install_dir.join("kthermo-cli"), b"old-cli-0.8.1").unwrap();

        // Create simulated v0.8.2 release archive
        fs::write(pkg_sub.join("kthermo"), b"new-gui-0.8.2").unwrap();
        fs::write(pkg_sub.join("kthermo-cli"), b"new-cli-0.8.2").unwrap();
        fs::write(pkg_sub.join("untrusted_evil"), b"should-not-copy").unwrap();

        let archive_path = root.join("kthermo-linux-x86_64.tar.gz");
        let status = Command::new("tar")
            .arg("-C")
            .arg(&pkg_root)
            .arg("-czf")
            .arg(&archive_path)
            .arg("kthermo-linux-x86_64")
            .status()
            .unwrap();
        assert!(status.success());

        let good_sha = sha256_file(&archive_path).unwrap();

        // 1. Wrong SHA-256 must be rejected without touching installed files
        let bad_res = apply_update_from_archive(
            &archive_path,
            &install_dir,
            Some("kthermo"),
            Some("0000000000000000000000000000000000000000000000000000000000000000"),
            "v0.8.2",
            false,
        );
        assert!(bad_res.is_err());
        assert_eq!(
            fs::read(install_dir.join("kthermo")).unwrap(),
            b"old-gui-0.8.1"
        );

        // 2. Valid SHA-256 replaces allowlisted binaries atomically and ignores untrusted files
        let report = apply_update_from_archive(
            &archive_path,
            &install_dir,
            Some("kthermo"),
            Some(&good_sha),
            "v0.8.2",
            false,
        )
        .unwrap();
        assert!(report.checksum_verified);
        assert!(report.replaced_binaries.contains(&"kthermo".to_string()));
        assert!(report
            .replaced_binaries
            .contains(&"kthermo-cli".to_string()));
        assert_eq!(
            fs::read(install_dir.join("kthermo")).unwrap(),
            b"new-gui-0.8.2"
        );
        assert_eq!(
            fs::read(install_dir.join("kthermo-cli")).unwrap(),
            b"new-cli-0.8.2"
        );
        assert!(!install_dir.join("untrusted_evil").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sha256_padding_boundaries_and_long_message_match_reference() {
        let msg = |n: usize| -> Vec<u8> { (0..n).map(|i| ((i * 7 + 3) % 256) as u8).collect() };
        // Reference digests from an independent implementation (Python hashlib).
        for (n, want) in [
            (
                55usize,
                "e7313d333c272e639f790978283f9eb392e843d0f29b7016828bb1daa4aac70b",
            ),
            (
                56usize,
                "4324d65f3c103567f5589c710bc08f8523f929a9272e3af36fc968e52abc6c27",
            ),
            (
                57usize,
                "35df609437dcfea3279283ab79fd554e2bf78f8f7ae2de532d8ee300b09e8f73",
            ),
            (
                63usize,
                "81c80242132f230c3bd41b3e63bbcff16107339549214a99614ff26664625055",
            ),
            (
                64usize,
                "39e3d7b6b5d075d37d053ad89b24b41bef4f3c29760c84447cab3f3be1882241",
            ),
            (
                65usize,
                "aacca6ff74fdbb296d165a45cecfa04e5127bc008770fbbdd48006f2d2fae95e",
            ),
            (
                119usize,
                "9ce7368e4daf32341631b492e80359dc9f594b48453cd0dd5bf0b19279cc177e",
            ),
            (
                120usize,
                "7836b787757e95e58b3ca5aec90b1b004e8deba1e50e9675af9cabf1a13a04b5",
            ),
            (
                1000usize,
                "1e9bc38cbf860b9ec31918b065f9b52476c549a782e0e7990bed8ce3868d2371",
            ),
        ] {
            assert_eq!(sha256_bytes(&msg(n)), want, "one-shot length {n}");
            // Streaming in odd-sized chunks must agree with one-shot hashing
            for step in [1usize, 3, 63, 64, 65] {
                let mut h = Sha256Hasher::new();
                for c in msg(n).chunks(step) {
                    h.update(c);
                }
                assert_eq!(h.finalize_hex(), want, "length {n}, chunk {step}");
            }
        }
        // FIPS 180-4 / NIST CAVP long vectors
        assert_eq!(
            sha256_bytes(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
        assert_eq!(
            sha256_bytes(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    fn release_with_checksum(checksum: Option<&str>) -> ReleaseInfo {
        let mk = |name: &str| ReleaseAsset {
            name: name.into(),
            download_url: format!(
                "https://github.com/MinaryHub/KThermo/releases/download/v9.9.9/{name}"
            ),
            size: 10,
            content_type: "application/octet-stream".into(),
        };
        ReleaseInfo {
            tag_name: "v9.9.9".into(),
            version: SemVer::parse("v9.9.9").unwrap(),
            name: "KThermo".into(),
            body: String::new(),
            html_url: String::new(),
            published_at: String::new(),
            prerelease: false,
            asset: Some(mk("kthermo-linux-x86_64.tar.gz")),
            checksum_asset: checksum.map(mk),
            manual_asset: None,
        }
    }

    #[test]
    fn missing_or_unavailable_checksum_blocks_the_update() {
        let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let rel = release_with_checksum(Some("SHA256SUMS.txt"));
        let asset = rel.asset.clone().unwrap();

        // Download of SHA256SUMS.txt fails (blocked / offline)
        assert!(require_expected_sha256(&rel, &asset, |_| Err(anyhow!("HTTP 503"))).is_err());
        // SHA256SUMS.txt exists but does not list this asset
        assert!(
            require_expected_sha256(&rel, &asset, |_| Ok(format!("{good}  other.zip\n"))).is_err()
        );
        // The release publishes no SHA256SUMS.txt at all
        let bare = release_with_checksum(None);
        assert!(require_expected_sha256(&bare, &asset, |_| Ok(String::new())).is_err());
        // Listed twice with different digests: ambiguous, must not pick one
        assert!(require_expected_sha256(&rel, &asset, |_| Ok(format!(
            "{good}  {n}\n{}  {n}\n",
            "0".repeat(64),
            n = asset.name
        )))
        .is_err());
        // Happy path
        assert_eq!(
            require_expected_sha256(&rel, &asset, |_| Ok(format!("{good}  {}\n", asset.name)))
                .unwrap(),
            good
        );
    }

    #[test]
    fn download_urls_are_restricted_to_github_over_https() {
        for ok in [
            "https://github.com/MinaryHub/KThermo/releases/download/v1/kthermo.zip",
            "https://objects.githubusercontent.com/x?a=1&b=2",
            "https://release-assets.githubusercontent.com/x",
        ] {
            assert!(validate_release_download_url(ok).is_ok(), "{ok}");
        }
        for bad in [
            "http://github.com/x",
            "https://evil.example/x",
            "https://github.com.evil.example/x",
            "https://evilgithubusercontent.com/x",
            "https://github.com@evil.example/x",
            "https://github.com:8443/x",
            "https://github.com\\@evil.example/x",
            "https:///x",
        ] {
            assert!(validate_release_download_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn shell_metacharacters_in_urls_are_rejected() {
        for bad in [
            "https://github.com/a|calc.exe",
            "https://github.com/a>b",
            "https://github.com/a<b",
            "https://github.com/a^b",
            "https://github.com/a b",
            "https://github.com/a\nb",
            "https://github.com/a'b",
            // PowerShell treats U+2019 as a closing single quote
            "https://github.com/a\u{2019};calc",
        ] {
            assert!(validate_https_url(bad).is_err(), "{bad:?}");
        }
        assert!(validate_https_url("https://github.com/a?x=1&y=%20").is_ok());
    }

    #[test]
    fn curl_arguments_pin_https_across_redirects_and_cap_size() {
        let args = curl_base_args(1234);
        let has = |a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert!(has("--proto", "=https"));
        assert!(has("--proto-redir", "=https"));
        assert!(has("--max-filesize", "1234"));
        assert!(args.iter().any(|a| a == "--globoff"));
    }

    #[test]
    fn malformed_version_tags_are_rejected() {
        for bad in [
            "",
            "v",
            "latest",
            "1.2.3.4",
            "1.2.3-",
            "1.2.3-rc..1",
            "1.2.3-../../../../home/user",
            "1.2.3-a/b",
            "1.2.3+a/b",
            "1.-2.3",
            "vv1.2.3",
        ] {
            assert!(SemVer::parse(bad).is_err(), "{bad:?} must be rejected");
        }
        assert_eq!(SemVer::parse(" V2.1 ").unwrap().to_string(), "2.1.0");
        assert_eq!(
            SemVer::parse("1.0.0+build-7").unwrap().to_string(),
            "1.0.0",
            "hyphen inside build metadata is not a prerelease"
        );
    }

    #[test]
    fn semver_prerelease_chain_from_spec_section_11() {
        let chain = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            // numeric identifiers beyond u64 are still numeric (lower than alphanumeric)
            "1.0.0-beta.99999999999999999999999",
            "1.0.0-beta.x",
            "1.0.0-rc.1",
            "1.0.0",
        ];
        for w in chain.windows(2) {
            let (a, b) = (SemVer::parse(w[0]).unwrap(), SemVer::parse(w[1]).unwrap());
            assert!(b.is_newer_than(&a), "{} > {}", w[1], w[0]);
            assert!(!a.is_newer_than(&b));
        }
    }

    #[test]
    fn repo_slug_must_be_a_plain_owner_and_name() {
        assert!(is_valid_repo_slug("MinaryHub/KThermo"));
        for bad in [
            "", "a", "a/b/c", "a/b?x", "a/..", "../b", "a b/c", "a/b#", "/b", "a/",
        ] {
            assert!(!is_valid_repo_slug(bad), "{bad:?}");
        }
    }

    #[test]
    fn settings_from_older_versions_keep_user_choices() {
        // A file written before `include_prereleases`/`repo` existed must not reset everything
        let cfg: UpdateSettings =
            serde_json::from_str(r#"{"auto_check_on_startup": false, "skipped_version": "1.2.0"}"#)
                .unwrap();
        assert!(!cfg.auto_check_on_startup);
        assert_eq!(cfg.skipped_version.as_deref(), Some("1.2.0"));

        // A clock that was ahead must not disable update checks until that date arrives again
        let s = UpdateSettings {
            last_checked_unix: 4_000_000_000,
            ..UpdateSettings::default()
        };
        assert!(s.should_auto_check(1_800_000_000));
    }

    fn unique_test_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("kthermo-upd-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn failed_swap_rolls_back_every_binary_already_replaced() {
        let root = unique_test_dir("rollback");
        let (src, dst) = (root.join("src"), root.join("dst"));
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        fs::write(src.join("kthermo"), b"new-gui").unwrap();
        fs::write(src.join("kthermo-cli"), b"new-cli").unwrap();
        fs::write(dst.join("kthermo"), b"old-gui").unwrap();
        // A non-empty directory in the way makes the second swap fail
        fs::create_dir_all(dst.join("kthermo-cli").join("x")).unwrap();

        let jobs = vec![
            (src.join("kthermo"), dst.join("kthermo")),
            (src.join("kthermo-cli"), dst.join("kthermo-cli")),
        ];
        assert!(replace_binaries(&jobs).is_err());
        assert_eq!(fs::read(dst.join("kthermo")).unwrap(), b"old-gui");
        let mut left: Vec<String> = fs::read_dir(&dst)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        left.sort();
        assert_eq!(left, ["kthermo", "kthermo-cli"], "no staging/backup litter");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn startup_cleanup_restores_a_binary_lost_mid_update() {
        let dir = unique_test_dir("cleanup");
        // Crash between "rename old -> backup" and "rename new -> target": only the backup is left
        fs::write(dir.join(format!("kthermo{BACKUP_SUFFIX}")), b"old-gui").unwrap();
        // Normal leftover from a finished update
        fs::write(dir.join("kthermo-cli"), b"new-cli").unwrap();
        fs::write(dir.join(format!("kthermo-cli{BACKUP_SUFFIX}")), b"old-cli").unwrap();
        fs::write(dir.join(".kthermo.new.4242"), b"half-copied").unwrap();
        fs::write(dir.join("notes.txt"), b"user file").unwrap();

        cleanup_backups_in(&dir);
        assert_eq!(fs::read(dir.join("kthermo")).unwrap(), b"old-gui");
        assert_eq!(fs::read(dir.join("kthermo-cli")).unwrap(), b"new-cli");
        assert!(!dir.join(format!("kthermo-cli{BACKUP_SUFFIX}")).exists());
        assert!(!dir.join(".kthermo.new.4242").exists());
        assert!(dir.join("notes.txt").exists());

        // While another process holds the update lock nothing may be touched
        fs::write(dir.join(format!("kthermo-cli{BACKUP_SUFFIX}")), b"old-cli").unwrap();
        let lock = UpdateLock::acquire(&dir).unwrap();
        assert!(UpdateLock::acquire(&dir).is_err(), "second updater refused");
        cleanup_backups_in(&dir);
        assert!(dir.join(format!("kthermo-cli{BACKUP_SUFFIX}")).exists());
        drop(lock);
        cleanup_backups_in(&dir);
        assert!(!dir.join(format!("kthermo-cli{BACKUP_SUFFIX}")).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn running_executable_is_found_again_after_being_replaced() {
        let dir = unique_test_dir("relaunch");
        let exe = dir.join("kthermo");
        fs::copy("/bin/sh", &exe).unwrap();
        let mut child = Command::new(&exe)
            .args(["-c", "read x"])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let new = dir.join("payload");
        fs::write(&new, b"#!/bin/sh\n").unwrap();
        replace_binaries(&[(new, exe.clone())]).unwrap();

        // What std::env::current_exe() would now report inside the running process
        let seen = fs::read_link(format!("/proc/{}/exe", child.id())).unwrap();
        assert!(
            !seen.exists(),
            "kernel reports a stale path: {}",
            seen.display()
        );
        assert_eq!(resolve_installed_exe(&seen), exe);
        drop(child.stdin.take());
        let _ = child.wait();

        // Path left behind by updaters that rename the running binary to the backup name
        let old_style = dir.join(format!("kthermo{BACKUP_SUFFIX} (deleted)"));
        assert_eq!(resolve_installed_exe(&old_style), exe);
        assert_eq!(resolve_installed_exe(&exe), exe);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn archives_without_checksum_or_with_traversal_never_reach_the_install_dir() {
        let root = unique_test_dir("traversal");
        let (install, pkg) = (root.join("install"), root.join("pkg"));
        fs::create_dir_all(&install).unwrap();
        fs::create_dir_all(pkg.join("p")).unwrap();
        fs::write(install.join("kthermo"), b"old").unwrap();
        fs::write(pkg.join("p").join("kthermo"), b"new").unwrap();
        fs::write(root.join("escape"), b"evil").unwrap();
        // A symlink posing as the binary must not be followed
        std::os::unix::fs::symlink("/etc/passwd", pkg.join("p").join("kthermo-cli")).unwrap();
        fs::write(install.join("kthermo-cli"), b"old-cli").unwrap();
        let archive = root.join("a.tar.gz");
        assert!(Command::new("tar")
            .args(["-P", "-czf"])
            .arg(&archive)
            .arg("-C")
            .arg(&pkg)
            .args(["p", "../escape"])
            .status()
            .unwrap()
            .success());

        let err = apply_update_from_archive(&archive, &install, Some("kthermo"), None, "v9", false);
        assert!(err.is_err(), "unverified archive must be refused");
        assert_eq!(fs::read(install.join("kthermo")).unwrap(), b"old");

        let sha = sha256_file(&archive).unwrap();
        let _ = apply_update_from_archive(
            &archive,
            &install,
            Some("kthermo"),
            Some(&sha),
            // Hostile tag: must not influence where files are extracted or deleted
            "v1.0.0-../../../../../../../../tmp/kthermo-evil",
            false,
        );
        assert_eq!(fs::read(install.join("kthermo-cli")).unwrap(), b"old-cli");
        assert!(!install.join("escape").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn powershell_paths_cannot_break_out_of_the_quotes() {
        assert_eq!(powershell_quote("C:\\O'Brien"), "'C:\\O''Brien'");
        assert_eq!(powershell_quote("a\u{2019};b"), "'a\u{2019}\u{2019};b'");
    }

    #[test]
    fn renamed_executable_is_updated_with_the_matching_program() {
        let mut found = BTreeMap::new();
        for n in ["kthermo", "kthermo-cli", "kthermo-mcp"] {
            found.insert(n.to_string(), PathBuf::from(n));
        }
        let pick =
            |cur: &str| pick_archive_binary_for(cur, &found).map(|p| p.display().to_string());
        assert_eq!(pick("KThermo").as_deref(), Some("kthermo"));
        assert_eq!(pick("kthermo-1.3.0").as_deref(), Some("kthermo"));
        assert_eq!(pick("kthermo-cli-1.3.0").as_deref(), Some("kthermo-cli"));
        assert_eq!(pick("kthermo-mcp_old").as_deref(), Some("kthermo-mcp"));
        assert_eq!(pick("some-host-app"), None);
    }
}
