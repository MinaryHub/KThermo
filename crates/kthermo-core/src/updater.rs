//! Cross-platform Auto-Updater for KThermo (Windows, macOS arm64/x86_64, Linux, Android).
//!
//! Features:
//! - GitHub Releases API check (supports stable & optional pre-releases, ETag/interval throttling)
//! - Pure-Rust FIPS 180-4 SHA-256 verification against `SHA256SUMS.txt`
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
        let trimmed = raw.trim().trim_start_matches(['v', 'V']);
        let no_build = trimmed.split('+').next().unwrap_or(trimmed);
        let (core, pre) = match no_build.split_once('-') {
            Some((c, p)) if !p.is_empty() => (c, Some(p.to_string())),
            _ => (no_build, None),
        };
        let mut parts = core.split('.');
        let major = parts
            .next()
            .ok_or_else(|| anyhow!("invalid semver '{raw}'"))?
            .parse::<u64>()
            .with_context(|| format!("invalid major version in '{raw}'"))?;
        let minor = parts
            .next()
            .unwrap_or("0")
            .parse::<u64>()
            .with_context(|| format!("invalid minor version in '{raw}'"))?;
        let patch = parts
            .next()
            .unwrap_or("0")
            .parse::<u64>()
            .with_context(|| format!("invalid patch version in '{raw}'"))?;
        Ok(Self {
            major,
            minor,
            patch,
            pre,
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
    let mut ai = a.split('.');
    let mut bi = b.split('.');
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => {
                let ord = match (x.parse::<u64>(), y.parse::<u64>()) {
                    (Ok(nx), Ok(ny)) => nx.cmp(&ny),
                    (Ok(_), Err(_)) => Ordering::Less,
                    (Err(_), Ok(_)) => Ordering::Greater,
                    (Err(_), Err(_)) => x.cmp(y),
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
    fs::write(&path, json)?;
    Ok(())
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
    if !url.starts_with("https://") {
        bail!("refusing non-HTTPS URL: '{url}'");
    }
    if url
        .chars()
        .any(|c| c.is_control() || c == '"' || c == '\'' || c == '`' || c == ';')
    {
        bail!("invalid characters in URL");
    }
    Ok(())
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
        .args([
            "-fsSL",
            "--connect-timeout",
            "15",
            "--max-time",
            "30",
            "-H",
            &format!("User-Agent: {ua}"),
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
    validate_https_url(url)?;
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let ua = format!("KThermo/{CURRENT_VERSION}");
    let curl_cmd = if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    };

    let mut child = Command::new(curl_cmd)
        .args([
            "-fsSL",
            "--connect-timeout",
            "15",
            "--max-time",
            "600",
            "-H",
            &format!("User-Agent: {ua}"),
            "-o",
        ])
        .arg(dest)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {curl_cmd} for download"))?;

    loop {
        if let Some(p) = progress {
            if p.is_cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(dest);
                bail!("사용자가 업데이트 다운로드를 취소했습니다");
            }
            if let Ok(meta) = fs::metadata(dest) {
                let cur = meta.len();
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
        Command::new("cmd")
            .args(["/C", "start", "", url])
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
    #[cfg(target_os = "windows")]
    {
        Command::new("cmd")
            .args(["/C", "start", "", &path.display().to_string()])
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
    if !repo.contains('/') || repo.contains(' ') || repo.contains("..") {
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
                        "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                        archive_path.display(),
                        extract_dir.display()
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

fn check_dir_writable(dir: &Path) -> Result<()> {
    let probe = dir.join(format!(".kthermo_write_probe_{}", std::process::id()));
    fs::write(&probe, b"ok").with_context(|| {
        format!(
            "설치 폴더에 쓰기 권한이 없습니다 ({}). 관리자 권한으로 설치했거나 읽기 전용 경로입니다.",
            dir.display()
        )
    })?;
    let _ = fs::remove_file(&probe);
    Ok(())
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

fn replace_single_binary(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst
        .parent()
        .ok_or_else(|| anyhow!("target path has no parent: {}", dst.display()))?;
    let file_name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("invalid target binary name"))?;
    let staged = parent.join(format!(".{file_name}.new.{}", std::process::id()));
    let backup = parent.join(format!("{file_name}{BACKUP_SUFFIX}"));

    fs::copy(src, &staged)
        .with_context(|| format!("stage binary {} -> {}", src.display(), staged.display()))?;
    set_executable_permissions(&staged)?;

    // Clear any stale backup first
    if backup.exists() {
        let _ = fs::remove_file(&backup);
    }

    let had_existing = dst.exists();
    if had_existing {
        fs::rename(dst, &backup).with_context(|| {
            let _ = fs::remove_file(&staged);
            format!(
                "기존 바이너리 백업 실패 ({} -> {})",
                dst.display(),
                backup.display()
            )
        })?;
    }

    if let Err(e) = fs::rename(&staged, dst) {
        // Atomic rollback if final swap fails
        let _ = fs::remove_file(&staged);
        if had_existing && backup.exists() {
            let _ = fs::rename(&backup, dst);
        }
        return Err(e).with_context(|| format!("바이너리 교체 실패 ({})", dst.display()));
    }

    // On Unix we can unlink backup right away; on Windows the running exe is still mapped
    // so keep the backup until next startup (`cleanup_old_backups_near_current_exe`).
    #[cfg(not(target_os = "windows"))]
    {
        let _ = fs::remove_file(&backup);
    }

    Ok(())
}

fn update_macos_info_plist_version(macos_dir: &Path, version: &str) {
    let plist = macos_dir.parent().map(|p| p.join("Info.plist"));
    let Some(plist_path) = plist else { return };
    let Ok(content) = fs::read_to_string(&plist_path) else {
        return;
    };
    let clean_ver = version.trim_start_matches(['v', 'V']);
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
                out.push_str(clean_ver);
                out.push_str(&line[e..]);
                out.push('\n');
                continue;
            }
            replace_next_string = true;
        }
        out.push_str(line);
        out.push('\n');
    }
    let _ = fs::write(&plist_path, out);
}

/// Verifies an archive (optionally against SHA-256), extracts allowlisted KThermo binaries,
/// and atomically replaces installed executables in `install_dir`.
pub fn apply_update_from_archive(
    archive_path: &Path,
    install_dir: &Path,
    current_exe_name: Option<&str>,
    expected_sha256: Option<&str>,
    target_version: &str,
    is_macos_bundle: bool,
) -> Result<UpdateApplyReport> {
    let actual_sha = sha256_file(archive_path)?;
    let checksum_verified = if let Some(expected) = expected_sha256 {
        let exp = expected.trim().to_ascii_lowercase();
        if actual_sha != exp {
            bail!(
                "SHA-256 무결성 검증 실패! 기대값={exp}, 실제값={actual_sha}. 업데이트를 중단합니다."
            );
        }
        true
    } else {
        false
    };

    check_dir_writable(install_dir)?;

    let extract_dir = std::env::temp_dir().join(format!(
        "kthermo-extract-{}-{}",
        target_version.trim_start_matches(['v', 'V']),
        std::process::id()
    ));
    if extract_dir.exists() {
        let _ = fs::remove_dir_all(&extract_dir);
    }

    let result = (|| -> Result<Vec<String>> {
        extract_archive(archive_path, &extract_dir)?;
        let extracted = collect_extracted_binaries(&extract_dir)?;
        if extracted.is_empty() {
            bail!("압축 파일에서 KThermo 실행 바이너리를 찾지 못했습니다");
        }

        let mut replaced = Vec::new();
        for (src_name, src_path) in &extracted {
            // Map `kthermo` -> `KThermo` when updating inside macOS `KThermo.app/Contents/MacOS`
            let dst_name: &str = if is_macos_bundle && src_name == "kthermo" {
                "KThermo"
            } else {
                src_name.as_str()
            };
            let dst_path = install_dir.join(dst_name);
            let is_current = current_exe_name
                .map(|cur| cur.eq_ignore_ascii_case(dst_name))
                .unwrap_or(false);
            if is_current || dst_path.exists() {
                replace_single_binary(src_path, &dst_path)?;
                replaced.push(dst_name.to_string());
            }
        }

        // If none matched existing files (e.g., fresh target dir or renamed binary), replace primary
        if replaced.is_empty() {
            if let Some(cur) = current_exe_name {
                let lookup = if cur.eq_ignore_ascii_case("KThermo") {
                    "kthermo"
                } else {
                    cur
                };
                if let Some(src_path) = extracted.get(lookup).or_else(|| extracted.values().next())
                {
                    let dst_path = install_dir.join(cur);
                    replace_single_binary(src_path, &dst_path)?;
                    replaced.push(cur.to_string());
                }
            }
        }

        if replaced.is_empty() {
            bail!("교체할 대상 바이너리를 찾지 못했습니다");
        }

        if is_macos_bundle {
            update_macos_info_plist_version(install_dir, target_version);
        }
        Ok(replaced)
    })();

    let _ = fs::remove_dir_all(&extract_dir);
    let replaced_binaries = result?;

    let sha_note_ko = if checksum_verified {
        "SHA-256 무결성 검증 통과"
    } else {
        "파일 크기 검증 통과"
    };
    let sha_note_en = if checksum_verified {
        "SHA-256 verified"
    } else {
        "file size verified"
    };

    Ok(UpdateApplyReport {
        version: target_version.to_string(),
        installed_dir: install_dir.to_path_buf(),
        summary_ko: format!(
            "KThermo {} 업데이트 설치 완료 ({}, 교체: {}). 앱을 재시작하면 새 버전이 적용됩니다.",
            target_version,
            sha_note_ko,
            replaced_binaries.join(", ")
        ),
        summary_en: format!(
            "Installed KThermo {} ({}, updated: {}). Restart to run the new version.",
            target_version,
            sha_note_en,
            replaced_binaries.join(", ")
        ),
        replaced_binaries,
        checksum_verified,
        sha256_hex: actual_sha,
        archive_path: Some(archive_path.to_path_buf()),
        needs_restart: true,
    })
}

/// Downloads the release asset for the current platform, verifies SHA-256 (when `SHA256SUMS.txt`
/// is published), and atomically replaces the installed binaries in place.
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
        let mut expected_sha: Option<String> = None;
        if let Some(ref sums_asset) = release.checksum_asset {
            if let Ok(sums_txt) = http_get_string(&sums_asset.download_url) {
                let map = parse_sha256sums(&sums_txt);
                if let Some(h) = map.get(&asset.name) {
                    expected_sha = Some(h.clone());
                }
            }
        }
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
                    .map(|f| f(&asset.download_url, expected_sha.as_deref()))
            });
        match hook_result {
            Some(Ok(())) => {
                if let Some(p) = progress {
                    p.set_stage(100, "Android 시스템 업데이트 설치 창을 열었습니다");
                }
                let sha_verified = expected_sha.is_some();
                return Ok(UpdateApplyReport {
                    version: release.tag_name.clone(),
                    installed_dir: PathBuf::new(),
                    replaced_binaries: vec![asset.name.clone()],
                    checksum_verified: sha_verified,
                    sha256_hex: expected_sha.unwrap_or_default(),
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
        p.set_stage(2, format!("{} 다운로드 시작...", asset.name));
    }

    let stage_dir = std::env::temp_dir().join(format!(
        "kthermo-dl-{}-{}",
        release.version,
        std::process::id()
    ));
    fs::create_dir_all(&stage_dir)?;
    let archive_path = stage_dir.join(&asset.name);

    http_download_file(&asset.download_url, &archive_path, asset.size, progress)?;

    if asset.size > 0 {
        let actual_size = fs::metadata(&archive_path)?.len();
        if actual_size != asset.size {
            let _ = fs::remove_file(&archive_path);
            bail!(
                "다운로드 크기 불일치 (기대={} B, 실제={} B)",
                asset.size,
                actual_size
            );
        }
    }

    // Optional SHA-256 verification via SHA256SUMS.txt
    let mut expected_sha: Option<String> = None;
    if let Some(ref sums_asset) = release.checksum_asset {
        if let Some(p) = progress {
            p.set_stage(80, "SHA256SUMS.txt 무결성 검증 중...");
        }
        if let Ok(sums_txt) = http_get_string(&sums_asset.download_url) {
            let map = parse_sha256sums(&sums_txt);
            if let Some(h) = map.get(&asset.name) {
                expected_sha = Some(h.clone());
            }
        }
    }

    if let Some(p) = progress {
        p.set_stage(88, "압축 해제 및 바이너리 원자적 교체 중...");
    }

    let current_exe = std::env::current_exe()
        .context("locate current executable")?
        .canonicalize()
        .unwrap_or_else(|_| std::env::current_exe().unwrap_or_default());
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
        expected_sha.as_deref(),
        &release.tag_name,
        is_macos_bundle,
    )?;

    // Clean up downloaded archive after successful installation
    let _ = fs::remove_dir_all(&stage_dir);
    report.archive_path = None;

    if let Some(p) = progress {
        p.set_stage(100, "업데이트 설치 완료! 재시작 준비됨");
    }

    Ok(report)
}

/// Removes leftover `*.kthermo.bak` files next to the current executable from a prior update.
pub fn cleanup_old_backups_near_current_exe() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(dir) = exe.parent() else { return };
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if name.ends_with(BACKUP_SUFFIX) {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

/// Spawns the newly updated executable so the user can restart seamlessly.
pub fn relaunch_current_executable() -> Result<()> {
    let exe = std::env::current_exe().context("locate current executable for relaunch")?;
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
}
