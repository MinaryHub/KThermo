//! 1-Click MCP Registration for AI Assistants (Claude Desktop, Claude Code, Cursor, VS Code, Gemini CLI, Codex CLI).
//! Safely adds `"kthermo"` alongside `"kreate"` without overwriting any existing MCP server entries.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use kthermo_core::project::write_file_atomic;

use crate::config_edit::{
    json_server_command, set_json_server, set_toml_server, toml_server_command,
};

const SERVER: &str = "kthermo";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiClientApp {
    ClaudeDesktop,
    ClaudeCode,
    Cursor,
    VsCode,
    GeminiCli,
    CodexCli,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectStatus {
    Absent,
    Ready,
    Connected,
}

impl AiClientApp {
    pub const ALL: [AiClientApp; 6] = [
        Self::ClaudeDesktop,
        Self::ClaudeCode,
        Self::Cursor,
        Self::VsCode,
        Self::GeminiCli,
        Self::CodexCli,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::ClaudeDesktop => "Claude Desktop",
            Self::ClaudeCode => "Claude Code",
            Self::Cursor => "Cursor",
            Self::VsCode => "VS Code",
            Self::GeminiCli => "Gemini CLI",
            Self::CodexCli => "Codex CLI",
        }
    }

    pub fn config_paths(self) -> Option<(PathBuf, PathBuf)> {
        let home =
            PathBuf::from(std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?);
        let support = if cfg!(target_os = "macos") {
            home.join("Library/Application Support")
        } else if cfg!(windows) {
            PathBuf::from(std::env::var_os("APPDATA")?)
        } else {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| home.join(".config"))
        };
        Some(match self {
            Self::ClaudeDesktop => {
                let d = support.join("Claude");
                (d.join("claude_desktop_config.json"), d)
            }
            Self::ClaudeCode => (home.join(".claude.json"), home.join(".claude")),
            Self::Cursor => {
                let d = home.join(".cursor");
                (d.join("mcp.json"), d)
            }
            Self::VsCode => {
                let d = support.join("Code").join("User");
                (d.join("mcp.json"), d)
            }
            Self::GeminiCli => {
                let d = home.join(".gemini");
                (d.join("settings.json"), d)
            }
            Self::CodexCli => {
                let d = home.join(".codex");
                (d.join("config.toml"), d)
            }
        })
    }

    pub fn status(self, mcp_bin: &Path) -> ConnectStatus {
        // The settings page asks for every program on every frame, and `~/.claude.json` can be
        // megabytes long: read a file again only after it has changed.
        type Seen = (PathBuf, PathBuf, Option<(SystemTime, u64)>, ConnectStatus);
        static CACHE: Mutex<Vec<Seen>> = Mutex::new(Vec::new());

        let Some((file, dir)) = self.config_paths() else {
            return ConnectStatus::Absent;
        };
        let stamp = std::fs::metadata(&file)
            .ok()
            .and_then(|m| Some((m.modified().ok()?, m.len())));
        if stamp.is_none() {
            return self.status_at(&file, &dir, mcp_bin);
        }
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(seen) = cache.iter().find(|s| s.0 == file && s.1 == mcp_bin) {
            if seen.2 == stamp {
                return seen.3;
            }
        }
        let status = self.status_at(&file, &dir, mcp_bin);
        cache.retain(|s| s.0 != file);
        cache.push((file, mcp_bin.to_path_buf(), stamp, status));
        status
    }

    fn status_at(self, file: &Path, dir: &Path, mcp_bin: &Path) -> ConnectStatus {
        if !dir.is_dir() && !file.is_file() {
            return ConnectStatus::Absent;
        }
        let text = std::fs::read_to_string(file).unwrap_or_default();
        let command = match self.json_section() {
            None => toml_server_command(&text, SERVER),
            Some(section) => json_server_command(&text, section, SERVER),
        };
        if command.is_some() && command.as_deref() == mcp_bin.to_str() {
            ConnectStatus::Connected
        } else {
            ConnectStatus::Ready
        }
    }

    /// Object that lists the MCP servers; `None` for Codex, which uses TOML.
    fn json_section(self) -> Option<&'static str> {
        match self {
            Self::CodexCli => None,
            Self::VsCode => Some("servers"),
            _ => Some("mcpServers"),
        }
    }

    pub fn register(self, mcp_bin: &Path) -> Result<String, String> {
        if !mcp_bin.is_file() {
            return Err(format!(
                "kthermo-mcp 실행 파일이 없어 등록하지 않았습니다 / Not registered, kthermo-mcp was not found: {}",
                mcp_bin.display()
            ));
        }
        let (file, dir) = self
            .config_paths()
            .ok_or("홈 디렉토리를 찾을 수 없습니다 / Home directory not found")?;
        self.register_at(&file, &dir, mcp_bin)
    }

    fn register_at(self, file: &Path, dir: &Path, mcp_bin: &Path) -> Result<String, String> {
        let unchanged = |what: &str, e: &dyn std::fmt::Display| {
            format!(
                "{what} (변경하지 않음 / left unchanged): {} - {e}",
                file.display()
            )
        };
        let cmd = mcp_bin
            .to_str()
            .ok_or("kthermo-mcp 경로를 문자로 표현할 수 없습니다 / The path of kthermo-mcp is not valid Unicode")?;
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        // Only a file that does not exist counts as empty. Anything unreadable holds settings.
        let old = match std::fs::read(file) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => {
                return Err(unchanged(
                    "설정 파일을 읽을 수 없습니다 / Cannot read settings",
                    &e,
                ))
            }
        };
        let text = std::str::from_utf8(old.as_deref().unwrap_or_default())
            .map_err(|e| unchanged("설정 파일이 UTF-8이 아닙니다 / Settings are not UTF-8", &e))?;

        let new = match self.json_section() {
            None => set_toml_server(text, SERVER, cmd)?,
            Some(section) => set_json_server(text, section, SERVER, cmd, self == Self::VsCode)?,
        };
        if old.as_deref() != Some(new.as_bytes()) {
            if old.is_some() {
                let mut backup = file.as_os_str().to_owned();
                backup.push(".kthermo-backup");
                std::fs::copy(file, &backup).map_err(|e| {
                    unchanged("백업을 만들 수 없습니다 / Cannot create a backup", &e)
                })?;
            }
            // The other program may be running and save its settings at any moment.
            if std::fs::read(file).ok() != old {
                return Err(unchanged(
                    "다른 프로그램이 설정을 바꾸고 있습니다. 다시 시도하세요 / Settings changed meanwhile, try again",
                    &self.name(),
                ));
            }
            write_file_atomic(file, new.as_bytes())
                .map_err(|e| unchanged("설정을 저장할 수 없습니다 / Cannot save settings", &e))?;
        }
        Ok(format!(
            "{}에 kthermo-mcp가 등록되었습니다 ({})",
            self.name(),
            file.display()
        ))
    }
}

/// Finds `kthermo-mcp` (or `kthermo-mcp.exe`) beside the running `kthermo` executable.
pub fn locate_sibling_mcp_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let name = if cfg!(windows) {
        "kthermo-mcp.exe"
    } else {
        "kthermo-mcp"
    };
    Some(dir.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const BIN: &str = "/opt/kthermo/kthermo-mcp";

    struct Folder(PathBuf);
    impl Folder {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("kthermo-ai-connect-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn file(&self, contents: impl AsRef<[u8]>) -> PathBuf {
            let f = self.0.join("config");
            std::fs::write(&f, contents).unwrap();
            f
        }
    }
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn register(app: AiClientApp, name: &str, old: &str) -> Result<String, String> {
        let dir = Folder::new(name);
        let file = dir.file(old);
        app.register_at(&file, &dir.0, Path::new(BIN))?;
        assert_eq!(
            app.status_at(&file, &dir.0, Path::new(BIN)),
            ConnectStatus::Connected
        );
        Ok(std::fs::read_to_string(&file).unwrap())
    }

    #[test]
    fn a_config_that_cannot_be_read_is_never_overwritten() {
        let dir = Folder::new("unreadable");
        // UTF-16, as written by `>` in Windows PowerShell; and one stray Latin-1 byte.
        let utf16: Vec<u8> = "\u{feff}{\"mcpServers\":{\"other\":{}}}"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        for bytes in [utf16, b"{\"name\":\"Andr\xe9\"}".to_vec()] {
            for app in [AiClientApp::ClaudeDesktop, AiClientApp::CodexCli] {
                let file = dir.file(&bytes);
                assert!(app.register_at(&file, &dir.0, Path::new(BIN)).is_err());
                assert_eq!(std::fs::read(&file).unwrap(), bytes, "{app:?}");
            }
        }
        for broken in [
            "{\"mcpServers\": {",
            "[]",
            "{\"mcpServers\": 3}",
            "{} trailing",
        ] {
            let file = dir.file(broken);
            assert!(AiClientApp::Cursor
                .register_at(&file, &dir.0, Path::new(BIN))
                .is_err());
            assert_eq!(std::fs::read_to_string(&file).unwrap(), broken);
        }
    }

    #[test]
    fn json_settings_keep_their_order_layout_and_numbers() {
        let old = "{\r\n    \"zeta\": 123456789012345678901234567890,\r\n    \"mcpServers\": {\r\n        \"kreate\": { \"command\": \"k\", \"args\": [\"{\", \"\\\"}\"] }\r\n    },\r\n    \"alpha\": 1e2\r\n}\r\n";
        let new = register(AiClientApp::ClaudeDesktop, "layout", old).unwrap();
        for kept in [
            "    \"zeta\": 123456789012345678901234567890,\r\n",
            "\"kreate\": { \"command\": \"k\", \"args\": [\"{\", \"\\\"}\"] }\r\n    },\r\n    \"alpha\": 1e2\r\n}\r\n",
        ] {
            assert!(new.contains(kept), "{kept:?} lost from {new}");
        }
        let v: Value = serde_json::from_str(&new).unwrap();
        assert_eq!(v["mcpServers"]["kthermo"]["command"], BIN);
        assert!(
            !new.replace("\r\n", "").contains('\n'),
            "mixed line endings"
        );
        // Registering again changes nothing.
        assert_eq!(
            register(AiClientApp::ClaudeDesktop, "again", &new).unwrap(),
            new
        );
    }

    #[test]
    fn comments_and_trailing_commas_survive() {
        let old = "{\n  // my servers, \"mcpServers\": {}\n  \"servers\": {\n    /* { */ \"a\": {\"command\": \"http://x\"}, // keep\n  },\n}\n";
        let new = register(AiClientApp::VsCode, "comments", old).unwrap();
        assert!(new.contains("// my servers, \"mcpServers\": {}\n"));
        assert!(new.contains("/* { */ \"a\": {\"command\": \"http://x\"}, // keep\n  },\n}\n"));
        assert!(new.contains("\"type\": \"stdio\""));
    }

    #[test]
    fn an_existing_entry_keeps_the_settings_the_user_added() {
        let old = r#"{"mcpServers": {"kthermo": {"command": "/old/kthermo-mcp", "args": ["-x"], "env": {"A": "1"}, "timeout": 90}, "b": {}}}"#;
        let new = register(AiClientApp::GeminiCli, "entry", old).unwrap();
        let v: Value = serde_json::from_str(&new).unwrap();
        assert_eq!(
            v["mcpServers"],
            json!({"kthermo": {"command": BIN, "args": [], "env": {"A": "1"}, "timeout": 90}, "b": {}})
        );
    }

    #[test]
    fn empty_and_minimal_json_files_are_filled_in() {
        for (i, old) in [
            "",
            " \n",
            "{}",
            "{ }",
            "\u{feff}{}",
            "{\"a\":1}",
            "{\"mcpServers\":{}}",
        ]
        .into_iter()
        .enumerate()
        {
            let new = register(AiClientApp::ClaudeCode, &format!("min{i}"), old).unwrap();
            let v: Value = serde_json::from_str(new.trim_start_matches('\u{feff}')).unwrap();
            assert_eq!(v["mcpServers"]["kthermo"]["command"], BIN, "{old:?}");
            assert_eq!(v["a"].is_null(), !old.contains('a'), "{old:?}");
        }
    }

    #[test]
    fn toml_edits_only_the_kthermo_table() {
        let old = "# [mcp_servers.kthermo] is documented below\nmodel = \"o\"\nnotes = \"\"\"\n[mcp_servers.kthermo]\ncommand = 'inside a string'\n\"\"\"\n\n[mcp_servers.\"kthermo\"] # mine\ncommand = \"/old\"\nargs = [\n  \"-x\", # [note]\n]\nstartup_timeout_sec = 40\n\n[mcp_servers.kthermo.env]\nA = \"1\"\n\n[profiles.x]\ncommand = \"stay\"\n";
        let new = register(AiClientApp::CodexCli, "toml", old).unwrap();
        let expected = old
            .replace("command = \"/old\"", &format!("command = \"{BIN}\""))
            .replace("args = [\n  \"-x\", # [note]\n]", "args = []");
        assert_eq!(new, expected);

        let new = register(AiClientApp::CodexCli, "toml-append", "model = \"o\"").unwrap();
        assert_eq!(
            new,
            format!("model = \"o\"\n\n[mcp_servers.kthermo]\ncommand = \"{BIN}\"\nargs = []\n")
        );
    }

    #[test]
    fn toml_that_would_become_a_duplicate_table_is_left_alone() {
        for old in [
            "mcp_servers = { other = { command = \"x\" } }\n",
            "mcp_servers.kthermo.command = \"x\"\n",
            "[mcp_servers]\nkthermo = { command = \"x\" }\n",
            "text = \"\"\"never closed\n",
        ] {
            let dir = Folder::new("toml-dup");
            let file = dir.file(old);
            let result = AiClientApp::CodexCli.register_at(&file, &dir.0, Path::new(BIN));
            assert!(result.is_err(), "{old}");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), old);
        }
    }

    #[test]
    fn a_windows_path_is_recognised_as_connected() {
        let bin = Path::new(r"C:\Program Files\KThermo\kthermo-mcp.exe");
        for app in AiClientApp::ALL {
            let dir = Folder::new("windows");
            let file = dir.0.join("config");
            app.register_at(&file, &dir.0, bin).unwrap();
            assert_eq!(
                app.status_at(&file, &dir.0, bin),
                ConnectStatus::Connected,
                "{app:?}"
            );
            assert_eq!(
                app.status_at(&file, &dir.0, Path::new(r"C:\other.exe")),
                ConnectStatus::Ready
            );
        }
    }

    #[test]
    fn the_previous_config_is_kept_as_a_backup() {
        let dir = Folder::new("backup");
        let file = dir.file("{\"a\": 1}");
        AiClientApp::Cursor
            .register_at(&file, &dir.0, Path::new(BIN))
            .unwrap();
        let backup = dir.0.join("config.kthermo-backup");
        assert_eq!(std::fs::read_to_string(&backup).unwrap(), "{\"a\": 1}");
        // Nothing left to change: neither the config nor the backup is touched again.
        AiClientApp::Cursor
            .register_at(&file, &dir.0, Path::new(BIN))
            .unwrap();
        assert_eq!(std::fs::read_to_string(&backup).unwrap(), "{\"a\": 1}");
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn links_and_private_permissions_are_kept() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Folder::new("link");
        let real = dir.file("{}");
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o600)).unwrap();
        let link = dir.0.join("link.json");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        AiClientApp::Cursor
            .register_at(&link, &dir.0, Path::new(BIN))
            .unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert!(std::fs::read_to_string(&real).unwrap().contains(BIN));
        for entry in std::fs::read_dir(&dir.0).unwrap() {
            let mode = std::fs::metadata(entry.unwrap().path())
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o077, 0);
        }
    }
}
