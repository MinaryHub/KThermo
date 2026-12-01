//! 1-Click MCP Registration for AI Assistants (Claude Desktop, Claude Code, Cursor, VS Code, Gemini CLI, Codex CLI).
//! Safely adds `"kthermo"` alongside `"kreate"` without overwriting any existing MCP server entries.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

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
        let Some((file, dir)) = self.config_paths() else {
            return ConnectStatus::Absent;
        };
        if !dir.is_dir() && !file.is_file() {
            return ConnectStatus::Absent;
        }
        let text = std::fs::read_to_string(&file).unwrap_or_default();
        let wanted = mcp_bin.to_string_lossy();
        if self == Self::CodexCli {
            if text.contains("[mcp_servers.kthermo]") && text.contains(&*wanted) {
                return ConnectStatus::Connected;
            }
            return ConnectStatus::Ready;
        }
        let key = if self == Self::VsCode {
            "servers"
        } else {
            "mcpServers"
        };
        if let Ok(val) = serde_json::from_str::<Value>(&text) {
            if val[key]["kthermo"]["command"].as_str() == Some(&*wanted) {
                return ConnectStatus::Connected;
            }
        }
        ConnectStatus::Ready
    }

    pub fn register(self, mcp_bin: &Path) -> Result<String, String> {
        let (file, dir) = self
            .config_paths()
            .ok_or("홈 디렉토리를 찾을 수 없습니다")?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let old = std::fs::read_to_string(&file).unwrap_or_default();
        let cmd = mcp_bin.to_string_lossy().into_owned();

        let new_text = if self == Self::CodexCli {
            let escaped = cmd.replace('\\', "\\\\").replace('"', "\\\"");
            let block = format!("[mcp_servers.kthermo]\ncommand = \"{escaped}\"\nargs = []\n");
            if old.trim().is_empty() {
                block
            } else if let Some(idx) = old.find("[mcp_servers.kthermo]") {
                let rest = &old[idx + "[mcp_servers.kthermo]".len()..];
                let end = rest
                    .find("\n[")
                    .map(|i| idx + "[mcp_servers.kthermo]".len() + i + 1)
                    .unwrap_or(old.len());
                format!("{}{}{}", &old[..idx], block, &old[end..])
            } else {
                format!("{}\n\n{block}", old.trim_end())
            }
        } else {
            let mut root: Value = if old.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&old)
                    .map_err(|e| format!("기존 설정 JSON 파싱 오류 (보존됨): {e}"))?
            };
            let obj = root
                .as_object_mut()
                .ok_or("설정 루트가 JSON 오브젝트가 아닙니다")?;
            let (key, entry) = if self == Self::VsCode {
                (
                    "servers",
                    json!({ "type": "stdio", "command": cmd, "args": [] }),
                )
            } else {
                ("mcpServers", json!({ "command": cmd, "args": [] }))
            };
            let servers = obj
                .entry(key)
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .ok_or("mcpServers 항목이 오브젝트가 아닙니다")?;
            servers.insert("kthermo".into(), entry);
            serde_json::to_string_pretty(&root).map_err(|e| e.to_string())?
        };

        std::fs::write(&file, new_text).map_err(|e| e.to_string())?;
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
