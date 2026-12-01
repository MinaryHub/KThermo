//! KThermo's own authenticated local TCP socket bridge (`~/.config/kthermo/bridge.json`
//! or `%APPDATA%\KThermo\bridge.json`), allowing `kthermo-mcp` to inspect and drive a live
//! running `KThermo` GUI window (with automatic fallback to headless solver when closed).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

const ANSWER_TIMEOUT: Duration = Duration::from_secs(90);
const MAX_LINE: u64 = 16 * 1024 * 1024;

pub struct BridgeRequest {
    pub method: String,
    pub params: Value,
    reply: Sender<Result<Value, String>>,
}

impl BridgeRequest {
    pub fn answer(self, result: Result<Value, String>) {
        let _ = self.reply.send(result);
    }
}

pub struct KThermoBridgeServer {
    requests: Receiver<BridgeRequest>,
    info: PathBuf,
    pid_info: Option<PathBuf>,
    pub port: u16,
}

impl KThermoBridgeServer {
    pub fn pending(&self) -> Vec<BridgeRequest> {
        self.requests.try_iter().collect()
    }
}

impl Drop for KThermoBridgeServer {
    fn drop(&mut self) {
        if let Some(p) = &self.pid_info {
            let _ = std::fs::remove_file(p);
        }
        let mine = std::fs::read_to_string(&self.info)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| v.get("pid").and_then(Value::as_u64))
            .is_none_or(|pid| pid == u64::from(std::process::id()));
        if mine {
            let _ = std::fs::remove_file(&self.info);
        }
    }
}

pub fn kthermo_config_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("APPDATA").map(|b| Path::new(&b).join("KThermo"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(|b| Path::new(&b).join("kthermo"))
            .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config/kthermo")))
    }
}

pub fn kthermo_bridge_info_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("KTHERMO_BRIDGE_FILE") {
        if !explicit.trim().is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    kthermo_config_dir().map(|d| d.join("bridge.json"))
}

fn new_token() -> std::io::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes)
        .map_err(|e| std::io::Error::other(format!("randomness error: {e}")))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn write_owner_only(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let _ = std::fs::remove_file(path);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(contents)?;
    file.flush()
}

pub fn start_local_bridge(
    info: &Path,
    wake: impl Fn() + Send + Sync + 'static,
) -> std::io::Result<KThermoBridgeServer> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    let token = new_token()?;
    let payload = json!({
        "port": port,
        "token": token,
        "pid": std::process::id(),
    })
    .to_string();
    write_owner_only(info, payload.as_bytes())?;

    let pid_info = info.parent().map(|d| {
        d.join("bridges")
            .join(format!("{}.json", std::process::id()))
    });
    if let Some(ref p) = pid_info {
        let _ = write_owner_only(p, payload.as_bytes());
    }

    let (tx, rx) = mpsc::channel();
    let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(wake);
    std::thread::Builder::new()
        .name("kthermo-bridge".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let (tx, wake, token) = (tx.clone(), wake.clone(), token.clone());
                let _ = std::thread::Builder::new()
                    .name("kthermo-bridge-conn".into())
                    .spawn(move || serve(stream, &token, &tx, &*wake));
            }
        })?;

    Ok(KThermoBridgeServer {
        requests: rx,
        info: info.to_path_buf(),
        pid_info,
        port,
    })
}

fn same_secret(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn serve(
    stream: TcpStream,
    token: &str,
    tx: &Sender<BridgeRequest>,
    wake: &(dyn Fn() + Send + Sync),
) {
    let Ok(mut out) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    loop {
        let mut line = String::new();
        match (&mut reader).take(MAX_LINE + 1).read_line(&mut line) {
            Ok(0) | Err(_) => return,
            Ok(n) if n as u64 > MAX_LINE => return,
            Ok(_) => {}
        }
        if line.trim().is_empty() {
            continue;
        }
        let ans = handle_line(&line, token, tx, wake);
        let msg = match ans {
            Ok(v) => json!({ "ok": v }),
            Err(e) => json!({ "error": e }),
        };
        if writeln!(out, "{msg}").and_then(|_| out.flush()).is_err() {
            return;
        }
    }
}

fn handle_line(
    line: &str,
    token: &str,
    tx: &Sender<BridgeRequest>,
    wake: &(dyn Fn() + Send + Sync),
) -> Result<Value, String> {
    let req: Value = serde_json::from_str(line).map_err(|e| format!("invalid JSON: {e}"))?;
    let given = req.get("token").and_then(Value::as_str).unwrap_or("");
    if !same_secret(given.as_bytes(), token.as_bytes()) {
        return Err("wrong or missing token".into());
    }
    let method = req
        .get("method")
        .and_then(Value::as_str)
        .ok_or("missing method")?
        .to_string();
    let params = req.get("params").cloned().unwrap_or(Value::Null);
    let (reply, rx) = mpsc::channel();
    tx.send(BridgeRequest {
        method,
        params,
        reply,
    })
    .map_err(|_| "KThermo is closing".to_string())?;
    wake();
    rx.recv_timeout(ANSWER_TIMEOUT)
        .map_err(|_| "KThermo GUI timed out".to_string())?
}

/// Calls a running `KThermo` GUI window if `bridge.json` is active; returns `None` if GUI is not open.
pub fn try_call_live_kthermo_gui(method: &str, params: &Value) -> Option<Result<Value, String>> {
    let info_path = kthermo_bridge_info_path()?;
    let text = std::fs::read_to_string(&info_path).ok()?;
    let info: Value = serde_json::from_str(&text).ok()?;
    let port = info.get("port")?.as_u64()? as u16;
    let token = info.get("token")?.as_str()?;

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let req = json!({
        "token": token,
        "method": method,
        "params": params,
    });
    if writeln!(stream, "{req}")
        .and_then(|_| stream.flush())
        .is_err()
    {
        return None;
    }
    let mut line = String::new();
    let mut reader = BufReader::new(stream);
    if reader.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let resp: Value = serde_json::from_str(&line).ok()?;
    if let Some(ok) = resp.get("ok") {
        Some(Ok(ok.clone()))
    } else {
        resp.get("error")
            .and_then(Value::as_str)
            .map(|err| Err(err.to_string()))
    }
}
