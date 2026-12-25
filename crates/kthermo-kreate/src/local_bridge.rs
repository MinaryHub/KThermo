//! KThermo's own authenticated local TCP socket bridge (`~/.config/kthermo/bridge.json`
//! or `%APPDATA%\KThermo\bridge.json`), allowing `kthermo-mcp` to inspect and drive a live
//! running `KThermo` GUI window (with automatic fallback to headless solver when closed).

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const ANSWER_TIMEOUT: Duration = Duration::from_secs(90);
/// How long an AI client waits for the window; a minimised window may not answer at all.
const CALL_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_LINE: u64 = 16 * 1024 * 1024;
/// Largest answer accepted from the window (a PNG screenshot in base64).
const MAX_REPLY: u64 = 256 * 1024 * 1024;
/// Every program on this computer can connect. Without the token it is only listened to briefly.
const AUTH_TIMEOUT: Duration = if cfg!(test) {
    Duration::from_millis(500)
} else {
    Duration::from_secs(10)
};
const MAX_CONNECTIONS: usize = 64;
const WRONG_TOKEN: &str = "wrong or missing token";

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
            .is_some_and(|pid| pid == u64::from(std::process::id()));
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

pub(crate) fn new_token() -> std::io::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes)
        .map_err(|e| std::io::Error::other(format!("randomness error: {e}")))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Writes a file that only the current user can read. Folders are created private too, but an
/// existing folder keeps its permissions: `KTHERMO_BRIDGE_FILE` may point into a shared one.
fn write_owner_only(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let mut dir = std::fs::DirBuilder::new();
        dir.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut dir, 0o700);
        dir.create(parent)?;
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    // Renamed into place, so that a client never reads half a file.
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}.tmp", new_token()?));
    let tmp = PathBuf::from(tmp);
    let written = opts
        .open(&tmp)
        .and_then(|mut file| file.write_all(contents))
        .and_then(|()| kthermo_core::project::rename_over(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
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
            let open = Arc::new(AtomicUsize::new(0));
            for stream in listener.incoming().flatten() {
                let slot = Slot(open.clone());
                if open.fetch_add(1, Ordering::Relaxed) >= MAX_CONNECTIONS {
                    continue; // hangs up and gives the slot back
                }
                let (tx, wake, token) = (tx.clone(), wake.clone(), token.clone());
                let _ = std::thread::Builder::new()
                    .name("kthermo-bridge-conn".into())
                    .spawn(move || {
                        let _slot = slot;
                        serve(stream, &token, &tx, &*wake)
                    });
            }
        })?;

    Ok(KThermoBridgeServer {
        requests: rx,
        info: info.to_path_buf(),
        pid_info,
        port,
    })
}

/// One of the [`MAX_CONNECTIONS`], given back when dropped.
struct Slot(Arc<AtomicUsize>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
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
    let deadline = Instant::now() + AUTH_TIMEOUT;
    let _ = stream.set_read_timeout(Some(AUTH_TIMEOUT));
    let _ = stream.set_write_timeout(Some(ANSWER_TIMEOUT));
    let mut trusted = false;
    let mut reader = BufReader::new(stream);
    let mut line = Vec::new();
    loop {
        line.clear();
        // Read piece by piece: a stranger must not stay connected by sending a byte now and then.
        loop {
            let chunk = match reader.fill_buf() {
                Ok(chunk) if !chunk.is_empty() => chunk,
                _ => return,
            };
            let end = chunk.iter().position(|b| *b == b'\n');
            let n = end.map_or(chunk.len(), |i| i + 1);
            line.extend_from_slice(&chunk[..n]);
            reader.consume(n);
            if line.len() as u64 > MAX_LINE || (!trusted && Instant::now() > deadline) {
                return;
            }
            if end.is_some() {
                break;
            }
        }
        if line.trim_ascii().is_empty() {
            continue;
        }
        let ans = serde_json::from_slice::<Value>(&line)
            .map_err(|e| format!("invalid JSON: {e}"))
            .and_then(|req| {
                let given = req.get("token").and_then(Value::as_str).unwrap_or("");
                if !same_secret(given.as_bytes(), token.as_bytes()) {
                    return Err(WRONG_TOKEN.into());
                }
                if !trusted {
                    trusted = true;
                    let _ = reader.get_ref().set_read_timeout(None);
                }
                handle_request(&req, tx, wake)
            });
        let msg = match ans {
            Ok(v) => json!({ "ok": v }),
            Err(e) => json!({ "error": e }),
        };
        if writeln!(out, "{msg}").and_then(|_| out.flush()).is_err() || !trusted {
            return;
        }
    }
}

fn handle_request(
    req: &Value,
    tx: &Sender<BridgeRequest>,
    wake: &(dyn Fn() + Send + Sync),
) -> Result<Value, String> {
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
    let info = kthermo_bridge_info_path()?;
    let own_folder = kthermo_config_dir().is_some_and(|d| info.parent() == Some(d.as_path()));
    let windows = if own_folder {
        with_other_windows(info)
    } else {
        vec![info]
    };
    call_live(&windows, method, params, CALL_TIMEOUT)
}

/// `bridge.json` names the window opened last and disappears with it; every window also has a file
/// of its own in `bridges/`. Returns the first followed by the others, newest first.
fn with_other_windows(info: PathBuf) -> Vec<PathBuf> {
    let mut others: Vec<_> = info
        .parent()
        .and_then(|d| std::fs::read_dir(d.join("bridges")).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter_map(|p| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    others.sort_by_key(|o| std::cmp::Reverse(o.0));
    std::iter::once(info)
        .chain(others.into_iter().map(|(_, p)| p).take(8))
        .collect()
}

fn call_live(
    windows: &[PathBuf],
    method: &str,
    params: &Value,
    timeout: Duration,
) -> Option<Result<Value, String>> {
    windows
        .iter()
        .find_map(|info| call_window(info, method, params, timeout))
}

/// `None` when no KThermo window answers behind `info`.
fn call_window(
    info: &Path,
    method: &str,
    params: &Value,
    timeout: Duration,
) -> Option<Result<Value, String>> {
    let text = std::fs::read_to_string(info).ok()?;
    let info: Value = serde_json::from_str(&text).ok()?;
    let port = u16::try_from(info.get("port")?.as_u64()?)
        .ok()
        .filter(|p| *p != 0)?;
    let token = info.get("token")?.as_str()?;

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(200)).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let mut req = json!({
        "token": token,
        "method": method,
        "params": params,
    })
    .to_string();
    req.push('\n');
    if req.len() as u64 > MAX_LINE {
        return Some(Err(format!(
            "모델이 너무 커서 KThermo 창으로 보낼 수 없습니다 / The model is too large to be sent to the KThermo window ({} MiB, max {} MiB)",
            req.len() >> 20,
            MAX_LINE >> 20
        )));
    }
    stream.write_all(req.as_bytes()).ok()?;
    let mut line = String::new();
    match BufReader::new(stream).take(MAX_REPLY).read_line(&mut line) {
        Ok(_) => {}
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
            return Some(Err(format!(
                "KThermo 창이 {}초 안에 응답하지 않았습니다 / The KThermo window did not answer within {} s",
                timeout.as_secs(),
                timeout.as_secs()
            )))
        }
        Err(_) => return None,
    }
    let resp: Value = serde_json::from_str(&line).ok()?;
    if let Some(ok) = resp.get("ok") {
        Some(Ok(ok.clone()))
    } else {
        // A leftover file whose port now belongs to another window is as good as no file.
        resp.get("error")
            .and_then(Value::as_str)
            .filter(|e| *e != WRONG_TOKEN)
            .map(|e| Err(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);
    impl Folder {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("kthermo-bridge-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const SOON: Duration = Duration::from_secs(5);

    fn call(info: &Path, method: &str, params: &Value) -> Option<Result<Value, String>> {
        call_live(&with_other_windows(info.into()), method, params, SOON)
    }

    /// Answers every request with its method and parameters until the test ends.
    fn echo(server: KThermoBridgeServer, stop: mpsc::Receiver<()>) {
        while stop.recv_timeout(Duration::from_millis(5)) == Err(mpsc::RecvTimeoutError::Timeout) {
            for r in server.pending() {
                let answer = json!([r.method, r.params]);
                r.answer(Ok(answer));
            }
        }
    }

    fn with_echo(info: &Path, test: impl FnOnce(u16)) {
        let server = start_local_bridge(info, || {}).unwrap();
        let port = server.port;
        let (stop, stopped) = mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(move || echo(server, stopped));
            test(port);
            drop(stop);
        });
    }

    fn connect(port: u16) -> TcpStream {
        let c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(SOON)).unwrap();
        c
    }

    #[test]
    fn requests_reach_the_window_and_the_file_disappears_with_it() {
        let dir = Folder::new("roundtrip");
        let info = dir.0.join("bridge.json");
        assert!(call(&info, "ping", &Value::Null).is_none());
        with_echo(&info, |_| {
            let reply = call(&info, "set", &json!({"이름": 3})).unwrap().unwrap();
            assert_eq!(reply, json!(["set", {"이름": 3}]));
        });
        assert!(!info.exists());
        assert!(call(&info, "ping", &Value::Null).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn an_existing_folder_keeps_its_permissions_and_the_token_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let dir = Folder::new("perms");
        std::fs::set_permissions(&dir.0, std::fs::Permissions::from_mode(0o755)).unwrap();
        let info = dir.0.join("bridge.json");
        let _server = start_local_bridge(&info, || {}).unwrap();
        assert_eq!(
            mode(&dir.0),
            0o755,
            "KTHERMO_BRIDGE_FILE may point into a shared folder"
        );
        assert_eq!(mode(&info), 0o600);
        assert_eq!(mode(&dir.0.join("bridges")), 0o700);
    }

    #[test]
    fn a_connection_without_the_token_is_closed() {
        let dir = Folder::new("auth");
        with_echo(&dir.0.join("bridge.json"), |port| {
            for bad in [
                "{\"token\":\"guess\",\"method\":\"x\"}\n",
                "GET / HTTP/1.1\r\n",
                "",
            ] {
                let mut c = connect(port);
                c.write_all(bad.as_bytes()).unwrap();
                let mut reply = String::new();
                // Ends only when the server hangs up.
                c.read_to_string(&mut reply)
                    .unwrap_or_else(|e| panic!("still open after {bad:?}: {e}"));
                assert_eq!(reply.contains("error"), !bad.is_empty(), "{reply}");
            }
        });
    }

    #[test]
    fn an_older_window_is_found_after_a_newer_one_closed() {
        let dir = Folder::new("two");
        let info = dir.0.join("bridge.json");
        with_echo(&info, |_| {
            // A second window (another process) replaced the file and removed it when it closed.
            std::fs::remove_file(&info).unwrap();
            assert!(call(&info, "ping", &Value::Null).is_some());
        });
    }

    #[test]
    fn damaged_or_stale_bridge_files_are_ignored() {
        let dir = Folder::new("stale");
        let info = dir.0.join("bridge.json");
        let free = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = u64::from(free.local_addr().unwrap().port());
        // 65536 + port used to be cut down to a valid port of some other program.
        std::fs::write(
            &info,
            json!({"port": 65536 + port, "token": "t"}).to_string(),
        )
        .unwrap();
        assert!(call(&info, "ping", &Value::Null).is_none());
        free.set_nonblocking(true).unwrap();
        assert!(
            free.accept().is_err(),
            "the token was sent to another program"
        );
        for text in ["", "{}", "[1]", "{\"port\":0,\"token\":\"t\"}"] {
            std::fs::write(&info, text).unwrap();
            assert!(call(&info, "ping", &Value::Null).is_none(), "{text}");
        }
    }

    #[test]
    fn a_window_that_does_not_answer_is_not_reported_as_closed() {
        let dir = Folder::new("busy");
        let info = dir.0.join("bridge.json");
        let _server = start_local_bridge(&info, || {}).unwrap();
        let reply = call_window(&info, "ping", &Value::Null, Duration::from_millis(100));
        assert!(matches!(reply, Some(Err(_))), "{reply:?}");
    }
}
