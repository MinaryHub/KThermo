//! Runs the real `kthermo-mcp` program and talks to it over stdin/stdout.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Stdio};

/// Sends raw bytes, closes stdin, and returns every reply line.
fn talk(input: &[u8]) -> Vec<Value> {
    talk_with_kreate(input, Path::new("/nonexistent/kreate-bridge.json"))
}

fn talk_with_kreate(input: &[u8], kreate: &Path) -> Vec<Value> {
    let mut server = Command::new(env!("CARGO_BIN_EXE_kthermo-mcp"))
        .env("KTHERMO_BRIDGE_FILE", "/nonexistent/kthermo-bridge.json")
        .env("KREATE_BRIDGE_FILE", kreate)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = server.stdin.take().unwrap();
    let bytes = input.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&bytes);
    });
    let out = server.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).expect("stdout carries JSON-RPC only"))
        .collect()
}

const PING: &[u8] = b"{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}\n";

#[test]
fn a_line_that_is_not_utf8_does_not_end_the_session() {
    let mut input = b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"\xff\xfe\"}\n".to_vec();
    input.extend_from_slice(PING);
    let replies = talk(&input);
    assert_eq!(replies.len(), 2, "{replies:?}");
    assert_eq!(replies[0]["error"]["code"], -32700);
    assert_eq!(replies[1]["id"], 9);
}

#[test]
fn oversized_and_deeply_nested_lines_are_refused() {
    let mut input = vec![b'['; 200_000];
    input.push(b'\n');
    // 40 MB in a single line, then an ordinary request.
    input.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"");
    input.resize(input.len() + 40_000_000, b'a');
    input.extend_from_slice(b"\"}\n");
    input.extend_from_slice(PING);
    let replies = talk(&input);
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0]["error"]["code"], -32700);
    assert!(replies[1]["error"]["code"].as_i64().unwrap() <= -32600);
    assert!(
        replies[1].to_string().len() < 1000,
        "the reply must not echo the line"
    );
    assert_eq!(replies[2]["id"], 9);
}

#[test]
fn bom_crlf_blank_lines_and_a_missing_final_newline_are_accepted() {
    let mut input =
        b"\xef\xbb\xbf{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\r\n\r\n  \n".to_vec();
    input.extend_from_slice(&PING[..PING.len() - 1]);
    let replies = talk(&input);
    assert_eq!(replies.len(), 2, "{replies:?}");
    assert_eq!(replies[0]["id"], 1);
    assert_eq!(replies[0]["result"], serde_json::json!({}));
    assert_eq!(replies[1]["id"], 9);
}

/// A box as Kreate's `mesh` request returns it.
fn box_mesh(min: [f64; 3], max: [f64; 3]) -> Value {
    let vertices: Vec<Value> = (0..8)
        .map(|i| {
            let at = |axis: usize| {
                if i >> axis & 1 == 1 {
                    max[axis]
                } else {
                    min[axis]
                }
            };
            json!({"index": i, "position": [at(0), at(1), at(2)]})
        })
        .collect();
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let faces: Vec<Value> = faces.iter().map(|f| json!({"vertices": f})).collect();
    json!({"vertices": vertices, "omitted": 0, "face_count": 6, "faces": faces})
}

#[test]
fn a_scene_from_kreate_gets_the_requested_heat_and_all_contacts() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming().map_while(Result::ok) {
            let mut line = String::new();
            let read = BufReader::new(&stream).read_line(&mut line);
            // Looking for a running Kreate only opens a connection.
            let Ok(request) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            read.unwrap();
            let object = |name: &str| json!({"name": name, "type": "mesh", "visible": true});
            let reply = match request["method"].as_str().unwrap() {
                "scene" => json!({"ok": {"objects": [object("Die"), object("Plate")]}}),
                "mesh" if request["params"]["object"] == "Die" => {
                    json!({"ok": box_mesh([-0.01, -0.01, 0.01], [0.01, 0.01, 0.014])})
                }
                "mesh" => json!({"ok": box_mesh([-0.03, -0.03, 0.0], [0.03, 0.03, 0.01])}),
                "overlaps" => json!({"ok": {
                    "overlapping": [{"a": "Die", "b": "Plate", "contact": "crossing", "depth": 1e-4}],
                    "touching": [],
                    "unchecked_pairs": 2
                }}),
                _ => json!({"error": "not here"}),
            };
            writeln!(&stream, "{reply}").unwrap();
        }
    });
    let info = std::env::temp_dir().join(format!("kthermo-mcp-test-{port}.json"));
    std::fs::write(&info, json!({"port": port, "token": "t"}).to_string()).unwrap();
    let call = |id: u32, tool: &str, arguments: Value| {
        let params = json!({"name": tool, "arguments": arguments});
        json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": params}).to_string()
    };
    let input = [
        call(
            1,
            "pull_kreate_and_solve",
            json!({"heat_power_w": 12.0, "grid_resolution": 16}),
        ),
        call(2, "pull_kreate_and_solve", json!({"grid_resolution": 16})),
        call(3, "detect_kreate_thermal_contacts", json!({})),
    ];
    let replies = talk_with_kreate((input.join("\n") + "\n").as_bytes(), &info);
    std::fs::remove_file(&info).unwrap();
    let result = |i: usize| -> Value {
        let text = replies[i]["result"]["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(text).unwrap_or_else(|_| panic!("{text}"))
    };
    let heat = |r: &Value| -> f64 {
        let bodies = r["bodies"].as_array().unwrap();
        bodies
            .iter()
            .map(|b| b["heat_power_w"].as_f64().unwrap())
            .sum()
    };
    assert_eq!(heat(&result(0)), 12.0);
    // Without a number the load follows from the part names.
    assert_eq!(heat(&result(1)), 45.0);
    let contacts = result(2);
    assert_eq!(contacts["crossing_count"], 1);
    assert_eq!(contacts["unchecked_pairs"], 2);
}
