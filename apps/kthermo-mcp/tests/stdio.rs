//! Runs the real `kthermo-mcp` program and talks to it over stdin/stdout.

use serde_json::Value;
use std::io::Write;
use std::process::{Command, Stdio};

/// Sends raw bytes, closes stdin, and returns every reply line.
fn talk(input: &[u8]) -> Vec<Value> {
    let mut server = Command::new(env!("CARGO_BIN_EXE_kthermo-mcp"))
        .env("KTHERMO_BRIDGE_FILE", "/nonexistent/kthermo-bridge.json")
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
