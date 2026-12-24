//! `kthermo-kreate`: Bidirectional integration with `Kreate` (Local TCP Bridge, native `.kreate`
//! & CAD I/O via `kreate-io`, real-time multi-device collaboration via `kreate-collab`),
//! KThermo's local GUI socket bridge, and 1-click MCP configuration.

pub mod ai_connect;
pub mod bridge_client;
pub mod collab_link;
mod config_edit;
pub mod local_bridge;
pub mod native_io;

/// Standard RFC 4648 padded base64 encoder (zero extra dependencies, shared by MCP & GUI viewport capture).
pub fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16
            | (*chunk.get(1).unwrap_or(&0) as u32) << 8
            | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}
