//! `kthermo-mcp`: Standard-I/O JSON-RPC 2.0 MCP server entry point.

fn main() {
    // An error here means that the client is gone; there is nobody left to tell.
    let _ = kthermo_mcp::serve(std::io::stdin().lock(), std::io::stdout().lock());
}
