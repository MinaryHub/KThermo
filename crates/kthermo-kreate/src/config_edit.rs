//! Adds one MCP server to a settings file that belongs to another program.
//!
//! The file is edited in place instead of being parsed and written back: order, layout, comments,
//! numbers and line endings of everything else stay byte for byte what the user had. Whenever the
//! text is not fully understood the functions return an error, and the caller leaves the file alone.

use std::ops::Range;

use serde::Serialize;
use serde_json::{json, Map, Value};

fn line_ending(text: &str) -> &'static str {
    if text.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

// ---------------------------------------------------------------------------------------------
// JSON (with the comments and trailing commas that VS Code and others accept)

/// The same text with byte order mark, comments and trailing commas blanked out, so that every
/// byte offset still refers to the original.
fn plain_json(text: &str) -> String {
    let mut out = text.as_bytes().to_vec();
    if text.starts_with('\u{feff}') {
        out[..3].fill(b' ');
    }
    // The last two characters outside of strings, comments and white space.
    let mut seen: [(usize, u8); 2] = [(0, b'{'); 2];
    let mut i = 0;
    while i < out.len() {
        match (out[i], out.get(i + 1)) {
            (b'"', _) => {
                seen = [seen[1], (i, b'"')];
                i = string_end(&out, i);
                continue;
            }
            (b'/', Some(b'/')) => {
                while i < out.len() && out[i] != b'\n' {
                    if out[i] != b'\r' {
                        out[i] = b' ';
                    }
                    i += 1;
                }
                continue;
            }
            (b'/', Some(b'*')) => {
                // An unterminated comment stays as it is and is reported by the JSON parser.
                if let Some(len) = text.as_bytes()[i + 2..].windows(2).position(|w| w == b"*/") {
                    for b in &mut out[i..i + len + 4] {
                        if !matches!(*b, b'\n' | b'\r') {
                            *b = b' ';
                        }
                    }
                    i += len + 4;
                    continue;
                }
            }
            (c @ (b'}' | b']'), _) => {
                if seen[1].1 == b',' && !matches!(seen[0].1, b'{' | b'[' | b',') {
                    out[seen[1].0] = b' ';
                }
                seen = [seen[1], (i, c)];
            }
            (c, _) if !c.is_ascii_whitespace() => seen = [seen[1], (i, c)],
            _ => {}
        }
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Offset just after the string that starts at `start`.
fn string_end(b: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 1,
            b'"' => return i + 1,
            _ => {}
        }
        i += 1;
    }
    b.len()
}

struct Member {
    key: String,
    key_at: usize,
    value: Range<usize>,
}

/// Members of the object that opens at `open`. `json` must already have been accepted by the parser.
fn members(json: &str, open: usize) -> Vec<Member> {
    let b = json.as_bytes();
    let blank = |mut i: usize| {
        while i < b.len() && (b[i].is_ascii_whitespace() || matches!(b[i], b',' | b':')) {
            i += 1;
        }
        i
    };
    let mut found = Vec::new();
    let mut i = blank(open + 1);
    while i < b.len() && b[i] == b'"' {
        let key_at = i;
        let key_end = string_end(b, i);
        let start = blank(key_end);
        let mut end = start;
        let mut depth = 0usize;
        while end < b.len() {
            match b[end] {
                b'"' => {
                    end = string_end(b, end);
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' if depth == 0 => break,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        end += 1;
                        break;
                    }
                }
                c if depth == 0 && (c == b',' || c.is_ascii_whitespace()) => break,
                _ => {}
            }
            end += 1;
        }
        found.push(Member {
            key: serde_json::from_str(&json[key_at..key_end]).unwrap_or_default(),
            key_at,
            value: start..end,
        });
        i = blank(end);
    }
    found
}

/// White space in front of the text at `at`, if nothing else precedes it on its line.
fn own_line_indent(text: &str, at: usize) -> Option<&str> {
    let line = text[..at].rfind('\n')? + 1;
    let indent = &text[line..at];
    indent
        .chars()
        .all(|c| c == ' ' || c == '\t')
        .then_some(indent)
}

fn pretty(value: &Value, unit: &str, indent: &str, nl: &str) -> String {
    let mut out = Vec::new();
    let format = serde_json::ser::PrettyFormatter::with_indent(unit.as_bytes());
    let mut ser = serde_json::Serializer::with_formatter(&mut out, format);
    if value.serialize(&mut ser).is_err() {
        return value.to_string();
    }
    String::from_utf8_lossy(&out).replace('\n', &format!("{nl}{indent}"))
}

/// Puts `member` first in the object that opens at `open`: valid whatever follows, be it another
/// member, a comment or the closing brace.
fn insert_first(text: &str, json: &str, open: usize, member: &str, indent: &str) -> String {
    let nl = line_ending(text);
    let (head, rest) = text.split_at(open + 1);
    if !members(json, open).is_empty() {
        return format!("{head}{nl}{indent}{member},{rest}");
    }
    let outer = &text[text[..open].rfind('\n').map_or(0, |i| i + 1)..open];
    let outer: String = outer
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .collect();
    let rest = if rest.trim_start().starts_with('}') {
        rest.trim_start()
    } else {
        rest
    };
    format!("{head}{nl}{indent}{member}{nl}{outer}{rest}")
}

/// Returns `old` with `section.name` starting `command`; other settings of an existing entry stay.
pub(crate) fn set_json_server(
    old: &str,
    section: &str,
    name: &str,
    command: &str,
    with_type: bool,
) -> Result<String, String> {
    let update = |entry: Option<&Value>| {
        let mut entry = entry
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if with_type {
            entry.insert("type".into(), json!("stdio"));
        }
        entry.insert("command".into(), json!(command));
        entry.insert("args".into(), json!([]));
        Value::Object(entry)
    };
    if old.trim_start_matches('\u{feff}').trim().is_empty() {
        let doc = json!({ section: { name: update(None) } });
        return Ok(pretty(&doc, "  ", "", "\n") + "\n");
    }

    let json = plain_json(old);
    let root: Value = serde_json::from_str(&json).map_err(|e| {
        format!("기존 설정 JSON 파싱 오류 (보존됨) / Existing settings are not valid JSON (left unchanged): {e}")
    })?;
    let root = root.as_object().ok_or(
        "설정 루트가 JSON 오브젝트가 아닙니다 (보존됨) / Settings are not a JSON object (left unchanged)",
    )?;
    let empty = Map::new();
    let servers = match root.get(section) {
        None => &empty,
        Some(v) => v.as_object().ok_or_else(|| {
            format!("{section} 항목이 오브젝트가 아닙니다 (보존됨) / `{section}` is not an object (left unchanged)")
        })?,
    };
    let entry = update(servers.get(name));
    if servers.get(name) == Some(&entry) {
        return Ok(old.to_string());
    }

    let nl = line_ending(old);
    let open = json.find('{').unwrap_or_default();
    let top = members(&json, open);
    let unit = top
        .first()
        .and_then(|m| own_line_indent(old, m.key_at))
        .filter(|s| !s.is_empty())
        .unwrap_or("  ");
    let new = match top.iter().rfind(|m| m.key == section) {
        None => {
            let doc = json!({ name: entry });
            let member = format!("{}: {}", json!(section), pretty(&doc, unit, unit, nl));
            insert_first(old, &json, open, &member, unit)
        }
        Some(found) => {
            let inner = members(&json, found.value.start);
            let indent = inner
                .first()
                .and_then(|m| own_line_indent(old, m.key_at))
                .map_or_else(|| unit.repeat(2), str::to_string);
            let value = pretty(&entry, unit, &indent, nl);
            match inner.iter().rfind(|m| m.key == name) {
                Some(m) => format!("{}{value}{}", &old[..m.value.start], &old[m.value.end..]),
                None => {
                    let member = format!("{}: {value}", json!(name));
                    insert_first(old, &json, found.value.start, &member, &indent)
                }
            }
        }
    };

    // The result must read back as exactly the old settings plus this one entry.
    let mut expected = root.clone();
    expected
        .entry(section)
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .map(|s| s.insert(name.into(), entry));
    match serde_json::from_str::<Value>(&plain_json(&new)) {
        Ok(Value::Object(got)) if got == expected => Ok(new),
        _ => Err(
            "설정을 안전하게 수정할 수 없어 변경하지 않았습니다 / The settings could not be edited safely (left unchanged)"
                .into(),
        ),
    }
}

/// The command `section.name` currently starts.
pub(crate) fn json_server_command(text: &str, section: &str, name: &str) -> Option<String> {
    let root: Value = serde_json::from_str(&plain_json(text)).ok()?;
    root[section][name]["command"].as_str().map(str::to_string)
}

// ---------------------------------------------------------------------------------------------
// TOML

enum Statement {
    /// `[a.b]`, or `[[a.b]]` when `repeated`.
    Table {
        path: Vec<String>,
        repeated: bool,
        end: usize,
    },
    /// `a.b = value`, with the bytes of the value.
    Assign {
        path: Vec<String>,
        value: Range<usize>,
    },
}

/// Splits TOML into its statements; values are skipped over, not interpreted.
fn toml_statements(text: &str) -> Result<Vec<Statement>, String> {
    let b = text.as_bytes();
    let bad = |at: usize| {
        let line = 1 + b[..at.min(b.len())].iter().filter(|c| **c == b'\n').count();
        format!("기존 설정 TOML 파싱 오류, {line}행 (보존됨) / Existing settings are not valid TOML, line {line} (left unchanged)")
    };
    let line_end = |i: usize| text[i..].find('\n').map_or(b.len(), |n| i + n);
    let spaces = |mut i: usize| {
        while matches!(b.get(i), Some(b' ' | b'\t')) {
            i += 1;
        }
        i
    };
    // Reads `a . "b" . 'c'`; returns the parts and the offset after them.
    let key = |mut i: usize| -> Result<(Vec<String>, usize), String> {
        let mut parts = Vec::new();
        loop {
            i = spaces(i);
            let start = i;
            match b.get(i) {
                Some(b'"') => {
                    i = string_end(b, i);
                    parts.push(serde_json::from_str(&text[start..i]).map_err(|_| bad(start))?);
                }
                Some(b'\'') => {
                    let len = text[i + 1..line_end(i)].find('\'').ok_or_else(|| bad(i))?;
                    parts.push(text[i + 1..i + 1 + len].to_string());
                    i += len + 2;
                }
                _ => {
                    while b
                        .get(i)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
                    {
                        i += 1;
                    }
                    if i == start {
                        return Err(bad(start));
                    }
                    parts.push(text[start..i].to_string());
                }
            }
            i = spaces(i);
            if b.get(i) != Some(&b'.') {
                return Ok((parts, i));
            }
            i += 1;
        }
    };
    // Offset after the value that starts at `i`, across lines for arrays and long strings.
    let value = |start: usize| -> Result<usize, String> {
        let (mut i, mut end, mut depth) = (start, start, 0usize);
        while i < b.len() {
            match b[i] {
                b'\n' if depth == 0 => break,
                b'#' => {
                    i = line_end(i);
                    continue;
                }
                q @ (b'"' | b'\'') => {
                    let long = if q == b'"' { "\"\"\"" } else { "'''" };
                    if text[i..].starts_with(long) {
                        let mut j = i + 3;
                        while j < b.len() && !b[j..].starts_with(long.as_bytes()) {
                            j += if q == b'"' && b[j] == b'\\' { 2 } else { 1 };
                        }
                        if j >= b.len() {
                            return Err(bad(i));
                        }
                        i = j + 3;
                        // Up to two quotes may directly precede the closing three.
                        while b.get(i) == Some(&q) {
                            i += 1;
                        }
                    } else {
                        let mut j = i + 1;
                        while j < b.len() && b[j] != q && b[j] != b'\n' {
                            j += if q == b'"' && b[j] == b'\\' { 2 } else { 1 };
                        }
                        if b.get(j) != Some(&q) {
                            return Err(bad(i));
                        }
                        i = j + 1;
                    }
                    end = i;
                    continue;
                }
                b'[' | b'{' => depth += 1,
                b']' | b'}' => depth = depth.checked_sub(1).ok_or_else(|| bad(i))?,
                _ => {}
            }
            if !b[i].is_ascii_whitespace() {
                end = i + 1;
            }
            i += 1;
        }
        if depth != 0 || end == start {
            return Err(bad(start));
        }
        Ok(end)
    };
    let rest_is_blank = |i: usize| {
        let rest = text[i..line_end(i)].trim();
        rest.is_empty() || rest.starts_with('#')
    };

    let mut out = Vec::new();
    let mut i = if text.starts_with('\u{feff}') { 3 } else { 0 };
    while i < b.len() {
        i = spaces(i);
        if i >= b.len() {
            break;
        }
        if rest_is_blank(i) {
            i = line_end(i) + 1;
            continue;
        }
        if b[i] == b'[' {
            let repeated = b.get(i + 1) == Some(&b'[');
            let (path, after) = key(i + 1 + usize::from(repeated))?;
            let close = if repeated { "]]" } else { "]" };
            if !text[after..].starts_with(close) || !rest_is_blank(after + close.len()) {
                return Err(bad(i));
            }
            let end = line_end(after);
            out.push(Statement::Table {
                path,
                repeated,
                end,
            });
            i = end + 1;
        } else {
            let (path, after) = key(i)?;
            if b.get(after) != Some(&b'=') {
                return Err(bad(i));
            }
            let start = spaces(after + 1);
            let end = value(start)?;
            out.push(Statement::Assign {
                path,
                value: start..end,
            });
            i = line_end(end) + 1;
        }
    }
    Ok(out)
}

/// The key of an assignment and where its value stands.
type Assignment = (String, Range<usize>);

/// Assignments directly inside `[mcp_servers.name]` and the end of its header line.
fn toml_server(statements: &[Statement], name: &str) -> Option<(usize, Vec<Assignment>)> {
    let wanted = ["mcp_servers", name];
    let at = statements.iter().position(
        |s| matches!(s, Statement::Table { path, repeated: false, .. } if *path == wanted),
    )?;
    let Statement::Table { end, .. } = &statements[at] else {
        return None;
    };
    let body = statements[at + 1..]
        .iter()
        .map_while(|s| match s {
            Statement::Assign { path, value } => Some((path.join("."), value.clone())),
            Statement::Table { .. } => None,
        })
        .collect();
    Some((*end, body))
}

/// Returns `old` with the table `[mcp_servers.name]` starting `command`.
pub(crate) fn set_toml_server(old: &str, name: &str, command: &str) -> Result<String, String> {
    let nl = line_ending(old);
    // JSON string escapes are also valid in a TOML basic string.
    let quoted = json!(command).to_string();
    let statements = toml_statements(old)?;
    if let Some((header_end, body)) = toml_server(&statements, name) {
        let mut edits: Vec<(Range<usize>, String)> = Vec::new();
        for (key, value) in &body {
            match key.as_str() {
                "command" => edits.push((value.clone(), quoted.clone())),
                "args" => edits.push((value.clone(), "[]".into())),
                _ => {}
            }
        }
        if !body.iter().any(|(key, _)| key == "command") {
            // Before the line break that ends the header, or after a header that ends the file.
            let line = if header_end == old.len() {
                format!("{nl}command = {quoted}{nl}")
            } else {
                format!("\ncommand = {quoted}{}", nl.trim_end_matches('\n'))
            };
            edits.insert(0, (header_end..header_end, line));
        }
        let mut new = old.to_string();
        for (range, text) in edits.into_iter().rev() {
            new.replace_range(range, &text);
        }
        return Ok(new);
    }

    // A second definition would make the whole file invalid and stop the other program.
    let wanted = ["mcp_servers".to_string(), name.to_string()];
    let mut table: Vec<String> = Vec::new();
    for s in &statements {
        let defined = match s {
            Statement::Table { path, repeated, .. } => {
                table.clone_from(path);
                *repeated && wanted.starts_with(path)
            }
            Statement::Assign { path, .. } if table.is_empty() || table == wanted[..1] => {
                let full = [table.as_slice(), path.as_slice()].concat();
                full.starts_with(&wanted) || full == wanted[..1]
            }
            Statement::Assign { .. } => false,
        };
        if defined {
            return Err(format!(
                "mcp_servers 가 다른 형식으로 이미 정의되어 있어 변경하지 않았습니다. 직접 추가하세요 / `mcp_servers` is already defined in another form (left unchanged). Add it by hand: {name} = {{ command = {quoted} }}"
            ));
        }
    }
    let block = format!("[mcp_servers.{name}]{nl}command = {quoted}{nl}args = []{nl}");
    let kept = old.trim_end();
    Ok(if kept.trim_start_matches('\u{feff}').is_empty() {
        block
    } else {
        format!("{kept}{nl}{nl}{block}")
    })
}

/// The command `[mcp_servers.name]` currently starts.
pub(crate) fn toml_server_command(text: &str, name: &str) -> Option<String> {
    let statements = toml_statements(text).ok()?;
    let (_, body) = toml_server(&statements, name)?;
    let (_, value) = body.into_iter().find(|(key, _)| key == "command")?;
    let value = &text[value];
    match value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')) {
        Some(literal) => Some(literal.to_string()),
        None => serde_json::from_str(value).ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = "a = 1 # x\r\n[mcp_servers.\"b.c\"]\r\ncommand = 'c'\r\nenv = { K = \"v\", L = [\"\"\"q\"\"\"\"\"] }\r\n[[list]]\r\nt = 1979-05-27T07:32:00Z\r\n[mcp_servers.kthermo]\r\nargs = [ # c\r\n '#', \"\\\"\" ]\r\n";
    const JSON: &str = "{ // c\n\t\"가\": [1, {\"}\": \"\\\\\"}, ], /* , */\n\t\"mcpServers\": {\"kthermo\": {\"x\": [ ]}, \"나\": null,},\n}";

    #[test]
    fn a_table_without_a_command_gets_one() {
        let new = set_toml_server(TOML, "kthermo", "/k").unwrap();
        let expected = TOML
            .replace(
                "[mcp_servers.kthermo]\r\n",
                "[mcp_servers.kthermo]\r\ncommand = \"/k\"\r\n",
            )
            .replace("[ # c\r\n '#', \"\\\"\" ]", "[]");
        assert_eq!(new, expected);
        assert_eq!(
            set_toml_server("\r\n[mcp_servers.kthermo]", "kthermo", "/k").unwrap(),
            "\r\n[mcp_servers.kthermo]\r\ncommand = \"/k\"\r\n"
        );
    }

    #[test]
    fn damaged_files_never_cause_a_panic_or_lose_other_settings() {
        // Every truncation, and every single character removed or replaced.
        for (sample, json) in [(TOML, false), (JSON, true)] {
            let chars: Vec<char> = sample.chars().collect();
            for at in 0..chars.len() {
                let mut variants = vec![chars[..at].to_vec(), chars.clone()];
                variants[1].remove(at);
                for c in ['"', '\'', '[', '}', ',', '\\', '\n', '#', '/', '.', '한'] {
                    let mut v = chars.clone();
                    v[at] = c;
                    variants.push(v);
                }
                for v in variants {
                    let old: String = v.into_iter().collect();
                    if json {
                        // Verifies its own result against the original settings.
                        if let Ok(new) = set_json_server(&old, "mcpServers", "kthermo", "/k", false)
                        {
                            assert_eq!(
                                json_server_command(&new, "mcpServers", "kthermo").as_deref(),
                                Some("/k")
                            );
                        }
                    } else if let Ok(new) = set_toml_server(&old, "kthermo", "/k") {
                        assert_eq!(toml_server_command(&new, "kthermo").as_deref(), Some("/k"));
                    }
                }
            }
        }
    }
}
