//! Live TCP bridge client to a running `Kreate` instance (`bridge.json` / `bridges/<pid>.json`).
//!
//! Speaks Kreate's exact JSON-per-line authenticated protocol:
//! `-> {"token": "...", "method": "scene" | "mesh" | "run" | "overlaps" | "import" | "undo" | "redo" | "capture", "params": {...}}`
//! `<- {"ok": {...}}` or `{"error": "..."}`

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use kreate_math::Vec3;
use kreate_mesh::tessellate::triangulate_polygon;
use kthermo_core::hx::{HeatExchangerResult, HeatExchangerSpec, HeatsinkParams};
use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::{
    export_thermal_glb, BatteryColdplateSpec, BodyPart, ContactInterface, TriMesh, VolumeShape,
};
use kthermo_core::optimize_uq::{pareto_to_heatsink_params, ParetoDesignPoint, ParetoOptConfig};
use kthermo_core::project::KreateThermalAssignment;
use kthermo_core::solver3d::ThermalSolution3D;
use kthermo_core::topology_opt::TopologyOptResult;
use kthermo_core::ColormapKind;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KreateEndpoint {
    pub port: u16,
    pub token: String,
    pub pid: Option<u64>,
    pub source_file: PathBuf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KreateObjectSummary {
    pub name: String,
    pub kind: String,
    pub selected: bool,
    pub dimensions_m: [f64; 3],
    pub location_m: [f64; 3],
    pub vertex_count: usize,
    pub face_count: usize,
}

/// Lightweight scene snapshot + deterministic geometry fingerprint used for Live Auto-Sync Watch mode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KreateSceneSnapshot {
    pub objects: Vec<KreateObjectSummary>,
    pub fingerprint: u64,
}

/// Geometric contact or interference pair reported by Kreate's `"overlaps"` surface test.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KreateContactPair {
    pub body_a: String,
    pub body_b: String,
    /// `"touching"` (surfaces meet -> TIM contact interface) or `"crossing"` / `"inside"` (overlap).
    pub contact_kind: String,
    pub overlap_depth_m: f64,
    pub overlap_volume_m3: f64,
}

/// Returns Kreate's default `bridge.json` path (`%APPDATA%\Kreate\bridge.json` on Windows,
/// `$XDG_CONFIG_HOME/kreate/bridge.json` or `~/.config/kreate/bridge.json` on Linux/macOS).
pub fn kreate_bridge_info_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("KREATE_BRIDGE_FILE") {
        if !explicit.trim().is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    let dir = if cfg!(windows) {
        std::env::var_os("APPDATA").map(|base| Path::new(&base).join("Kreate"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(|base| Path::new(&base).join("kreate"))
            .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config/kreate")))
    };
    dir.map(|d| d.join("bridge.json"))
}

fn parse_endpoint_file(path: &Path) -> Option<KreateEndpoint> {
    let text = std::fs::read_to_string(path).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let port = u16::try_from(val.get("port")?.as_u64()?)
        .ok()
        .filter(|&p| p != 0)?;
    let token = val.get("token")?.as_str()?.to_string();
    let pid = val.get("pid").and_then(Value::as_u64);
    // Probe TCP reachability with short timeout
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    Some(KreateEndpoint {
        port,
        token,
        pid,
        source_file: path.to_path_buf(),
    })
}

/// Discovers a live running `Kreate` instance on the current machine.
pub fn discover_kreate() -> Option<KreateEndpoint> {
    let info = kreate_bridge_info_path()?;
    if let Some(dir) = info.parent() {
        let bridges_dir = dir.join("bridges");
        if let Ok(pid) = std::env::var("KREATE_BRIDGE_PID") {
            let target = bridges_dir.join(format!("{}.json", pid.trim()));
            if let Some(ep) = parse_endpoint_file(&target) {
                return Some(ep);
            }
        }
        if let Some(ep) = parse_endpoint_file(&info) {
            return Some(ep);
        }
        if let Ok(entries) = std::fs::read_dir(&bridges_dir) {
            let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = entries
                .flatten()
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                .map(|e| {
                    let mtime = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    (mtime, e.path())
                })
                .collect();
            candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
            for (_, p) in candidates {
                if let Some(ep) = parse_endpoint_file(&p) {
                    return Some(ep);
                }
            }
        }
        return None;
    }
    parse_endpoint_file(&info)
}

/// Longest answer that is read. The largest one Kreate gives, a mesh of 100 000 vertices, is about 30 MB.
const MAX_ANSWER_BYTES: u64 = 256 * 1024 * 1024;

/// Sends one RPC request to a `KreateEndpoint` and returns `ok` JSON payload.
pub fn call_kreate(ep: &KreateEndpoint, method: &str, params: Value) -> Result<Value, String> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], ep.port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .map_err(|e| format!("Kreate 소켓 연결 실패 (127.0.0.1:{}): {e}", ep.port))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let req = json!({
        "token": ep.token,
        "method": method,
        "params": params,
    });
    writeln!(stream, "{req}").map_err(|e| format!("Kreate 요청 전송 실패: {e}"))?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut line = Vec::new();
    let n = BufReader::new(stream)
        .take(MAX_ANSWER_BYTES)
        .read_until(b'\n', &mut line)
        .map_err(|e| match e.kind() {
            ErrorKind::WouldBlock | ErrorKind::TimedOut => format!(
                "Kreate가 30초 안에 `{method}` 요청에 응답하지 않았습니다. 아직 처리 중일 수 있으니 Kreate 화면을 확인하세요"
            ),
            _ => format!("Kreate 응답 수신 실패: {e}"),
        })?;
    if n == 0 {
        return Err("Kreate 연결이 닫혔습니다".into());
    }
    if n as u64 == MAX_ANSWER_BYTES {
        return Err("Kreate 응답이 너무 큽니다 (256 MB 초과)".into());
    }
    let resp: Value =
        serde_json::from_slice(&line).map_err(|e| format!("Kreate JSON 파싱 오류: {e}"))?;
    if let Some(ok) = resp.get("ok") {
        Ok(ok.clone())
    } else if let Some(err) = resp.get("error").and_then(Value::as_str) {
        Err(err.to_string())
    } else {
        Err("Kreate 응답에 ok/error 필드가 없습니다".into())
    }
}

/// Runs a `kreate.ops` script. Kreate answers `ok` even when lines failed or were only tried, so the
/// answer is an error here whenever the scene does not contain what the script describes.
fn run_script(ep: &KreateEndpoint, script: &str, atomic: bool) -> Result<Value, String> {
    let reply = call_kreate(ep, "run", json!({ "script": script, "atomic": atomic }))?;
    if reply.get("pending_approval").is_some() {
        return Err(
            "Kreate가 변경 승인을 기다리고 있습니다. Kreate 채팅 창에서 '적용'을 누르면 반영됩니다"
                .into(),
        );
    }
    let lines = reply
        .get("lines")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let failed: Vec<&Value> = lines
        .iter()
        .filter(|l| l.get("ok").and_then(Value::as_bool) == Some(false))
        .collect();
    let undone = reply.get("rolled_back").is_some() || (atomic && !failed.is_empty());
    if undone || (!failed.is_empty() && failed.len() == lines.len()) {
        let why = failed
            .first()
            .and_then(|l| l.get("error"))
            .or_else(|| reply.get("rolled_back"))
            .and_then(Value::as_str)
            .unwrap_or("?");
        return Err(format!("Kreate가 스크립트를 적용하지 못했습니다: {why}"));
    }
    Ok(reply)
}

/// Fetches open mesh objects in `Kreate` alongside a deterministic geometry fingerprint for live change detection.
pub fn fetch_kreate_snapshot(ep: &KreateEndpoint) -> Result<KreateSceneSnapshot, String> {
    let (objects, fingerprint) = fetch_scene_objects(ep)?;
    Ok(KreateSceneSnapshot {
        objects: objects.into_iter().map(|(o, _)| o).collect(),
        fingerprint,
    })
}

/// Mesh objects with whether each is shown, and the fingerprint of the geometry.
fn fetch_scene_objects(
    ep: &KreateEndpoint,
) -> Result<(Vec<(KreateObjectSummary, bool)>, u64), String> {
    let scene = call_kreate(ep, "scene", json!({ "compact": false }))?;
    let mut out = Vec::new();
    let mut hasher = DefaultHasher::new();
    let objects = scene.get("objects").and_then(Value::as_array);
    for obj in objects.into_iter().flatten() {
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("mesh");
        if kind != "mesh" {
            continue;
        }
        let name = obj.get("name").and_then(Value::as_str).unwrap_or("Object");
        let flag = |key: &str| obj.get(key).and_then(Value::as_bool);
        let count = |key: &str| obj.get(key).and_then(Value::as_u64).unwrap_or(0) as usize;
        let shown = flag("visible").unwrap_or(true);
        let dims = read_vec3(obj.get("dimensions"));
        // `location` is relative to the parent object.
        let loc = match obj.get("world_position_mm") {
            Some(mm) => read_vec3(Some(mm)).map(|v| v * 1e-3),
            None => read_vec3(obj.get("location")),
        };
        let (vertex_count, face_count) = (count("vertices"), count("faces"));

        // KThermo's own overlays and markers are no change of the geometry.
        if !crate::native_io::is_kthermo_helper_object(name) {
            (name, vertex_count, face_count, shown).hash(&mut hasher);
            // To the micrometre: a changed TIM gap is a few hundredths of a millimetre.
            for v in dims.iter().chain(&loc) {
                ((v * 1e6).round() as i64).hash(&mut hasher);
            }
            for v in read_vec3(obj.get("rotation_deg")) {
                ((v * 1e3).round() as i64).hash(&mut hasher);
            }
        }

        out.push((
            KreateObjectSummary {
                name: name.to_string(),
                kind: kind.to_string(),
                selected: flag("selected").unwrap_or(false),
                dimensions_m: dims,
                location_m: loc,
                vertex_count,
                face_count,
            },
            shown,
        ));
    }
    Ok((out, hasher.finish()))
}

fn read_vec3(val: Option<&Value>) -> [f64; 3] {
    std::array::from_fn(|i| {
        val.and_then(|v| v.get(i))
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
    })
}

/// Lists mesh objects currently open in `Kreate`.
pub fn list_kreate_meshes(ep: &KreateEndpoint) -> Result<Vec<KreateObjectSummary>, String> {
    Ok(fetch_kreate_snapshot(ep)?.objects)
}

/// Queries Kreate's exact surface overlap & contact engine (`"overlaps"`) to automatically discover
/// touching pairs (thermal TIM contact interfaces) and geometric crossings (CAD interference warnings).
pub fn detect_kreate_contacts(
    ep: &KreateEndpoint,
    tolerance_m: f64,
    only_selected: bool,
) -> Result<Vec<KreateContactPair>, String> {
    Ok(scan_kreate_contacts(ep, tolerance_m, only_selected)?.0)
}

/// Like [`detect_kreate_contacts`], together with the number of close pairs that Kreate did not get
/// to within its time limit. The list is only complete when that is zero.
pub fn scan_kreate_contacts(
    ep: &KreateEndpoint,
    tolerance_m: f64,
    only_selected: bool,
) -> Result<(Vec<KreateContactPair>, u64), String> {
    let raw = call_kreate(
        ep,
        "overlaps",
        json!({
            "tolerance": tolerance_m.max(1e-5),
            "exact": true,
            "selected": only_selected,
            "time_limit": 15
        }),
    )?;

    let mut pairs = Vec::new();
    let mut push_list = |arr_opt: Option<&Value>, default_kind: &str| {
        if let Some(arr) = arr_opt.and_then(Value::as_array) {
            for item in arr {
                let a = item
                    .get("a")
                    .or_else(|| item.get("first"))
                    .or_else(|| item.get("objects").and_then(|v| v.get(0)))
                    .and_then(Value::as_str);
                let b = item
                    .get("b")
                    .or_else(|| item.get("second"))
                    .or_else(|| item.get("objects").and_then(|v| v.get(1)))
                    .and_then(Value::as_str);
                if let (Some(ba), Some(bb)) = (a, b) {
                    let kind = item
                        .get("contact")
                        .and_then(Value::as_str)
                        .unwrap_or(default_kind)
                        .to_string();
                    let depth = item
                        .get("depth")
                        .or_else(|| item.get("avg_depth"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let vol = item.get("volume").and_then(Value::as_f64).unwrap_or(0.0);
                    pairs.push(KreateContactPair {
                        body_a: ba.to_string(),
                        body_b: bb.to_string(),
                        contact_kind: kind,
                        overlap_depth_m: depth,
                        overlap_volume_m3: vol,
                    });
                }
            }
        }
    };
    push_list(
        raw.get("overlapping").or_else(|| raw.get("overlaps")),
        "crossing",
    );
    push_list(raw.get("touching"), "touching");
    let unchecked = raw.get("unchecked_pairs").and_then(Value::as_u64);
    Ok((pairs, unchecked.unwrap_or(0)))
}

/// Converts discovered Kreate contact pairs into KThermo `ContactInterface` entries with TIM resistance `r_c`.
pub fn contacts_to_thermal_interfaces(
    pairs: &[KreateContactPair],
    default_tim_r_m2_k_w: f64,
) -> Vec<ContactInterface> {
    pairs
        .iter()
        .map(|p| ContactInterface {
            body_a: p.body_a.clone(),
            body_b: p.body_b.clone(),
            resistance_m2_k_w: default_tim_r_m2_k_w.max(0.0),
        })
        .collect()
}

/// Pulls mesh geometry (`faces=true, space="world"`) from `Kreate` and converts into `BodyPart`s.
pub fn pull_bodies_from_kreate(
    ep: &KreateEndpoint,
    only_selected: bool,
    default_material: SolidMaterialId,
) -> Result<Vec<BodyPart>, String> {
    pull_bodies_with_assignments(ep, only_selected, default_material, &BTreeMap::new())
}

/// Pulls mesh geometry from `Kreate`, honoring user-configured per-object thermal assignments
/// (material, heat load [W], fixed temperature [°C]) so live edits in Kreate preserve boundary conditions!
///
/// Uses Kreate's lossless binary `"export"` (`.glb`) + `kreate-io` fast path first (zero 100k-vertex
/// JSON truncation, ~10× faster on dense assemblies), with transparent fallback to per-object `"mesh"` JSON RPC.
pub fn pull_bodies_with_assignments(
    ep: &KreateEndpoint,
    only_selected: bool,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Result<Vec<BodyPart>, String> {
    let export_error =
        match pull_bodies_via_glb_export(ep, only_selected, default_material, assignments) {
            Ok(bodies) if !bodies.is_empty() => return Ok(bodies),
            Ok(_) => String::from("빈 장면"),
            Err(e) => e,
        };
    pull_bodies_via_mesh_json(ep, only_selected, default_material, assignments)
        .map_err(|e| format!("{e} (GLB 내보내기: {export_error})"))
}

fn pull_bodies_via_mesh_json(
    ep: &KreateEndpoint,
    only_selected: bool,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Result<Vec<BodyPart>, String> {
    let mut targets: Vec<KreateObjectSummary> = fetch_scene_objects(ep)?
        .0
        .into_iter()
        .filter(|(o, shown)| *shown && !crate::native_io::is_kthermo_helper_object(&o.name))
        .map(|(o, _)| o)
        .collect();
    if targets.is_empty() {
        return Err("Kreate 열린 문서에 메쉬(Mesh) 오브젝트가 없습니다".into());
    }
    if only_selected && targets.iter().any(|o| o.selected) {
        targets.retain(|o| o.selected);
    }

    let mut parts = Vec::with_capacity(targets.len());
    for obj in targets {
        let raw = call_kreate(
            ep,
            "mesh",
            json!({
                "object": obj.name,
                "space": "world",
                "faces": true,
                "limit": 100_000
            }),
        )?;
        let mesh = parse_kreate_mesh_json(&raw).map_err(|e| format!("'{}': {e}", obj.name))?;
        parts.push((obj.name, mesh));
    }
    Ok(assign_thermal_loads(parts, default_material, assignments))
}

/// Gives pulled meshes their material and loads: what the user assigned, or a guess from the name.
pub(crate) fn assign_thermal_loads(
    parts: Vec<(String, TriMesh)>,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Vec<BodyPart> {
    let total = parts.len();
    let mut bodies: Vec<BodyPart> = parts
        .into_iter()
        .map(|(name, mesh)| {
            let (material, heat_power_w, fixed_temperature_k) = match assignments.get(&name) {
                Some(a) => (
                    a.material,
                    a.heat_power_w.max(0.0),
                    a.fixed_temperature_c.map(|c| c + 273.15),
                ),
                None => {
                    let material = infer_material_from_name(&name).unwrap_or(default_material);
                    let power = match infer_power_from_name(&name) {
                        None if total == 1 => 35.0,
                        inferred => inferred.unwrap_or(0.0),
                    };
                    let low = name.to_ascii_lowercase();
                    let cooled = low.contains("coldplate") || low.contains("cold_plate");
                    (material, power, cooled.then_some(295.15))
                }
            };
            BodyPart {
                name,
                material,
                mesh,
                shape: VolumeShape::CustomMesh,
                heat_power_w,
                fixed_temperature_k,
                custom_material: None,
                load_profile: kthermo_core::mesh3d::HeatLoadProfile::Constant,
            }
        })
        .collect();

    // Guarantee at least one active heat source so immediate thermal solve is meaningful
    if assignments.is_empty() && bodies.iter().all(|b| b.heat_power_w <= 0.0) {
        if let Some(first) = bodies.first_mut() {
            first.heat_power_w = 45.0;
        }
    }
    bodies
}

/// The words of an object name in lower case: `CPUDie_2` -> `cpu`, `die`, `2`.
fn name_words(name: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    let chars: Vec<char> = name.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let before = i.checked_sub(1).map(|k| chars[k]);
        let starts_word = before.is_some_and(|b| {
            (b.is_lowercase() && c.is_uppercase())
                || b.is_ascii_digit() != c.is_ascii_digit()
                || (b.is_uppercase()
                    && c.is_uppercase()
                    && chars.get(i + 1).is_some_and(|n| n.is_lowercase()))
        });
        if starts_word || !c.is_alphanumeric() {
            words.push(String::new());
        }
        if c.is_alphanumeric() {
            if let Some(word) = words.last_mut() {
                word.extend(c.to_lowercase());
            }
        }
    }
    words.retain(|w| !w.is_empty());
    words
}

/// Whether the name speaks of a chip die: `CPU_Die`, `cpudie1`, but not `Diesel`.
fn names_a_die(words: &[String]) -> bool {
    words.iter().any(|w| w.ends_with("die") || w == "dies")
}

/// Typical power [W] of a part whose name says that it makes heat.
fn infer_power_from_name(name: &str) -> Option<f64> {
    let low = name.to_ascii_lowercase();
    let words = name_words(name);
    let cell = words.iter().any(|w| w.ends_with("cell") || w == "cells");
    let source = names_a_die(&words)
        || cell
        || ["chip", "heater", "cpu", "gpu"]
            .iter()
            .any(|w| low.contains(w));
    source.then(|| {
        if low.contains("hotspot") {
            28.0
        } else if cell {
            10.0
        } else {
            45.0
        }
    })
}

/// Guesses the material from an object name. Short names count only as whole words, so that `Cube`,
/// `Circuit` or `Optimized` do not become copper or thermal paste.
pub fn infer_material_from_name(name: &str) -> Option<SolidMaterialId> {
    let low = name.to_ascii_lowercase();
    let words = name_words(name);
    let has = |parts: &[&str]| parts.iter().any(|p| low.contains(p));
    let word = |w: &str| words.iter().any(|x| x == w);
    if has(&["copper", "tube"]) || word("cu") {
        Some(SolidMaterialId::CopperC10200)
    } else if has(&["chip", "silicon"]) || names_a_die(&words) {
        Some(SolidMaterialId::SiliconDie)
    } else if has(&["pcb", "fr4"]) {
        Some(SolidMaterialId::Fr4Pcb)
    } else if has(&["steel", "pipe", "shell"]) {
        Some(SolidMaterialId::Stainless304)
    } else if has(&["insul"]) {
        Some(SolidMaterialId::MineralInsulation)
    } else if has(&["plastic", "case", "housing", "cover", "enclosure"]) {
        Some(SolidMaterialId::AbsPlastic)
    } else if has(&["paste"]) || word("tim") {
        Some(SolidMaterialId::ThermalPasteTim)
    } else {
        None
    }
}

/// Converts Kreate's `mesh_json` payload (vertices + polygon faces) into a triangulated `TriMesh`.
pub fn parse_kreate_mesh_json(raw: &Value) -> Result<TriMesh, String> {
    let verts_arr = raw
        .get("vertices")
        .and_then(Value::as_array)
        .ok_or("Kreate mesh JSON에 vertices 배열이 없습니다")?;
    let faces_arr = raw
        .get("faces")
        .and_then(Value::as_array)
        .ok_or("Kreate mesh JSON에 faces 배열이 없습니다")?;

    // Kreate sends at most 100 000 vertices and faces and only counts the rest.
    let omitted = raw.get("omitted").and_then(Value::as_u64).unwrap_or(0);
    let face_count = raw.get("face_count").and_then(Value::as_u64).unwrap_or(0);
    if omitted > 0 || face_count > faces_arr.len() as u64 {
        return Err(
            "메쉬가 너무 커서 일부만 받았습니다 (정점/면 100,000개 초과). Kreate에서 .glb로 저장해 불러오세요"
                .into(),
        );
    }

    let mut orig_to_dense: HashMap<u64, u32> = HashMap::with_capacity(verts_arr.len());
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(verts_arr.len());
    for (k, v) in verts_arr.iter().enumerate() {
        let p = v
            .get("position")
            .and_then(Value::as_array)
            .filter(|p| p.len() == 3)
            .and_then(|p| {
                let mut out = [0.0f32; 3];
                for (o, c) in out.iter_mut().zip(p) {
                    *o = c.as_f64()? as f32;
                }
                out.iter().all(|c| c.is_finite()).then_some(out)
            })
            .ok_or_else(|| format!("정점 {k}의 좌표가 올바르지 않습니다"))?;
        let index = v.get("index").and_then(Value::as_u64).unwrap_or(k as u64);
        orig_to_dense.insert(index, positions.len() as u32);
        positions.push(p);
    }

    let mut indices: Vec<[u32; 3]> = Vec::with_capacity(faces_arr.len() * 2);
    let mut corners = Vec::new();
    for (k, face) in faces_arr.iter().enumerate() {
        let ring: Vec<u32> = face
            .get("vertices")
            .and_then(Value::as_array)
            .and_then(|ring| {
                ring.iter()
                    .map(|v| orig_to_dense.get(&v.as_u64()?).copied())
                    .collect()
            })
            .ok_or_else(|| format!("면 {k}이(가) 없는 정점을 가리킵니다"))?;
        // Faces are polygons and may be concave, so a fan from the first corner is not enough.
        let points: Vec<Vec3> = ring
            .iter()
            .map(|&i| Vec3::from_array(positions[i as usize]))
            .collect();
        corners.clear();
        triangulate_polygon(&points, &mut corners);
        indices.extend(corners.iter().map(|t| t.map(|c| ring[c as usize])));
    }

    if positions.is_empty() || indices.is_empty() {
        return Err("Kreate 메쉬에 유효한 삼각형 면이 없습니다".into());
    }
    let mut mesh = TriMesh {
        positions,
        normals: Vec::new(),
        indices,
    };
    mesh.recompute_normals();
    Ok(mesh)
}

/// Generates a `Kreate` operator script (`kreate.ops.*`) that builds a 3D parametric finned heatsink
/// inside Kreate's active scene!
pub fn build_kreate_heatsink_script(hp: &HeatsinkParams) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let w = hp.base_width_m;
    let l = hp.base_length_m;
    let bt = hp.base_thickness_m;
    let fh = hp.fin_height_m;
    let ft = hp.fin_thickness_m;
    let (r, g, b) = match hp.material {
        SolidMaterialId::CopperC10200 => (0.85, 0.46, 0.25),
        SolidMaterialId::AbsPlastic => (0.26, 0.28, 0.32),
        _ => (0.76, 0.79, 0.83),
    };

    // Base plate
    let _ = writeln!(
        s,
        "kreate.ops.object.add_primitive(shape=\"cube\", size=0.1, location=(0.0, 0.0, {:.6}))",
        0.5 * bt
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.rename(name=\"KThermo_Heatsink_Base\")"
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
        w, l, bt
    );
    let _ = writeln!(
        s,
        "kreate.ops.material.set_properties(color=({:.3}, {:.3}, {:.3}), metallic=0.85, roughness=0.30)",
        r, g, b
    );

    // Extruded fins
    let n = hp.fin_count.max(2);
    let pitch = if n > 1 {
        (w - ft) / (n - 1) as f64
    } else {
        0.0
    };
    let z_fin = bt + 0.5 * fh;
    for i in 0..n {
        let x = -0.5 * w + 0.5 * ft + (i as f64) * pitch;
        let _ = writeln!(
            s,
            "kreate.ops.object.add_primitive(shape=\"cube\", size=0.05, location=({:.6}, 0.0, {:.6}))",
            x, z_fin
        );
        let _ = writeln!(
            s,
            "kreate.ops.object.rename(name=\"KThermo_Fin_{:02}\")",
            i + 1
        );
        let _ = writeln!(
            s,
            "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
            ft, l, fh
        );
        let _ = writeln!(
            s,
            "kreate.ops.material.set_properties(color=({:.3}, {:.3}, {:.3}), metallic=0.85, roughness=0.30)",
            r, g, b
        );
    }

    // Heat source CPU Die underneath
    let die_w = (0.032_f64).min(w * 0.6);
    let _ = writeln!(
        s,
        "kreate.ops.object.add_primitive(shape=\"cube\", size=0.03, location=(0.0, 0.0, -0.0012))"
    );
    let _ = writeln!(s, "kreate.ops.object.rename(name=\"KThermo_CPU_Die\")");
    let _ = writeln!(
        s,
        "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, 0.0024))",
        die_w, die_w
    );
    let _ = writeln!(
        s,
        "kreate.ops.material.set_properties(color=(0.92, 0.24, 0.14), metallic=0.35, roughness=0.25)"
    );
    s
}

/// Pushes a parametric heatsink directly into a live `Kreate` viewport (`atomic=true`).
pub fn push_heatsink_to_kreate(ep: &KreateEndpoint, hp: &HeatsinkParams) -> Result<Value, String> {
    let script = build_kreate_heatsink_script(hp);
    run_script(ep, &script, true)
}

/// Generates a `Kreate` operator script building a complete EV Cylindrical Battery Module
/// (`rows × cols` cells + Aluminum Liquid Cold-Plate + Inlet/Outlet Coolant Manifold Pipes).
pub fn build_kreate_battery_coldplate_script(spec: &BatteryColdplateSpec) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let rows = spec.rows.clamp(1, 6);
    let cols = spec.cols.clamp(1, 6);
    let d_cell = spec.cell_diameter_m.clamp(0.010, 0.050);
    let h_cell = spec.cell_height_m.clamp(0.030, 0.140);
    let pitch = (d_cell + spec.cell_gap_m).max(d_cell * 1.05);
    let plate_t = spec.coldplate_thickness_m.clamp(0.003, 0.020);
    let margin = 0.006;
    let plate_w = (cols as f64 - 1.0) * pitch + d_cell + 2.0 * margin;
    let plate_l = (rows as f64 - 1.0) * pitch + d_cell + 2.0 * margin;

    // Liquid Cold-Plate
    let _ = writeln!(
        s,
        "kreate.ops.object.add_primitive(shape=\"cube\", size=0.1, location=(0.0, 0.0, {:.6}))",
        -0.5 * plate_t
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.rename(name=\"KThermo_Battery_ColdPlate\")"
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
        plate_w, plate_l, plate_t
    );
    let _ = writeln!(
        s,
        "kreate.ops.material.set_properties(color=(0.30, 0.64, 0.88), metallic=0.82, roughness=0.28)"
    );

    // Coolant Inlet & Outlet Manifold Pipes along +/- X ends. Dimensions are measured along the
    // part's own axes, before its rotation, so the length of a cylinder is always the last one.
    let pipe_d = (plate_t * 1.15).clamp(0.006, 0.018);
    let pipe_len = 0.024;
    for (sign, name, col) in [
        (-1.0, "KThermo_Coolant_Inlet", "(0.16, 0.56, 0.96)"),
        (1.0, "KThermo_Coolant_Outlet", "(0.94, 0.44, 0.18)"),
    ] {
        let px = sign * (0.5 * plate_w + 0.5 * pipe_len);
        let _ = writeln!(
            s,
            "kreate.ops.object.add_primitive(shape=\"cylinder\", size={:.6}, segments=24, location=({:.6}, 0.0, {:.6}), rotation=(0.0, 1.570796, 0.0))",
            pipe_d, px, -0.5 * plate_t
        );
        let _ = writeln!(s, "kreate.ops.object.rename(name=\"{name}\")");
        let _ = writeln!(
            s,
            "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
            pipe_d, pipe_d, pipe_len
        );
        let _ = writeln!(
            s,
            "kreate.ops.material.set_properties(color={col}, metallic=0.75, roughness=0.32)"
        );
    }

    // Cylindrical Battery Cells
    let x0 = -0.5 * (cols as f64 - 1.0) * pitch;
    let y0 = -0.5 * (rows as f64 - 1.0) * pitch;
    for r in 0..rows {
        for c in 0..cols {
            let cx = x0 + c as f64 * pitch;
            let cy = y0 + r as f64 * pitch;
            let is_hot = r == 0 && c == 0 && spec.hotspot_multiplier > 1.01;
            let name = if is_hot {
                format!("KThermo_Cell_{}_{}_HotSpot", r + 1, c + 1)
            } else {
                format!("KThermo_Cell_{}_{}", r + 1, c + 1)
            };
            let color = if is_hot {
                "(0.95, 0.30, 0.18)"
            } else {
                "(0.22, 0.72, 0.48)"
            };
            let _ = writeln!(
                s,
                "kreate.ops.object.add_primitive(shape=\"cylinder\", size={:.6}, segments=24, location=({:.6}, {:.6}, {:.6}))",
                d_cell, cx, cy, 0.5 * h_cell
            );
            let _ = writeln!(s, "kreate.ops.object.rename(name=\"{name}\")");
            let _ = writeln!(
                s,
                "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
                d_cell, d_cell, h_cell
            );
            let _ = writeln!(
                s,
                "kreate.ops.material.set_properties(color={color}, metallic=0.62, roughness=0.35)"
            );
        }
    }
    s
}

/// Pushes a parametric EV Battery Module + Liquid Cold-Plate assembly live into `Kreate` (`atomic=true`).
pub fn push_battery_coldplate_to_kreate(
    ep: &KreateEndpoint,
    spec: &BatteryColdplateSpec,
) -> Result<Value, String> {
    let script = build_kreate_battery_coldplate_script(spec);
    run_script(ep, &script, true)
}

/// Generates a 3D Shell-and-Tube Heat Exchanger CAD assembly from KThermo's ε-NTU / LMTD design!
pub fn build_kreate_heat_exchanger_script(
    spec: &HeatExchangerSpec,
    res: &HeatExchangerResult,
) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    // Size tube bundle geometrically from required heat-transfer area A = N * pi * d_o * L
    let d_tube = 0.016_f64;
    let n_tubes = 7usize; // 1 center + 6 hexagonal ring
    let length = (spec.area_m2 / (n_tubes as f64 * std::f64::consts::PI * d_tube)).clamp(0.35, 2.4);
    let shell_d = 0.13_f64;
    let ring_r = 0.032_f64;

    // Outer Stainless Shell along X axis
    let _ = writeln!(
        s,
        "kreate.ops.object.add_primitive(shape=\"cylinder\", size={:.6}, segments=36, location=(0.0, 0.0, 0.0), rotation=(0.0, 1.570796, 0.0))",
        shell_d
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.rename(name=\"KThermo_HX_Shell_{:.0}kW\")",
        res.q_dot_w * 1e-3
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
        shell_d, shell_d, length
    );
    let _ = writeln!(
        s,
        "kreate.ops.material.set_properties(color=(0.68, 0.72, 0.78), metallic=0.88, roughness=0.28)"
    );

    // Copper Tube Bundle protruding slightly past tube sheets
    let tube_len = length + 0.08;
    for k in 0..n_tubes {
        let (ty, tz) = if k == 0 {
            (0.0, 0.0)
        } else {
            let ang = (k - 1) as f64 * std::f64::consts::TAU / 6.0;
            (ring_r * ang.cos(), ring_r * ang.sin())
        };
        let _ = writeln!(
            s,
            "kreate.ops.object.add_primitive(shape=\"cylinder\", size={:.6}, segments=18, location=(0.0, {:.6}, {:.6}), rotation=(0.0, 1.570796, 0.0))",
            d_tube, ty, tz
        );
        let _ = writeln!(
            s,
            "kreate.ops.object.rename(name=\"KThermo_HX_Tube_{:02}\")",
            k + 1
        );
        let _ = writeln!(
            s,
            "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
            d_tube, d_tube, tube_len
        );
        let _ = writeln!(
            s,
            "kreate.ops.material.set_properties(color=(0.86, 0.48, 0.26), metallic=0.90, roughness=0.24)"
        );
    }

    // Shell-side Hot Inlet (+Z left) & Outlet (-Z right) Nozzles
    let noz_d = 0.034;
    let noz_h = 0.065;
    for (nx, nz, name, col) in [
        (
            -0.36 * length,
            0.5 * shell_d + 0.4 * noz_h,
            "KThermo_HX_Hot_Inlet",
            "(0.95, 0.28, 0.16)",
        ),
        (
            0.36 * length,
            -(0.5 * shell_d + 0.4 * noz_h),
            "KThermo_HX_Hot_Outlet",
            "(0.94, 0.62, 0.22)",
        ),
        (
            0.5 * tube_len + 0.015,
            0.0,
            "KThermo_HX_Cold_Inlet",
            "(0.18, 0.58, 0.96)",
        ),
        (
            -(0.5 * tube_len + 0.015),
            0.0,
            "KThermo_HX_Cold_Outlet",
            "(0.36, 0.80, 0.72)",
        ),
    ] {
        let is_end = name.contains("Cold");
        let rot = if is_end {
            "(0.0, 1.570796, 0.0)"
        } else {
            "(0.0, 0.0, 0.0)"
        };
        let _ = writeln!(
            s,
            "kreate.ops.object.add_primitive(shape=\"cylinder\", size={:.6}, segments=24, location=({:.6}, 0.0, {:.6}), rotation={rot})",
            noz_d, nx, nz
        );
        let _ = writeln!(s, "kreate.ops.object.rename(name=\"{name}\")");
        if is_end {
            let _ = writeln!(
                s,
                "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, 0.045))",
                noz_d * 1.4,
                noz_d * 1.4
            );
        } else {
            let _ = writeln!(
                s,
                "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
                noz_d, noz_d, noz_h
            );
        }
        let _ = writeln!(
            s,
            "kreate.ops.material.set_properties(color={col}, metallic=0.72, roughness=0.30)"
        );
    }
    s
}

/// Pushes a 3D Shell-and-Tube Heat Exchanger CAD assembly live into `Kreate` (`atomic=true`).
pub fn push_heat_exchanger_to_kreate(
    ep: &KreateEndpoint,
    spec: &HeatExchangerSpec,
    res: &HeatExchangerResult,
) -> Result<Value, String> {
    let script = build_kreate_heat_exchanger_script(spec, res);
    run_script(ep, &script, true)
}

/// Folder for the files exchanged with Kreate, which only the current user can open. The temporary
/// folder of Linux is shared by all users: a file with a fixed name in it can belong to somebody
/// else, or be read and replaced by them.
fn exchange_dir() -> std::io::Result<PathBuf> {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    let shared_temp = cfg!(all(unix, not(target_os = "macos")));
    let dir = match DIR.get() {
        Some(dir) => dir,
        None => {
            let base = if shared_temp {
                std::env::var_os("XDG_RUNTIME_DIR")
                    .map(PathBuf::from)
                    .filter(|d| d.is_absolute() && d.is_dir())
            } else {
                Some(std::env::temp_dir())
            };
            let dir = match base {
                Some(base) => base.join("kthermo"),
                None => {
                    let id = crate::local_bridge::new_token()?;
                    std::env::temp_dir().join(format!("kthermo-{id}"))
                }
            };
            DIR.get_or_init(|| dir)
        }
    };
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)?;
    Ok(dir.clone())
}

/// Removes files that earlier sessions left in the exchange folder.
fn remove_old_overlays(dir: &Path) {
    const KEEP: Duration = Duration::from_secs(24 * 3600);
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|t| t.elapsed().is_ok_and(|age| age > KEEP));
        if old && entry.path().extension().is_some_and(|e| e == "glb") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Writes a coloured mesh and has Kreate import it (one undoable step).
fn import_overlay(
    ep: &KreateEndpoint,
    name: &str,
    mesh: &TriMesh,
    colors: &[[f32; 3]],
) -> Result<(PathBuf, Value), String> {
    let dir = exchange_dir().map_err(|e| e.to_string())?;
    remove_old_overlays(&dir);
    // Named after the process, so that the window and an MCP server do not write the same file.
    let path = dir.join(format!("{name}_{}.glb", std::process::id()));
    export_thermal_glb(&path, mesh, colors).map_err(|e| e.to_string())?;
    let reply = call_kreate(ep, "import", json!({ "path": path.to_string_lossy() }))?;
    Ok((path, reply))
}

/// Exports KThermo's exact per-vertex FLIR thermal heatmap `.glb` and imports it straight into `Kreate`
/// via Kreate's native `"import"` bridge RPC (single undoable step)!
pub fn push_thermal_glb_to_kreate(
    ep: &KreateEndpoint,
    sol: &ThermalSolution3D,
    colormap: ColormapKind,
) -> Result<(PathBuf, Value), String> {
    let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
    let cols: Vec<[f32; 3]> = sol
        .vertex_temps_k
        .iter()
        .map(|&tk| colormap.sample((tk - sol.t_min_k as f32) / span))
        .collect();
    let (abs, reply) = import_overlay(ep, "KThermo_Thermal_Overlay", &sol.combined_mesh, &cols)
        .map_err(|e| format!("열화상 GLB 전송 실패: {e}"))?;
    Ok((abs, reply))
}

/// Exports an exaggerated thermo-elastic thermal warpage `.glb` (colored by temperature) and
/// imports it directly into `Kreate` so CAD engineers can inspect thermal bow/expansion visually.
pub fn push_warped_glb_to_kreate(
    ep: &KreateEndpoint,
    scene: &kthermo_core::mesh3d::ThermalScene3D,
    sol: &ThermalSolution3D,
    colormap: ColormapKind,
    exaggeration_scale: f32,
) -> Result<(PathBuf, f64, Value), String> {
    let (warped_mesh, max_disp_um) =
        kthermo_core::solver3d::build_warped_mesh(scene, sol, exaggeration_scale.max(1.0));
    let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
    let cols: Vec<[f32; 3]> = sol
        .vertex_temps_k
        .iter()
        .map(|&tk| colormap.sample((tk - sol.t_min_k as f32) / span))
        .collect();
    let (abs, reply) = import_overlay(ep, "KThermo_Thermal_Warpage", &warped_mesh, &cols)
        .map_err(|e| format!("열변형 GLB 전송 실패: {e}"))?;
    Ok((abs, max_disp_um, reply))
}

/// Drops glowing 3D thermal hotspot marker spheres/pins inside `Kreate` at KThermo's exact simulated
/// `(x, y, z)` peak temperature location so CAD engineers immediately pinpoint thermal bottlenecks.
pub fn build_hotspot_markers_script(sol: &ThermalSolution3D) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let [hx, hy, hz] = sol.hotspot_pos;
    let extent = (sol.grid_max[0] - sol.grid_min[0])
        .max(sol.grid_max[1] - sol.grid_min[1])
        .max(sol.grid_max[2] - sol.grid_min[2])
        .max(0.02);
    let pin_r = (extent * 0.045).clamp(0.0025, 0.025);
    let pin_h = pin_r * 2.8;
    let t_max_c = sol.t_max_k - 273.15;

    // Glowing sphere at exact hotspot coordinate
    let _ = writeln!(
        s,
        "kreate.ops.object.add_primitive(shape=\"uv_sphere\", size={:.6}, segments=20, rings=12, location=({:.6}, {:.6}, {:.6}))",
        pin_r * 2.0,
        hx,
        hy,
        hz
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.rename(name=\"KThermo_Hotspot_{:.1}C\")",
        t_max_c
    );
    let _ = writeln!(
        s,
        "kreate.ops.material.set_properties(color=(1.0, 0.16, 0.06), metallic=0.10, roughness=0.20)"
    );

    // Inverted pointer cone hovering slightly above the hotspot
    let _ = writeln!(
        s,
        "kreate.ops.object.add_primitive(shape=\"cone\", size={:.6}, segments=18, location=({:.6}, {:.6}, {:.6}), rotation=(3.141593, 0.0, 0.0))",
        pin_h,
        hx,
        hy,
        hz + pin_r * 2.6
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.rename(name=\"KThermo_Hotspot_Pin_{:.1}C\")",
        t_max_c
    );
    let _ = writeln!(
        s,
        "kreate.ops.object.set_dimensions(dimensions=({:.6}, {:.6}, {:.6}))",
        pin_r * 1.8,
        pin_r * 1.8,
        pin_h
    );
    let _ = writeln!(
        s,
        "kreate.ops.material.set_properties(color=(1.0, 0.72, 0.08), metallic=0.15, roughness=0.22)"
    );
    s
}

/// Pushes 3D hotspot markers live into `Kreate` (`atomic=true`).
pub fn push_hotspot_markers_to_kreate(
    ep: &KreateEndpoint,
    sol: &ThermalSolution3D,
) -> Result<Value, String> {
    let script = build_hotspot_markers_script(sol);
    run_script(ep, &script, true)
}

/// Applies simulated body-level thermal colors back onto matching object names inside `Kreate`!
pub fn push_thermal_colors_to_kreate(
    ep: &KreateEndpoint,
    body_temps: &[(String, f64)],
    t_min_k: f64,
    t_max_k: f64,
    colormap: ColormapKind,
) -> Result<Value, String> {
    use std::fmt::Write as _;
    let span = (t_max_k - t_min_k).max(1.0);
    let mut script = String::new();
    for (name, t_k) in body_temps {
        let norm = ((*t_k - t_min_k) / span).clamp(0.0, 1.0) as f32;
        let [r, g, b] = colormap.sample(norm);
        // Kreate reads strings with Rust's escapes. A name may hold quotes and even line breaks,
        // which would end the line and run the rest of the name as a command.
        let _ = writeln!(
            script,
            "kreate.ops.material.set_properties(object={name:?}, color=({r:.4}, {g:.4}, {b:.4}), roughness=0.38)"
        );
    }
    if script.trim().is_empty() {
        return Err("적용할 부품 온도 데이터가 없습니다".into());
    }
    run_script(ep, &script, false)
}

/// Lossless binary `.glb` pull via Kreate's `"export"` RPC + `kreate-io` parser.
/// Avoids JSON vertex serialization overhead and the 100k-vertex `"mesh"` RPC limit.
pub fn pull_bodies_via_glb_export(
    ep: &KreateEndpoint,
    only_selected: bool,
    default_material: SolidMaterialId,
    assignments: &BTreeMap<String, KreateThermalAssignment>,
) -> Result<Vec<BodyPart>, String> {
    let mut selected_names = Vec::new();
    if only_selected {
        if let Ok(ctx) = call_kreate(ep, "context", json!({})) {
            if let Some(arr) = ctx.get("selected").and_then(Value::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        selected_names.push(s.to_string());
                    }
                }
            }
        }
    }

    static PULLS: AtomicU64 = AtomicU64::new(0);
    let tmp_glb = exchange_dir().map_err(|e| e.to_string())?.join(format!(
        "kreate_pull_{}_{}.glb",
        std::process::id(),
        PULLS.fetch_add(1, Ordering::Relaxed)
    ));
    let bytes =
        call_kreate(ep, "export", json!({ "path": tmp_glb.to_string_lossy() })).and_then(|_| {
            std::fs::read(&tmp_glb)
                .map_err(|e| format!("Kreate export GLB 읽기 실패 ({}): {e}", tmp_glb.display()))
        });
    let _ = std::fs::remove_file(&tmp_glb);
    let bytes = bytes?;

    let filter = if only_selected && !selected_names.is_empty() {
        Some(selected_names.as_slice())
    } else {
        None
    };
    crate::native_io::load_kreate_or_cad_bytes(
        "kreate_live_export.glb",
        &bytes,
        filter,
        default_material,
        assignments,
    )
}

/// Exports KThermo's 3D SIMP organic topology optimization mesh (colored by optimized temperature)
/// as a binary `.glb` and imports it straight into `Kreate` (single undoable step)!
pub fn push_topology_to_kreate(
    ep: &KreateEndpoint,
    topo: &TopologyOptResult,
    colormap: ColormapKind,
) -> Result<(PathBuf, Value), String> {
    if topo.extracted_mesh.positions.is_empty() || topo.extracted_mesh.indices.is_empty() {
        return Err("전송할 3D SIMP 위상최적화 메쉬가 비어 있습니다".into());
    }
    let [nx, ny, nz] = topo.dims;
    let [sx, sy, sz] = topo.domain_size_m;
    let t_min = topo.temps_c.iter().copied().fold(f32::INFINITY, f32::min);
    let t_max = topo
        .temps_c
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let span = (t_max - t_min).max(1.0);

    let cols: Vec<[f32; 3]> = topo
        .extracted_mesh
        .positions
        .iter()
        .map(|p| {
            let ix = (((p[0] + 0.5 * sx) / sx.max(1e-6)) * nx as f32)
                .clamp(0.0, (nx.saturating_sub(1)) as f32) as usize;
            let iy = (((p[1] + 0.5 * sy) / sy.max(1e-6)) * ny as f32)
                .clamp(0.0, (ny.saturating_sub(1)) as f32) as usize;
            let iz = ((p[2] / sz.max(1e-6)) * nz as f32).clamp(0.0, (nz.saturating_sub(1)) as f32)
                as usize;
            let idx = (iz * ny + iy) * nx + ix;
            let tc = topo.temps_c.get(idx).copied().unwrap_or(t_min);
            colormap.sample(((tc - t_min) / span).clamp(0.0, 1.0))
        })
        .collect();

    let (abs, reply) = import_overlay(ep, "KThermo_Topology_SIMP", &topo.extracted_mesh, &cols)
        .map_err(|e| format!("SIMP 위상최적화 GLB 전송 실패: {e}"))?;
    Ok((abs, reply))
}

/// Converts KThermo's 3D CFD coolant streamlines and/or 3D heat-flux streamlines into colored
/// 3D hexagonal streamtubes (`.glb`) and imports them directly into `Kreate`!
pub fn push_flow_overlay_to_kreate(
    ep: &KreateEndpoint,
    sol: &ThermalSolution3D,
    include_cfd: bool,
    include_flux: bool,
) -> Result<(PathBuf, usize, Value), String> {
    let extent = (sol.grid_max[0] - sol.grid_min[0])
        .max(sol.grid_max[1] - sol.grid_min[1])
        .max(sol.grid_max[2] - sol.grid_min[2])
        .max(0.02);
    let tube_radius = (extent * 0.0055).clamp(0.00025, 0.0035);

    let mut polylines: Vec<Vec<([f32; 3], [f32; 3])>> = Vec::new();
    let t_min = sol.t_min_k as f32;
    let t_span = (sol.t_max_k - sol.t_min_k).max(1.0) as f32;

    if include_cfd {
        if let Some(ref cfd) = sol.cfd_result {
            let tf_min = cfd.t_inlet_k as f32;
            let tf_span = (cfd.t_outlet_k - cfd.t_inlet_k).max(1.0) as f32;
            for line in &cfd.streamlines {
                if line.points.len() < 2 {
                    continue;
                }
                let pts: Vec<([f32; 3], [f32; 3])> = line
                    .points
                    .iter()
                    .map(|p| {
                        // Cool cyan -> warm amber along fluid heating
                        let u = ((p.t_fluid_k - tf_min) / tf_span).clamp(0.0, 1.0);
                        let col = [
                            0.14 + 0.84 * u,
                            0.78 - 0.14 * u,
                            0.95 * (1.0 - u) + 0.18 * u,
                        ];
                        (p.pos, col)
                    })
                    .collect();
                polylines.push(pts);
            }
        }
    }

    if include_flux {
        for line in &sol.flux_streamlines {
            if line.points.len() < 2 {
                continue;
            }
            let pts: Vec<([f32; 3], [f32; 3])> = line
                .points
                .iter()
                .map(|p| {
                    // Platinum gold (hot source) -> coral magenta (cooled sink)
                    let u = ((p.temp_k - t_min) / t_span).clamp(0.0, 1.0);
                    let col = [0.96, 0.32 + 0.62 * u, 0.28 + 0.56 * u * u];
                    (p.pos, col)
                })
                .collect();
            polylines.push(pts);
        }
    }

    if polylines.is_empty() {
        return Err(
            "전송할 3D 유선/열흐름 데이터가 없습니다. 먼저 3D 열해석 또는 CFD 해석을 실행하세요."
                .into(),
        );
    }

    let line_count = polylines.len();
    let (mesh, cols) = crate::native_io::build_colored_streamtube_mesh(&polylines, tube_radius);
    if mesh.indices.is_empty() {
        return Err("스트림튜브 메쉬 생성 결과가 비어 있습니다".into());
    }

    let (abs, reply) = import_overlay(ep, "KThermo_Flow_Overlay", &mesh, &cols)
        .map_err(|e| format!("유선 오버레이 GLB 전송 실패: {e}"))?;
    Ok((abs, line_count, reply))
}

/// Pushes an NSGA-II Pareto optimal heatsink candidate directly into a live `Kreate` scene.
pub fn push_pareto_best_to_kreate(
    ep: &KreateEndpoint,
    cfg: &ParetoOptConfig,
    best: &ParetoDesignPoint,
) -> Result<Value, String> {
    let hp = pareto_to_heatsink_params(cfg, best);
    push_heatsink_to_kreate(ep, &hp)
}

/// Triggers Kreate's native `"undo"` step via bridge.
pub fn kreate_undo(ep: &KreateEndpoint) -> Result<Value, String> {
    call_kreate(ep, "undo", json!({}))
}

/// Triggers Kreate's native `"redo"` step via bridge.
pub fn kreate_redo(ep: &KreateEndpoint) -> Result<Value, String> {
    call_kreate(ep, "redo", json!({}))
}

/// Captures a PNG screenshot of Kreate's live 3D CAD viewport via Kreate's `"capture"` RPC.
pub fn capture_kreate_viewport(
    ep: &KreateEndpoint,
    save_path: Option<&Path>,
) -> Result<Value, String> {
    let params = if let Some(p) = save_path {
        json!({ "path": p.to_string_lossy() })
    } else {
        json!({})
    };
    call_kreate(ep, "capture", params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn mock_kreate_bridge_full_codesign_roundtrip() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let token = "0123456789abcdef0123456789abcdef".to_string();
        let tok_srv = token.clone();

        let srv = std::thread::spawn(move || {
            // 10 requests: context + export(err->fallback) + scene + mesh + overlaps + 3 runs + import + undo
            for _ in 0..10 {
                let (stream, _) = listener.accept().unwrap();
                let mut out = stream.try_clone().unwrap();
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let req: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(req["token"].as_str(), Some(tok_srv.as_str()));
                let reply = match req["method"].as_str().unwrap() {
                    "context" => json!({ "ok": { "selected": ["Kreate_Block"] } }),
                    "export" => json!({ "error": "mock export disabled to test JSON fallback" }),
                    "scene" => json!({
                        "ok": {
                            "objects": [{
                                "name": "Kreate_Block",
                                "type": "mesh",
                                "selected": true,
                                "dimensions": [0.04, 0.04, 0.02],
                                "location": [0.0, 0.0, 0.01],
                                "vertices": 8,
                                "faces": 6
                            }]
                        }
                    }),
                    "mesh" => json!({
                        "ok": {
                            "object": "Kreate_Block",
                            "vertices": [
                                {"index": 0, "position": [-0.02, -0.02, 0.0]},
                                {"index": 1, "position": [ 0.02, -0.02, 0.0]},
                                {"index": 2, "position": [ 0.02,  0.02, 0.0]},
                                {"index": 3, "position": [-0.02,  0.02, 0.0]},
                                {"index": 4, "position": [-0.02, -0.02, 0.02]},
                                {"index": 5, "position": [ 0.02, -0.02, 0.02]},
                                {"index": 6, "position": [ 0.02,  0.02, 0.02]},
                                {"index": 7, "position": [-0.02,  0.02, 0.02]}
                            ],
                            "faces": [
                                {"index": 0, "vertices": [0, 3, 2, 1]},
                                {"index": 1, "vertices": [4, 5, 6, 7]},
                                {"index": 2, "vertices": [0, 1, 5, 4]},
                                {"index": 3, "vertices": [2, 3, 7, 6]},
                                {"index": 4, "vertices": [1, 2, 6, 5]},
                                {"index": 5, "vertices": [3, 0, 4, 7]}
                            ]
                        }
                    }),
                    "overlaps" => json!({
                        "ok": {
                            "overlaps": [],
                            "touching": [
                                {"a": "CPU_Die", "b": "Kreate_Block", "contact": "touching", "depth": 0.0001}
                            ]
                        }
                    }),
                    "import" => {
                        let p = req["params"]["path"].as_str().unwrap();
                        assert!(p.ends_with(".glb"));
                        json!({"ok": {"imported": p}})
                    }
                    "undo" => json!({"ok": {"undone": true}}),
                    "run" => json!({"ok": {"lines": [{"ok": true}]}}),
                    other => panic!("unexpected method {other}"),
                };
                writeln!(out, "{reply}").unwrap();
            }
        });

        let ep = KreateEndpoint {
            port,
            token,
            pid: Some(1234),
            source_file: PathBuf::from("mock_bridge.json"),
        };

        // 1. Pull with custom thermal assignment (exercises fallback from export -> scene+mesh)
        let mut assignments = BTreeMap::new();
        assignments.insert(
            "Kreate_Block".to_string(),
            KreateThermalAssignment {
                material: SolidMaterialId::CopperC10200,
                heat_power_w: 77.0,
                fixed_temperature_c: None,
            },
        );
        let bodies =
            pull_bodies_with_assignments(&ep, true, SolidMaterialId::Aluminum6063, &assignments)
                .expect("pull ok");
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].material, SolidMaterialId::CopperC10200);
        assert_eq!(bodies[0].heat_power_w, 77.0);
        assert_eq!(bodies[0].mesh.indices.len(), 12);

        // 2. Contact auto-detection via "overlaps"
        let contacts = detect_kreate_contacts(&ep, 0.001, true).expect("overlaps ok");
        assert_eq!(contacts.len(), 1);
        assert_eq!(contacts[0].body_a, "CPU_Die");
        let ifaces = contacts_to_thermal_interfaces(&contacts, 25e-6);
        assert_eq!(ifaces.len(), 1);

        // 3. Push heatsink, battery cold-plate, shell-and-tube HX
        push_heatsink_to_kreate(
            &ep,
            &HeatsinkParams {
                fin_count: 5,
                ..Default::default()
            },
        )
        .expect("heatsink push ok");
        push_battery_coldplate_to_kreate(&ep, &BatteryColdplateSpec::default())
            .expect("battery push ok");
        let hx_spec = HeatExchangerSpec::default();
        let hx_res = kthermo_core::hx::solve_heat_exchanger(&hx_spec);
        push_heat_exchanger_to_kreate(&ep, &hx_spec, &hx_res).expect("hx push ok");

        // 4. Push per-vertex thermal GLB overlay + undo
        let scene = kthermo_core::mesh3d::ThermalScene3D {
            grid_resolution: 18,
            ..Default::default()
        };
        let sol = kthermo_core::solver3d::solve_thermal_3d(&scene).unwrap();
        let (_p, imp) =
            push_thermal_glb_to_kreate(&ep, &sol, ColormapKind::Ironbow).expect("glb import ok");
        assert!(imp["imported"].as_str().unwrap().ends_with(".glb"));
        kreate_undo(&ep).expect("undo ok");

        srv.join().unwrap();
    }

    #[test]
    fn native_kreate_container_and_glb_export_and_cae_pushes() {
        // 1. Build a real Kreate Document with two parts (CPU_Die + Copper_Spreader)
        let mut doc = kreate_scene::Document::new();
        let m_die = kreate_mesh::primitives::cube(0.02);
        let m_spreader = kreate_mesh::primitives::cube(0.06);
        doc.add_mesh_object("CPU_Die", m_die.clone());
        doc.add_mesh_object("Copper_Spreader", m_spreader.clone());

        // Save as native `.kreate` bytes via kreate-io and load directly into KThermo BodyParts
        let mut kreate_buf = Vec::new();
        kreate_io::container::write_to(
            std::io::Cursor::new(&mut kreate_buf),
            &doc,
            &kreate_io::container::Manifest::default(),
            &[],
        )
        .expect("write .kreate");
        let bodies = crate::native_io::load_kreate_or_cad_bytes(
            "assembly.kreate",
            &kreate_buf,
            None,
            SolidMaterialId::Aluminum6063,
            &BTreeMap::new(),
        )
        .expect("load .kreate");
        assert_eq!(bodies.len(), 2);
        assert!(bodies.iter().any(|b| {
            b.name == "CPU_Die" && b.material == SolidMaterialId::SiliconDie && b.heat_power_w > 0.0
        }));
        assert!(bodies
            .iter()
            .any(|b| b.name == "Copper_Spreader" && b.material == SolidMaterialId::CopperC10200));

        // 2. Test lossless binary `.glb` pull + 3D SIMP topology push + CFD/flux streamtube push!
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let token = "fedcba9876543210fedcba9876543210".to_string();
        let tok_srv = token.clone();
        let (glb_bytes, _notes) = kreate_io::gltf_export::write_gltf(
            &[
                ("CPU_Die".to_string(), &m_die),
                ("Copper_Spreader".to_string(), &m_spreader),
            ],
            &[],
            &Default::default(),
        );

        let srv = std::thread::spawn(move || {
            for _ in 0..3 {
                let (stream, _) = listener.accept().unwrap();
                let mut out = stream.try_clone().unwrap();
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let req: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(req["token"].as_str(), Some(tok_srv.as_str()));
                let reply = match req["method"].as_str().unwrap() {
                    "export" => {
                        let p = req["params"]["path"].as_str().unwrap();
                        std::fs::write(p, &glb_bytes).unwrap();
                        json!({"ok": {"exported": p}})
                    }
                    "import" => {
                        let p = req["params"]["path"].as_str().unwrap();
                        assert!(std::path::Path::new(p).exists());
                        assert!(p.ends_with(".glb"));
                        json!({"ok": {"imported": p}})
                    }
                    other => panic!("unexpected method {other}"),
                };
                writeln!(out, "{reply}").unwrap();
            }
        });

        let ep = KreateEndpoint {
            port,
            token,
            pid: Some(4321),
            source_file: PathBuf::from("mock_glb_bridge.json"),
        };

        // Fast binary GLB pull (no `scene` or `mesh` JSON calls needed!)
        let pulled = pull_bodies_with_assignments(
            &ep,
            false,
            SolidMaterialId::Aluminum6063,
            &BTreeMap::new(),
        )
        .expect("binary glb pull");
        assert_eq!(pulled.len(), 2);

        // Push 3D SIMP Topology Optimization mesh to Kreate
        let topo_cfg = kthermo_core::topology_opt::TopologyOptConfig {
            dims: [8, 8, 5],
            iterations: 8,
            ..Default::default()
        };
        let topo = kthermo_core::topology_opt::run_thermal_topology_opt(&topo_cfg).unwrap();
        let (_tp, t_imp) =
            push_topology_to_kreate(&ep, &topo, ColormapKind::Ironbow).expect("topo push");
        assert!(t_imp["imported"].as_str().unwrap().contains("Topology"));

        // Push 3D Heat-Flux + CFD Streamtubes to Kreate
        let mut scene = kthermo_core::mesh3d::ThermalScene3D {
            grid_resolution: 18,
            ..Default::default()
        };
        scene.cfd.enabled = true;
        let sol = kthermo_core::solver3d::solve_thermal_3d(&scene).unwrap();
        let (_fp, n_lines, f_imp) =
            push_flow_overlay_to_kreate(&ep, &sol, true, true).expect("flow push");
        assert!(n_lines > 0);
        assert!(f_imp["imported"].as_str().unwrap().contains("Flow"));

        srv.join().unwrap();
    }

    #[test]
    fn live_kreate_collab_relay_sync_roundtrip() {
        // Spin up a real in-process kreate-collab Relay server!
        let relay = kreate_collab::Relay::start(
            "127.0.0.1:0",
            kreate_collab::RelayConfig {
                key: "kthermo-test-key".into(),
                ..Default::default()
            },
        )
        .expect("start kreate relay");
        let addr = relay.addr().to_string();

        // Host (simulating Kreate) connects and seeds a 3D scene
        let host = kreate_collab::client::Connection::open(
            &addr,
            "KreateHost",
            "main",
            "kthermo-test-key",
        )
        .expect("host connect");
        let welcome = host.wait(Duration::from_secs(3)).expect("host welcome");
        assert!(matches!(
            welcome,
            kreate_collab::client::Incoming::Frame(f)
                if matches!(f.msg, kreate_collab::wire::Msg::Welcome { seeded: false, .. })
        ));

        let mut doc = kreate_scene::Document::new();
        doc.add_mesh_object("Heatsink_Live", kreate_mesh::primitives::cube(0.05));
        let snap_bytes = kreate_io::sync::encode_all(&doc).expect("encode snapshot");
        host.send(kreate_collab::wire::Frame::with_body(
            kreate_collab::wire::Msg::Patch,
            snap_bytes,
        ));
        let _ = host.wait(Duration::from_secs(2));

        // KThermo subscribes via KreateSessionLink (same path used by Desktop & Android!)
        let mut link = crate::collab_link::KreateSessionLink::new(&addr, "kthermo-test-key");
        let mut got_scene = false;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            for ev in link.poll() {
                if let crate::collab_link::KreateSessionEvent::SceneUpdated { body_count, .. } = ev
                {
                    assert_eq!(body_count, 1);
                    got_scene = true;
                }
            }
            if got_scene {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            got_scene,
            "KThermo KreateSessionLink should receive seeded scene"
        );
        assert!(link.is_live());

        let bodies = link
            .extract_bodies(SolidMaterialId::Aluminum6063, &BTreeMap::new())
            .expect("extract live bodies");
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].name, "Heatsink_Live");
        assert!(!bodies[0].mesh.indices.is_empty());

        drop(link);
        drop(host);
        drop(relay);
    }
}
