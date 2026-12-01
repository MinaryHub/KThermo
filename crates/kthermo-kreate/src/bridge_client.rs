//! Live TCP bridge client to a running `Kreate` instance (`bridge.json` / `bridges/<pid>.json`).
//!
//! Speaks Kreate's exact JSON-per-line authenticated protocol:
//! `-> {"token": "...", "method": "scene" | "mesh" | "run", "params": {...}}`
//! `<- {"ok": {...}}` or `{"error": "..."}`

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use kthermo_core::hx::HeatsinkParams;
use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::{BodyPart, TriMesh, VolumeShape};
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
    pub vertex_count: usize,
    pub face_count: usize,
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
    let port = val.get("port")?.as_u64()? as u16;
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

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .map_err(|e| format!("Kreate 응답 수신 실패: {e}"))?;
    if n == 0 {
        return Err("Kreate 연결이 닫혔습니다".into());
    }
    let resp: Value =
        serde_json::from_str(&line).map_err(|e| format!("Kreate JSON 파싱 오류: {e}"))?;
    if let Some(ok) = resp.get("ok") {
        Ok(ok.clone())
    } else if let Some(err) = resp.get("error").and_then(Value::as_str) {
        Err(err.to_string())
    } else {
        Err("Kreate 응답에 ok/error 필드가 없습니다".into())
    }
}

/// Lists mesh objects currently open in `Kreate`.
pub fn list_kreate_meshes(ep: &KreateEndpoint) -> Result<Vec<KreateObjectSummary>, String> {
    let scene = call_kreate(ep, "scene", json!({ "compact": false }))?;
    let mut out = Vec::new();
    if let Some(objs) = scene.get("objects").and_then(Value::as_array) {
        for obj in objs {
            let kind = obj
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("mesh")
                .to_string();
            if kind != "mesh" {
                continue;
            }
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Object")
                .to_string();
            let selected = obj
                .get("selected")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let dims = obj
                .get("dimensions")
                .and_then(Value::as_array)
                .map(|a| {
                    [
                        a.first().and_then(Value::as_f64).unwrap_or(0.0),
                        a.get(1).and_then(Value::as_f64).unwrap_or(0.0),
                        a.get(2).and_then(Value::as_f64).unwrap_or(0.0),
                    ]
                })
                .unwrap_or([0.0; 3]);
            let vertex_count = obj.get("vertices").and_then(Value::as_u64).unwrap_or(0) as usize;
            let face_count = obj.get("faces").and_then(Value::as_u64).unwrap_or(0) as usize;
            out.push(KreateObjectSummary {
                name,
                kind,
                selected,
                dimensions_m: dims,
                vertex_count,
                face_count,
            });
        }
    }
    Ok(out)
}

/// Pulls mesh geometry (`faces=true, space="world"`) from `Kreate` and converts into `BodyPart`s.
/// If `only_selected` is true and at least one mesh is selected in Kreate, pulls only selected meshes;
/// otherwise pulls all visible mesh objects!
pub fn pull_bodies_from_kreate(
    ep: &KreateEndpoint,
    only_selected: bool,
    default_material: SolidMaterialId,
) -> Result<Vec<BodyPart>, String> {
    let objs = list_kreate_meshes(ep)?;
    if objs.is_empty() {
        return Err("Kreate 열린 문서에 메쉬(Mesh) 오브젝트가 없습니다".into());
    }
    let has_selected = objs.iter().any(|o| o.selected);
    let targets: Vec<&KreateObjectSummary> = if only_selected && has_selected {
        objs.iter().filter(|o| o.selected).collect()
    } else {
        objs.iter().collect()
    };

    let mut bodies = Vec::with_capacity(targets.len());
    for (idx, obj) in targets.iter().enumerate() {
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
        let mesh = parse_kreate_mesh_json(&raw)?;
        let mat = infer_material_from_name(&obj.name).unwrap_or(default_material);
        // Give first heat-generating looking body (or first body if none) a sensible default power
        let power = if obj.name.to_ascii_lowercase().contains("die")
            || obj.name.to_ascii_lowercase().contains("chip")
            || obj.name.to_ascii_lowercase().contains("heater")
        {
            45.0
        } else if idx == 0 && targets.len() == 1 {
            35.0
        } else {
            0.0
        };
        bodies.push(BodyPart {
            name: obj.name.clone(),
            material: mat,
            mesh,
            shape: VolumeShape::CustomMesh,
            heat_power_w: power,
            fixed_temperature_k: None,
        });
    }
    Ok(bodies)
}

fn infer_material_from_name(name: &str) -> Option<SolidMaterialId> {
    let low = name.to_ascii_lowercase();
    if low.contains("copper") || low.contains("cu") {
        Some(SolidMaterialId::CopperC10200)
    } else if low.contains("die") || low.contains("chip") || low.contains("silicon") {
        Some(SolidMaterialId::SiliconDie)
    } else if low.contains("pcb") || low.contains("fr4") {
        Some(SolidMaterialId::Fr4Pcb)
    } else if low.contains("steel") || low.contains("pipe") {
        Some(SolidMaterialId::Stainless304)
    } else if low.contains("insul") {
        Some(SolidMaterialId::MineralInsulation)
    } else if low.contains("tim") || low.contains("paste") {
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

    let mut orig_to_dense: HashMap<u32, u32> = HashMap::with_capacity(verts_arr.len());
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(verts_arr.len());

    for (k, v) in verts_arr.iter().enumerate() {
        let orig_idx = v.get("index").and_then(Value::as_u64).unwrap_or(k as u64) as u32;
        let pos = v
            .get("position")
            .and_then(Value::as_array)
            .ok_or("vertex position 누락")?;
        if pos.len() < 3 {
            continue;
        }
        let p = [
            pos[0].as_f64().unwrap_or(0.0) as f32,
            pos[1].as_f64().unwrap_or(0.0) as f32,
            pos[2].as_f64().unwrap_or(0.0) as f32,
        ];
        let dense = positions.len() as u32;
        positions.push(p);
        orig_to_dense.insert(orig_idx, dense);
    }

    let mut indices: Vec<[u32; 3]> = Vec::with_capacity(faces_arr.len() * 2);
    for face in faces_arr {
        let Some(ring) = face.get("vertices").and_then(Value::as_array) else {
            continue;
        };
        let mapped: Vec<u32> = ring
            .iter()
            .filter_map(|vi| {
                vi.as_u64()
                    .and_then(|u| orig_to_dense.get(&(u as u32)).copied())
            })
            .collect();
        if mapped.len() >= 3 {
            for i in 1..(mapped.len() - 1) {
                indices.push([mapped[0], mapped[i], mapped[i + 1]]);
            }
        }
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
    call_kreate(
        ep,
        "run",
        json!({
            "script": script,
            "atomic": true
        }),
    )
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
        let safe_name = name.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = writeln!(
            script,
            "kreate.ops.material.set_properties(object=\"{safe_name}\", color=({r:.4}, {g:.4}, {b:.4}), roughness=0.38)"
        );
    }
    if script.trim().is_empty() {
        return Err("적용할 부품 온도 데이터가 없습니다".into());
    }
    call_kreate(ep, "run", json!({ "script": script, "atomic": false }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn mock_kreate_bridge_pull_mesh_and_push_heatsink_roundtrip() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let token = "0123456789abcdef0123456789abcdef".to_string();
        let tok_srv = token.clone();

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
                    "scene" => json!({
                        "ok": {
                            "objects": [{
                                "name": "Kreate_Block",
                                "type": "mesh",
                                "selected": true,
                                "dimensions": [0.04, 0.04, 0.02],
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
                    "run" => {
                        let script = req["params"]["script"].as_str().unwrap();
                        assert!(script.contains("KThermo_Heatsink_Base"));
                        json!({"ok": {"lines": [{"ok": true}]}})
                    }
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
        let bodies =
            pull_bodies_from_kreate(&ep, true, SolidMaterialId::Aluminum6063).expect("pull ok");
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0].name, "Kreate_Block");
        // 6 quads -> 12 triangles
        assert_eq!(bodies[0].mesh.indices.len(), 12);

        let hp = HeatsinkParams {
            fin_count: 5,
            ..Default::default()
        };
        let res = push_heatsink_to_kreate(&ep, &hp).expect("push ok");
        assert_eq!(res["lines"][0]["ok"], true);
        srv.join().unwrap();
    }
}
