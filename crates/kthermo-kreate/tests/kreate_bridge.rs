//! Behaviour towards a running Kreate, checked against a stand-in that answers in the format of
//! Kreate 0.21 (`apps/kreate/src/connector.rs`).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use kreate_scene::Document;
use kthermo_core::hx::{solve_heat_exchanger, HeatExchangerSpec, HeatsinkParams};
use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::BatteryColdplateSpec;
use kthermo_core::ColormapKind;
use kthermo_kreate::bridge_client::*;
use kthermo_kreate::collab_link::{KreateSessionEvent, KreateSessionLink};
use kthermo_kreate::native_io::bodies_from_kreate_document;

/// Answers `calls` requests with `answer(method, params)` and returns the requests.
fn kreate(
    calls: usize,
    answer: impl Fn(&str, &Value) -> Value + Send + 'static,
) -> (KreateEndpoint, std::thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        (0..calls)
            .map(|_| {
                let (stream, _) = listener.accept().unwrap();
                let mut out = stream.try_clone().unwrap();
                let mut line = String::new();
                BufReader::new(stream).read_line(&mut line).unwrap();
                let req: Value = serde_json::from_str(&line).unwrap();
                let reply = answer(req["method"].as_str().unwrap(), &req["params"]);
                writeln!(out, "{reply}").unwrap();
                req
            })
            .collect()
    });
    let ep = KreateEndpoint {
        port,
        token: "t".into(),
        pid: None,
        source_file: PathBuf::new(),
    };
    (ep, server)
}

/// Runs a `kreate.ops` script the way Kreate does and returns name -> world size and centre [mm].
fn build(script: &str) -> BTreeMap<String, ([i64; 3], [i64; 3])> {
    fn arg<'a>(line: &'a str, name: &str) -> Option<&'a str> {
        let at = line.find(&format!("{name}="))? + name.len() + 1;
        let rest = &line[at..];
        let end = if rest.starts_with('(') {
            rest.find(')')? + 1
        } else {
            rest.find([',', ')'])?
        };
        Some(rest[..end].trim_matches(['(', ')', '"']))
    }
    fn vec(text: &str) -> [f64; 3] {
        let v: Vec<f64> = text.split(',').map(|t| t.trim().parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    }
    struct Part {
        name: String,
        mesh: kreate_mesh::MeshData,
        location: [f64; 3],
        rotation: [f64; 3],
        scale: [f64; 3],
    }
    let mut parts: Vec<Part> = Vec::new();
    for line in script.lines() {
        if line.contains("add_primitive") {
            let size: f32 = arg(line, "size").unwrap().parse().unwrap();
            let seg = arg(line, "segments").map_or(32, |s| s.parse().unwrap());
            let mesh = match arg(line, "shape").unwrap() {
                "cube" => kreate_mesh::primitives::cube(size),
                "cylinder" => kreate_mesh::primitives::cylinder(size * 0.5, size, seg),
                other => panic!("{other}"),
            };
            parts.push(Part {
                name: String::new(),
                mesh,
                location: vec(arg(line, "location").unwrap()),
                rotation: arg(line, "rotation").map_or([0.0; 3], vec),
                scale: [1.0; 3],
            });
        } else if line.contains("object.rename") {
            parts.last_mut().unwrap().name = arg(line, "name").unwrap().to_string();
        } else if line.contains("set_dimensions") {
            // Along the object's own axes, before its rotation.
            let part = parts.last_mut().unwrap();
            let wanted = vec(arg(line, "dimensions").unwrap());
            let b = part.mesh.bounds();
            for i in 0..3 {
                part.scale[i] = wanted[i] / f64::from(b.max[i] - b.min[i]);
            }
        }
    }
    let mut doc = Document::new();
    for p in parts {
        let id = doc.add_mesh_object(&p.name, p.mesh);
        let t = &mut doc.object_mut(id).unwrap().transform;
        t.translation = p.location.into();
        t.rotation = kreate_scene::animation::from_euler(p.rotation.into());
        t.scale = p.scale.into();
    }
    doc.objects()
        .map(|(id, o)| {
            let world = doc.world_transform(id);
            let points: Vec<_> = doc
                .mesh(o.mesh().unwrap())
                .unwrap()
                .positions()
                .iter()
                .map(|p| world.transform_point3(p.as_dvec3()))
                .collect();
            let of = |i: usize| {
                let v = points.iter().map(|p| p[i]);
                (
                    v.clone().fold(f64::MAX, f64::min),
                    v.fold(f64::MIN, f64::max),
                )
            };
            let mm = |v: f64| (v * 1e3).round() as i64;
            (
                o.name.clone(),
                (
                    std::array::from_fn(|i| mm(of(i).1 - of(i).0)),
                    std::array::from_fn(|i| mm(0.5 * (of(i).0 + of(i).1))),
                ),
            )
        })
        .collect()
}

#[test]
fn generated_assemblies_have_the_designed_shape_in_kreate() {
    let spec = HeatExchangerSpec {
        area_m2: 0.4,
        ..Default::default()
    };
    let res = solve_heat_exchanger(&spec);
    let hx = build(&build_kreate_heat_exchanger_script(&spec, &res));
    // 0.4 m^2 on seven 16 mm tubes: 1137 mm long, lying along X inside a 130 mm shell.
    let shell = hx.iter().find(|(n, _)| n.contains("Shell")).unwrap().1;
    assert_eq!(*shell, ([1137, 130, 130], [0, 0, 0]));
    assert_eq!(hx["KThermo_HX_Tube_01"], ([1217, 16, 16], [0, 0, 0]));
    for (name, (size, _)) in hx.iter().filter(|(n, _)| n.contains("Cold")) {
        assert_eq!(*size, [45, 48, 48], "{name}");
    }

    let battery = build(&build_kreate_battery_coldplate_script(
        &BatteryColdplateSpec::default(),
    ));
    let plate = battery["KThermo_Battery_ColdPlate"];
    for name in ["KThermo_Coolant_Inlet", "KThermo_Coolant_Outlet"] {
        let (size, at) = battery[name];
        assert_eq!(size[0], 24, "{name} must stick out along X: {size:?}");
        assert_eq!(size[1], size[2], "{name} must be round");
        // Touches the end of the plate instead of floating or cutting through it.
        assert!((at[0].abs() - (plate.0[0] / 2 + 12)).abs() <= 1, "{name}");
    }

    let hp = HeatsinkParams::default();
    let sink = build(&build_kreate_heatsink_script(&hp));
    let fins: Vec<_> = sink.iter().filter(|(n, _)| n.contains("Fin_")).collect();
    assert_eq!(fins.len(), hp.fin_count);
    assert_eq!(sink["KThermo_Heatsink_Base"], ([80, 80, 5], [0, 0, 3]));
    assert_eq!(fins[0].1 .1[0], -39);
    assert_eq!(fins[hp.fin_count - 1].1 .1[0], 39);
}

#[test]
fn material_is_only_inferred_from_whole_words() {
    use SolidMaterialId::*;
    for (name, expected) in [
        ("Cube", None),
        ("Cube.001", None),
        ("Circuit_Holder", None),
        ("Vacuum Cup", None),
        ("Optimized_Bracket", None),
        ("Diesel_Block", None),
        ("CPU_Die", Some(SiliconDie)),
        ("CPUDie1", Some(SiliconDie)),
        ("Copper_Spreader", Some(CopperC10200)),
        ("busbar-Cu", Some(CopperC10200)),
        ("Cu2", Some(CopperC10200)),
        ("TIM_Layer", Some(ThermalPasteTim)),
        ("KThermo_HX_Tube_01", Some(CopperC10200)),
        ("Main PCB", Some(Fr4Pcb)),
        ("SteamPipe", Some(Stainless304)),
        ("Rear housing", Some(AbsPlastic)),
    ] {
        assert_eq!(infer_material_from_name(name), expected, "{name}");
    }
}

#[test]
fn object_names_cannot_add_lines_to_a_script() {
    let (ep, server) = kreate(
        1,
        |_, _| json!({"ok": {"lines": [{"ok": true}, {"ok": true}]}}),
    );
    let names = ["A\nkreate.ops.object.delete()", "따옴표 \" \\ \t"];
    let temps: Vec<(String, f64)> = names.iter().map(|n| (n.to_string(), 300.0)).collect();
    push_thermal_colors_to_kreate(&ep, &temps, 290.0, 310.0, ColormapKind::Turbo).unwrap();
    let script = server.join().unwrap()[0]["params"]["script"]
        .as_str()
        .unwrap()
        .to_string();
    let lines: Vec<&str> = script.lines().collect();
    assert_eq!(lines.len(), 2, "{script}");
    assert!(
        lines[0].contains(r#"object="A\nkreate.ops.object.delete()""#),
        "{script}"
    );
    assert!(lines[1].contains(r#"object="따옴표 \" \\ \t""#), "{script}");
}

#[test]
fn a_script_kreate_undid_or_wants_approved_is_not_reported_as_done() {
    let undone = json!({"ok": {
        "lines": [{"line": "a", "ok": true}, {"line": "b", "ok": false, "error": "no such shape"}],
        "rolled_back": "a line failed, so every line of this call was undone"
    }});
    let (ep, server) = kreate(1, move |_, _| undone.clone());
    let error = push_heatsink_to_kreate(&ep, &HeatsinkParams::default()).unwrap_err();
    assert!(error.contains("no such shape"), "{error}");
    server.join().unwrap();

    let waiting = json!({"ok": {
        "lines": [{"line": "a", "ok": true}],
        "pending_approval": "the person asked to approve each change"
    }});
    let (ep, server) = kreate(1, move |_, _| waiting.clone());
    let error = push_heatsink_to_kreate(&ep, &HeatsinkParams::default()).unwrap_err();
    assert!(error.contains("승인"), "{error}");
    server.join().unwrap();
}

#[test]
fn crossing_and_contained_parts_are_reported() {
    let (ep, server) = kreate(1, |method, _| {
        assert_eq!(method, "overlaps");
        json!({"ok": {
            "checked": 3, "pairs_tested": 3,
            "overlapping": [
                {"a": "Pin", "b": "Plate", "contact": "crossing", "volume": 2e-9, "depth": 0.0004},
                {"a": "Die", "b": "Mold", "contact": "Die inside Mold", "volume": 1e-9, "depth": 0.001}
            ],
            "touching": [{"a": "TIM", "b": "Plate", "depth": 0.0}]
        }})
    });
    let pairs = detect_kreate_contacts(&ep, 0.001, false).unwrap();
    server.join().unwrap();
    let kinds: Vec<_> = pairs
        .iter()
        .map(|p| (p.body_a.as_str(), p.contact_kind.as_str()))
        .collect();
    assert_eq!(
        kinds,
        [
            ("Pin", "crossing"),
            ("Die", "Die inside Mold"),
            ("TIM", "touching")
        ]
    );
}

fn scene_object(name: &str, rotation: f64) -> Value {
    json!({
        "name": name, "type": "mesh", "visible": true, "selected": false,
        "location": [0.0, 0.0, 0.0], "world_position_mm": [0.0, 0.0, 0.0],
        "rotation_deg": [0.0, 0.0, rotation], "dimensions": [0.1, 0.02, 0.02],
        "vertices": 8, "faces": 6
    })
}

#[test]
fn live_sync_notices_rotation_but_not_its_own_overlay() {
    let fingerprint = |objects: Value| {
        let (ep, server) = kreate(1, move |_, _| json!({"ok": {"objects": objects}}));
        let f = fetch_kreate_snapshot(&ep).unwrap().fingerprint;
        server.join().unwrap();
        f
    };
    let before = fingerprint(json!([scene_object("Bar", 0.0)]));
    assert_eq!(before, fingerprint(json!([scene_object("Bar", 0.0)])));
    assert_ne!(before, fingerprint(json!([scene_object("Bar", 30.0)])));
    // The name every heat map pushed by KThermo gets when Kreate imports it.
    for overlay in ["ThermalFieldMesh", "ThermalFieldMesh.001"] {
        assert_eq!(
            before,
            fingerprint(json!([
                scene_object("Bar", 0.0),
                scene_object(overlay, 0.0)
            ])),
            "pushing {overlay} would trigger an endless re-solve"
        );
    }
}

#[test]
fn a_pushed_heat_map_is_not_pulled_back_as_a_solid() {
    let mut doc = Document::new();
    let load = |doc: &Document| {
        bodies_from_kreate_document(doc, None, SolidMaterialId::Aluminum6063, &BTreeMap::new())
            .map(|b| b.into_iter().map(|b| b.name).collect::<Vec<_>>())
    };
    doc.add_mesh_object("ThermalFieldMesh", kreate_mesh::primitives::cube(0.05));
    // On its own (a heat map file opened on purpose) it is the model.
    assert_eq!(load(&doc).unwrap(), ["ThermalFieldMesh"]);
    doc.add_mesh_object("Bracket", kreate_mesh::primitives::cube(0.05));
    assert_eq!(load(&doc).unwrap(), ["Bracket"]);
}

fn mesh_reply() -> Value {
    json!({
        "vertices": [
            {"index": 0, "position": [0.0, 0.0, 0.0]},
            {"index": 1, "position": [1.0, 0.0, 0.0]},
            {"index": 2, "position": [0.0, 1.0, 0.0]},
            {"index": 3, "position": [0.0, 0.0, 1.0]}
        ],
        "omitted": 0, "face_count": 4,
        "faces": [
            {"index": 0, "vertices": [0, 2, 1]},
            {"index": 1, "vertices": [0, 1, 3]},
            {"index": 2, "vertices": [1, 2, 3]},
            {"index": 3, "vertices": [2, 0, 3]}
        ]
    })
}

#[test]
fn incomplete_or_damaged_meshes_are_refused() {
    assert_eq!(
        parse_kreate_mesh_json(&mesh_reply()).unwrap().indices.len(),
        4
    );
    let damaged = |change: &dyn Fn(&mut Value)| {
        let mut m = mesh_reply();
        change(&mut m);
        assert!(parse_kreate_mesh_json(&m).is_err(), "{m}");
    };
    // More than 100 000 vertices or faces: Kreate leaves the rest out and says so.
    damaged(&|m| m["omitted"] = json!(7));
    damaged(&|m| m["face_count"] = json!(9));
    damaged(&|m| m["faces"][1]["vertices"] = json!([0, 1, 9]));
    damaged(&|m| m["faces"][1]["vertices"] = json!([0, 1, 4_294_967_296u64]));
    damaged(&|m| m["vertices"][2]["position"] = json!([0.0, null, 0.0]));
    damaged(&|m| m["vertices"][2]["position"] = json!([0.0, 1.0]));
    damaged(&|m| m["vertices"][2]["position"] = json!([0.0, 1e300, 0.0]));
}

#[test]
fn concave_faces_are_not_filled_in() {
    // An L of three unit squares; a fan from its first corner would cover the missing one.
    let ring = [[1, 2], [0, 2], [0, 0], [2, 0], [2, 1], [1, 1]];
    let vertices: Vec<Value> = ring
        .iter()
        .map(|p| json!({"position": [p[0], p[1], 0]}))
        .collect();
    let raw = json!({"vertices": vertices, "faces": [{"vertices": [0, 1, 2, 3, 4, 5]}]});
    let mesh = parse_kreate_mesh_json(&raw).unwrap();
    let area: f32 = mesh
        .indices
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
            0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
        })
        .sum();
    assert!((area - 3.0).abs() < 1e-6, "{area}");
}

#[test]
fn mirrored_objects_keep_their_faces_outwards() {
    let mut doc = Document::new();
    let id = doc.add_mesh_object("Bracket", kreate_mesh::primitives::cube(1.0));
    let volume = |doc: &Document| -> f32 {
        let bodies =
            bodies_from_kreate_document(doc, None, SolidMaterialId::Aluminum6063, &BTreeMap::new())
                .unwrap();
        let mesh = &bodies[0].mesh;
        mesh.indices
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| kreate_math::Vec3::from(mesh.positions[i as usize]));
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    };
    assert!((volume(&doc) - 1.0).abs() < 1e-5);
    doc.object_mut(id).unwrap().transform.scale.x = -1.0;
    assert!((volume(&doc) - 1.0).abs() < 1e-5, "{}", volume(&doc));
}

#[test]
fn a_damaged_kreate_file_is_an_error_and_not_a_crash() {
    // One flipped byte in the layer list of a saved mesh: its positions have the wrong type.
    use kreate_mesh::attribute::{AttrData, AttrType, Domain};
    let mut mesh = kreate_mesh::primitives::cube(1.0);
    let wrong = AttrData::zeroed(AttrType::F32, mesh.num_verts() as usize);
    mesh.attributes_mut()
        .insert("position", Domain::Point, wrong);
    let mut doc = Document::new();
    doc.add_mesh_object("Bracket", mesh);
    let mut file = Vec::new();
    kreate_io::container::write_to(
        std::io::Cursor::new(&mut file),
        &doc,
        &Default::default(),
        &[],
    )
    .unwrap();
    let loaded = kthermo_kreate::native_io::load_kreate_or_cad_bytes(
        "damaged.kreate",
        &file,
        None,
        SolidMaterialId::Aluminum6063,
        &BTreeMap::new(),
    );
    assert!(loaded.is_err());
}

#[test]
fn exchanged_files_are_private_and_do_not_pile_up() {
    let topo = kthermo_core::topology_opt::run_thermal_topology_opt(
        &kthermo_core::topology_opt::TopologyOptConfig {
            dims: [6, 6, 4],
            iterations: 3,
            ..Default::default()
        },
    )
    .unwrap();
    // The third answer is a file that cannot be read back.
    let (ep, server) = kreate(4, |method, params| match method {
        "export" => {
            std::fs::write(params["path"].as_str().unwrap(), b"not a glb").unwrap();
            json!({"ok": {}})
        }
        _ => json!({"ok": {"message": "added"}}),
    });
    let (first, _) = push_topology_to_kreate(&ep, &topo, ColormapKind::Turbo).unwrap();
    let (second, _) = push_topology_to_kreate(&ep, &topo, ColormapKind::Turbo).unwrap();
    assert_eq!(first, second);
    assert!(pull_bodies_from_kreate(&ep, false, SolidMaterialId::Aluminum6063).is_err());
    let requests = server.join().unwrap();
    let exported = requests[2]["params"]["path"].as_str().unwrap();
    assert!(!std::path::Path::new(exported).exists(), "{exported}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let folder = std::fs::metadata(first.parent().unwrap()).unwrap();
        assert_eq!(folder.permissions().mode() & 0o777, 0o700);
    }
    std::fs::remove_file(first).unwrap();
}

#[test]
fn both_ways_of_pulling_a_scene_give_the_same_loads() {
    let (ep, server) = kreate(4, |method, _| match method {
        "export" => json!({"error": "no export here"}),
        "scene" => {
            let mut hidden = scene_object("Hidden_Fixture", 0.0);
            hidden["visible"] = json!(false);
            json!({"ok": {"objects": [scene_object("GPU_Block", 0.0), scene_object("Plate", 0.0), hidden]}})
        }
        "mesh" => json!({"ok": mesh_reply()}),
        other => panic!("{other}"),
    });
    let by_json = pull_bodies_from_kreate(&ep, false, SolidMaterialId::Aluminum6063).unwrap();
    server.join().unwrap();

    let mut doc = Document::new();
    doc.add_mesh_object("GPU_Block", kreate_mesh::primitives::cube(0.05));
    doc.add_mesh_object("Plate", kreate_mesh::primitives::cube(0.05));
    let by_file =
        bodies_from_kreate_document(&doc, None, SolidMaterialId::Aluminum6063, &BTreeMap::new())
            .unwrap();
    let loads = |bodies: &[kthermo_core::mesh3d::BodyPart]| -> Vec<_> {
        bodies
            .iter()
            .map(|b| (b.name.clone(), b.material, b.heat_power_w as i64))
            .collect()
    };
    assert_eq!(loads(&by_json), loads(&by_file));
}

#[test]
fn a_silent_relay_does_not_freeze_the_window() {
    // Accepts the connection and never answers the TLS greeting.
    let silent = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = silent.local_addr().unwrap().port();
    let mut link = KreateSessionLink::new(&format!("tls://127.0.0.1:{port}"), "k");
    let start = Instant::now();
    for _ in 0..5 {
        assert!(link.poll().is_empty());
    }
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "{:?}",
        start.elapsed()
    );

    // A refused connection is still reported.
    drop(silent);
    let mut link = KreateSessionLink::new(&format!("127.0.0.1:{port}"), "k");
    let start = Instant::now();
    let offline = loop {
        if let Some(e) = link.poll().pop() {
            break e;
        }
        assert!(start.elapsed() < Duration::from_secs(8));
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(matches!(offline, KreateSessionEvent::Offline(_)));
}

#[test]
fn relay_addresses_get_the_default_port() {
    for (given, used) in [
        ("192.168.0.7", "192.168.0.7:7878"),
        (" host.local:9000 ", "host.local:9000"),
        ("::1", "[::1]:7878"),
        ("[fe80::1]", "[fe80::1]:7878"),
        ("[::1]:9000", "[::1]:9000"),
        ("tls://relay.example", "tls://relay.example"),
        ("tls://relay.example:443", "tls://relay.example:443"),
    ] {
        assert_eq!(KreateSessionLink::new(given, "").address(), used);
    }
}
