//! JSON-RPC / MCP behaviour a client relies on, checked through the public entry point.

use kthermo_core::cycles::CycleKind;
use kthermo_core::mesh3d::ThermalPreset3D;
use kthermo_core::topology_opt::{run_thermal_topology_opt, TopologyOptConfig};
use kthermo_mcp::{handle_mcp_message, tools};
use serde_json::{json, Value};

fn call(tool: &str, arguments: Value) -> Value {
    handle_mcp_message(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": tool, "arguments": arguments }
    }))
    .expect("a request always gets a reply")["result"]
        .clone()
}

fn output(result: &Value) -> Value {
    assert_eq!(result["isError"], false, "{result}");
    serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap()
}

/// The tool must refuse, and the message must name every given fragment.
fn refused(tool: &str, arguments: Value, fragments: &[&str]) {
    let result = call(tool, arguments.clone());
    assert_eq!(
        result["isError"], true,
        "{tool} silently accepted {arguments}"
    );
    let text = result["content"][0]["text"].as_str().unwrap();
    for f in fragments {
        assert!(text.contains(f), "{tool} {arguments}: `{f}` not in: {text}");
    }
}

#[test]
fn malformed_requests_are_answered_instead_of_leaving_the_client_waiting() {
    let code = |msg: Value| {
        let reply = handle_mcp_message(&msg).unwrap_or_else(|| panic!("no reply to {msg}"));
        (reply["error"]["code"].clone(), reply["id"].clone())
    };
    let invalid = json!(-32600);
    assert_eq!(code(json!({"jsonrpc": "2.0", "id": 7})).0, invalid);
    assert_eq!(code(json!({"jsonrpc": "2.0", "id": 7})).1, json!(7));
    assert_eq!(
        code(json!({"jsonrpc": "2.0", "id": "a", "method": 5})).0,
        invalid
    );
    assert_eq!(
        code(json!({"jsonrpc": "1.0", "id": 1, "method": "ping"})).0,
        invalid
    );
    assert_eq!(
        code(json!({"jsonrpc": "2.0", "id": {}, "method": "ping"})).0,
        invalid
    );
    assert_eq!(code(json!("ping")), (invalid.clone(), Value::Null));
    assert_eq!(code(json!(42)), (invalid, Value::Null));
    assert_eq!(
        code(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [1]})).0,
        json!(-32602)
    );
    assert_eq!(
        code(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": "x"})).0,
        json!(-32602)
    );
    assert_eq!(
        code(json!({"jsonrpc": "2.0", "id": 1, "method": "no/such"})).0,
        json!(-32601)
    );
    assert_eq!(
        code(
            json!({"jsonrpc": "2.0", "id": 1, "method": "resources/read",
            "params": {"uri": "kthermo://nope"}})
        )
        .0,
        json!(-32002),
        "MCP reserves -32002 for a resource that does not exist"
    );
    // Notifications and replies to the server never get an answer.
    for silent in [
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 1, "result": {}}),
        json!({"jsonrpc": "2.0", "id": 1, "error": {"code": 1, "message": "x"}}),
    ] {
        assert!(handle_mcp_message(&silent).is_none(), "{silent}");
    }
}

#[test]
fn batches_are_answered_together() {
    let reply = handle_mcp_message(&json!([
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": "b", "method": "prompts/list"},
        3
    ]))
    .expect("a batch with requests gets a reply");
    let replies = reply.as_array().expect("batch replies are an array");
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0]["id"], 1);
    assert_eq!(replies[1]["id"], "b");
    assert_eq!(replies[2]["error"]["code"], -32600);

    let only_notifications = json!([{"jsonrpc": "2.0", "method": "notifications/initialized"}]);
    assert!(handle_mcp_message(&only_notifications).is_none());
    assert_eq!(
        handle_mcp_message(&json!([])).unwrap()["error"]["code"],
        -32600
    );
}

#[test]
fn prompts_use_the_given_arguments() {
    let get = |arguments: Value| {
        handle_mcp_message(&json!({"jsonrpc": "2.0", "id": 1, "method": "prompts/get",
            "params": {"name": "kreate_thermal_loop", "arguments": arguments}}))
        .unwrap()
    };
    let text = |r: &Value| r["result"]["messages"][0]["content"]["text"].to_string();
    assert!(text(&get(json!({"max_temp_c": "62"}))).contains("62 °C"));
    assert!(text(&get(json!({"max_temp_c": 62}))).contains("62 °C"));
    assert_eq!(get(json!({}))["error"]["code"], -32602);
    assert_eq!(get(json!({"max_temp_c": [1]}))["error"]["code"], -32602);
}

#[test]
fn arguments_that_cannot_be_used_are_refused_instead_of_replaced_by_defaults() {
    let solve = "solve_3d_thermal";
    refused(
        solve,
        json!({"preset": "GpuCooler"}),
        &["preset", "GpuCooler", "MultiChipPcb"],
    );
    refused(
        solve,
        json!({"heat_powr_w": 30}),
        &["heat_powr_w", "Did you mean `heat_power_w`"],
    );
    refused(
        solve,
        json!({"heat_power_w": "30"}),
        &["heat_power_w", "number", "string"],
    );
    refused(solve, json!({"heat_power_w": -5}), &["heat_power_w", "-5"]);
    refused(
        solve,
        json!({"grid_resolution": 500}),
        &["grid_resolution", "80"],
    );
    refused(
        solve,
        json!({"grid_resolution": 20.5}),
        &["grid_resolution", "integer"],
    );
    refused(
        solve,
        json!({"enable_cfd": "yes"}),
        &["enable_cfd", "boolean"],
    );
    refused(
        solve,
        json!({"cfd_fluid": "Mercury"}),
        &["Mercury", "Water"],
    );
    refused(solve, json!({"cfd_axis": "Up"}), &["cfd_axis", "PosY"]);
    refused(
        solve,
        json!({"mesh_path": "/nonexistent.stl", "material": "Unobtainium"}),
        &["Unobtainium", "CopperC10200"],
    );
    refused(
        solve,
        json!({"face_bcs": [{"side": "Top", "kind": "HeatFlux", "value": 1}]}),
        &["face_bcs[0].side", "PosZ"],
    );
    refused(
        solve,
        json!({"face_bcs": [{"side": "PosZ", "kind": "FixedTemp"}]}),
        &["face_bcs[0]", "value"],
    );
    refused(solve, json!({"face_bcs": "PosZ"}), &["face_bcs", "array"]);
    refused(
        solve,
        json!({"face_bcs": [{"side": "PosZ", "kind": "FixedTemp", "value": 300, "body_name": "Nope"}]}),
        &["Nope", "CPU_Die"],
    );
    refused("solve_cycle", json!({}), &["kind"]);
    refused(
        "solve_cycle",
        json!({"kind": "Rankine", "fluid": "Mercury"}),
        &["Mercury"],
    );
    refused(
        "solve_cycle",
        json!({"kind": "Rankine", "eta_turbine": 85}),
        &["eta_turbine", "1"],
    );
    refused(
        "parametric_cycle_sweep",
        json!({"param": "Pressure"}),
        &["PressureRatio"],
    );
    refused(
        "run_doe_matrix",
        json!({"template": "Nope"}),
        &["TimSensitivity"],
    );
    refused(
        "solve_fan_and_flow_network",
        json!({"fan_preset": "200mm"}),
        &["Compact40mm"],
    );
    refused(
        "mesh_convergence_study",
        json!({"resolutions": [20]}),
        &["resolutions"],
    );
    refused(
        "mesh_convergence_study",
        json!({"resolutions": [16, "22", 30]}),
        &["resolutions[1]"],
    );
    refused(
        "sample_thermal_probes",
        json!({"probes": [{"name": "A", "pos_mm": [0, 1]}]}),
        &["probes[0].pos_mm"],
    );
    refused(
        "sample_thermal_probes",
        json!({"probes": [{"name": "A"}]}),
        &["probes[0].pos_mm"],
    );
    refused(
        "sample_thermal_probes",
        json!({"probes": [{"pos_mm": ["a", 0, 0]}]}),
        &["probes[0].pos_mm[0]"],
    );
    refused(
        "calibrate_thermal_model",
        json!({"measured_probes": [{"pos_mm": [0, 0, 1]}]}),
        &["measured_t_c"],
    );
    refused(
        "export_thermal_mesh",
        json!({"output_path": "/tmp/kthermo-never-written.stl"}),
        &[".glb", ".obj"],
    );
    refused("optimize_heatsink", json!({"material": "Wood"}), &["Wood"]);
    let reply = handle_mcp_message(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "fluid_state", "arguments": ["Water"]}}))
    .unwrap();
    assert!(
        reply["error"]["code"] == -32602 || reply["result"]["isError"] == true,
        "{reply}"
    );
}

#[test]
fn equivalent_spellings_of_an_argument_give_the_same_model() {
    let probe = |preset: Value, res: Value| {
        output(&call(
            "sample_thermal_probes",
            json!({"preset": preset, "grid_resolution": res, "n_samples": 8, "line_axis": null}),
        ))
    };
    let exact = probe(json!("SealedChargerAdapter"), json!(16));
    assert_eq!(probe(json!("charger"), json!(16.0)), exact);
    assert_eq!(probe(json!("sealed_charger_adapter"), json!(16)), exact);
}

#[test]
fn every_tool_with_a_preset_solves_the_requested_one() {
    // InsulatedSteamPipe used to be answered with the numbers of CpuFinnedHeatsink here.
    let jedec = |preset: &str| {
        output(&call(
            "jedec_thermal_report",
            json!({"preset": preset, "grid_resolution": 16}),
        ))
    };
    assert_ne!(jedec("MultiChipPcb"), jedec("CpuFinnedHeatsink"));
    let steam = call(
        "jedec_thermal_report",
        json!({"preset": "InsulatedSteamPipe", "grid_resolution": 16}),
    );
    if steam["isError"] == false {
        assert_ne!(output(&steam), jedec("CpuFinnedHeatsink"));
    }

    let published = tools();
    let mut with_preset = 0;
    for tool in published.as_array().unwrap() {
        let preset = &tool["inputSchema"]["properties"]["preset"];
        if preset.is_null() {
            continue;
        }
        with_preset += 1;
        let names = preset["enum"]
            .as_array()
            .unwrap_or_else(|| panic!("{} does not say which presets exist", tool["name"]));
        for p in ThermalPreset3D::ALL {
            assert!(
                names.contains(&json!(format!("{p:?}"))),
                "{} hides {p:?}",
                tool["name"]
            );
        }
    }
    assert!(with_preset >= 15);
}

#[test]
fn every_cycle_kind_is_published_and_solvable() {
    for tool in ["solve_cycle", "parametric_cycle_sweep"] {
        let published = tools();
        let tool = published
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == tool)
            .unwrap();
        for kind in CycleKind::ALL {
            let name = json!(format!("{kind:?}"));
            let list = tool["inputSchema"]["properties"]["kind"]["enum"]
                .as_array()
                .unwrap();
            assert!(list.contains(&name), "{} hides {name}", tool["name"]);
        }
    }
    let jet = output(&call(
        "solve_cycle",
        json!({"kind": "Turbojet", "flight_mach": 0.6}),
    ));
    assert_eq!(jet["propulsion"]["flight_mach"], 0.6);
    assert_eq!(
        output(&call(
            "solve_cycle",
            json!({"kind": "jet", "flight_mach": 0.6})
        )),
        jet
    );
}

#[test]
fn published_defaults_satisfy_their_own_schema() {
    fn visit(tool: &str, name: &str, prop: &Value) {
        let Some(d) = prop.get("default") else { return };
        if let Some(list) = prop.get("enum").and_then(Value::as_array) {
            assert!(list.contains(d), "{tool}.{name}: default {d}");
        }
        if let Some(v) = d.as_f64() {
            let min = prop
                .get("minimum")
                .and_then(Value::as_f64)
                .unwrap_or(f64::MIN);
            let max = prop
                .get("maximum")
                .and_then(Value::as_f64)
                .unwrap_or(f64::MAX);
            assert!((min..=max).contains(&v), "{tool}.{name}: default {v}");
        }
    }
    for tool in tools().as_array().unwrap() {
        let name = tool["name"].as_str().unwrap();
        let schema = &tool["inputSchema"];
        assert_eq!(schema["additionalProperties"], false, "{name}");
        for (key, prop) in schema["properties"].as_object().unwrap() {
            assert!(prop["type"].is_string(), "{name}.{key}");
            visit(name, key, prop);
        }
        // A tool that can write a file must not be offered as read-only.
        let writes = schema["properties"]
            .as_object()
            .unwrap()
            .keys()
            .any(|k| k.ends_with("_path") && k != "mesh_path" || k == "fmu_dir");
        if writes || name.starts_with("capture_") {
            assert_ne!(tool["annotations"]["readOnlyHint"], true, "{name}");
        }
    }
}

#[test]
fn heat_power_is_the_total_of_the_whole_assembly() {
    let out = output(&call(
        "solve_3d_thermal",
        json!({"preset": "MultiChipPcb", "heat_power_w": 30.0, "grid_resolution": 20}),
    ));
    let q = out["total_heat_in_w"].as_f64().unwrap();
    assert!(
        (q - 30.0).abs() < 0.05,
        "asked for 30 W in total, solved {q} W"
    );

    // Two chips in one file, each of which would get 45 W from its name.
    let cube = "AAAAAAAAAAAAAAAACtejPAAAAAAAAAAAAAAAAArXozwAAAAACtejPArXozwAAAAAAAAAAAAAAAAK16M8CtejPAAAAAAK16M8AAAAAArXozwK16M8CtejPArXozwK16M8AAACAAMAAAADAAEABAAFAAcABAAHAAYAAAABAAUAAAAFAAQAAgAGAAcAAgAHAAMAAAAEAAYAAAAGAAIAAQADAAcAAQAHAAUA";
    let gltf = json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Chip_A", "mesh": 0},
            {"name": "Chip_B", "mesh": 0, "translation": [0.02, 0.0, 0.0]}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": 168, "uri": format!("data:application/octet-stream;base64,{cube}")}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 96},
            {"buffer": 0, "byteOffset": 96, "byteLength": 72}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
             "min": [0.0, 0.0, 0.0], "max": [0.02, 0.02, 0.02]},
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}
        ]
    });
    let path = std::env::temp_dir().join(format!("kthermo-mcp-chips-{}.gltf", std::process::id()));
    std::fs::write(&path, gltf.to_string()).unwrap();
    let out = output(&call(
        "import_cad_inspect",
        json!({"path": path, "solve_thermal": true, "heat_power_w": 20.0, "grid_resolution": 20}),
    ));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(out["solid_count"], 2, "{out}");
    let q = out["thermal_result"]["total_heat_in_w"].as_f64().unwrap();
    assert!(
        (q - 20.0).abs() < 0.05,
        "asked for 20 W in total, solved {q} W"
    );
}

#[test]
fn inlet_air_follows_the_room_temperature() {
    let out = output(&call(
        "solve_3d_thermal",
        json!({"preset": "CpuFinnedHeatsink", "grid_resolution": 16, "enable_cfd": true, "t_ambient_k": 283.15}),
    ));
    let inlet = out["cfd_result"]["t_inlet_celsius"].as_f64().unwrap();
    assert!((inlet - 10.0).abs() < 1e-6, "{inlet}");
}

#[test]
fn topology_triangle_count_matches_the_mesh() {
    let cfg = TopologyOptConfig {
        dims: [8, 8, 4],
        ..Default::default()
    };
    let mesh = run_thermal_topology_opt(&cfg).unwrap().extracted_mesh;
    let out = output(&call(
        "run_topology_optimization",
        json!({"nx": 8, "ny": 8, "nz": 4}),
    ));
    assert_eq!(out["extracted_vertices"], mesh.positions.len());
    assert_eq!(out["extracted_triangles"], mesh.indices.len());
}

#[test]
fn exports_create_missing_folders() {
    let root = std::env::temp_dir().join(format!("kthermo-mcp-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let at = |name: &str| root.join(name).join("새 폴더").join(name);
    let run = |tool: &str, args: Value| {
        let r = call(tool, args);
        assert_eq!(r["isError"], false, "{tool}: {r}");
    };
    run(
        "jedec_thermal_report",
        json!({"grid_resolution": 16, "csv_path": at("jedec.csv")}),
    );
    run(
        "extract_rc_thermal_network",
        json!({"n_stages": 2, "spice_path": at("rc.cir")}),
    );
    run("run_vv_benchmarks", json!({"html_path": at("vv.html")}));
    run(
        "export_cae_artifacts",
        json!({"grid_resolution": 16, "vtk_path": at("a.vtk"), "pdf_path": at("a.pdf")}),
    );
    for f in ["jedec.csv", "rc.cir", "vv.html", "a.vtk", "a.pdf"] {
        assert!(at(f).is_file(), "{f}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn imported_parts_do_not_inherit_the_sensors_of_the_built_in_heatsink() {
    let path = std::env::temp_dir().join(format!("kthermo-mcp-cube-{}.obj", std::process::id()));
    // A 20 mm cube centred at x = 100 mm, far away from the heatsink preset.
    let mut obj = String::from("o Cube\n");
    for (x, y, z) in [
        (90, 0, 0),
        (110, 0, 0),
        (110, 20, 0),
        (90, 20, 0),
        (90, 0, 20),
        (110, 0, 20),
        (110, 20, 20),
        (90, 20, 20),
    ] {
        obj += &format!("v {x} {y} {z}\n");
    }
    for f in [
        "1 4 3 2", "5 6 7 8", "1 2 6 5", "2 3 7 6", "3 4 8 7", "4 1 5 8",
    ] {
        obj += &format!("f {f}\n");
    }
    std::fs::write(&path, obj).unwrap();
    let out = output(&call(
        "solve_3d_thermal",
        json!({"mesh_path": path, "cad_unit": "mm", "grid_resolution": 16, "heat_power_w": 5}),
    ));
    let _ = std::fs::remove_file(&path);
    let probes = out["probe_readings"].as_array().unwrap();
    assert_eq!(probes.len(), 1, "{probes:?}");
    assert!((out["total_heat_in_w"].as_f64().unwrap() - 5.0).abs() < 0.01);
}

/// Everything a tool answers except how long it took.
fn timeless(v: &Value) -> Value {
    match v {
        Value::Object(o) => o
            .iter()
            .filter(|(k, _)| *k != "solve_time_ms")
            .map(|(k, v)| (k.clone(), timeless(v)))
            .collect::<serde_json::Map<_, _>>()
            .into(),
        Value::Array(a) => a.iter().map(timeless).collect(),
        _ => v.clone(),
    }
}

#[test]
fn leaving_an_argument_out_gives_the_advertised_default() {
    let list = tools();
    let mut compared = 0;
    for tool in list.as_array().unwrap() {
        let name = tool["name"].as_str().unwrap();
        let schema = &tool["inputSchema"];
        let mut given = serde_json::Map::new();
        for key in schema["required"].as_array().into_iter().flatten() {
            if key == "fluid" {
                given.insert("fluid".into(), json!("Water"));
            }
        }
        let mut spelled_out = given.clone();
        for (key, prop) in schema["properties"].as_object().unwrap() {
            // A test must not change the scene of a running Kreate.
            if key == "push_to_kreate" {
                given.insert(key.clone(), json!(false));
                spelled_out.insert(key.clone(), json!(false));
            } else if !given.contains_key(key) && !prop["default"].is_null() {
                spelled_out.insert(key.clone(), prop["default"].clone());
            }
        }
        let other_program = name.contains("kreate") || name == "check_updates";
        if other_program || spelled_out.len() == given.len() {
            continue;
        }
        let (short, long) = (
            call(name, given.into()),
            call(name, Value::from(spelled_out)),
        );
        // Tools that need a file or measurements to work on refuse both calls.
        if short["isError"] == true {
            assert_eq!(short, long, "{name}");
            continue;
        }
        assert!(
            timeless(&output(&short)) == timeless(&output(&long)),
            "{name} does not use the defaults it advertises"
        );
        compared += 1;
    }
    assert!(compared >= 18, "only {compared} tools compared");
}
