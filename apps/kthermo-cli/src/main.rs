//! `kthermo-cli`: Command-line companion for headless thermodynamic cycle solving,
//! fluid property tables, 3D thermal FEA/FVM solving, `.glb` export, and Kreate synchronization.

use std::path::Path;

use serde_json::json;

use kthermo_core::benchmarks::{export_vv_certificate_html, run_vv_benchmarks};
use kthermo_core::cycles::{solve_cycle, CycleConfig, CycleKind};
use kthermo_core::doe::{
    build_doe_template_scenarios, export_doe_csv, export_doe_html, run_doe_matrix, DoeTemplate,
};
use kthermo_core::flow_network::{default_ev_manifold_branches, solve_parallel_flow_network};
use kthermo_core::fluids::{state_pt, FluidKind};
use kthermo_core::hx::{
    optimize_heatsink, solve_heat_exchanger, HeatExchangerSpec, HeatsinkParams,
};
use kthermo_core::jedec::export_jedec_csv;
use kthermo_core::mesh3d::{
    export_thermal_glb, import_cad_assembly_with_unit, BatteryColdplateSpec, CadLengthUnit,
    ThermalPreset3D, ThermalScene3D,
};
use kthermo_core::psychrometrics::{psychro_from_tdb_rh, solve_hvac_coil};
use kthermo_core::reliability::{
    export_spice_netlist, extract_rc_thermal_network, solve_fan_operating_point, FanCurvePreset,
};
use kthermo_core::report::{export_thermal_csv, export_thermal_html_report};
use kthermo_core::solver3d::{run_mesh_convergence_study, solve_thermal_3d};
use kthermo_core::updater::{
    check_for_updates, cleanup_old_backups_near_current_exe, download_and_apply_update,
    format_bytes, load_settings, now_unix_secs, save_settings,
};
use kthermo_core::ColormapKind;
use kthermo_kreate::bridge_client::{
    detect_kreate_contacts, discover_kreate, push_battery_coldplate_to_kreate,
    push_heat_exchanger_to_kreate, push_heatsink_to_kreate, push_hotspot_markers_to_kreate,
    push_thermal_glb_to_kreate,
};

fn print_help() {
    println!(
        "KThermo CLI {} — 열역학 & 3D 열전달·유동 시뮬레이터 · Kreate 3D CAD 연동 도구

사용법:
  kthermo-cli state <Fluid> <P_Pa> <T_K>          실제유체 상태량 계산 (예: Water 8000000 773.15)
  kthermo-cli cycle <Rankine|Brayton|Turbojet|CCGT|sCO2|ORC|VCC|Otto|Diesel|Stirling>
                                                  열역학 사이클 해석 및 엑서지 분석 JSON 출력
  kthermo-cli psychro <T_db_C> <RH_pct> [T_coil_C]
                                                  ASHRAE 습공기 물성 및 냉각·제습 코일 부하 계산
  kthermo-cli thermal3d [Cpu|Battery|Pipe|Pcb|Jet] [out.glb] [--cfd] [--velocity 3.5] [--transient 60]
                        [--contact-r 2.5e-5] [--html report.html] [--csv report.csv]
                                                  3D 유한체적 열전달·CFD 해석 및 GLB/HTML/CSV 내보내기
  kthermo-cli convergence [Cpu|Battery|Pipe|Pcb|Jet]
                                                  ASME V&V 20 다중 격자 수렴성 검증(GCI & 리처드슨 외삽)
  kthermo-cli doe [Cpu|Battery|Pipe|Pcb|Jet] [MaterialAirflow|Tim|Power|Ambient] [--html out.html] [--csv out.csv]
                                                  다중 시나리오 DOE 병렬 비교 매트릭스 및 파레토 최적화
  kthermo-cli jedec [Cpu|Battery|Pcb|Jet] [--csv jedec.csv]
                                                  IEC 60747-15 / JEDEC JESD51 열저항(θ_JA, θ_JC, θ_JB, Ψ_JT, Ψ_JB)
  kthermo-cli rc [Cpu|Battery|Pcb|Jet] [--spice net.cir]
                                                  Foster/Cauer 동적 RC 열회로망 추출 & SPICE 넷리스트 내보내기
  kthermo-cli fan-pq [Cpu|Battery|Pcb|Jet] [40mm|80mm|120mm|blower]
                                                  팬 P-Q 곡선과 3D 채널 CFD 유동저항 운전점 매칭
  kthermo-cli flow-net [total_kg_s]               병렬 냉각수 매니폴드 유량 분배·압력강하 네트워크 해석
  kthermo-cli benchmark [--html vv_cert.html]     NAFEMS / 해석해 4종 V&V 표준 검증 스위트 및 인증서 출력
  kthermo-cli cad-inspect <file.step|stp|iges|igs|stl|obj>
                                                  STEP/IGES/STL/OBJ CAD 어셈블리 단위·솔리드·삼각형 검사
  kthermo-cli kreate-heatsink [W_watts]           실행 중인 Kreate에 최적 방열판 3D 모델 생성
  kthermo-cli kreate-battery [rows] [cols] [W]    실행 중인 Kreate에 EV 배터리+수냉 콜드플레이트 생성
  kthermo-cli kreate-hx                           실행 중인 Kreate에 다관식 열교환기 3D 어셈블리 생성
  kthermo-cli kreate-contacts                     실행 중인 Kreate 어셈블리의 접촉면(TIM)/간섭 자동감지
  kthermo-cli kreate-overlay [Cpu|Battery|Pipe|Pcb|Jet]
                                                  3D 열해석 후 열화상 GLB + 핫스팟 마커를 Kreate에 전송
  kthermo-cli update [--check] [--apply] [--force] [--prerelease] [--json]
                                                  GitHub Releases 최신 버전 확인 및 SHA-256 검증 자동 업데이트
",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> anyhow::Result<()> {
    cleanup_old_backups_near_current_exe();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_help();
        return Ok(());
    }

    match args[0].as_str() {
        "state" => {
            let f = args
                .get(1)
                .and_then(|s| FluidKind::from_name(s))
                .unwrap_or(FluidKind::Water);
            let p: f64 = args
                .get(2)
                .and_then(|s| s.parse().ok())
                .unwrap_or(101_325.0);
            let t: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(373.15);
            let st = state_pt(f, p, t)?;
            println!("{}", serde_json::to_string_pretty(&st)?);
        }
        "cycle" => {
            let kind = match args
                .get(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("rankine")
            {
                "brayton" => CycleKind::Brayton,
                "turbojet" | "jet" | "jetengine" => CycleKind::Turbojet,
                "ccgt" | "combined" | "combinedcycle" => CycleKind::CombinedCycle,
                "sco2" | "supercriticalco2" => CycleKind::SupercriticalCo2,
                "orc" | "organicrankine" => CycleKind::OrganicRankine,
                "vcc" | "heatpump" | "vaporcompression" => CycleKind::VaporCompression,
                "otto" => CycleKind::Otto,
                "diesel" => CycleKind::Diesel,
                "stirling" => CycleKind::Stirling,
                _ => CycleKind::Rankine,
            };
            let res = solve_cycle(&CycleConfig::preset(kind))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "summary_ko": res.summary_ko,
                    "summary_en": res.summary_en,
                    "thermal_efficiency": res.thermal_efficiency,
                    "second_law_efficiency": res.second_law_efficiency,
                    "cop_cooling": res.cop_cooling,
                    "net_power_kw": res.net_power_w * 1e-3,
                    "total_exergy_destruction_kw": res.total_exergy_destruction_w * 1e-3,
                    "propulsion": res.propulsion,
                    "components": res.components,
                }))?
            );
        }
        "psychro" => {
            let t_db_c: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(32.0);
            let rh_pct: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(65.0);
            let t_coil_c: Option<f64> = args.get(3).and_then(|s| s.parse().ok());
            let st = psychro_from_tdb_rh(t_db_c + 273.15, rh_pct * 0.01, 101_325.0);
            if let Some(tc) = t_coil_c {
                let coil = solve_hvac_coil(&st, tc + 273.15, 0.15, 1.0);
                println!("{}", serde_json::to_string_pretty(&coil)?);
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "t_db_c": st.t_db_c(),
                        "rh_pct": st.rh * 100.0,
                        "t_wb_c": st.t_wb_c(),
                        "t_dp_c": st.t_dp_c(),
                        "w_g_per_kg": st.w_g_per_kg(),
                        "h_kj_per_kg_da": st.h_kj_per_kg(),
                        "v_m3_per_kg_da": st.specific_volume_m3_kg_da,
                        "in_ashrae55_comfort": st.in_ashrae55_comfort,
                    }))?
                );
            }
        }
        "thermal3d" => {
            let preset = match args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pipe" => ThermalPreset3D::InsulatedSteamPipe,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let mut scene = ThermalScene3D::from_preset(preset);
            let mut glb_out: Option<String> = None;
            let mut html_out: Option<String> = None;
            let mut csv_out: Option<String> = None;

            let mut i = 1;
            if args.get(1).is_some_and(|s| !s.starts_with("--")) {
                i = 2;
            }
            if args.get(i).is_some_and(|s| !s.starts_with("--")) {
                glb_out = Some(args[i].clone());
                i += 1;
            }
            while i < args.len() {
                match args[i].as_str() {
                    "--cfd" => {
                        scene.cfd.enabled = true;
                        scene.cfd.t_inlet_k = scene.t_ambient_k;
                    }
                    "--velocity" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                            scene.cfd.inlet_velocity_m_s = v;
                            scene.cfd.enabled = true;
                            i += 1;
                        }
                    }
                    "--transient" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                            scene.transient_duration_s = v;
                            scene.transient_dt_s = (v / 20.0).max(0.5);
                            i += 1;
                        }
                    }
                    "--contact-r" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                            scene.default_contact_resistance_m2_k_w = v;
                            i += 1;
                        }
                    }
                    "--glb" => {
                        if let Some(p) = args.get(i + 1) {
                            glb_out = Some(p.clone());
                            i += 1;
                        }
                    }
                    "--html" => {
                        if let Some(p) = args.get(i + 1) {
                            html_out = Some(p.clone());
                            i += 1;
                        }
                    }
                    "--csv" => {
                        if let Some(p) = args.get(i + 1) {
                            csv_out = Some(p.clone());
                            i += 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }

            let sol = solve_thermal_3d(&scene)?;
            if let Some(ref glb_path) = glb_out {
                let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
                let cols: Vec<[f32; 3]> = sol
                    .vertex_temps_k
                    .iter()
                    .map(|&tk| ColormapKind::Ironbow.sample((tk - sol.t_min_k as f32) / span))
                    .collect();
                export_thermal_glb(Path::new(glb_path), &sol.combined_mesh, &cols)?;
            }
            if let Some(ref html_path) = html_out {
                export_thermal_html_report(Path::new(html_path), &scene, &sol, None)?;
            }
            if let Some(ref csv_path) = csv_out {
                export_thermal_csv(Path::new(csv_path), &scene, &sol)?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "diagnosis_ko": sol.diagnosis_ko,
                    "t_min_c": sol.t_min_k - 273.15,
                    "t_mean_c": sol.t_mean_k - 273.15,
                    "t_max_c": sol.t_max_k - 273.15,
                    "r_theta_ja_k_w": sol.r_theta_ja_k_w,
                    "energy_balance_rel_err": sol.energy_balance_rel_err,
                    "transient_frames": sol.transient_frames.len(),
                    "cfd": sol.cfd_result.as_ref().map(|c| json!({
                        "pressure_drop_pa": c.pressure_drop_pa,
                        "pumping_power_w": c.pumping_power_w,
                        "t_outlet_c": c.t_outlet_k - 273.15,
                        "mean_h_w_m2_k": c.mean_h_w_m2_k,
                        "mean_reynolds": c.mean_reynolds,
                        "regime": c.regime_ko,
                    })),
                    "bodies": sol.body_summaries,
                }))?
            );
        }
        "kreate-heatsink" => {
            let mut hp = HeatsinkParams::default();
            if let Some(w) = args.get(1).and_then(|s| s.parse().ok()) {
                hp.heat_load_w = w;
            }
            let (opt_hp, rating) = optimize_heatsink(&hp);
            let Some(ep) = discover_kreate() else {
                anyhow::bail!("실행 중인 Kreate를 찾을 수 없습니다 (~/.config/kreate/bridge.json)");
            };
            let res = push_heatsink_to_kreate(&ep, &opt_hp).map_err(|e| anyhow::anyhow!(e))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "kreate_port": ep.port,
                    "optimized_fins": opt_hp.fin_count,
                    "r_theta_k_w": rating.r_theta_k_w,
                    "t_base_max_c": rating.t_base_max_k - 273.15,
                    "kreate_result": res
                }))?
            );
        }
        "kreate-battery" => {
            let mut spec = BatteryColdplateSpec::default();
            if let Some(r) = args.get(1).and_then(|s| s.parse().ok()) {
                spec.rows = r;
            }
            if let Some(c) = args.get(2).and_then(|s| s.parse().ok()) {
                spec.cols = c;
            }
            if let Some(w) = args.get(3).and_then(|s| s.parse().ok()) {
                spec.heat_per_cell_w = w;
            }
            let scene = ThermalScene3D::from_battery_coldplate(&spec);
            let sol = solve_thermal_3d(&scene)?;
            let Some(ep) = discover_kreate() else {
                anyhow::bail!("실행 중인 Kreate를 찾을 수 없습니다 (~/.config/kreate/bridge.json)");
            };
            let reply =
                push_battery_coldplate_to_kreate(&ep, &spec).map_err(|e| anyhow::anyhow!(e))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "kreate_port": ep.port,
                    "battery_spec": spec,
                    "t_max_c": sol.t_max_k - 273.15,
                    "kreate_result": reply
                }))?
            );
        }
        "kreate-hx" => {
            let spec = HeatExchangerSpec::default();
            let res = solve_heat_exchanger(&spec);
            let Some(ep) = discover_kreate() else {
                anyhow::bail!("실행 중인 Kreate를 찾을 수 없습니다 (~/.config/kreate/bridge.json)");
            };
            let reply =
                push_heat_exchanger_to_kreate(&ep, &spec, &res).map_err(|e| anyhow::anyhow!(e))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "kreate_port": ep.port,
                    "q_dot_kw": res.q_dot_w * 1e-3,
                    "effectiveness": res.effectiveness,
                    "kreate_result": reply
                }))?
            );
        }
        "kreate-contacts" => {
            let Some(ep) = discover_kreate() else {
                anyhow::bail!("실행 중인 Kreate를 찾을 수 없습니다 (~/.config/kreate/bridge.json)");
            };
            let contacts =
                detect_kreate_contacts(&ep, 0.001, false).map_err(|e| anyhow::anyhow!(e))?;
            println!("{}", serde_json::to_string_pretty(&contacts)?);
        }
        "kreate-overlay" => {
            let preset = match args
                .get(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pipe" => ThermalPreset3D::InsulatedSteamPipe,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)?;
            let Some(ep) = discover_kreate() else {
                anyhow::bail!("실행 중인 Kreate를 찾을 수 없습니다 (~/.config/kreate/bridge.json)");
            };
            let (glb_path, imp) = push_thermal_glb_to_kreate(&ep, &sol, ColormapKind::Ironbow)
                .map_err(|e| anyhow::anyhow!(e))?;
            let pins = push_hotspot_markers_to_kreate(&ep, &sol).map_err(|e| anyhow::anyhow!(e))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "kreate_port": ep.port,
                    "glb_path": glb_path,
                    "t_max_c": sol.t_max_k - 273.15,
                    "import_reply": imp,
                    "hotspot_pins_reply": pins
                }))?
            );
        }
        "convergence" => {
            let preset = match args
                .get(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pipe" => ThermalPreset3D::InsulatedSteamPipe,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let study = run_mesh_convergence_study(&scene, &[20, 30, 42])?;
            println!("{}", serde_json::to_string_pretty(&study)?);
        }
        "doe" => {
            let preset = match args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pipe" => ThermalPreset3D::InsulatedSteamPipe,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let tpl_str = args
                .get(2)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("MaterialAirflow");
            let tpl = DoeTemplate::from_name(tpl_str);
            let scene = ThermalScene3D::from_preset(preset);
            let scenarios = build_doe_template_scenarios(&scene, tpl);
            let doe = run_doe_matrix(&scene, tpl.label_en(), &scenarios, 22)?;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--html" => {
                        if let Some(p) = args.get(i + 1) {
                            export_doe_html(Path::new(p), &doe)?;
                            i += 1;
                        }
                    }
                    "--csv" => {
                        if let Some(p) = args.get(i + 1) {
                            export_doe_csv(Path::new(p), &doe)?;
                            i += 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            println!("{}", serde_json::to_string_pretty(&doe)?);
        }
        "jedec" => {
            let preset = match args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)?;
            let Some(jm) = sol.jedec_metrics.as_ref() else {
                anyhow::bail!("발열체가 없어 JEDEC JESD51 열저항을 산출할 수 없습니다");
            };
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--csv" {
                    if let Some(p) = args.get(i + 1) {
                        export_jedec_csv(Path::new(p), &scene, jm)?;
                        i += 1;
                    }
                }
                i += 1;
            }
            println!("{}", serde_json::to_string_pretty(jm)?);
        }
        "cad-inspect" => {
            let Some(path_str) = args.get(1) else {
                anyhow::bail!(
                    "검사할 CAD 파일 경로를 지정하세요 (.step/.stp/.iges/.igs/.stl/.obj)"
                );
            };
            let asm =
                import_cad_assembly_with_unit(Path::new(path_str), CadLengthUnit::AutoDetect)?;
            let solids_info: Vec<_> = asm
                .solids
                .iter()
                .map(|s| {
                    let (mn, mx) = s.mesh.bounds();
                    json!({
                        "name": s.name,
                        "vertices": s.mesh.positions.len(),
                        "triangles": s.mesh.indices.len(),
                        "size_mm": [
                            (mx[0] - mn[0]) * 1e3,
                            (mx[1] - mn[1]) * 1e3,
                            (mx[2] - mn[2]) * 1e3
                        ]
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "format": asm.format.label(),
                    "applied_unit": asm.applied_unit.label_en(),
                    "scale_factor": asm.scale_factor,
                    "raw_max_dim": asm.raw_max_dim,
                    "entity_count": asm.entity_count,
                    "solid_count": asm.solids.len(),
                    "solids": solids_info
                }))?
            );
        }
        "rc" => {
            let preset = match args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let rc = extract_rc_thermal_network(&scene, None, 4)?;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--spice" {
                    if let Some(p) = args.get(i + 1) {
                        export_spice_netlist(Path::new(p), &rc)?;
                        i += 1;
                    }
                }
                i += 1;
            }
            println!("{}", serde_json::to_string_pretty(&rc)?);
        }
        "fan-pq" => {
            let preset = match args
                .get(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                "jet" | "turbine" | "jetturbine" | "blade" => {
                    ThermalPreset3D::JetEngineTurbineBlade
                }
                "charger" | "adapter" | "gan" => ThermalPreset3D::SealedChargerAdapter,
                "led" | "lamp" | "floodlight" => ThermalPreset3D::HighPowerLedLamp,
                "laptop" | "heatpipe" | "minipc" => ThermalPreset3D::LaptopHeatpipeCooler,
                "motor" | "enclosure" | "driver" => ThermalPreset3D::MotorDriverEnclosure,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let fan = FanCurvePreset::from_name(args.get(2).map(String::as_str).unwrap_or("80mm"));
            let scene = ThermalScene3D::from_preset(preset);
            let op = solve_fan_operating_point(&scene, fan);
            println!("{}", serde_json::to_string_pretty(&op)?);
        }
        "flow-net" => {
            let m_total: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0.08);
            let branches = default_ev_manifold_branches();
            let res = solve_parallel_flow_network(FluidKind::Water, 295.15, m_total, &branches)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        "benchmark" => {
            let res = run_vv_benchmarks()?;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--html" {
                    if let Some(p) = args.get(i + 1) {
                        export_vv_certificate_html(Path::new(p), &res)?;
                        i += 1;
                    }
                }
                i += 1;
            }
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        "update" | "self-update" => {
            let apply = args.iter().any(|a| a == "--apply") || args[0] == "self-update";
            let force = args.iter().any(|a| a == "--force");
            let prerelease = args.iter().any(|a| a == "--prerelease");
            let as_json = args.iter().any(|a| a == "--json");

            let mut settings = load_settings();
            if prerelease {
                settings.include_prereleases = true;
            }
            let chk = check_for_updates(&settings)?;
            settings.last_checked_unix = now_unix_secs();
            let _ = save_settings(&settings);

            if apply && (chk.update_available || force) {
                let report = download_and_apply_update(&chk.latest, None)?;
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "check": chk,
                            "applied": report
                        }))?
                    );
                } else {
                    println!("{}", report.summary_ko);
                    println!("SHA-256: {}", report.sha256_hex);
                }
            } else if as_json {
                println!("{}", serde_json::to_string_pretty(&chk)?);
            } else {
                println!(
                    "현재 버전: v{} ({})",
                    chk.current_version,
                    chk.platform.label_ko()
                );
                println!("최신 릴리즈: {} ({})", chk.latest.name, chk.latest.tag_name);
                if let Some(ref asset) = chk.latest.asset {
                    println!(
                        "패키지: {} ({}) | SHA-256: {}",
                        asset.name,
                        format_bytes(asset.size),
                        if chk.latest.checksum_asset.is_some() {
                            "SHA256SUMS.txt 제공"
                        } else {
                            "크기 검증"
                        }
                    );
                }
                if chk.update_available {
                    println!(
                        "새 버전이 있습니다! 'kthermo-cli update --apply' 로 자동 업데이트할 수 있습니다."
                    );
                } else {
                    println!("이미 최신 버전을 사용 중입니다.");
                }
            }
        }
        _ => print_help(),
    }
    Ok(())
}
