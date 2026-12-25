//! `kthermo-cli`: Command-line companion for headless thermodynamic cycle solving,
//! fluid property tables, 3D thermal FEA/FVM solving, `.glb` export, and Kreate synchronization.

mod args;

use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use args::{Args, Range, UsageError, ABOVE_ZERO, ZERO_OR_MORE};
use serde_json::json;

use kthermo_core::benchmarks::{export_vv_certificate_html, run_vv_benchmarks};
use kthermo_core::cycles::{solve_cycle, CycleConfig};
use kthermo_core::doe::{
    build_doe_template_scenarios, export_doe_csv, export_doe_html, run_doe_matrix,
};
use kthermo_core::flow_network::{default_ev_manifold_branches, solve_parallel_flow_network};
use kthermo_core::fluids::{state_pt, FluidKind};
use kthermo_core::hx::{
    optimize_heatsink, solve_heat_exchanger, HeatExchangerSpec, HeatsinkParams,
};
use kthermo_core::jedec::export_jedec_csv;
use kthermo_core::mesh3d::{
    export_thermal_glb, import_cad_assembly_with_unit, BatteryColdplateSpec, CadLengthUnit,
    ThermalScene3D,
};
use kthermo_core::psychrometrics::{psychro_from_tdb_rh, solve_hvac_coil};
use kthermo_core::reliability::{
    export_spice_netlist, extract_rc_thermal_network, solve_fan_operating_point,
};
use kthermo_core::report::{export_thermal_csv, export_thermal_html_report};
use kthermo_core::solver3d::{run_mesh_convergence_study, solve_thermal_3d};
use kthermo_core::updater::{
    check_for_updates, cleanup_old_backups_near_current_exe, download_and_apply_update,
    format_bytes, load_settings, now_unix_secs, save_settings, UpdateSettings,
};
use kthermo_core::ColormapKind;
use kthermo_kreate::bridge_client::{
    discover_kreate, push_battery_coldplate_to_kreate, push_heat_exchanger_to_kreate,
    push_heatsink_to_kreate, push_hotspot_markers_to_kreate, push_thermal_glb_to_kreate,
    scan_kreate_contacts, KreateEndpoint,
};

/// Prints a result. `println!` would panic when the reader has gone, as in `kthermo-cli ... | head`.
fn say(text: &str) -> anyhow::Result<()> {
    writeln!(std::io::stdout().lock(), "{text}")?;
    Ok(())
}

fn help() -> String {
    format!(
        "KThermo CLI {} — 열역학 & 3D 열전달·유동 시뮬레이터 · Kreate 3D CAD 연동 도구

사용법 (<모델> = Cpu|Battery|Pipe|Pcb|Jet|Charger|Led|Laptop|Motor):
  kthermo-cli state <Fluid> <P_Pa> <T_K>          실제유체 상태량 계산 (예: Water 8000000 773.15)
  kthermo-cli cycle <Rankine|Brayton|Turbojet|CCGT|sCO2|ORC|VCC|Otto|Diesel|Stirling>
                                                  열역학 사이클 해석 및 엑서지 분석 JSON 출력
  kthermo-cli psychro <T_db_C> <RH_pct> [T_coil_C]
                                                  ASHRAE 습공기 물성 및 냉각·제습 코일 부하 계산
  kthermo-cli thermal3d [모델] [out.glb] [--cfd] [--velocity 3.5] [--transient 60]
                        [--contact-r 2.5e-5] [--html report.html] [--csv report.csv]
                                                  3D 유한체적 열전달·CFD 해석 및 GLB/HTML/CSV 내보내기
  kthermo-cli convergence [모델]                  ASME V&V 20 다중 격자 수렴성 검증(GCI & 리처드슨 외삽)
  kthermo-cli doe [모델] [MaterialAirflow|Tim|Power|Ambient] [--html out.html] [--csv out.csv]
                                                  다중 시나리오 DOE 병렬 비교 매트릭스 및 파레토 최적화
  kthermo-cli jedec [모델] [--csv jedec.csv]      IEC 60747-15 / JEDEC JESD51 열저항(θ_JA, θ_JC, θ_JB, Ψ_JT, Ψ_JB)
  kthermo-cli rc [모델] [--spice net.cir]         Foster/Cauer 동적 RC 열회로망 추출 & SPICE 넷리스트 내보내기
  kthermo-cli fan-pq [모델] [40mm|80mm|120mm|blower]
                                                  팬 P-Q 곡선과 3D 채널 CFD 유동저항 운전점 매칭
  kthermo-cli flow-net [total_kg_s]               병렬 냉각수 매니폴드 유량 분배·압력강하 네트워크 해석
  kthermo-cli benchmark [--html vv_cert.html]     NAFEMS / 해석해 V&V 표준 검증 스위트 및 인증서 출력
  kthermo-cli cad-inspect <file.step|stp|iges|igs|stl|obj>
                                                  STEP/IGES/STL/OBJ CAD 어셈블리 단위·솔리드·삼각형 검사
  kthermo-cli kreate-heatsink [W_watts]           실행 중인 Kreate에 최적 방열판 3D 모델 생성
  kthermo-cli kreate-battery [rows] [cols] [W]    실행 중인 Kreate에 EV 배터리+수냉 콜드플레이트 생성 (최대 6 x 6)
  kthermo-cli kreate-hx                           실행 중인 Kreate에 다관식 열교환기 3D 어셈블리 생성
  kthermo-cli kreate-contacts                     실행 중인 Kreate 어셈블리의 접촉면(TIM)/간섭 자동감지
  kthermo-cli kreate-overlay [모델]               3D 열해석 후 열화상 GLB + 핫스팟 마커를 Kreate에 전송
  kthermo-cli update [--check] [--apply] [--force] [--prerelease] [--json]
                                                  GitHub Releases 최신 버전 확인 및 SHA-256 검증 자동 업데이트
  kthermo-cli --help | --version                  도움말 / 버전

종료 코드: 0 성공, 1 계산·연결 실패, 2 잘못된 인수
",
        env!("CARGO_PKG_VERSION")
    )
}

fn main() -> ExitCode {
    cleanup_old_backups_near_current_exe();
    let args: Result<Vec<String>, _> = std::env::args_os()
        .skip(1)
        .map(|a| {
            a.into_string().map_err(|a| {
                let shown = a.to_string_lossy();
                UsageError(format!("읽을 수 없는 문자입니다 / Not valid text: {shown}"))
            })
        })
        .collect();
    match args.map_err(Into::into).and_then(|args| run(&args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.is::<UsageError>() => {
            eprintln!("{e}\n도움말 / Help: kthermo-cli --help");
            ExitCode::from(2)
        }
        // Whoever read the output has seen enough of it.
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Error: {e:?}");
            ExitCode::FAILURE
        }
    }
}

fn kreate() -> anyhow::Result<KreateEndpoint> {
    discover_kreate().ok_or_else(|| {
        anyhow::anyhow!("실행 중인 Kreate를 찾을 수 없습니다 (~/.config/kreate/bridge.json)")
    })
}

fn run(args: &[String]) -> anyhow::Result<()> {
    let Some((command, rest)) = args.split_first() else {
        return say(&help());
    };
    if rest.iter().any(|a| a == "--help" || a == "-h") {
        return say(&help());
    }
    let parse =
        |max_words, flags: &[&str], valued: &[&str]| Args::parse(rest, max_words, flags, valued);

    match command.as_str() {
        "help" | "--help" | "-h" => say(&help())?,
        "version" | "--version" | "-V" => {
            say(concat!("kthermo-cli ", env!("CARGO_PKG_VERSION")))?;
        }
        "state" => {
            let a = parse(3, &[], &[])?;
            let f = a.fluid()?;
            let p = a.number(1, "P_Pa", ABOVE_ZERO)?.unwrap_or(101_325.0);
            let t = a.number(2, "T_K", ABOVE_ZERO)?.unwrap_or(373.15);
            let st = state_pt(f, p, t)?;
            say(&serde_json::to_string_pretty(&st)?)?;
        }
        "cycle" => {
            let kind = parse(1, &[], &[])?.cycle()?;
            let res = solve_cycle(&CycleConfig::preset(kind))?;
            say(&serde_json::to_string_pretty(&json!({
                "summary_ko": res.summary_ko,
                "summary_en": res.summary_en,
                "thermal_efficiency": res.thermal_efficiency,
                "second_law_efficiency": res.second_law_efficiency,
                "cop_cooling": res.cop_cooling,
                "net_power_kw": res.net_power_w * 1e-3,
                "total_exergy_destruction_kw": res.total_exergy_destruction_w * 1e-3,
                "propulsion": res.propulsion,
                "components": res.components,
            }))?)?;
        }
        "psychro" => {
            const AIR_C: Range = Range(-40.0, 95.0, "-40 ~ 95 °C");
            let a = parse(3, &[], &[])?;
            let t_db_c = a.number(0, "T_db_C", AIR_C)?.unwrap_or(32.0);
            let rh_range = Range(0.0, 100.0, "0 ~ 100 %");
            let rh_pct = a.number(1, "RH_pct", rh_range)?.unwrap_or(65.0);
            let t_coil_c = a.number(2, "T_coil_C", AIR_C)?;
            let st = psychro_from_tdb_rh(t_db_c + 273.15, rh_pct * 0.01, 101_325.0);
            if let Some(tc) = t_coil_c {
                let coil = solve_hvac_coil(&st, tc + 273.15, 0.15, 1.0);
                say(&serde_json::to_string_pretty(&coil)?)?;
            } else {
                say(&serde_json::to_string_pretty(&json!({
                    "t_db_c": st.t_db_c(),
                    "rh_pct": st.rh * 100.0,
                    "t_wb_c": st.t_wb_c(),
                    "t_dp_c": st.t_dp_c(),
                    "w_g_per_kg": st.w_g_per_kg(),
                    "h_kj_per_kg_da": st.h_kj_per_kg(),
                    "v_m3_per_kg_da": st.specific_volume_m3_kg_da,
                    "in_ashrae55_comfort": st.in_ashrae55_comfort,
                }))?)?;
            }
        }
        "thermal3d" => {
            let a = parse(
                2,
                &["--cfd"],
                &[
                    "--velocity",
                    "--transient",
                    "--contact-r",
                    "--glb",
                    "--html",
                    "--csv",
                ],
            )?;
            let mut scene = ThermalScene3D::from_preset(a.preset()?);
            scene.cfd.enabled |= a.has("--cfd");
            if let Some(v) = a.number_option("--velocity", ABOVE_ZERO)? {
                scene.cfd.inlet_velocity_m_s = v;
                scene.cfd.enabled = true;
            }
            if let Some(v) = a.number_option("--transient", ZERO_OR_MORE)? {
                scene.transient_duration_s = v;
                scene.transient_dt_s = (v / 20.0).max(0.5);
            }
            if let Some(v) = a.number_option("--contact-r", ZERO_OR_MORE)? {
                scene.default_contact_resistance_m2_k_w = v;
            }
            let glb_out = match a.output("--glb")? {
                Some(path) => Some(path),
                None => a.word(1).map(args::output_path).transpose()?,
            };
            let html_out = a.output("--html")?;
            let csv_out = a.output("--csv")?;

            let sol = solve_thermal_3d(&scene)?;
            if let Some(ref glb_path) = glb_out {
                let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
                let cols: Vec<[f32; 3]> = sol
                    .vertex_temps_k
                    .iter()
                    .map(|&tk| ColormapKind::Ironbow.sample((tk - sol.t_min_k as f32) / span))
                    .collect();
                export_thermal_glb(glb_path, &sol.combined_mesh, &cols)?;
            }
            if let Some(ref html_path) = html_out {
                export_thermal_html_report(html_path, &scene, &sol, None)?;
            }
            if let Some(ref csv_path) = csv_out {
                export_thermal_csv(csv_path, &scene, &sol)?;
            }
            say(&serde_json::to_string_pretty(&json!({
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
            }))?)?;
        }
        "kreate-heatsink" => {
            let a = parse(1, &[], &[])?;
            let mut hp = HeatsinkParams::default();
            if let Some(w) = a.number(0, "W", ABOVE_ZERO)? {
                hp.heat_load_w = w;
            }
            let ep = kreate()?;
            let (opt_hp, rating) = optimize_heatsink(&hp);
            let res = push_heatsink_to_kreate(&ep, &opt_hp).map_err(|e| anyhow::anyhow!(e))?;
            say(&serde_json::to_string_pretty(&json!({
                "kreate_port": ep.port,
                "optimized_fins": opt_hp.fin_count,
                "r_theta_k_w": rating.r_theta_k_w,
                "t_base_max_c": rating.t_base_max_k - 273.15,
                "kreate_result": res
            }))?)?;
        }
        "kreate-battery" => {
            let a = parse(3, &[], &[])?;
            let mut spec = BatteryColdplateSpec::default();
            if let Some(rows) = a.count(0, "rows", 6)? {
                spec.rows = rows;
            }
            if let Some(cols) = a.count(1, "cols", 6)? {
                spec.cols = cols;
            }
            if let Some(w) = a.number(2, "W", ZERO_OR_MORE)? {
                spec.heat_per_cell_w = w;
            }
            let ep = kreate()?;
            let scene = ThermalScene3D::from_battery_coldplate(&spec);
            let sol = solve_thermal_3d(&scene)?;
            let reply =
                push_battery_coldplate_to_kreate(&ep, &spec).map_err(|e| anyhow::anyhow!(e))?;
            say(&serde_json::to_string_pretty(&json!({
                "kreate_port": ep.port,
                "battery_spec": spec,
                "t_max_c": sol.t_max_k - 273.15,
                "kreate_result": reply
            }))?)?;
        }
        "kreate-hx" => {
            parse(0, &[], &[])?;
            let ep = kreate()?;
            let spec = HeatExchangerSpec::default();
            let res = solve_heat_exchanger(&spec);
            let reply =
                push_heat_exchanger_to_kreate(&ep, &spec, &res).map_err(|e| anyhow::anyhow!(e))?;
            say(&serde_json::to_string_pretty(&json!({
                "kreate_port": ep.port,
                "q_dot_kw": res.q_dot_w * 1e-3,
                "effectiveness": res.effectiveness,
                "kreate_result": reply
            }))?)?;
        }
        "kreate-contacts" => {
            parse(0, &[], &[])?;
            let ep = kreate()?;
            let (contacts, unchecked) =
                scan_kreate_contacts(&ep, 0.001, false).map_err(|e| anyhow::anyhow!(e))?;
            if unchecked > 0 {
                eprintln!(
                    "시간 제한으로 {unchecked}개 부품 쌍은 검사하지 못했습니다 / {unchecked} part pair(s) were not checked in time"
                );
            }
            say(&serde_json::to_string_pretty(&contacts)?)?;
        }
        "kreate-overlay" => {
            let preset = parse(1, &[], &[])?.preset()?;
            let ep = kreate()?;
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)?;
            let (glb_path, imp) = push_thermal_glb_to_kreate(&ep, &sol, ColormapKind::Ironbow)
                .map_err(|e| anyhow::anyhow!(e))?;
            let pins = push_hotspot_markers_to_kreate(&ep, &sol).map_err(|e| anyhow::anyhow!(e))?;
            say(&serde_json::to_string_pretty(&json!({
                "kreate_port": ep.port,
                "glb_path": glb_path,
                "t_max_c": sol.t_max_k - 273.15,
                "import_reply": imp,
                "hotspot_pins_reply": pins
            }))?)?;
        }
        "convergence" => {
            let preset = parse(1, &[], &[])?.preset()?;
            let scene = ThermalScene3D::from_preset(preset);
            let study = run_mesh_convergence_study(&scene, &[20, 30, 42])?;
            say(&serde_json::to_string_pretty(&study)?)?;
        }
        "doe" => {
            let a = parse(2, &[], &["--html", "--csv"])?;
            let (preset, tpl) = (a.preset()?, a.doe_template()?);
            let (html_out, csv_out) = (a.output("--html")?, a.output("--csv")?);
            let scene = ThermalScene3D::from_preset(preset);
            let scenarios = build_doe_template_scenarios(&scene, tpl);
            let doe = run_doe_matrix(&scene, tpl.label_en(), &scenarios, 22)?;
            if let Some(path) = html_out {
                export_doe_html(&path, &doe)?;
            }
            if let Some(path) = csv_out {
                export_doe_csv(&path, &doe)?;
            }
            say(&serde_json::to_string_pretty(&doe)?)?;
        }
        "jedec" => {
            let a = parse(1, &[], &["--csv"])?;
            let (preset, csv_out) = (a.preset()?, a.output("--csv")?);
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)?;
            let Some(jm) = sol.jedec_metrics.as_ref() else {
                anyhow::bail!("발열체가 없어 JEDEC JESD51 열저항을 산출할 수 없습니다");
            };
            if let Some(path) = csv_out {
                export_jedec_csv(&path, &scene, jm)?;
            }
            say(&serde_json::to_string_pretty(jm)?)?;
        }
        "cad-inspect" => {
            let a = parse(1, &[], &[])?;
            let path_str = a.word(0).ok_or_else(|| {
                UsageError(
                    "검사할 CAD 파일 경로를 지정하세요 (.step/.stp/.iges/.igs/.stl/.obj) / cad-inspect needs a CAD file"
                        .into(),
                )
            })?;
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
            say(&serde_json::to_string_pretty(&json!({
                "format": asm.format.label(),
                "applied_unit": asm.applied_unit.label_en(),
                "scale_factor": asm.scale_factor,
                "raw_max_dim": asm.raw_max_dim,
                "entity_count": asm.entity_count,
                "solid_count": asm.solids.len(),
                "solids": solids_info
            }))?)?;
        }
        "rc" => {
            let a = parse(1, &[], &["--spice"])?;
            let (preset, spice_out) = (a.preset()?, a.output("--spice")?);
            let scene = ThermalScene3D::from_preset(preset);
            let rc = extract_rc_thermal_network(&scene, 4)?;
            if let Some(path) = spice_out {
                export_spice_netlist(&path, &rc)?;
            }
            say(&serde_json::to_string_pretty(&rc)?)?;
        }
        "fan-pq" => {
            let a = parse(2, &[], &[])?;
            let (preset, fan) = (a.preset()?, a.fan()?);
            let scene = ThermalScene3D::from_preset(preset);
            let op = solve_fan_operating_point(&scene, fan)?;
            say(&serde_json::to_string_pretty(&op)?)?;
        }
        "flow-net" => {
            let a = parse(1, &[], &[])?;
            let m_total = a.number(0, "total_kg_s", ABOVE_ZERO)?.unwrap_or(0.08);
            let branches = default_ev_manifold_branches();
            let res = solve_parallel_flow_network(FluidKind::Water, 295.15, m_total, &branches)?;
            say(&serde_json::to_string_pretty(&res)?)?;
        }
        "benchmark" => {
            let html_out = parse(0, &[], &["--html"])?.output("--html")?;
            let res = run_vv_benchmarks()?;
            if let Some(path) = html_out {
                export_vv_certificate_html(&path, &res)?;
            }
            say(&serde_json::to_string_pretty(&res)?)?;
        }
        "update" | "self-update" => {
            let a = parse(
                0,
                &["--check", "--apply", "--force", "--prerelease", "--json"],
                &[],
            )?;
            let apply = a.has("--apply") || command == "self-update";
            let force = a.has("--force");
            let as_json = a.has("--json");

            // `--prerelease` is meant for this check; the saved choice stays the user's.
            let saved = load_settings();
            let chk = check_for_updates(&UpdateSettings {
                include_prereleases: saved.include_prereleases || a.has("--prerelease"),
                ..saved
            })?;
            let _ = save_settings(&UpdateSettings {
                last_checked_unix: now_unix_secs(),
                ..load_settings()
            });

            if apply && (chk.update_available || force) {
                let report = download_and_apply_update(&chk.latest, None)?;
                if as_json {
                    say(&serde_json::to_string_pretty(&json!({
                        "check": chk,
                        "applied": report
                    }))?)?;
                } else {
                    say(&format!(
                        "{}\nSHA-256: {}",
                        report.summary_ko, report.sha256_hex
                    ))?;
                }
            } else if as_json {
                say(&serde_json::to_string_pretty(&chk)?)?;
            } else {
                say(&format!(
                    "현재 버전: v{} ({})",
                    chk.current_version,
                    chk.platform.label_ko()
                ))?;
                say(&format!(
                    "최신 릴리즈: {} ({})",
                    chk.latest.name, chk.latest.tag_name
                ))?;
                if let Some(ref asset) = chk.latest.asset {
                    say(&format!(
                        "패키지: {} ({}) | SHA-256: {}",
                        asset.name,
                        format_bytes(asset.size),
                        if chk.latest.checksum_asset.is_some() {
                            "SHA256SUMS.txt 제공"
                        } else {
                            "없음 / missing (자동 업데이트 불가)"
                        }
                    ))?;
                }
                if chk.update_available {
                    say("새 버전이 있습니다! 'kthermo-cli update --apply' 로 자동 업데이트할 수 있습니다.")?;
                } else {
                    say("이미 최신 버전을 사용 중입니다.")?;
                }
            }
        }
        other => {
            return Err(
                UsageError(format!("알 수 없는 명령입니다 / Unknown command: {other}")).into(),
            )
        }
    }
    Ok(())
}
