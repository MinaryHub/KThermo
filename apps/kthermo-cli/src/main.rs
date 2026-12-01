//! `kthermo-cli`: Command-line companion for headless thermodynamic cycle solving,
//! fluid property tables, 3D thermal FEA/FVM solving, `.glb` export, and Kreate synchronization.

use std::path::Path;

use serde_json::json;

use kthermo_core::cycles::{solve_cycle, CycleConfig, CycleKind};
use kthermo_core::fluids::{state_pt, FluidKind};
use kthermo_core::hx::{optimize_heatsink, HeatsinkParams};
use kthermo_core::mesh3d::{export_thermal_glb, ThermalPreset3D, ThermalScene3D};
use kthermo_core::solver3d::solve_thermal_3d;
use kthermo_core::ColormapKind;
use kthermo_kreate::bridge_client::{discover_kreate, push_heatsink_to_kreate};

fn print_help() {
    println!(
        "KThermo CLI {} — 열역학 & 3D 열전달 시뮬레이터 커맨드라인 도구

사용법:
  kthermo-cli state <Fluid> <P_Pa> <T_K>          실제유체 상태량 계산 (예: Water 8000000 773.15)
  kthermo-cli cycle <Rankine|Brayton|VCC|Otto|Diesel|Stirling>
                                                  열역학 사이클 해석 및 엑서지 분석 JSON 출력
  kthermo-cli thermal3d [Cpu|Battery|Pipe|Pcb] [out.glb]
                                                  3D 유한체적 열전달 해석 및 열화상 GLB 내보내기
  kthermo-cli kreate-heatsink [W_watts]           실행 중인 Kreate에 최적 방열판 3D 모델 즉시 생성
",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> anyhow::Result<()> {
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
                    "components": res.components,
                }))?
            );
        }
        "thermal3d" => {
            let preset = match args
                .get(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
                .unwrap_or("cpu")
            {
                "battery" => ThermalPreset3D::BatteryPackCooling,
                "pipe" => ThermalPreset3D::InsulatedSteamPipe,
                "pcb" => ThermalPreset3D::MultiChipPcb,
                _ => ThermalPreset3D::CpuFinnedHeatsink,
            };
            let scene = ThermalScene3D::from_preset(preset);
            let sol = solve_thermal_3d(&scene)?;
            if let Some(glb_path) = args.get(2) {
                let span = (sol.t_max_k - sol.t_min_k).max(0.5) as f32;
                let cols: Vec<[f32; 3]> = sol
                    .vertex_temps_k
                    .iter()
                    .map(|&tk| ColormapKind::Ironbow.sample((tk - sol.t_min_k as f32) / span))
                    .collect();
                export_thermal_glb(Path::new(glb_path), &sol.combined_mesh, &cols)?;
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
        _ => print_help(),
    }
    Ok(())
}
