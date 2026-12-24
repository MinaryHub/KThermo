//! Multi-Scenario Design-of-Experiments (DOE) Comparison Matrix
//! with Rayon parallel solving, Pareto-front optimality flagging, and CSV/HTML trade-off reports.

use std::fmt::Write as _;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::materials::SolidMaterialId;
use crate::mesh3d::{BodyPart, FaceBoundaryKind, ThermalScene3D};
use crate::solver3d::{solve_thermal_3d, AuditVerdict};
use crate::thermal_fvm::body_volume_m3;

/// Built-in industrial DOE study templates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DoeTemplate {
    MaterialVsAirflow,
    TimSensitivity,
    PowerLoadSweep,
    AmbientMarginSweep,
}

impl DoeTemplate {
    pub const ALL: [Self; 4] = [
        Self::MaterialVsAirflow,
        Self::TimSensitivity,
        Self::PowerLoadSweep,
        Self::AmbientMarginSweep,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::MaterialVsAirflow => "재질 × 풍속 2D 매트릭스 (6개)",
            Self::TimSensitivity => "TIM 접촉열저항 민감도 (5개)",
            Self::PowerLoadSweep => "발열량 부하 스윕 50~150% (5개)",
            Self::AmbientMarginSweep => "주변온도 마진 검증 20~60°C (5개)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::MaterialVsAirflow => "Material × Airflow 2D Matrix (6)",
            Self::TimSensitivity => "TIM Contact Resistance Sweep (5)",
            Self::PowerLoadSweep => "Heat Load Sweep 50–150% (5)",
            Self::AmbientMarginSweep => "Ambient Temp Margin 20–60°C (5)",
        }
    }

    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "tim" | "timsensitivity" | "contact" => Self::TimSensitivity,
            "power" | "powerloadsweep" | "load" => Self::PowerLoadSweep,
            "ambient" | "ambientmarginsweep" | "margin" => Self::AmbientMarginSweep,
            _ => Self::MaterialVsAirflow,
        }
    }
}

/// Parameter override for a single DOE candidate scenario.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DoeScenarioOverride {
    pub name: String,
    pub param_summary: String,
    pub heat_scale: Option<f64>,
    pub t_ambient_c: Option<f64>,
    pub h_conv_w_m2_k: Option<f64>,
    pub cfd_velocity_m_s: Option<f64>,
    pub contact_r_mm2_k_w: Option<f64>,
    /// Replaces the material of the heatsink/spreader: the largest metallic body that generates no
    /// heat, together with the passive bodies of the same material (its fins). Interface layers,
    /// boards and insulation keep theirs.
    pub structural_material: Option<SolidMaterialId>,
}

/// Evaluated thermal, structural, JEDEC, and audit KPIs for one DOE scenario.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoeRowResult {
    pub index: usize,
    pub name: String,
    pub param_summary: String,
    pub t_max_c: f64,
    pub t_min_c: f64,
    pub r_theta_ja_k_w: Option<f64>,
    pub psi_jt_k_w: Option<f64>,
    pub max_stress_mpa: f64,
    pub min_stress_fos: f64,
    pub pressure_drop_pa: Option<f64>,
    pub temp_margin_c: f64,
    pub verdict: AuditVerdict,
    pub is_pareto_optimal: bool,
    pub solve_time_ms: f64,
}

/// Complete DOE comparison matrix outcome.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DoeMatrixResult {
    pub scene_title: String,
    pub template_name: String,
    pub grid_resolution: usize,
    pub rows: Vec<DoeRowResult>,
    pub best_index: Option<usize>,
    pub pass_count: usize,
    pub marginal_count: usize,
    pub fail_count: usize,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Builds a curated list of production DOE scenarios for a chosen template.
pub fn build_doe_template_scenarios(
    base_scene: &ThermalScene3D,
    template: DoeTemplate,
) -> Vec<DoeScenarioOverride> {
    match template {
        DoeTemplate::MaterialVsAirflow => {
            let mats = [
                ("Al 6063", SolidMaterialId::Aluminum6063),
                ("Cu C10200", SolidMaterialId::CopperC10200),
                ("Graphite Spreader", SolidMaterialId::GraphiteSpreader),
            ];
            let flows = [
                ("Low (1.5 m/s)", 1.5_f64, 24.0_f64),
                ("High (4.0 m/s)", 4.0_f64, 58.0_f64),
            ];
            let mut out = Vec::new();
            for (m_lbl, mat) in mats {
                for (f_lbl, vel, h_est) in flows {
                    out.push(DoeScenarioOverride {
                        name: format!("{m_lbl} | {f_lbl}"),
                        param_summary: format!("{m_lbl}, v={vel:.1} m/s"),
                        cfd_velocity_m_s: Some(vel),
                        h_conv_w_m2_k: Some(h_est),
                        structural_material: Some(mat),
                        ..Default::default()
                    });
                }
            }
            out
        }
        DoeTemplate::TimSensitivity => {
            let cases = [
                ("Ideal Bond (0)", 0.0_f64),
                ("High-End Grease (15)", 15.0),
                ("Standard TIM (30)", 30.0),
                ("Silicone Pad (65)", 65.0),
                ("Dry Bolted (150)", 150.0),
            ];
            cases
                .into_iter()
                .map(|(lbl, rc)| DoeScenarioOverride {
                    name: lbl.to_string(),
                    param_summary: format!("R''_c = {rc:.0} mm²·K/W"),
                    contact_r_mm2_k_w: Some(rc),
                    ..Default::default()
                })
                .collect()
        }
        DoeTemplate::PowerLoadSweep => {
            let base_q: f64 = base_scene.bodies.iter().map(|b| b.heat_power_w).sum();
            [0.50, 0.75, 1.00, 1.25, 1.50]
                .into_iter()
                .map(|scale| DoeScenarioOverride {
                    name: format!("Load {:.0}%", scale * 100.0),
                    param_summary: format!("Q = {:.1} W ({:.0}%)", base_q * scale, scale * 100.0),
                    heat_scale: Some(scale),
                    ..Default::default()
                })
                .collect()
        }
        DoeTemplate::AmbientMarginSweep => [20.0, 30.0, 40.0, 50.0, 60.0]
            .into_iter()
            .map(|ta| DoeScenarioOverride {
                name: format!("T_amb = {ta:.0}°C"),
                param_summary: format!("Ambient {ta:.0} °C"),
                t_ambient_c: Some(ta),
                ..Default::default()
            })
            .collect(),
    }
}

/// Indices of the bodies that `structural_material` applies to.
fn structural_bodies(scene: &ThermalScene3D) -> Vec<usize> {
    /// Conductivity above which a material counts as a heat-spreading metal [W/(m K)].
    const METAL_K: f64 = 50.0;
    let largest = |keep: &dyn Fn(&BodyPart) -> bool| {
        (0..scene.bodies.len())
            .filter(|&i| keep(&scene.bodies[i]))
            .max_by(|&a, &b| {
                body_volume_m3(&scene.bodies[a]).total_cmp(&body_volume_m3(&scene.bodies[b]))
            })
    };
    let passive = |b: &BodyPart| b.heat_power_w <= 1e-6;
    let primary = largest(&|b| passive(b) && b.effective_material().k_300_w_m_k >= METAL_K)
        .or_else(|| largest(&passive))
        .or_else(|| largest(&|_| true));
    let Some(primary) = primary else {
        return Vec::new();
    };
    let main = &scene.bodies[primary];
    let k_main = main.effective_material().k_300_w_m_k;
    (0..scene.bodies.len())
        .filter(|&i| {
            let b = &scene.bodies[i];
            i == primary
                || (passive(b)
                    && passive(main)
                    && b.material == main.material
                    && b.effective_material().k_300_w_m_k == k_main)
        })
        .collect()
}

/// Runs all DOE scenarios in parallel using Rayon and ranks them with Pareto-front tagging.
pub fn run_doe_matrix(
    base_scene: &ThermalScene3D,
    template_name: &str,
    scenarios: &[DoeScenarioOverride],
    grid_resolution: usize,
) -> anyhow::Result<DoeMatrixResult> {
    if scenarios.is_empty() {
        anyhow::bail!("DOE 시나리오 목록이 비어 있습니다");
    }
    let res = grid_resolution.clamp(16, 48);

    let structural = structural_bodies(base_scene);

    let raw_rows: anyhow::Result<Vec<DoeRowResult>> = scenarios
        .par_iter()
        .enumerate()
        .map(|(idx, ov)| {
            let mut sc = base_scene.clone();
            sc.grid_resolution = res;
            sc.transient_duration_s = 0.0; // steady-state DOE matrix comparison

            if let Some(scale) = ov.heat_scale {
                for b in &mut sc.bodies {
                    b.heat_power_w *= scale.max(0.0);
                }
            }
            if let Some(ta_c) = ov.t_ambient_c {
                let old_ambient_k = sc.t_ambient_k;
                sc.t_ambient_k = ta_c + 273.15;
                // Face patches that were exposed to the same ambient follow it.
                for bc in &mut sc.face_bcs {
                    if let FaceBoundaryKind::Convection { t_amb_k, .. } = &mut bc.kind {
                        if (*t_amb_k - old_ambient_k).abs() < 1e-6 {
                            *t_amb_k = sc.t_ambient_k;
                        }
                    }
                }
                sc.cfd.t_inlet_k = sc.t_ambient_k;
            }
            if let Some(h) = ov.h_conv_w_m2_k {
                sc.h_conv_w_m2_k = h.max(1.0);
            }
            if let Some(vel) = ov.cfd_velocity_m_s {
                sc.cfd.enabled = true;
                sc.cfd.t_inlet_k = sc.t_ambient_k;
                sc.cfd.inlet_velocity_m_s = vel.max(0.2);
            }
            if let Some(rc_mm2) = ov.contact_r_mm2_k_w {
                sc.default_contact_resistance_m2_k_w = (rc_mm2 * 1e-6).max(0.0);
            }
            if let Some(mat) = ov.structural_material {
                for &i in &structural {
                    sc.bodies[i].material = mat;
                    sc.bodies[i].custom_material = None;
                }
            }

            let t0 = std::time::Instant::now();
            let sol = solve_thermal_3d(&sc)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

            Ok(DoeRowResult {
                index: idx + 1,
                name: ov.name.clone(),
                param_summary: ov.param_summary.clone(),
                t_max_c: sol.t_max_k - 273.15,
                t_min_c: sol.t_min_k - 273.15,
                r_theta_ja_k_w: sol.r_theta_ja_k_w,
                psi_jt_k_w: sol.jedec_metrics.as_ref().map(|j| j.psi_jt_k_w),
                max_stress_mpa: sol.max_thermal_stress_mpa,
                min_stress_fos: sol.spec_audit.min_stress_fos,
                pressure_drop_pa: sol.cfd_result.as_ref().map(|c| c.pressure_drop_pa),
                temp_margin_c: sol.spec_audit.min_temp_margin_c,
                verdict: sol.spec_audit.overall,
                is_pareto_optimal: false,
                solve_time_ms: elapsed_ms,
            })
        })
        .collect();

    let mut rows = raw_rows?;

    // Flag Pareto-optimal points: non-dominated in (T_max [°C] ↓, secondary objective ↓)
    // Secondary objective is pressure_drop_pa if CFD enabled, else max_stress_mpa.
    // Pascals and megapascals are never compared: every row needs a pressure drop to use it.
    let use_pressure = rows.iter().all(|r| r.pressure_drop_pa.is_some());
    let objectives: Vec<(f64, f64)> = rows
        .iter()
        .map(|r| {
            let second = r.pressure_drop_pa.filter(|_| use_pressure);
            (r.t_max_c, second.unwrap_or(r.max_stress_mpa))
        })
        .collect();
    for (row, &(a_t, a_s)) in rows.iter_mut().zip(&objectives) {
        row.is_pareto_optimal = !objectives.iter().any(|&(b_t, b_s)| {
            b_t <= a_t + 1e-6 && b_s <= a_s + 1e-6 && (b_t < a_t - 0.05 || b_s < a_s - 0.05)
        });
    }

    let pass_count = rows
        .iter()
        .filter(|r| r.verdict == AuditVerdict::Pass)
        .count();
    let marginal_count = rows
        .iter()
        .filter(|r| r.verdict == AuditVerdict::Marginal)
        .count();
    let fail_count = rows
        .iter()
        .filter(|r| r.verdict == AuditVerdict::Fail)
        .count();

    // Best scenario: prefer PASS with lowest T_max, else MARGINAL with lowest T_max, else lowest T_max overall
    let best_index = rows
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let rank = |v: AuditVerdict| match v {
                AuditVerdict::Pass => 0,
                AuditVerdict::Marginal => 1,
                AuditVerdict::Fail => 2,
            };
            rank(a.verdict).cmp(&rank(b.verdict)).then_with(|| {
                a.t_max_c
                    .partial_cmp(&b.t_max_c)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        })
        .map(|(i, _)| i);

    let best_desc = best_index
        .map(|bi| {
            format!(
                "{} ({:.1}°C, {})",
                rows[bi].name,
                rows[bi].t_max_c,
                rows[bi].verdict.label_en()
            )
        })
        .unwrap_or_else(|| "-".into());

    let summary_ko = format!(
        "DOE 매트릭스 완료 ({}개 시나리오: PASS {} / MARGINAL {} / FAIL {}) | 최적: {}",
        rows.len(),
        pass_count,
        marginal_count,
        fail_count,
        best_desc
    );
    let summary_en = format!(
        "DOE Matrix Complete ({} cases: {} PASS / {} MARGINAL / {} FAIL) | Best: {}",
        rows.len(),
        pass_count,
        marginal_count,
        fail_count,
        best_desc
    );

    Ok(DoeMatrixResult {
        scene_title: base_scene.title.clone(),
        template_name: template_name.to_string(),
        grid_resolution: res,
        rows,
        best_index,
        pass_count,
        marginal_count,
        fail_count,
        summary_ko,
        summary_en,
    })
}

/// Generates a UTF-8 BOM CSV comparing all DOE scenarios side by side.
pub fn generate_doe_csv(doe: &DoeMatrixResult) -> String {
    let mut out = String::from("\u{FEFF}");
    let _ = writeln!(
        out,
        "# KThermo Multi-Scenario DOE Matrix — {} ({})",
        doe.scene_title, doe.template_name
    );
    let _ = writeln!(
        out,
        "Index,Scenario,Parameters,T_max_C,T_min_C,R_theta_JA_K_W,Psi_JT_K_W,MaxStress_MPa,Stress_FoS,PressureDrop_Pa,TempMargin_C,Verdict,ParetoOptimal,SolveTime_ms"
    );
    for r in &doe.rows {
        let _ = writeln!(
            out,
            "{},\"{}\",\"{}\",{:.3},{:.3},{},{},{:.2},{:.2},{},{:.2},{},{},{:.1}",
            r.index,
            r.name.replace('"', "\"\""),
            r.param_summary.replace('"', "\"\""),
            r.t_max_c,
            r.t_min_c,
            r.r_theta_ja_k_w
                .map(|v| format!("{v:.4}"))
                .unwrap_or_default(),
            r.psi_jt_k_w.map(|v| format!("{v:.4}")).unwrap_or_default(),
            r.max_stress_mpa,
            r.min_stress_fos,
            r.pressure_drop_pa
                .map(|v| format!("{v:.2}"))
                .unwrap_or_default(),
            r.temp_margin_c,
            r.verdict.label_en(),
            if r.is_pareto_optimal { "YES" } else { "NO" },
            r.solve_time_ms
        );
    }
    out
}

/// Generates a self-contained HTML DOE Trade-Off Report with an inline SVG peak-temperature bar chart.
pub fn generate_doe_html(doe: &DoeMatrixResult) -> String {
    let t_ceiling = doe.rows.iter().map(|r| r.t_max_c).fold(40.0_f64, f64::max) * 1.12;
    let bar_h = 26.0;
    let svg_h = 40.0 + doe.rows.len() as f64 * (bar_h + 10.0);
    let mut bars = String::new();
    for (i, r) in doe.rows.iter().enumerate() {
        let y = 24.0 + i as f64 * (bar_h + 10.0);
        let frac = (r.t_max_c / t_ceiling.max(1.0)).clamp(0.05, 1.0);
        let bw = frac * 390.0;
        let fill = match r.verdict {
            AuditVerdict::Pass => "#22c55e",
            AuditVerdict::Marginal => "#f59e0b",
            AuditVerdict::Fail => "#ef4444",
        };
        let _ = writeln!(
            bars,
            "<text x=\"8\" y=\"{:.1}\" fill=\"#cbd5e1\" font-size=\"11\">{}</text>\
             <rect x=\"190\" y=\"{:.1}\" width=\"{:.1}\" height=\"{bar_h}\" rx=\"4\" fill=\"{fill}\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#f8fafc\" font-size=\"11\" font-weight=\"600\">{:.1}°C{}</text>",
            y + 17.0,
            r.name.replace('&', "&amp;").replace('<', "&lt;"),
            y,
            bw,
            198.0 + bw,
            y + 17.0,
            r.t_max_c,
            if r.is_pareto_optimal { " ★" } else { "" }
        );
    }

    let mut rows_html = String::new();
    for r in &doe.rows {
        let badge = match r.verdict {
            AuditVerdict::Pass => "<span style=\"color:#4ade80;font-weight:700\">PASS</span>",
            AuditVerdict::Marginal => {
                "<span style=\"color:#facc15;font-weight:700\">MARGINAL</span>"
            }
            AuditVerdict::Fail => "<span style=\"color:#f87171;font-weight:700\">FAIL</span>",
        };
        let _ = writeln!(
            rows_html,
            "<tr><td>{}</td><td><b>{}</b>{}</td><td>{}</td><td>{:.2} °C</td><td>{}</td><td>{}</td><td>{:.2}</td><td>{}</td><td>{:+.1} °C</td><td>{}</td></tr>",
            r.index,
            r.name.replace('&', "&amp;").replace('<', "&lt;"),
            if r.is_pareto_optimal { " ★" } else { "" },
            r.param_summary.replace('&', "&amp;").replace('<', "&lt;"),
            r.t_max_c,
            r.r_theta_ja_k_w
                .map(|v| format!("{v:.3} K/W"))
                .unwrap_or_else(|| "-".into()),
            r.psi_jt_k_w
                .map(|v| format!("{v:.3} K/W"))
                .unwrap_or_else(|| "-".into()),
            r.min_stress_fos,
            r.pressure_drop_pa
                .map(|v| format!("{v:.1} Pa"))
                .unwrap_or_else(|| "-".into()),
            r.temp_margin_c,
            badge
        );
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<title>KThermo DOE Matrix — {title}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b101b; color:#e2e8f0; margin:24px; }}
h1 {{ color:#fb923c; margin-bottom:4px; }}
.sub {{ color:#94a3b8; margin-bottom:18px; }}
table {{ width:100%; border-collapse:collapse; margin-top:16px; font-size:13px; }}
th, td {{ border:1px solid #233047; padding:8px 10px; text-align:left; }}
th {{ background:#162033; color:#93c5fd; }}
tr:nth-child(even) {{ background:#111827; }}
</style>
</head>
<body>
<h1>KThermo Multi-Scenario DOE Trade-Off Report</h1>
<div class="sub">{title} · {tpl} · {summary}</div>
<svg viewBox="0 0 680 {svg_h:.0}" style="width:100%;max-width:760px;background:#0f1626;border-radius:10px;border:1px solid #24324a">
{bars}
</svg>
<table>
<thead><tr><th>#</th><th>Scenario (★=Pareto)</th><th>Parameters</th><th>Peak T_max</th><th>θ_JA</th><th>Ψ_JT</th><th>Stress FoS</th><th>CFD ΔP</th><th>Margin</th><th>Verdict</th></tr></thead>
<tbody>{rows_html}</tbody>
</table>
</body>
</html>"#,
        title = doe.scene_title.replace('&', "&amp;").replace('<', "&lt;"),
        tpl = doe.template_name,
        summary = doe.summary_ko,
        svg_h = svg_h,
        bars = bars,
        rows_html = rows_html
    )
}

pub fn export_doe_csv(path: &Path, doe: &DoeMatrixResult) -> anyhow::Result<()> {
    std::fs::write(path, generate_doe_csv(doe))?;
    Ok(())
}

pub fn export_doe_html(path: &Path, doe: &DoeMatrixResult) -> anyhow::Result<()> {
    std::fs::write(path, generate_doe_html(doe))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::ThermalPreset3D;

    #[test]
    fn doe_matrix_runs_in_parallel_and_exports_reports() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let scenarios = build_doe_template_scenarios(&scene, DoeTemplate::TimSensitivity);
        assert_eq!(scenarios.len(), 5);
        let res = run_doe_matrix(&scene, "TimSensitivity", &scenarios, 18).expect("DOE run");
        assert_eq!(res.rows.len(), 5);
        // Higher TIM resistance must monotonically raise junction temperature
        assert!(res.rows[4].t_max_c > res.rows[0].t_max_c + 1.0);
        assert!(res.best_index.is_some());
        assert!(res.rows.iter().any(|r| r.is_pareto_optimal));
        let csv = generate_doe_csv(&res);
        assert!(csv.contains("Psi_JT_K_W"));
        let html = generate_doe_html(&res);
        assert!(html.contains("<svg"));
    }

    #[test]
    fn material_sweep_leaves_interface_layers_and_boards_alone() {
        let names = |preset| {
            let scene = ThermalScene3D::from_preset(preset);
            structural_bodies(&scene)
                .into_iter()
                .map(|i| scene.bodies[i].name.clone())
                .collect::<Vec<_>>()
        };
        let sink = names(ThermalPreset3D::CpuFinnedHeatsink);
        assert_eq!(sink.len(), 12, "base and 11 fins: {sink:?}");
        assert!(sink.iter().all(|n| n != "TIM_Layer"), "{sink:?}");
        assert_eq!(
            names(ThermalPreset3D::MultiChipPcb),
            ["Copper_Heat_Spreader"]
        );
    }
}
