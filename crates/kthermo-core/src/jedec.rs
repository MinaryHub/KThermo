//! IEC 60747-15 / JEDEC JESD51 Semiconductor Thermal Resistance & Characterization Metrics
//! (`theta_JA`, `theta_JC,top`, `theta_JB`, `Psi_JT`, `Psi_JB`, `P_max` & Thermal Derating Curve).

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::mesh3d::ThermalScene3D;
use crate::solver3d::{sample_solution_at_point, ThermalSolution3D};

/// Point on the JEDEC thermal derating curve `P_max(T_A)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalDeratingPoint {
    pub t_ambient_c: f64,
    pub p_max_w: f64,
}

/// Complete IEC 60747-15 / JEDEC JESD51 thermal characterization report for the primary heat source.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JedecThermalMetrics {
    pub source_body_name: String,
    pub power_w: f64,
    /// Peak junction temperature `T_J` [°C].
    pub t_junction_c: f64,
    /// Package top-center case temperature `T_C,top` [°C] (JESD51-2A thermocouple site).
    pub t_case_top_c: f64,
    /// Board / baseplate reference temperature `T_B` [°C] (JESD51-8, ~1 mm outside package edge).
    pub t_board_c: f64,
    /// Ambient coolant reference temperature `T_A` [°C].
    pub t_ambient_c: f64,
    /// Maximum allowable junction temperature `T_J,max` [°C].
    pub t_j_max_limit_c: f64,
    /// Junction-to-Ambient Thermal Resistance `theta_JA = (T_J - T_A) / P` [K/W] (JESD51-2A).
    pub theta_ja_k_w: f64,
    /// Junction-to-Case (Top) Thermal Resistance `theta_JC,top = (T_J - T_C,top) / P_top` [K/W] (JESD51-14).
    pub theta_jc_top_k_w: f64,
    /// Junction-to-Board Thermal Resistance `theta_JB = (T_J - T_B) / P_board` [K/W] (JESD51-8).
    pub theta_jb_k_w: f64,
    /// Junction-to-Top Characterization Parameter `Psi_JT = (T_J - T_C,top) / P_total` [K/W] (JESD51-2A).
    pub psi_jt_k_w: f64,
    /// Junction-to-Board Characterization Parameter `Psi_JB = (T_J - T_B) / P_total` [K/W] (JESD51-6).
    pub psi_jb_k_w: f64,
    /// Estimated fraction of heat conducted through top cooling path (`0.05..=0.95`).
    pub top_heat_fraction: f64,
    /// Maximum allowable power dissipation at current ambient `P_max = (T_J,max - T_A) / theta_JA` [W].
    pub p_max_at_ambient_w: f64,
    /// Remaining power margin `(P_max - P) / P_max * 100` [%].
    pub power_headroom_pct: f64,
    /// JEDEC / IEC test environment classification.
    pub environment_std: String,
    /// AEC-Q100 / IEC temperature qualification grade satisfied at current `T_J`.
    pub qualified_grade: String,
    /// Thermal derating curve `P_max(T_A)` across ambient temperatures.
    pub derating_curve: Vec<ThermalDeratingPoint>,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Computes IEC 60747-15 / JEDEC JESD51 metrics (`theta_JA`, `theta_JC`, `theta_JB`, `Psi_JT`, `Psi_JB`,
/// `P_max`, and derating curve) directly from a solved 3D thermal field.
pub fn compute_jedec_metrics(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
) -> Option<JedecThermalMetrics> {
    // Identify primary heat-generating die/source (highest power, breaking ties by peak temperature)
    let (src_idx, src_summary) = sol
        .body_summaries
        .iter()
        .enumerate()
        .filter(|(_, b)| b.heat_power_w > 1e-4)
        .max_by(|(_, a), (_, b)| {
            a.heat_power_w
                .partial_cmp(&b.heat_power_w)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.t_max_k
                        .partial_cmp(&b.t_max_k)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })?;

    let power_w = src_summary.heat_power_w.max(1e-3);
    let t_j_c = src_summary.t_max_k - 273.15;
    let t_a_c = scene.t_ambient_k - 273.15;
    let t_j_max_limit_c = scene
        .criteria
        .target_max_temp_c
        .unwrap_or(src_summary.max_service_t_k - 273.15);

    // Sample T_C,top at top-center of source package (or directly above source on assembly top)
    let (s_min, s_max) = scene
        .bodies
        .get(src_idx)
        .map(|b| b.mesh.bounds())
        .unwrap_or((sol.grid_min, sol.grid_max));
    let cx = 0.5 * (s_min[0] + s_max[0]);
    let cy = 0.5 * (s_min[1] + s_max[1]);
    let dz = sol.cell_size[2];

    let top_probe_pos = [cx, cy, (s_max[2] - 0.35 * dz).max(s_min[2])];
    let t_case_top_c = sample_solution_at_point(sol, top_probe_pos)
        .map(|tk| tk - 273.15)
        .unwrap_or_else(|| (src_summary.t_mean_k - 273.15).min(t_j_c))
        .min(t_j_c);

    // Sample T_B on adjacent PCB/heatsink base (~2 mm outside source perimeter per JESD51-8)
    let board_candidates = [
        [
            s_max[0] + 0.002,
            cy,
            (s_min[2] + 0.5 * dz).min(sol.grid_max[2]),
        ],
        [
            s_min[0] - 0.002,
            cy,
            (s_min[2] + 0.5 * dz).min(sol.grid_max[2]),
        ],
        [
            cx,
            s_max[1] + 0.002,
            (s_min[2] + 0.5 * dz).min(sol.grid_max[2]),
        ],
        [cx, cy, (s_min[2] - 0.75 * dz).max(sol.grid_min[2])],
        [cx, cy, (s_max[2] + 0.75 * dz).min(sol.grid_max[2])],
    ];
    let t_board_c = board_candidates
        .iter()
        .filter_map(|&pos| sample_solution_at_point(sol, pos))
        .map(|tk| tk - 273.15)
        .next()
        .unwrap_or_else(|| {
            // Fallback to mean temperature of largest non-source structural body (PCB / baseplate)
            sol.body_summaries
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != src_idx)
                .map(|(_, b)| b.t_mean_k - 273.15)
                .next()
                .unwrap_or(sol.t_mean_k - 273.15)
        })
        .min(t_j_c);

    let dt_ja = (t_j_c - t_a_c).max(0.01);
    let dt_jc = (t_j_c - t_case_top_c).max(0.0);
    let dt_jb = (t_j_c - t_board_c).max(0.0);

    // Estimate upward vs downward/board heat split from temperature gradients above & below source
    let t_above = sample_solution_at_point(sol, [cx, cy, (s_max[2] + dz).min(sol.grid_max[2])])
        .map(|tk| tk - 273.15);
    let t_below = sample_solution_at_point(sol, [cx, cy, (s_min[2] - dz).max(sol.grid_min[2])])
        .map(|tk| tk - 273.15);
    let top_heat_fraction = match (t_above, t_below) {
        (Some(ta), Some(tb)) => {
            let g_up = (t_j_c - ta).max(0.05);
            let g_dn = (t_j_c - tb).max(0.05);
            (g_up / (g_up + g_dn)).clamp(0.15, 0.85)
        }
        (Some(_), None) => 0.80, // insulated bottom / heatsink above die
        (None, Some(_)) => 0.25, // PCB / coldplate below die
        (None, None) => 0.50,
    };

    let theta_ja_k_w = dt_ja / power_w;
    let psi_jt_k_w = dt_jc / power_w;
    let psi_jb_k_w = dt_jb / power_w;
    let theta_jc_top_k_w = dt_jc / (power_w * top_heat_fraction).max(1e-3);
    let theta_jb_k_w = dt_jb / (power_w * (1.0 - top_heat_fraction)).max(1e-3);

    let p_max_at_ambient_w = ((t_j_max_limit_c - t_a_c) / theta_ja_k_w.max(1e-4)).max(0.0);
    let power_headroom_pct = if p_max_at_ambient_w > 1e-6 {
        ((p_max_at_ambient_w - power_w) / p_max_at_ambient_w) * 100.0
    } else {
        -100.0
    };

    let environment_std = if scene.cfd.enabled {
        if matches!(scene.cfd.fluid, crate::fluids::FluidKind::Water) {
            "JESD51-14 (Liquid Cold-Plate)".to_string()
        } else {
            format!(
                "JESD51-6 (Forced Air {:.1} m/s)",
                scene.cfd.inlet_velocity_m_s
            )
        }
    } else if scene.h_conv_w_m2_k <= 12.0 {
        "JESD51-2A (Natural Convection Still-Air)".to_string()
    } else if scene.h_conv_w_m2_k >= 200.0 {
        "JESD51-14 (High-h Liquid / Cold-Plate)".to_string()
    } else {
        format!("JESD51-6 (Forced Convection h={:.0})", scene.h_conv_w_m2_k)
    };

    let qualified_grade = if t_j_c <= 85.0 {
        "Commercial (≤ 85°C) / All Grades PASS".to_string()
    } else if t_j_c <= 105.0 {
        "Industrial (≤ 105°C) / AEC-Q100 Gr.2".to_string()
    } else if t_j_c <= 125.0 {
        "AEC-Q100 Grade 1 (≤ 125°C)".to_string()
    } else if t_j_c <= 150.0 {
        "AEC-Q100 Grade 0 (≤ 150°C)".to_string()
    } else {
        "EXCEEDS AEC-Q100 GRADE 0 (> 150°C)".to_string()
    };

    // Build thermal derating curve P_max(T_A) from 20°C up to T_J,max
    let mut derating_curve = Vec::new();
    let t_start = 20.0_f64;
    let t_end = t_j_max_limit_c.max(t_start + 10.0);
    let steps = 8usize;
    for k in 0..=steps {
        let ta = t_start + (t_end - t_start) * (k as f64 / steps as f64);
        let pmax = ((t_j_max_limit_c - ta) / theta_ja_k_w.max(1e-4)).max(0.0);
        derating_curve.push(ThermalDeratingPoint {
            t_ambient_c: ta,
            p_max_w: pmax,
        });
    }

    let summary_ko = format!(
        "JEDEC JESD51 [{}] θ_JA={:.3} | Ψ_JT={:.3} | θ_JC={:.3} | θ_JB={:.3} K/W | P_max={:.1}W (여유 {:+.1}%)",
        src_summary.name,
        theta_ja_k_w,
        psi_jt_k_w,
        theta_jc_top_k_w,
        theta_jb_k_w,
        p_max_at_ambient_w,
        power_headroom_pct
    );
    let summary_en = format!(
        "JEDEC JESD51 [{}] theta_JA={:.3} | Psi_JT={:.3} | theta_JC={:.3} | theta_JB={:.3} K/W | P_max={:.1}W (margin {:+.1}%)",
        src_summary.name,
        theta_ja_k_w,
        psi_jt_k_w,
        theta_jc_top_k_w,
        theta_jb_k_w,
        p_max_at_ambient_w,
        power_headroom_pct
    );

    Some(JedecThermalMetrics {
        source_body_name: src_summary.name.clone(),
        power_w,
        t_junction_c: t_j_c,
        t_case_top_c,
        t_board_c,
        t_ambient_c: t_a_c,
        t_j_max_limit_c,
        theta_ja_k_w,
        theta_jc_top_k_w,
        theta_jb_k_w,
        psi_jt_k_w,
        psi_jb_k_w,
        top_heat_fraction,
        p_max_at_ambient_w,
        power_headroom_pct,
        environment_std,
        qualified_grade,
        derating_curve,
        summary_ko,
        summary_en,
    })
}

/// Generates a standalone IEC 60747-15 / JEDEC JESD51 compliance CSV with thermal derating table.
pub fn generate_jedec_csv(scene: &ThermalScene3D, m: &JedecThermalMetrics) -> String {
    let mut out = String::from("\u{FEFF}");
    let _ = writeln!(
        out,
        "# KThermo IEC 60747-15 / JEDEC JESD51 Thermal Characterization Report"
    );
    let _ = writeln!(out, "Standard,Metric,Value,Unit");
    let _ = writeln!(out, "Scene,Title,{},", scene.title);
    let _ = writeln!(out, "JESD51-1,SourceDie,{},", m.source_body_name);
    let _ = writeln!(out, "JESD51-2A,Environment,{},", m.environment_std);
    let _ = writeln!(out, "AEC-Q100,QualifiedGrade,{},", m.qualified_grade);
    let _ = writeln!(out, "JESD51-1,Power_P,{:.3},W", m.power_w);
    let _ = writeln!(out, "JESD51-1,T_Junction,{:.3},C", m.t_junction_c);
    let _ = writeln!(out, "JESD51-2A,T_Case_Top,{:.3},C", m.t_case_top_c);
    let _ = writeln!(out, "JESD51-8,T_Board,{:.3},C", m.t_board_c);
    let _ = writeln!(out, "JESD51-2A,T_Ambient,{:.3},C", m.t_ambient_c);
    let _ = writeln!(out, "JESD51-2A,Theta_JA,{:.4},K/W", m.theta_ja_k_w);
    let _ = writeln!(out, "JESD51-14,Theta_JC_top,{:.4},K/W", m.theta_jc_top_k_w);
    let _ = writeln!(out, "JESD51-8,Theta_JB,{:.4},K/W", m.theta_jb_k_w);
    let _ = writeln!(out, "JESD51-2A,Psi_JT,{:.4},K/W", m.psi_jt_k_w);
    let _ = writeln!(out, "JESD51-6,Psi_JB,{:.4},K/W", m.psi_jb_k_w);
    let _ = writeln!(out, "JESD51-12,P_max_at_TA,{:.3},W", m.p_max_at_ambient_w);
    let _ = writeln!(out, "JESD51-12,PowerHeadroom,{:.2},%", m.power_headroom_pct);
    let _ = writeln!(out);
    let _ = writeln!(out, "Derating_T_Ambient_C,P_Max_Allowable_W");
    for pt in &m.derating_curve {
        let _ = writeln!(out, "{:.2},{:.3}", pt.t_ambient_c, pt.p_max_w);
    }
    out
}

pub fn export_jedec_csv(
    path: &Path,
    scene: &ThermalScene3D,
    m: &JedecThermalMetrics,
) -> anyhow::Result<()> {
    std::fs::write(path, generate_jedec_csv(scene, m))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::ThermalPreset3D;
    use crate::solver3d::solve_thermal_3d;

    #[test]
    fn jedec_metrics_extract_theta_ja_psi_jt_and_derating_curve() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 22;
        let sol = solve_thermal_3d(&scene).expect("solve");
        let jm = sol.jedec_metrics.as_ref().expect("jedec metrics present");
        assert_eq!(jm.source_body_name, "CPU_Die");
        assert!(jm.theta_ja_k_w > 0.1 && jm.theta_ja_k_w < 3.0);
        assert!(jm.psi_jt_k_w >= 0.0 && jm.psi_jt_k_w <= jm.theta_ja_k_w);
        assert!(jm.theta_jc_top_k_w >= jm.psi_jt_k_w - 1e-6);
        assert!(jm.p_max_at_ambient_w > 20.0);
        assert!(jm.derating_curve.len() >= 8);
        assert!(
            jm.derating_curve.first().unwrap().p_max_w > jm.derating_curve.last().unwrap().p_max_w
        );
        let csv = generate_jedec_csv(&scene, jm);
        assert!(csv.contains("Psi_JT"));
        assert!(csv.contains("Derating_T_Ambient_C"));
    }
}
