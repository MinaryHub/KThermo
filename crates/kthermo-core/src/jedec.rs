//! IEC 60747-15 / JEDEC JESD51 Semiconductor Thermal Resistance & Characterization Metrics
//! (`theta_JA`, `theta_JC,top`, `theta_JB`, `Psi_JT`, `Psi_JB`, `P_max` & Thermal Derating Curve).

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::mesh3d::ThermalScene3D;
use crate::report::escape_csv;
use crate::solver3d::ThermalSolution3D;

/// Surface temperatures and heat paths of the characterised source, read from the solved field.
#[derive(Clone, Debug)]
pub(crate) struct SourceHeatPaths {
    pub body: usize,
    /// Heat leaving through the -x, +x, -y, +y, -z and +z sides [W].
    pub side_heat_w: [f64; 6],
    /// Top-centre surface temperature of the source body [K].
    pub t_case_top_k: Option<f64>,
    /// Temperature of the supporting body 1 mm outside the package edge, or of the underside [K].
    pub t_board_k: Option<f64>,
}

/// The heat source that the metrics describe: the most powerful one that owns grid cells.
pub(crate) fn primary_source(
    scene: &ThermalScene3D,
    resolved: impl Fn(usize) -> bool,
) -> Option<usize> {
    scene
        .bodies
        .iter()
        .enumerate()
        .filter(|&(i, b)| b.heat_power_w > 1e-4 && b.fixed_temperature_k.is_none() && resolved(i))
        .max_by(|a, b| a.1.heat_power_w.total_cmp(&b.1.heat_power_w))
        .map(|(i, _)| i)
}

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
    /// Junction-to-Case (Top) Thermal Resistance `theta_JC,top = (T_J - T_C,top) / P_top` [K/W], with the
    /// heat that leaves through the top. Meaningless when hardly any does (`top_heat_fraction` near 0).
    pub theta_jc_top_k_w: f64,
    /// Junction-to-Board Thermal Resistance `theta_JB = (T_J - T_B) / P_board` [K/W] (JESD51-8), with the
    /// heat that leaves through the underside.
    pub theta_jb_k_w: f64,
    /// Junction-to-Top Characterization Parameter `Psi_JT = (T_J - T_C,top) / P_total` [K/W] (JESD51-2A).
    pub psi_jt_k_w: f64,
    /// Junction-to-Board Characterization Parameter `Psi_JB = (T_J - T_B) / P_total` [K/W] (JESD51-6).
    pub psi_jb_k_w: f64,
    /// Fraction of the source's heat that leaves through its top (`0..=1`).
    pub top_heat_fraction: f64,
    /// Maximum allowable power dissipation at current ambient `P_max = (T_J,max - T_A) / theta_JA` [W].
    /// With several heat sources this assumes that all of them scale together.
    pub p_max_at_ambient_w: f64,
    /// Remaining power margin `(P_max - P) / P_max * 100` [%].
    pub power_headroom_pct: f64,
    /// JEDEC / IEC test environment classification.
    pub environment_std: String,
    /// Lowest AEC-Q100 grade temperature that the current `T_J` stays below. The grades themselves are
    /// defined by the ambient temperature and need qualification tests; this is only a comparison.
    pub qualified_grade: String,
    /// Thermal derating curve `P_max(T_A)` across ambient temperatures.
    pub derating_curve: Vec<ThermalDeratingPoint>,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Computes IEC 60747-15 / JEDEC JESD51 metrics (`theta_JA`, `theta_JC`, `theta_JB`, `Psi_JT`, `Psi_JB`,
/// `P_max`, and derating curve) directly from a solved 3D thermal field.
pub(crate) fn compute_jedec_metrics(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    paths: &SourceHeatPaths,
) -> Option<JedecThermalMetrics> {
    let src_summary = sol.body_summaries.get(paths.body)?;
    let power_w = src_summary.heat_power_w;
    if power_w <= 0.0 {
        return None;
    }
    let t_j_c = src_summary.t_max_k - 273.15;
    let t_a_c = scene.coolant_reference_k() - 273.15;
    let t_j_max_limit_c = scene
        .criteria
        .target_max_temp_c
        .unwrap_or(src_summary.max_service_t_k - 273.15);

    let surface_c =
        |t_k: Option<f64>| t_k.unwrap_or(src_summary.t_mean_k).min(src_summary.t_max_k) - 273.15;
    let t_case_top_c = surface_c(paths.t_case_top_k);
    let t_board_c = surface_c(paths.t_board_k);

    let dt_ja = (t_j_c - t_a_c).max(0.01);
    let dt_jc = t_j_c - t_case_top_c;
    let dt_jb = t_j_c - t_board_c;

    let outflow: f64 = paths.side_heat_w.iter().map(|q| q.max(0.0)).sum();
    let share = |side: usize| {
        if outflow > 0.0 {
            paths.side_heat_w[side].max(0.0) / outflow
        } else {
            0.0
        }
    };
    let top_heat_fraction = share(5);

    let theta_ja_k_w = dt_ja / power_w;
    let psi_jt_k_w = dt_jc / power_w;
    let psi_jb_k_w = dt_jb / power_w;
    // Below 1 % the temperature difference is no longer caused by this heat path.
    let theta_jc_top_k_w = dt_jc / (power_w * top_heat_fraction.max(0.01));
    let theta_jb_k_w = dt_jb / (power_w * share(4).max(0.01));

    let p_max_at_ambient_w = ((t_j_max_limit_c - t_a_c) / theta_ja_k_w.max(1e-4)).max(0.0);
    let power_headroom_pct = if p_max_at_ambient_w > 1e-6 {
        ((p_max_at_ambient_w - power_w) / p_max_at_ambient_w) * 100.0
    } else {
        -100.0
    };

    let mut environment_std = if scene.cfd.enabled {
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

    if !sol.transient_frames.is_empty() {
        // The JESD51 quantities are defined at thermal equilibrium.
        environment_std.push_str(" - transient result at end time, not steady state");
    }

    let qualified_grade = if t_j_c <= 85.0 {
        "T_J ≤ 85°C (AEC-Q100 Grade 3 / Industrial limit)"
    } else if t_j_c <= 105.0 {
        "T_J ≤ 105°C (AEC-Q100 Grade 2 limit)"
    } else if t_j_c <= 125.0 {
        "T_J ≤ 125°C (AEC-Q100 Grade 1 limit)"
    } else if t_j_c <= 150.0 {
        "T_J ≤ 150°C (AEC-Q100 Grade 0 limit)"
    } else {
        "T_J > 150°C (above every AEC-Q100 grade limit)"
    }
    .to_string();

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
    let _ = writeln!(out, "Scene,Title,{},", escape_csv(&scene.title));
    let _ = writeln!(
        out,
        "JESD51-1,SourceDie,{},",
        escape_csv(&m.source_body_name)
    );
    let _ = writeln!(
        out,
        "JESD51-2A,Environment,{},",
        escape_csv(&m.environment_std)
    );
    let _ = writeln!(
        out,
        "AEC-Q100,QualifiedGrade,{},",
        escape_csv(&m.qualified_grade)
    );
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

    /// Die on a board of poor conductivity with a well cooled spreader on top, and the reverse.
    fn sandwich(k_above: f64, k_below: f64) -> (ThermalScene3D, ThermalSolution3D) {
        use crate::materials::{SolidMaterial, SolidMaterialId};
        use crate::mesh3d::{BodyPart, HeatLoadProfile, TriMesh, VolumeShape};
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.cfd.enabled = false;
        scene.h_conv_w_m2_k = 50.0;
        scene.grid_resolution = 40;
        scene.insulate_bottom = false;
        scene.probes.clear();
        scene.face_bcs.clear();
        let slab = |name: &str, half: f32, z: [f32; 2], k: f64, heat_power_w: f64| {
            let (min, max) = ([-half, -half, z[0]], [half, half, z[1]]);
            let mut material = SolidMaterial::preset(SolidMaterialId::Custom);
            material.k_300_w_m_k = k;
            material.dk_dt = 0.0;
            BodyPart {
                name: name.into(),
                material: SolidMaterialId::Custom,
                mesh: TriMesh::box_solid(min, max),
                shape: VolumeShape::Box { min, max },
                heat_power_w,
                fixed_temperature_k: None,
                custom_material: Some(material),
                load_profile: HeatLoadProfile::Constant,
            }
        };
        scene.bodies = vec![
            slab("board", 0.02, [0.0, 0.002], k_below, 0.0),
            slab("die, main", 0.005, [0.002, 0.004], 100.0, 5.0),
            slab("lid", 0.02, [0.004, 0.006], k_above, 0.0),
        ];
        let sol = solve_thermal_3d(&scene).expect("solve");
        (scene, sol)
    }

    #[test]
    fn heat_split_follows_the_solved_heat_flow() {
        let (_, up) = sandwich(200.0, 0.3);
        let (_, down) = sandwich(0.3, 200.0);
        let (up, down) = (up.jedec_metrics.unwrap(), down.jedec_metrics.unwrap());
        assert!(up.top_heat_fraction > 0.75, "{}", up.top_heat_fraction);
        assert!(down.top_heat_fraction < 0.25, "{}", down.top_heat_fraction);
        // The board next to the die is cooler than the die itself
        assert!(up.t_board_c < up.t_junction_c - 5.0);
        // theta * P_path == Psi * P by definition
        assert!((up.theta_jc_top_k_w * up.top_heat_fraction - up.psi_jt_k_w).abs() < 1e-9);
    }

    #[test]
    fn csv_quotes_names_and_transient_results_are_marked() {
        let (mut scene, sol) = sandwich(200.0, 200.0);
        scene.title = "board, rev B".into();
        let csv = generate_jedec_csv(&scene, sol.jedec_metrics.as_ref().unwrap());
        assert!(csv.contains("Scene,Title,\"board, rev B\","));
        assert!(csv.contains("JESD51-1,SourceDie,\"die, main\","));
        scene.transient_duration_s = 4.0;
        scene.transient_dt_s = 1.0;
        let jm = solve_thermal_3d(&scene).unwrap().jedec_metrics.unwrap();
        assert!(jm.environment_std.contains("not steady state"));
    }
}
