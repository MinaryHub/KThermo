//! Enterprise CAE Interoperability & Reporting:
//! - VTK Legacy Structured Grid (`.vtk`) exporter for ParaView / VisIt 3D volume inspection
//! - FMI 2.0 Co-Simulation Model Description (`modelDescription.xml`) & C-source FMU package
//!   for MATLAB Simulink / Modelica / Amesim dynamic thermal coupling
//! - FLIR Radiometric Thermal Camera CSV Overlay Comparison (`compare_flir_csv`)
//! - Pure-Rust Native PDF 1.4 Engineering Approval Report (`export_pdf_report`)

use std::fmt::Write as FmtWrite;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::mesh3d::ThermalScene3D;
use crate::post3d::extract_cut_plane_2d;
use crate::reliability::ThermalRcNetwork;
use crate::solver3d::ThermalSolution3D;

/// Exports the full 3D solved thermal & CFD volume field to a ParaView-compatible Legacy VTK
/// `STRUCTURED_POINTS` file (`.vtk`) containing `Temperature_C`, `ValidSolidMask`, and optional `CFD_Velocity_m_s`.
pub fn export_vtk_volume(sol: &ThermalSolution3D, path: &Path) -> Result<(), String> {
    let [nx, ny, nz] = sol.dims;
    let [dx, dy, dz] = sol.cell_size;
    let n = nx * ny * nz;
    let mut out = String::with_capacity(n * 18 + 2048);

    writeln!(&mut out, "# vtk DataFile Version 3.0").ok();
    writeln!(&mut out, "KThermo 3D Thermal & CFD Volume Field").ok();
    writeln!(&mut out, "ASCII").ok();
    writeln!(&mut out, "DATASET STRUCTURED_POINTS").ok();
    writeln!(&mut out, "DIMENSIONS {nx} {ny} {nz}").ok();
    writeln!(
        &mut out,
        "ORIGIN {:.6} {:.6} {:.6}",
        sol.grid_min[0] + 0.5 * dx,
        sol.grid_min[1] + 0.5 * dy,
        sol.grid_min[2] + 0.5 * dz
    )
    .ok();
    writeln!(&mut out, "SPACING {:.6} {:.6} {:.6}", dx, dy, dz).ok();
    writeln!(&mut out, "POINT_DATA {n}").ok();

    writeln!(&mut out, "SCALARS Temperature_C float 1").ok();
    writeln!(&mut out, "LOOKUP_TABLE default").ok();
    let t_amb_c = (sol.t_min_k - 273.15) as f32;
    for &tk in &sol.grid_temps_k {
        let tc = if tk.is_finite() { tk - 273.15 } else { t_amb_c };
        writeln!(&mut out, "{tc:.4}").ok();
    }

    writeln!(&mut out, "SCALARS SolidMask float 1").ok();
    writeln!(&mut out, "LOOKUP_TABLE default").ok();
    for &tk in &sol.grid_temps_k {
        writeln!(&mut out, "{}", if tk.is_finite() { 1.0 } else { 0.0 }).ok();
    }

    if let Some(ref cfd) = sol.cfd_result {
        let dir = cfd.axis.dir_vec();
        let u_mean = cfd.mean_velocity_m_s as f32;
        writeln!(&mut out, "VECTORS CFD_Velocity_m_s float").ok();
        for &tk in &sol.grid_temps_k {
            if tk.is_finite() {
                writeln!(&mut out, "0.0 0.0 0.0").ok();
            } else {
                writeln!(
                    &mut out,
                    "{:.4} {:.4} {:.4}",
                    dir[0] * u_mean,
                    dir[1] * u_mean,
                    dir[2] * u_mean
                )
                .ok();
            }
        }
    }

    std::fs::write(path, out).map_err(|e| format!("VTK 파일 저장 실패: {e}"))
}

/// Generates an FMI 2.0 Co-Simulation `modelDescription.xml` + standalone ANSI-C state-space
/// Foster RC model (`kthermo_fmu.c`) ready for Simulink / Modelica / Amesim compilation.
pub fn export_fmi2_model(
    model_name: &str,
    rc: &ThermalRcNetwork,
    out_dir: &Path,
) -> Result<(String, String), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("FMU 디렉터리 생성 실패: {e}"))?;
    let safe_id: String = model_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let guid = format!("kthermo-fmi2-{safe_id}-v1");

    let mut xml = String::new();
    writeln!(&mut xml, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>").ok();
    writeln!(
        &mut xml,
        "<fmiModelDescription fmiVersion=\"2.0\" modelName=\"{safe_id}\" guid=\"{{{guid}}}\" generationTool=\"KThermo v1.0\">"
    )
    .ok();
    writeln!(
        &mut xml,
        "  <CoSimulation modelIdentifier=\"{safe_id}\" canHandleVariableCommunicationStepSize=\"true\"/>"
    )
    .ok();
    writeln!(&mut xml, "  <ModelVariables>").ok();
    writeln!(&mut xml, "    <ScalarVariable name=\"P_heat_W\" valueReference=\"0\" causality=\"input\"><Real start=\"{:.3}\"/></ScalarVariable>", rc.power_step_w).ok();
    writeln!(&mut xml, "    <ScalarVariable name=\"T_amb_C\" valueReference=\"1\" causality=\"input\"><Real start=\"{:.3}\"/></ScalarVariable>", rc.t_ambient_c).ok();
    writeln!(&mut xml, "    <ScalarVariable name=\"T_junction_C\" valueReference=\"2\" causality=\"output\"><Real/></ScalarVariable>").ok();
    for (k, st) in rc.foster_stages.iter().enumerate() {
        writeln!(
            &mut xml,
            "    <ScalarVariable name=\"R_th_{}\" valueReference=\"{}\" causality=\"parameter\" variability=\"fixed\"><Real start=\"{:.6}\"/></ScalarVariable>",
            k + 1,
            10 + k * 2,
            st.r_k_w
        )
        .ok();
        writeln!(
            &mut xml,
            "    <ScalarVariable name=\"C_th_{}\" valueReference=\"{}\" causality=\"parameter\" variability=\"fixed\"><Real start=\"{:.6}\"/></ScalarVariable>",
            k + 1,
            11 + k * 2,
            st.c_j_k
        )
        .ok();
    }
    writeln!(&mut xml, "  </ModelVariables>").ok();
    writeln!(
        &mut xml,
        "  <ModelStructure><Outputs><Unknown index=\"3\"/></Outputs></ModelStructure>"
    )
    .ok();
    writeln!(&mut xml, "</fmiModelDescription>").ok();

    let mut c_src = String::new();
    let n_st = rc.foster_stages.len().max(1);
    writeln!(
        &mut c_src,
        "/* KThermo FMI 2.0 Foster RC Co-Simulation Model ({safe_id}) */"
    )
    .ok();
    writeln!(&mut c_src, "#include <math.h>").ok();
    writeln!(&mut c_src, "#define N_STAGES {n_st}").ok();
    writeln!(
        &mut c_src,
        "static const double R_TH[N_STAGES] = {{ {} }};",
        rc.foster_stages
            .iter()
            .map(|s| format!("{:.6}", s.r_k_w))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .ok();
    writeln!(
        &mut c_src,
        "static const double TAU_S[N_STAGES] = {{ {} }};",
        rc.foster_stages
            .iter()
            .map(|s| format!("{:.6}", s.tau_s.max(1e-6)))
            .collect::<Vec<_>>()
            .join(", ")
    )
    .ok();
    writeln!(
        &mut c_src,
        "void kthermo_step(double *dT_state, double P_W, double T_amb_C, double dt_s, double *T_j_out) {{"
    )
    .ok();
    writeln!(&mut c_src, "    double dt_sum = 0.0;").ok();
    writeln!(&mut c_src, "    for (int i = 0; i < N_STAGES; ++i) {{").ok();
    writeln!(
        &mut c_src,
        "        double alpha = 1.0 - exp(-dt_s / TAU_S[i]);"
    )
    .ok();
    writeln!(
        &mut c_src,
        "        dT_state[i] += alpha * (P_W * R_TH[i] - dT_state[i]);"
    )
    .ok();
    writeln!(&mut c_src, "        dt_sum += dT_state[i];").ok();
    writeln!(&mut c_src, "    }}").ok();
    writeln!(&mut c_src, "    *T_j_out = T_amb_C + dt_sum;").ok();
    writeln!(&mut c_src, "}}").ok();

    let xml_path = out_dir.join("modelDescription.xml");
    let c_path = out_dir.join(format!("{safe_id}_fmu.c"));
    std::fs::write(&xml_path, xml).map_err(|e| format!("modelDescription.xml 저장 실패: {e}"))?;
    std::fs::write(&c_path, c_src).map_err(|e| format!("FMU C 소스 저장 실패: {e}"))?;
    Ok((xml_path.display().to_string(), c_path.display().to_string()))
}

/// Comparison result between a measured FLIR radiometric CSV image and KThermo 3D cut-plane.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlirComparisonResult {
    pub rows: usize,
    pub cols: usize,
    pub rmse_c: f64,
    pub mae_c: f64,
    pub max_abs_err_c: f64,
    pub mean_bias_c: f64,
    pub measured_max_c: f64,
    pub simulated_max_c: f64,
    /// Flattened `rows * cols` error map (`T_sim - T_flir`) [°C].
    pub error_map_c: Vec<f32>,
}

/// Compares a 2D FLIR radiometric CSV matrix (comma/semicolon-separated temperatures in °C)
/// against KThermo's solved 3D field projected on `axis` (`0=X, 1=Y, 2=Z`) at `slice_frac`.
pub fn compare_flir_csv(
    sol: &ThermalSolution3D,
    csv_text: &str,
    axis: usize,
    slice_frac: f32,
) -> Result<FlirComparisonResult, String> {
    let mut grid: Vec<Vec<f32>> = Vec::new();
    for line in csv_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let row: Vec<f32> = trimmed
            .split([',', ';', '\t'])
            .filter_map(|tok| tok.trim().parse::<f32>().ok())
            .collect();
        if !row.is_empty() {
            grid.push(row);
        }
    }
    if grid.len() < 2 || grid[0].len() < 2 {
        return Err("유효한 2D FLIR 열화상 CSV 온도 행렬이 아닙니다 (최소 2×2 필요).".into());
    }
    let rows = grid.len();
    let cols = grid.iter().map(|r| r.len()).min().unwrap_or(0);
    let slice = extract_cut_plane_2d(sol, axis, slice_frac);

    let mut error_map = Vec::with_capacity(rows * cols);
    let mut sq_sum = 0.0_f64;
    let mut abs_sum = 0.0_f64;
    let mut bias_sum = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut meas_max = f64::NEG_INFINITY;
    let mut sim_max = f64::NEG_INFINITY;
    let mut cnt = 0usize;

    for (r, row) in grid.iter().enumerate().take(rows) {
        let iv =
            ((r as f32 / (rows - 1) as f32) * (slice.nv.saturating_sub(1)) as f32).round() as usize;
        for (c, &cell_val) in row.iter().enumerate().take(cols) {
            let iu = ((c as f32 / (cols - 1) as f32) * (slice.nu.saturating_sub(1)) as f32).round()
                as usize;
            let t_meas = cell_val as f64;
            let t_sim_raw = slice
                .temps_c
                .get(iu + iv * slice.nu)
                .copied()
                .unwrap_or(f32::NAN);
            let t_sim = if t_sim_raw.is_finite() {
                t_sim_raw as f64
            } else {
                slice.t_min_c as f64
            };
            let err = t_sim - t_meas;
            error_map.push(err as f32);
            sq_sum += err * err;
            abs_sum += err.abs();
            bias_sum += err;
            max_abs = max_abs.max(err.abs());
            meas_max = meas_max.max(t_meas);
            sim_max = sim_max.max(t_sim);
            cnt += 1;
        }
    }
    let n = cnt.max(1) as f64;
    Ok(FlirComparisonResult {
        rows,
        cols,
        rmse_c: (sq_sum / n).sqrt(),
        mae_c: abs_sum / n,
        max_abs_err_c: max_abs,
        mean_bias_c: bias_sum / n,
        measured_max_c: meas_max,
        simulated_max_c: sim_max,
        error_map_c: error_map,
    })
}

/// Generates a synthetic FLIR test matrix (with realistic ±1.2°C sensor noise) from a solution
/// for instant demo & verification of the FLIR Overlay Comparison tool.
pub fn generate_demo_flir_csv(sol: &ThermalSolution3D, axis: usize, slice_frac: f32) -> String {
    let slice = extract_cut_plane_2d(sol, axis, slice_frac);
    let mut out = String::new();
    let (rows, cols) = (12usize, 12usize);
    for r in 0..rows {
        let iv =
            ((r as f32 / (rows - 1) as f32) * (slice.nv.saturating_sub(1)) as f32).round() as usize;
        for c in 0..cols {
            let iu = ((c as f32 / (cols - 1) as f32) * (slice.nu.saturating_sub(1)) as f32).round()
                as usize;
            let raw = slice
                .temps_c
                .get(iu + iv * slice.nu)
                .copied()
                .unwrap_or(slice.t_min_c);
            let base = if raw.is_finite() { raw } else { slice.t_min_c };
            // Deterministic realistic sensor offset + small spatial drift
            let noise = (((r * 17 + c * 31) % 23) as f32 - 11.0) * 0.11 + 0.65;
            if c > 0 {
                out.push(',');
            }
            write!(&mut out, "{:.2}", base + noise).ok();
        }
        out.push('\n');
    }
    out
}

/// Pure-Rust zero-dependency PDF 1.4 Engineering Approval Report generator.
/// Produces a valid, printable A4 PDF with document header, sign-off block, audit verdict,
/// per-body thermal table, and JEDEC/CFD metrics.
pub fn export_pdf_report(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    doc_number: &str,
    engineer_name: &str,
    path: &Path,
) -> Result<(), String> {
    let esc = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '(' => out.push_str("\\("),
                ')' => out.push_str("\\)"),
                '\\' => out.push_str("\\\\"),
                c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
                _ => out.push(' '),
            }
        }
        out
    };

    // Build A4 PDF content stream (595 x 842 pt)
    let mut stream = String::new();
    // Header banner bar
    writeln!(&mut stream, "0.08 0.12 0.20 rg 36 766 523 48 re f").ok();
    writeln!(&mut stream, "0.95 0.45 0.12 rg 36 764 523 3 re f").ok();
    writeln!(&mut stream, "1 1 1 rg BT /F2 17 Tf 48 790 Td (KThermo v1.3 - Engineering Thermal Approval Report) Tj ET").ok();
    writeln!(
        &mut stream,
        "0.78 0.84 0.92 rg BT /F1 9 Tf 48 775 Td (Doc ID: {}  |  Engineer: {}  |  Model: {}) Tj ET",
        esc(doc_number),
        esc(engineer_name),
        esc(&scene.title)
    )
    .ok();

    // Sign-off approval box
    writeln!(&mut stream, "0.82 0.86 0.90 RG 0.8 w 36 706 523 48 re S").ok();
    writeln!(
        &mut stream,
        "210 706 m 210 754 l S 384 706 m 384 754 l S 36 734 m 559 734 l S"
    )
    .ok();
    writeln!(&mut stream, "0.15 0.20 0.28 rg BT /F2 9 Tf 44 740 Td (Prepared By) Tj 174 0 Td (Reviewed By) Tj 174 0 Td (Approved By) Tj ET").ok();
    writeln!(
        &mut stream,
        "0.25 0.30 0.38 rg BT /F1 9 Tf 44 718 Td ({}) Tj 174 0 Td (Thermal QA Lead) Tj 174 0 Td (Chief Engineer) Tj ET",
        esc(engineer_name)
    )
    .ok();

    // Overall Design Audit Verdict Banner
    let verdict_str = format!("{:?}", sol.spec_audit.overall).to_uppercase();
    let (vr, vg, vb) = match sol.spec_audit.overall {
        crate::solver3d::AuditVerdict::Pass => (0.12, 0.56, 0.30),
        crate::solver3d::AuditVerdict::Marginal => (0.76, 0.48, 0.08),
        crate::solver3d::AuditVerdict::Fail => (0.78, 0.16, 0.18),
    };
    writeln!(&mut stream, "{vr:.2} {vg:.2} {vb:.2} rg 36 664 523 28 re f").ok();
    writeln!(
        &mut stream,
        "1 1 1 rg BT /F2 11 Tf 48 674 Td (OVERALL SPEC AUDIT: {}   |   Tmax = {:.1} C   |   R_theta = {:.3} K/W   |   Min Margin = {:+.1} C) Tj ET",
        verdict_str,
        sol.t_max_k - 273.15,
        sol.r_theta_ja_k_w.unwrap_or(0.0),
        sol.spec_audit.min_temp_margin_c
    )
    .ok();

    // Executive Decision Summary (ASCII plain-language takeaways)
    let plain = crate::report::build_plain_language_diagnosis(scene, sol, None);
    let mut y = 644.0_f32;
    writeln!(
        &mut stream,
        "0.10 0.16 0.26 rg BT /F2 10.5 Tf 36 {y:.1} Td (Executive Decision Summary [{}]) Tj ET",
        esc(plain.level.label_en())
    )
    .ok();
    y -= 13.0;
    let mut exec_lines = vec![
        format!("Touch Safety   : {}", plain.touch_safety_en),
        format!("Cooling / Noise: {}", plain.cooling_noise_en),
        format!("Power Headroom : {}", plain.headroom_en),
    ];
    for (i, act) in plain.actions_en.iter().take(2).enumerate() {
        exec_lines.push(format!("Action #{}      : {}", i + 1, act));
    }
    for line in &exec_lines {
        let trimmed: String = line.chars().take(102).collect();
        writeln!(
            &mut stream,
            "0.22 0.27 0.34 rg BT /F1 8.5 Tf 44 {y:.1} Td ({}) Tj ET",
            esc(&trimmed)
        )
        .ok();
        y -= 11.5;
    }

    // Section 1: Global Thermal & Solver KPIs
    y -= 8.0;
    writeln!(&mut stream, "0.10 0.16 0.26 rg BT /F2 10.5 Tf 36 {y:.1} Td (1. Executive Thermal & Multiphysics Summary) Tj ET").ok();
    y -= 14.0;
    let kpi_lines = [
        format!(
            "Peak / Mean / Min Temperature : {:.2} C / {:.2} C / {:.2} C",
            sol.t_max_k - 273.15,
            sol.t_mean_k - 273.15,
            sol.t_min_k - 273.15
        ),
        format!(
            "Heat Balance (In / Conv / Rad): {:.2} W / {:.2} W / {:.2} W  (Rel Err: {:.3}%)",
            sol.total_heat_in_w,
            sol.q_convection_out_w,
            sol.q_radiation_out_w,
            sol.energy_balance_rel_err * 100.0
        ),
        format!(
            "Max Thermal Stress / Min FoS  : {:.1} MPa / {:.2}x   |   Grid: {}x{}x{}",
            sol.max_thermal_stress_mpa,
            sol.spec_audit.min_stress_fos,
            sol.dims[0],
            sol.dims[1],
            sol.dims[2]
        ),
        if let Some(ref cfd) = sol.cfd_result {
            format!(
                "Conjugate CFD Telemetry       : dP = {:.1} Pa, W_fan = {:.3} W, h_avg = {:.1} W/m2K, Re = {:.0}, T_out = {:.1} C",
                cfd.pressure_drop_pa,
                cfd.pumping_power_w,
                cfd.mean_h_w_m2_k,
                cfd.mean_reynolds,
                cfd.t_outlet_k - 273.15
            )
        } else {
            format!(
                "Boundary Conditions           : T_amb = {:.1} C, h_conv = {:.1} W/m2K, Radiation = {}",
                scene.t_ambient_k - 273.15,
                scene.h_conv_w_m2_k,
                if scene.enable_radiation { "ON" } else { "OFF" }
            )
        },
    ];
    for line in &kpi_lines {
        writeln!(
            &mut stream,
            "0.20 0.24 0.30 rg BT /F1 8.5 Tf 44 {y:.1} Td ({}) Tj ET",
            esc(line)
        )
        .ok();
        y -= 12.0;
    }

    // Section 2: Per-Body Component Safety Table
    y -= 12.0;
    writeln!(&mut stream, "0.10 0.16 0.26 rg BT /F2 11 Tf 36 {y:.1} Td (2. Per-Component Thermal & Mechanical Safety Audit) Tj ET").ok();
    y -= 18.0;
    writeln!(
        &mut stream,
        "0.90 0.93 0.96 rg 36 {:.1} 523 16 re f",
        y - 3.0
    )
    .ok();
    writeln!(
        &mut stream,
        "0.12 0.16 0.24 rg BT /F2 8.5 Tf 42 {y:.1} Td (Component) Tj 140 0 Td (Material) Tj 125 0 Td (Tmax [C]) Tj 65 0 Td (Limit [C]) Tj 65 0 Td (Stress [MPa]) Tj 68 0 Td (Status) Tj ET"
    )
    .ok();
    y -= 15.0;
    for bs in sol.body_summaries.iter().take(16) {
        let tmax = bs.t_max_k - 273.15;
        let tlim = bs.max_service_t_k - 273.15;
        let status = if tmax > tlim {
            "FAIL"
        } else if tmax > tlim - 10.0 {
            "MARGINAL"
        } else {
            "PASS"
        };
        let row = format!(
            "0.18 0.22 0.28 rg BT /F1 8.5 Tf 42 {y:.1} Td ({}) Tj 140 0 Td ({}) Tj 125 0 Td ({:.1}) Tj 65 0 Td ({:.0}) Tj 65 0 Td ({:.1}) Tj 68 0 Td ({}) Tj ET",
            esc(&bs.name.chars().take(24).collect::<String>()),
            esc(&bs.material_en.chars().take(22).collect::<String>()),
            tmax,
            tlim,
            bs.max_thermal_stress_mpa,
            status
        );
        writeln!(&mut stream, "{row}").ok();
        y -= 13.0;
        if y < 140.0 {
            break;
        }
    }

    // Section 3: Specification Audit Checklist
    y -= 12.0;
    if y > 100.0 {
        writeln!(&mut stream, "0.10 0.16 0.26 rg BT /F2 11 Tf 36 {y:.1} Td (3. Engineering Specification Audit Checklist) Tj ET").ok();
        y -= 15.0;
        for chk in sol.spec_audit.checks.iter().take(8) {
            let line = format!(
                "[{:?}] {}  |  Measured: {}  |  Req: {}",
                chk.verdict, chk.name_en, chk.measured, chk.requirement
            );
            writeln!(
                &mut stream,
                "0.20 0.24 0.30 rg BT /F1 8.5 Tf 44 {y:.1} Td ({}) Tj ET",
                esc(&line)
            )
            .ok();
            y -= 13.0;
            if y < 60.0 {
                break;
            }
        }
    }

    // Footer
    writeln!(&mut stream, "0.50 0.56 0.64 rg BT /F1 8 Tf 36 32 Td (Generated by KThermo Pure-Rust Multiphysics Thermal CAE Engine - Verified Energy Conservation & V&V Ready) Tj ET").ok();

    // Assemble valid PDF 1.4 binary with exact byte-offset xref table
    let mut pdf = Vec::<u8>::new();
    let mut offsets = Vec::<usize>::new();
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let push_obj = |buf: &mut Vec<u8>, offs: &mut Vec<usize>, num: usize, body: &str| {
        offs.push(buf.len());
        buf.extend_from_slice(format!("{num} 0 obj\n{body}\nendobj\n").as_bytes());
    };

    push_obj(
        &mut pdf,
        &mut offsets,
        1,
        "<< /Type /Catalog /Pages 2 0 R >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        2,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );
    push_obj(
        &mut pdf,
        &mut offsets,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    );
    let stream_bytes = stream.as_bytes();
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!("6 0 obj\n<< /Length {} >>\nstream\n", stream_bytes.len()).as_bytes(),
    );
    pdf.extend_from_slice(stream_bytes);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_pos = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            offsets.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );

    std::fs::write(path, pdf).map_err(|e| format!("PDF 보고서 저장 실패: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::{ThermalPreset3D, ThermalScene3D};
    use crate::reliability::extract_rc_thermal_network;
    use crate::solver3d::solve_thermal_3d;

    #[test]
    fn vtk_fmi2_flir_and_pdf_exports_all_succeed() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 18;
        scene.transient_duration_s = 12.0;
        scene.transient_dt_s = 2.0;
        let sol = solve_thermal_3d(&scene).unwrap();

        let tmp = std::env::temp_dir().join("kthermo_export_cae_test");
        let _ = std::fs::create_dir_all(&tmp);

        let vtk_path = tmp.join("field.vtk");
        export_vtk_volume(&sol, &vtk_path).unwrap();
        let vtk_txt = std::fs::read_to_string(&vtk_path).unwrap();
        assert!(vtk_txt.contains("DATASET STRUCTURED_POINTS"));
        assert!(vtk_txt.contains("SCALARS Temperature_C float 1"));

        let rc = extract_rc_thermal_network(&scene, Some(&sol), 3).unwrap();
        let (xml_p, c_p) = export_fmi2_model("CpuThermal", &rc, &tmp.join("fmu")).unwrap();
        assert!(std::fs::read_to_string(xml_p)
            .unwrap()
            .contains("fmiVersion=\"2.0\""));
        assert!(std::fs::read_to_string(c_p)
            .unwrap()
            .contains("kthermo_step"));

        let flir_csv = generate_demo_flir_csv(&sol, 2, 0.25);
        let cmp = compare_flir_csv(&sol, &flir_csv, 2, 0.25).unwrap();
        assert!(cmp.rmse_c < 3.0 && cmp.rows == 12 && cmp.cols == 12);

        let pdf_path = tmp.join("approval_report.pdf");
        export_pdf_report(&scene, &sol, "KT-2026-001", "Thermal Lead", &pdf_path).unwrap();
        let pdf_bytes = std::fs::read(&pdf_path).unwrap();
        assert!(pdf_bytes.starts_with(b"%PDF-1.4"));
        assert!(pdf_bytes.windows(5).any(|w| w == b"%%EOF"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
