//! Engineering Report Exporters (UTF-8 BOM CSV + Self-Contained Print-Ready HTML Report with SVG Charts).

use std::fmt::Write as _;
use std::path::Path;

use crate::mesh3d::{FaceBoundaryKind, ThermalScene3D};
use crate::solver3d::ThermalSolution3D;

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn escape_csv(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Generates a UTF-8 CSV (with BOM for Korean Excel compatibility) covering:
/// 1. Global KPI & Energy Conservation summary
/// 2. Per-Body Thermal & Structural Stress summary
/// 3. Transient `T(t)` timeline table (if available)
/// 4. Conjugate CFD channel profile `x, T_fluid, h_local, u_ch, Re, dP` (if enabled)
pub fn generate_thermal_csv(scene: &ThermalScene3D, sol: &ThermalSolution3D) -> String {
    let mut out = String::from("\u{FEFF}");
    let _ = writeln!(out, "# KThermo 3D Thermal & Conjugate CFD Analysis CSV");
    let _ = writeln!(out, "Section,Key,Value,Unit");
    let _ = writeln!(out, "Summary,Title,{},", escape_csv(&scene.title));
    let _ = writeln!(
        out,
        "Summary,GridDims,{}x{}x{},voxels",
        sol.dims[0], sol.dims[1], sol.dims[2]
    );
    let _ = writeln!(out, "Summary,T_max,{:.3},C", sol.t_max_k - 273.15);
    let _ = writeln!(out, "Summary,T_mean,{:.3},C", sol.t_mean_k - 273.15);
    let _ = writeln!(out, "Summary,T_min,{:.3},C", sol.t_min_k - 273.15);
    let _ = writeln!(out, "Summary,T_ambient,{:.3},C", scene.t_ambient_k - 273.15);
    if let Some(rth) = sol.r_theta_ja_k_w {
        let _ = writeln!(out, "Summary,R_theta_ja,{:.4},K/W", rth);
    }
    let _ = writeln!(out, "Summary,Q_in_total,{:.4},W", sol.total_heat_in_w);
    let _ = writeln!(
        out,
        "Summary,Q_convection_out,{:.4},W",
        sol.q_convection_out_w
    );
    let _ = writeln!(
        out,
        "Summary,Q_radiation_out,{:.4},W",
        sol.q_radiation_out_w
    );
    let _ = writeln!(
        out,
        "Summary,EnergyBalanceRelErr,{:.6},%",
        sol.energy_balance_rel_err * 100.0
    );
    let _ = writeln!(
        out,
        "Summary,MaxThermalStress,{:.3},MPa",
        sol.max_thermal_stress_mpa
    );
    let _ = writeln!(
        out,
        "Summary,DefaultContactResistance,{:.6},m2*K/W",
        scene.default_contact_resistance_m2_k_w
    );
    if let Some(ref cfd) = sol.cfd_result {
        let _ = writeln!(out, "CFD,Fluid,{},", cfd.fluid.label_en());
        let _ = writeln!(out, "CFD,T_inlet,{:.3},C", cfd.t_inlet_k - 273.15);
        let _ = writeln!(out, "CFD,T_outlet,{:.3},C", cfd.t_outlet_k - 273.15);
        let _ = writeln!(out, "CFD,Delta_T_fluid,{:.3},K", cfd.delta_t_fluid_k);
        let _ = writeln!(out, "CFD,PressureDrop,{:.3},Pa", cfd.pressure_drop_pa);
        let _ = writeln!(out, "CFD,PumpingPower,{:.4},W", cfd.pumping_power_w);
        let _ = writeln!(out, "CFD,Mean_h,{:.3},W/(m2*K)", cfd.mean_h_w_m2_k);
        let _ = writeln!(out, "CFD,Mean_Re,{:.1},-", cfd.mean_reynolds);
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "Body,Material,HeatPower_W,T_min_C,T_mean_C,T_max_C,MaxServiceT_C,MaxStress_MPa,Yield_MPa,Status"
    );
    for b in &sol.body_summaries {
        let status = if b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa {
            "WARNING"
        } else {
            "PASS"
        };
        let _ = writeln!(
            out,
            "{},{},{:.3},{:.3},{:.3},{:.3},{:.2},{:.3},{:.2},{}",
            escape_csv(&b.name),
            escape_csv(&b.material_en),
            b.heat_power_w,
            b.t_min_k - 273.15,
            b.t_mean_k - 273.15,
            b.t_max_k - 273.15,
            b.max_service_t_k - 273.15,
            b.max_thermal_stress_mpa,
            b.yield_mpa,
            status
        );
    }

    if !sol.transient_frames.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "Transient_Time_s,T_min_C,T_mean_C,T_max_C");
        for f in &sol.transient_frames {
            let _ = writeln!(
                out,
                "{:.3},{:.3},{:.3},{:.3}",
                f.time_s,
                f.t_min_k - 273.15,
                f.t_mean_k - 273.15,
                f.t_max_k - 273.15
            );
        }
    }

    if let Some(ref cfd) = sol.cfd_result {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "CFD_x_mm,VoidFraction,Dh_mm,Velocity_m_s,Reynolds,Nusselt,h_local_W_m2K,T_fluid_C,Cumulative_dP_Pa"
        );
        for s in &cfd.slices {
            let _ = writeln!(
                out,
                "{:.3},{:.4},{:.3},{:.3},{:.1},{:.2},{:.2},{:.3},{:.3}",
                s.x_stream_m * 1e3,
                s.void_fraction,
                s.d_hydraulic_m * 1e3,
                s.velocity_m_s,
                s.reynolds,
                s.nusselt,
                s.h_local_w_m2_k,
                s.t_fluid_k - 273.15,
                s.cumulative_dp_pa
            );
        }
    }

    if !sol.probe_readings.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Probe,Body,X_mm,Y_mm,Z_mm,Temp_C,HeatFlux_W_m2,ThermalStress_MPa"
        );
        for p in &sol.probe_readings {
            let _ = writeln!(
                out,
                "{},{},{:.2},{:.2},{:.2},{:.3},{:.1},{:.3}",
                escape_csv(&p.name),
                escape_csv(&p.body_name),
                p.pos_m[0] * 1e3,
                p.pos_m[1] * 1e3,
                p.pos_m[2] * 1e3,
                p.t_c,
                p.heat_flux_w_m2,
                p.thermal_stress_mpa
            );
        }
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "AuditCheck,Measured,Requirement,Verdict");
    for chk in &sol.spec_audit.checks {
        let _ = writeln!(
            out,
            "{},{},{},{}",
            escape_csv(&chk.name_en),
            escape_csv(&chk.measured),
            escape_csv(&chk.requirement),
            chk.verdict.label_en()
        );
    }

    if let Some(ref jm) = sol.jedec_metrics {
        let _ = writeln!(out);
        let _ = writeln!(out, "JEDEC_Standard,Metric,Value,Unit");
        let _ = writeln!(
            out,
            "JESD51-1,SourceDie,{},",
            escape_csv(&jm.source_body_name)
        );
        let _ = writeln!(
            out,
            "JESD51-2A,Environment,{},",
            escape_csv(&jm.environment_std)
        );
        let _ = writeln!(
            out,
            "AEC-Q100,QualifiedGrade,{},",
            escape_csv(&jm.qualified_grade)
        );
        let _ = writeln!(out, "JESD51-2A,Theta_JA,{:.4},K/W", jm.theta_ja_k_w);
        let _ = writeln!(out, "JESD51-14,Theta_JC_top,{:.4},K/W", jm.theta_jc_top_k_w);
        let _ = writeln!(out, "JESD51-8,Theta_JB,{:.4},K/W", jm.theta_jb_k_w);
        let _ = writeln!(out, "JESD51-2A,Psi_JT,{:.4},K/W", jm.psi_jt_k_w);
        let _ = writeln!(out, "JESD51-6,Psi_JB,{:.4},K/W", jm.psi_jb_k_w);
        let _ = writeln!(out, "JESD51-12,P_max_at_TA,{:.3},W", jm.p_max_at_ambient_w);
        let _ = writeln!(
            out,
            "JESD51-12,PowerHeadroom,{:.2},%",
            jm.power_headroom_pct
        );
    }

    out
}

pub fn export_thermal_csv(
    path: &Path,
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
) -> anyhow::Result<()> {
    let csv = generate_thermal_csv(scene, sol);
    std::fs::write(path, csv)?;
    Ok(())
}

type SvgSeries<'a> = (&'a str, &'a str, Vec<(f64, f64)>);

fn render_svg_line_chart(
    title: &str,
    x_label: &str,
    y_label: &str,
    series: &[SvgSeries<'_>],
) -> String {
    let w = 680.0;
    let h = 230.0;
    let ml = 58.0;
    let mr = 20.0;
    let mt = 28.0;
    let mb = 38.0;
    let pw = w - ml - mr;
    let ph = h - mt - mb;

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for (_, _, pts) in series {
        for &(x, y) in pts {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
    }
    if !x_min.is_finite() || !y_min.is_finite() {
        return String::new();
    }
    let dx = (x_max - x_min).max(1e-6);
    let dy = (y_max - y_min).max(0.5);
    y_min -= 0.06 * dy;
    y_max += 0.08 * dy;
    let dy = (y_max - y_min).max(0.5);

    let mut svg = String::new();
    let _ = writeln!(
        svg,
        "<svg viewBox=\"0 0 {w} {h}\" style=\"width:100%;max-width:720px;background:#0f1420;border-radius:10px;border:1px solid #263147\">"
    );
    let _ = writeln!(
        svg,
        "<text x=\"{ml}\" y=\"19\" fill=\"#e2e8f0\" font-size=\"13\" font-weight=\"600\">{}</text>",
        escape_html(title)
    );
    // Grid lines
    for i in 0..=4 {
        let f = i as f64 / 4.0;
        let gy = mt + ph * (1.0 - f);
        let yv = y_min + f * dy;
        let _ = writeln!(
            svg,
            "<line x1=\"{ml}\" y1=\"{gy:.1}\" x2=\"{}\" y2=\"{gy:.1}\" stroke=\"#1e293b\" stroke-width=\"1\"/>",
            ml + pw
        );
        let _ = writeln!(
            svg,
            "<text x=\"{}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"end\">{yv:.1}</text>",
            ml - 6.0,
            gy + 3.0
        );
    }
    for i in 0..=4 {
        let f = i as f64 / 4.0;
        let gx = ml + pw * f;
        let xv = x_min + f * dx;
        let _ = writeln!(
            svg,
            "<text x=\"{gx:.1}\" y=\"{}\" fill=\"#94a3b8\" font-size=\"10\" text-anchor=\"middle\">{xv:.1}</text>",
            mt + ph + 15.0
        );
    }
    let _ = writeln!(
        svg,
        "<text x=\"{:.1}\" y=\"{}\" fill=\"#cbd5e1\" font-size=\"11\" text-anchor=\"middle\">{}</text>",
        ml + pw * 0.5,
        h - 6.0,
        escape_html(x_label)
    );
    let _ = writeln!(
        svg,
        "<text x=\"14\" y=\"{:.1}\" fill=\"#cbd5e1\" font-size=\"11\" transform=\"rotate(-90 14 {:.1})\" text-anchor=\"middle\">{}</text>",
        mt + ph * 0.5,
        mt + ph * 0.5,
        escape_html(y_label)
    );

    let mut legend_x = ml + pw - 10.0;
    for (name, color, pts) in series.iter().rev() {
        if pts.is_empty() {
            continue;
        }
        let mut d = String::new();
        for (idx, &(x, y)) in pts.iter().enumerate() {
            let px = ml + ((x - x_min) / dx) * pw;
            let py = mt + (1.0 - (y - y_min) / dy) * ph;
            if idx == 0 {
                let _ = write!(d, "M{px:.1},{py:.1}");
            } else {
                let _ = write!(d, " L{px:.1},{py:.1}");
            }
        }
        let _ = writeln!(
            svg,
            "<path d=\"{d}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2.2\" stroke-linejoin=\"round\"/>"
        );
        let _ = writeln!(
            svg,
            "<text x=\"{legend_x:.1}\" y=\"19\" fill=\"{color}\" font-size=\"11\" text-anchor=\"end\" font-weight=\"600\">● {}</text>",
            escape_html(name)
        );
        legend_x -= 95.0;
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

/// Generates a self-contained, print-ready HTML engineering report with KPI cards,
/// embedded 3D thermal snapshot (optional base64 PNG), SVG transient/CFD curves,
/// per-body thermal/stress safety table, and boundary condition log.
pub fn generate_thermal_html(
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    viewport_png_base64: Option<&str>,
) -> String {
    let mut html = String::new();
    let rth_str = sol
        .r_theta_ja_k_w
        .map(|r| format!("{r:.3} K/W"))
        .unwrap_or_else(|| "N/A".into());

    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>KThermo Engineering Report — {title}</title>
<style>
  :root {{ --bg:#0b101b; --card:#131a29; --border:#243047; --text:#e2e8f0; --muted:#94a3b8; --accent:#fb923c; --ok:#34d399; --warn:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; font-family:-apple-system,BlinkMacSystemFont,"Pretendard","Segoe UI",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:22px; }}
  h1 {{ margin:0; font-size:24px; color:#f8fafc; }}
  .subtitle {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .badge {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .pass {{ background:rgba(52,211,153,.16); color:var(--ok); border:1px solid rgba(52,211,153,.4); }}
  .warn {{ background:rgba(248,113,113,.16); color:var(--warn); border:1px solid rgba(248,113,113,.4); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:22px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi-label {{ font-size:11.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }}
  .kpi-val {{ font-size:21px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .kpi-val.hot {{ color:var(--accent); }}
  .section {{ margin-bottom:24px; }}
  h2 {{ font-size:16px; color:#cbd5e1; margin:0 0 10px 0; border-left:3px solid var(--accent); padding-left:10px; }}
  .diag {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 16px; font-size:14px; margin-bottom:20px; }}
  .shot {{ text-align:center; background:#090d16; border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:22px; }}
  .shot img {{ max-width:100%; border-radius:8px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:10px; overflow:hidden; border:1px solid var(--border); font-size:13px; }}
  th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:right; }}
  th {{ background:#182235; color:#cbd5e1; font-weight:600; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align:left; }}
  .charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
  footer {{ color:var(--muted); font-size:12px; text-align:center; margin-top:28px; padding-top:14px; border-top:1px solid var(--border); }}
  @media print {{ body {{ background:#fff; color:#111; }} .card, table, .diag {{ background:#fff; border-color:#cbd5e1; }} th {{ background:#f1f5f9; color:#0f172a; }} }}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div>
    <h1>🔥 KThermo 3D 열전달·유동 엔지니어링 보고서</h1>
    <div class="subtitle">{title} · 격자 {nx}×{ny}×{nz} ({n_bodies} Bodies) · PCG {lin} iters / Newton {nl} iters</div>
  </div>
  <div class="badge {overall_cls}">{overall_lbl}</div>
</header>
<div class="diag"><b>진단 요약:</b> {diag_ko}<br/><span style="color:#94a3b8">{diag_en}</span></div>
"#,
        title = escape_html(&scene.title),
        nx = sol.dims[0],
        ny = sol.dims[1],
        nz = sol.dims[2],
        n_bodies = sol.body_summaries.len(),
        lin = sol.linear_iterations,
        nl = sol.nonlinear_iterations,
        overall_cls = if sol
            .body_summaries
            .iter()
            .any(|b| b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa)
        {
            "warn"
        } else {
            "pass"
        },
        overall_lbl = if sol
            .body_summaries
            .iter()
            .any(|b| b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa)
        {
            "THERMAL / STRESS WARNING"
        } else {
            "ALL BODIES WITHIN LIMITS"
        },
        diag_ko = escape_html(&sol.diagnosis_ko),
        diag_en = escape_html(&sol.diagnosis_en),
    );

    // KPI Cards
    let _ = writeln!(html, "<div class=\"grid\">");
    let kpis = [
        (
            "최고 온도 T_max",
            format!("{:.2} °C", sol.t_max_k - 273.15),
            true,
        ),
        (
            "평균 / 최저 온도",
            format!(
                "{:.1} / {:.1} °C",
                sol.t_mean_k - 273.15,
                sol.t_min_k - 273.15
            ),
            false,
        ),
        ("열저항 R_θ,ja", rth_str, false),
        (
            "총 입력 열량 Q_in",
            format!("{:.2} W", sol.total_heat_in_w),
            false,
        ),
        (
            "에너지 보존 오차",
            format!("{:.4} %", sol.energy_balance_rel_err * 100.0),
            false,
        ),
        (
            "최대 열응력 σ_th",
            format!("{:.1} MPa", sol.max_thermal_stress_mpa),
            false,
        ),
    ];
    for (lbl, val, hot) in kpis {
        let cls = if hot { "kpi-val hot" } else { "kpi-val" };
        let _ = writeln!(
            html,
            "<div class=\"card\"><div class=\"kpi-label\">{lbl}</div><div class=\"{cls}\">{val}</div></div>"
        );
    }
    if let Some(ref cfd) = sol.cfd_result {
        let _ = writeln!(
            html,
            "<div class=\"card\"><div class=\"kpi-label\">CFD 압력강하 ΔP</div><div class=\"kpi-val\">{:.2} Pa</div></div>",
            cfd.pressure_drop_pa
        );
        let _ = writeln!(
            html,
            "<div class=\"card\"><div class=\"kpi-label\">유체 출구온도 / 팬동력</div><div class=\"kpi-val\">{:.1}°C / {:.3}W</div></div>",
            cfd.t_outlet_k - 273.15,
            cfd.pumping_power_w
        );
    }
    let _ = writeln!(html, "</div>");

    if let Some(b64) = viewport_png_base64 {
        let _ = writeln!(
            html,
            "<div class=\"shot\"><img src=\"data:image/png;base64,{b64}\" alt=\"KThermo 3D Thermal Field\"/></div>"
        );
    }

    // Embedded SVG Charts (Transient T(t) and/or CFD T_fluid(x) + h(x))
    let mut charts_html = String::new();
    if sol.transient_frames.len() >= 2 {
        let tmax_pts: Vec<(f64, f64)> = sol
            .transient_frames
            .iter()
            .map(|f| (f.time_s, f.t_max_k - 273.15))
            .collect();
        let tmean_pts: Vec<(f64, f64)> = sol
            .transient_frames
            .iter()
            .map(|f| (f.time_s, f.t_mean_k - 273.15))
            .collect();
        let tmin_pts: Vec<(f64, f64)> = sol
            .transient_frames
            .iter()
            .map(|f| (f.time_s, f.t_min_k - 273.15))
            .collect();
        charts_html.push_str(&render_svg_line_chart(
            "과도 열해석 온도 추이 T(t)",
            "시간 t [s]",
            "온도 [°C]",
            &[
                ("T_max", "#fb923c", tmax_pts),
                ("T_mean", "#38bdf8", tmean_pts),
                ("T_min", "#34d399", tmin_pts),
            ],
        ));
    }
    if let Some(ref cfd) = sol.cfd_result {
        let tf_pts: Vec<(f64, f64)> = cfd
            .slices
            .iter()
            .map(|s| (s.x_stream_m * 1e3, s.t_fluid_k - 273.15))
            .collect();
        charts_html.push_str(&render_svg_line_chart(
            &format!("CFD 유로 온도 상승 T_fluid(x) — {}", cfd.regime_ko),
            "유동 방향 거리 x [mm]",
            "유체 온도 [°C]",
            &[("T_fluid", "#38bdf8", tf_pts)],
        ));
        let h_pts: Vec<(f64, f64)> = cfd
            .slices
            .iter()
            .map(|s| (s.x_stream_m * 1e3, s.h_local_w_m2_k))
            .collect();
        charts_html.push_str(&render_svg_line_chart(
            "CFD 국소 대류 열전달 계수 h(x)",
            "유동 방향 거리 x [mm]",
            "h [W/(m²·K)]",
            &[("h_local", "#a78bfa", h_pts)],
        ));
    }
    if !charts_html.is_empty() {
        let _ = writeln!(
            html,
            "<div class=\"section\"><h2>해석 곡선 (Transient / Conjugate CFD)</h2><div class=\"charts\">{charts_html}</div></div>"
        );
    }

    // Per-body table
    let _ = writeln!(
        html,
        r#"<div class="section"><h2>부품별 온도·열응력 안전성 표</h2>
<table><thead><tr><th>부품명</th><th>재질</th><th>발열 [W]</th><th>최저 [°C]</th><th>평균 [°C]</th><th>최고 [°C]</th><th>허용 [°C]</th><th>열응력 [MPa]</th><th>판정</th></tr></thead><tbody>"#
    );
    for b in &sol.body_summaries {
        let warn = b.t_max_k > b.max_service_t_k || b.max_thermal_stress_mpa > b.yield_mpa;
        let _ = writeln!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{:.2}</td><td>{:.2}</td><td>{:.2}</td><td><b>{:.2}</b></td><td>{:.1}</td><td>{:.2} / {:.0}</td><td><span class=\"badge {}\">{}</span></td></tr>",
            escape_html(&b.name),
            escape_html(&b.material_ko),
            b.heat_power_w,
            b.t_min_k - 273.15,
            b.t_mean_k - 273.15,
            b.t_max_k - 273.15,
            b.max_service_t_k - 273.15,
            b.max_thermal_stress_mpa,
            b.yield_mpa,
            if warn { "warn" } else { "pass" },
            if warn { "주의" } else { "안전" }
        );
    }
    let _ = writeln!(html, "</tbody></table></div>");

    // Design Spec Audit Table
    let _ = writeln!(
        html,
        r#"<div class="section"><h2>실무 설계 기준 적합성 검토 (Overall: {})</h2>
<table><thead><tr><th>검토 항목</th><th>해석 측정값</th><th>설계 요구 기준</th><th>판정</th></tr></thead><tbody>"#,
        escape_html(sol.spec_audit.overall.label_ko())
    );
    for chk in &sol.spec_audit.checks {
        let cls = match chk.verdict {
            crate::solver3d::AuditVerdict::Pass => "pass",
            crate::solver3d::AuditVerdict::Marginal | crate::solver3d::AuditVerdict::Fail => "warn",
        };
        let _ = writeln!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge {cls}\">{}</span></td></tr>",
            escape_html(&chk.name_ko),
            escape_html(&chk.measured),
            escape_html(&chk.requirement),
            chk.verdict.label_en()
        );
    }
    let _ = writeln!(html, "</tbody></table></div>");

    // Virtual Thermocouple Probes Table
    if !sol.probe_readings.is_empty() {
        let _ = writeln!(
            html,
            r#"<div class="section"><h2>가상 열전대 프로브 측정값 (Virtual Thermocouples)</h2>
<table><thead><tr><th>프로브명</th><th>부품</th><th>좌표 (X, Y, Z) [mm]</th><th>온도 [°C]</th><th>열유속 [W/m²]</th><th>열응력 [MPa]</th></tr></thead><tbody>"#
        );
        for p in &sol.probe_readings {
            let _ = writeln!(
                html,
                "<tr><td>{}</td><td>{}</td><td>({:.1}, {:.1}, {:.1})</td><td><b>{:.2}</b></td><td>{:.0}</td><td>{:.2}</td></tr>",
                escape_html(&p.name),
                escape_html(&p.body_name),
                p.pos_m[0] * 1e3,
                p.pos_m[1] * 1e3,
                p.pos_m[2] * 1e3,
                p.t_c,
                p.heat_flux_w_m2,
                p.thermal_stress_mpa
            );
        }
        let _ = writeln!(html, "</tbody></table></div>");
    }

    // IEC 60747-15 / JEDEC JESD51 Thermal Resistance & Characterization Metrics
    if let Some(ref jm) = sol.jedec_metrics {
        let derating_pts: Vec<(f64, f64)> = jm
            .derating_curve
            .iter()
            .map(|p| (p.t_ambient_c, p.p_max_w))
            .collect();
        let derating_svg = render_svg_line_chart(
            "JEDEC JESD51-12 Thermal Derating Curve P_max(T_A)",
            "Ambient T_A [°C]",
            "P_max [W]",
            &[("P_max [W]", "#38bdf8", derating_pts)],
        );
        let _ = writeln!(
            html,
            r#"<div class="section"><h2>IEC 60747-15 / JEDEC JESD51 반도체 열저항 규격 리포트 ({})</h2>
<p style="color:#94a3b8;font-size:13px;margin:4px 0 12px 0">환경 규격: <b>{}</b> · 온도 등급 판정: <b>{}</b> · 상부 방열 분배율: {:.0}%</p>
<table><thead><tr><th>규격</th><th>지표</th><th>측정값</th><th>산출 근거 / 용도</th></tr></thead><tbody>
<tr><td>JESD51-1</td><td>T_J / T_C,top / T_B / T_A</td><td><b>{:.2}</b> / {:.2} / {:.2} / {:.2} °C</td><td>접합부·패키지 상면·기판 기준온도</td></tr>
<tr><td>JESD51-2A</td><td>θ_JA (Junction-to-Ambient)</td><td><b>{:.4} K/W</b></td><td>(T_J − T_A) / P ({:.2} W)</td></tr>
<tr><td>JESD51-14</td><td>θ_JC,top (Junction-to-Case)</td><td><b>{:.4} K/W</b></td><td>(T_J − T_C,top) / P_top</td></tr>
<tr><td>JESD51-8</td><td>θ_JB (Junction-to-Board)</td><td><b>{:.4} K/W</b></td><td>(T_J − T_B) / P_board</td></tr>
<tr><td>JESD51-2A</td><td><b>Ψ_JT</b> (Junction-to-Top Char.)</td><td><b>{:.4} K/W</b></td><td>실험실 상면 열전대 계측 보정 (T_J = T_C,top + Ψ_JT·P)</td></tr>
<tr><td>JESD51-6</td><td><b>Ψ_JB</b> (Junction-to-Board Char.)</td><td><b>{:.4} K/W</b></td><td>기판 열전대 계측 보정 (T_J = T_B + Ψ_JB·P)</td></tr>
<tr><td>JESD51-12</td><td>최대 허용 전력 P_max (T_A 기준)</td><td><b>{:.2} W</b> (여유 {:+.1}%)</td><td>(T_J,max {:.1}°C − T_A) / θ_JA</td></tr>
</tbody></table>
<div style="margin-top:12px">{derating_svg}</div></div>"#,
            escape_html(&jm.source_body_name),
            escape_html(&jm.environment_std),
            escape_html(&jm.qualified_grade),
            jm.top_heat_fraction * 100.0,
            jm.t_junction_c,
            jm.t_case_top_c,
            jm.t_board_c,
            jm.t_ambient_c,
            jm.theta_ja_k_w,
            jm.power_w,
            jm.theta_jc_top_k_w,
            jm.theta_jb_k_w,
            jm.psi_jt_k_w,
            jm.psi_jb_k_w,
            jm.p_max_at_ambient_w,
            jm.power_headroom_pct,
            jm.t_j_max_limit_c,
        );
    }

    // Boundary Conditions & Contact Interfaces
    let _ = writeln!(
        html,
        r#"<div class="section"><h2>경계조건 및 접촉열저항 (TIM / Face BCs)</h2>
<table><thead><tr><th>구분</th><th>대상</th><th>조건 상세</th></tr></thead><tbody>
<tr><td>기본 대류 / 복사</td><td>전체 외벽</td><td>h = {:.2} W/(m²·K), T_amb = {:.2} °C, 복사 = {}</td></tr>
<tr><td>기본 계면 접촉열저항</td><td>이종 부품 접합면</td><td>R''_c = {:.2} mm²·K/W ({:.3e} m²·K/W)</td></tr>"#,
        scene.h_conv_w_m2_k,
        scene.t_ambient_k - 273.15,
        if scene.enable_radiation {
            "ON (T⁴)"
        } else {
            "OFF"
        },
        scene.default_contact_resistance_m2_k_w * 1e6,
        scene.default_contact_resistance_m2_k_w,
    );
    for ci in &scene.contact_interfaces {
        let _ = writeln!(
            html,
            "<tr><td>지정 접촉열저항</td><td>{} ↔ {}</td><td>R''_c = {:.2} mm²·K/W</td></tr>",
            escape_html(&ci.body_a),
            escape_html(&ci.body_b),
            ci.resistance_m2_k_w * 1e6
        );
    }
    for bc in &scene.face_bcs {
        let target = bc.body_name.as_deref().unwrap_or("전체 부품 (*)");
        let desc = match bc.kind {
            FaceBoundaryKind::Convection { h_w_m2_k, t_amb_k } => {
                format!(
                    "대류 h={h_w_m2_k:.1} W/(m²·K), T∞={:.1}°C",
                    t_amb_k - 273.15
                )
            }
            FaceBoundaryKind::HeatFlux { q_w_m2 } => format!("열유속 q''={q_w_m2:.1} W/m²"),
            FaceBoundaryKind::FixedTemp { t_k } => format!("고정온도 T={:.2}°C", t_k - 273.15),
            FaceBoundaryKind::Adiabatic => "단열 (q'' = 0)".into(),
        };
        let _ = writeln!(
            html,
            "<tr><td>면 경계조건 ({:?})</td><td>{}</td><td>{}</td></tr>",
            bc.side,
            escape_html(target),
            escape_html(&desc)
        );
    }
    let _ = writeln!(
        html,
        "</tbody></table></div><footer>Generated by <b>KThermo v{}</b> — Pure-Rust 3D Thermal FEA/FVM &amp; Conjugate CFD Simulator</footer></div></body></html>",
        env!("CARGO_PKG_VERSION")
    );
    html
}

pub fn export_thermal_html_report(
    path: &Path,
    scene: &ThermalScene3D,
    sol: &ThermalSolution3D,
    viewport_png_base64: Option<&str>,
) -> anyhow::Result<()> {
    let html = generate_thermal_html(scene, sol, viewport_png_base64);
    std::fs::write(path, html)?;
    Ok(())
}
