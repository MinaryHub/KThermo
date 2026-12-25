//! Reliability & Inverse Thermal Engineering Toolkit:
//! 1. **Foster & Cauer Dynamic RC Thermal Network Extraction** + **SPICE (LTspice/PSpice) `.subckt` Netlist Export**
//! 2. **Inverse Thermocouple Calibration** (auto-fits `h_conv` & TIM contact resistance `R''_c` from experimental CSV)
//! 3. **Fan P-Q Curve Operating Point Matcher** (intersects fan delivery curve with the channel-flow impedance)

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::fluids::{state_pt, FluidKind};
use crate::mesh3d::{ThermalProbe, ThermalScene3D};
use crate::solver3d::{
    power_step_response, sample_solution_at_point, solve_thermal_3d, ChannelImpedance,
};

// ============================================================================
// 1. Foster & Cauer Dynamic RC Thermal Network + SPICE Export
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RcThermalStage {
    pub stage: usize,
    /// Thermal resistance `R_i` [K/W].
    pub r_k_w: f64,
    /// Thermal capacitance `C_i` [J/K].
    pub c_j_k: f64,
    /// Time constant `tau_i = R_i * C_i` [s].
    pub tau_s: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalRcNetwork {
    pub model_name: String,
    pub power_step_w: f64,
    pub t_ambient_c: f64,
    pub r_theta_total_k_w: f64,
    pub fit_rmse_c: f64,
    /// Mathematical Foster RC stages (parallel R-C pairs in series) directly fitted to `Z_th(t)`.
    pub foster_stages: Vec<RcThermalStage>,
    /// Physical Cauer RC ladder stages (series R with grounded C nodes) with the same `Z_th(t)` as the
    /// Foster network, ordered from the junction to the ambient.
    pub cauer_stages: Vec<RcThermalStage>,
    /// Sampled `(time_s, z_th_actual_k_w, z_th_fitted_k_w)` curve for visual verification.
    pub fit_curve: Vec<(f64, f64, f64)>,
    /// Ready-to-import LTspice / PSpice / ngspice `.subckt` netlist (includes both Foster & Cauer).
    pub spice_netlist: String,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Solves a small dense system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_small_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap_or(k);
        a.swap(k, pivot);
        b.swap(k, pivot);
        if a[k][k] == 0.0 {
            continue;
        }
        let (done, rest) = a.split_at_mut(k + 1);
        let row_k = &done[k];
        for (row, i) in rest.iter_mut().zip(k + 1..) {
            let f = row[k] / row_k[k];
            for (v, p) in row.iter_mut().zip(row_k).skip(k) {
                *v -= f * p;
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = b[k] - (k + 1..n).map(|j| a[k][j] * x[j]).sum::<f64>();
        x[k] = if a[k][k] == 0.0 { 0.0 } else { s / a[k][k] };
    }
    x
}

/// Exact conversion of a Foster chain into the Cauer ladder with the same impedance.
///
/// `Z(s) = sum 1/C_i / (s + 1/tau_i)` is `b^T (s I + diag(1/tau))^-1 b` with `b_i = C_i^-1/2`. The
/// Lanczos process started from `b` turns the diagonal matrix into the tridiagonal one of the ladder.
fn foster_to_cauer(foster: &[RcThermalStage]) -> Vec<RcThermalStage> {
    let n = foster.len();
    let mut q: Vec<f64> = foster.iter().map(|s| s.c_j_k.recip().sqrt()).collect();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut beta = norm(&q);
    if n == 0 || beta <= 0.0 || !beta.is_finite() {
        return Vec::new();
    }
    q.iter_mut().for_each(|x| *x /= beta);
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut ladder = Vec::with_capacity(n);
    let mut c = (beta * beta).recip();
    let mut g_prev = 0.0;
    for stage in 1..=n {
        let mut w: Vec<f64> = q.iter().zip(foster).map(|(x, s)| x / s.tau_s).collect();
        let alpha: f64 = w.iter().zip(&q).map(|(a, b)| a * b).sum();
        // Conductance towards the next node, or towards the ambient for the last one
        let g = alpha * c - g_prev;
        ladder.push(RcThermalStage {
            stage,
            r_k_w: g.recip(),
            c_j_k: c,
            tau_s: c / g,
        });
        basis.push(q);
        if stage == n {
            break;
        }
        for _ in 0..2 {
            for v in &basis {
                let p: f64 = w.iter().zip(v).map(|(a, b)| a * b).sum();
                w.iter_mut().zip(v).for_each(|(a, b)| *a -= p * b);
            }
        }
        beta = norm(&w);
        q = w.iter().map(|x| x / beta).collect();
        c = g * g / (beta * beta * c);
        g_prev = g;
    }
    ladder
}

/// Fits `Z(t) = sum R_k (1 - exp(-t / tau_k))` with `sum R_k = z_end` and returns `(R_k, tau_k)`.
///
/// Levenberg-Marquardt on `ln R_k` and `ln tau_k`, which keeps every element positive.
fn fit_foster(samples: &[(f64, f64)], z_end: f64, n_stages: usize) -> Vec<(f64, f64)> {
    let (t_first, t_last) = (samples[0].0, samples[samples.len() - 1].0);
    // Weight of the steady-state condition relative to all samples together
    let w_end = 10.0 * (samples.len() as f64).sqrt();
    let n = 2 * n_stages;
    let evaluate = |p: &[f64]| -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let mut residuals = Vec::with_capacity(samples.len() + 1);
        let mut jacobian = Vec::with_capacity(samples.len() + 1);
        for &(t, z) in samples {
            let mut row = vec![0.0; n];
            let mut sum = 0.0;
            for k in 0..n_stages {
                let (r, x) = (p[k].exp(), t * (-p[n_stages + k]).exp());
                let e = (-x).exp();
                sum += r * (1.0 - e);
                row[k] = r * (1.0 - e) / z_end;
                row[n_stages + k] = -r * x * e / z_end;
            }
            residuals.push((sum - z) / z_end);
            jacobian.push(row);
        }
        let mut row = vec![0.0; n];
        let mut sum = 0.0;
        for k in 0..n_stages {
            sum += p[k].exp();
            row[k] = w_end * p[k].exp() / z_end;
        }
        residuals.push(w_end * (sum / z_end - 1.0));
        jacobian.push(row);
        (residuals.iter().map(|r| r * r).sum(), residuals, jacobian)
    };

    let refine = |mut p: Vec<f64>, iterations: usize| -> (f64, Vec<f64>) {
        let mut damping = 1e-2;
        let (mut cost, mut res, mut jac) = evaluate(&p);
        for _ in 0..iterations {
            let mut a = vec![vec![0.0; n]; n];
            let mut b = vec![0.0; n];
            for (r, row) in res.iter().zip(&jac) {
                for i in 0..n {
                    b[i] -= row[i] * r;
                    for j in 0..n {
                        a[i][j] += row[i] * row[j];
                    }
                }
            }
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += damping * row[i] + 1e-12;
            }
            let step = solve_small_linear(a, b);
            let trial: Vec<f64> = p
                .iter()
                .zip(&step)
                .map(|(x, d)| x + d.clamp(-1.5, 1.5))
                .collect();
            let (c, r, j) = evaluate(&trial);
            if c < cost {
                (p, cost, res, jac) = (trial, c, r, j);
                damping = (damping * 0.3).max(1e-12);
            } else {
                damping *= 4.0;
                if damping > 1e12 {
                    break;
                }
            }
        }
        (cost, p)
    };

    // The fit has local minima: start from every choice of time constants on a coarse grid.
    const GRID: usize = 8;
    let span = (t_last / t_first).ln();
    let p = (0u32..1 << GRID)
        .filter(|set| set.count_ones() as usize == n_stages)
        .map(|set| {
            let taus = (0..GRID).filter(|k| set >> k & 1 == 1);
            let mut p = vec![(z_end / n_stages as f64).ln(); n_stages];
            p.extend(taus.map(|k| t_first.ln() + span * (k as f64 + 0.5) / GRID as f64));
            refine(p, 25)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, p)| refine(p, 400).1)
        .unwrap_or_default();
    let mut stages: Vec<(f64, f64)> = (0..n_stages)
        .map(|k| (p[k].exp(), p[n_stages + k].exp()))
        .filter(|(r, tau)| r.is_finite() && tau.is_finite() && *r > 1e-6 * z_end)
        .collect();
    stages.sort_by(|a, b| a.1.total_cmp(&b.1));
    // Two stages with the same time constant are one stage.
    stages.dedup_by(|b, a| {
        let same = b.1 < a.1 * 1.01;
        if same {
            a.0 += b.0;
        }
        same
    });
    let scale = z_end / stages.iter().map(|s| s.0).sum::<f64>();
    stages.iter_mut().for_each(|s| s.0 *= scale);
    stages
}

/// Generates an LTspice / PSpice / ngspice compatible `.subckt` thermal network file.
pub fn generate_spice_netlist(
    model_name: &str,
    foster: &[RcThermalStage],
    cauer: &[RcThermalStage],
    t_ambient_c: f64,
) -> String {
    let words: Vec<&str> = model_name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    // SPICE names start with a letter; a title without any Latin letters gets a generic name.
    let clean_name = match words.first().and_then(|w| w.chars().next()) {
        Some(c) if c.is_ascii_alphabetic() => words.join("_"),
        Some(_) => format!("M_{}", words.join("_")),
        None => "KTHERMO_MODEL".to_string(),
    };
    let mut s = String::new();
    let _ = writeln!(
        s,
        "* KThermo v{} Dynamic RC Thermal Network (SPICE / LTspice / PSpice)",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(s, "* Thermal-Electrical Analogy: Voltage [V] = Temperature [degC], Current [A] = Heat Power [W]");
    let _ = writeln!(s, "* Reference Ambient T_amb = {:.2} degC", t_ambient_c);
    let _ = writeln!(s, "* Connect TAMB to a voltage source of the ambient temperature and drive TJ with the power.");
    let _ = writeln!(s, "* Only the CAUER nodes are physical temperatures; both subcircuits have the same Zth at TJ.");
    let _ = writeln!(s);
    let _ = writeln!(s, ".SUBCKT {clean_name}_FOSTER TJ TAMB");
    for (i, st) in foster.iter().enumerate() {
        let n_in = if i == 0 {
            "TJ".to_string()
        } else {
            format!("N{i}")
        };
        let n_out = if i + 1 == foster.len() {
            "TAMB".to_string()
        } else {
            format!("N{}", i + 1)
        };
        let _ = writeln!(s, "R_F{} {n_in} {n_out} {:.6e}", i + 1, st.r_k_w);
        let _ = writeln!(s, "C_F{} {n_in} {n_out} {:.6e}", i + 1, st.c_j_k);
    }
    let _ = writeln!(s, ".ENDS {clean_name}_FOSTER");
    let _ = writeln!(s);
    let _ = writeln!(s, ".SUBCKT {clean_name}_CAUER TJ TAMB");
    for (i, st) in cauer.iter().enumerate() {
        let n_in = if i == 0 {
            "TJ".to_string()
        } else {
            format!("C{i}")
        };
        let n_out = if i + 1 == cauer.len() {
            "TAMB".to_string()
        } else {
            format!("C{}", i + 1)
        };
        let _ = writeln!(s, "C_C{} {n_in} TAMB {:.6e}", i + 1, st.c_j_k);
        let _ = writeln!(s, "R_C{} {n_in} {n_out} {:.6e}", i + 1, st.r_k_w);
    }
    let _ = writeln!(s, ".ENDS {clean_name}_CAUER");
    s
}

/// Extracts a Foster & Cauer dynamic RC thermal network with `n_stages` (2 to 5) stages.
///
/// The scene is heated from its powerless state to steady state by switching all heat sources on at
/// once, with time steps that grow from the diffusion time of one cell to the time constant of the
/// whole assembly, so the network covers both ends of `Z_th(t)` and its resistance is the steady one.
pub fn extract_rc_thermal_network(
    base_scene: &ThermalScene3D,
    n_stages: usize,
) -> anyhow::Result<ThermalRcNetwork> {
    let mut sc = base_scene.clone();
    sc.grid_resolution = sc.grid_resolution.min(26);
    let step = power_step_response(&sc, None)?;
    let power_w = step.power_w;
    let z_end = step.steady_rise_k / power_w;
    let samples: Vec<(f64, f64)> = step
        .samples
        .iter()
        .map(|&(t, dt)| (t, dt / power_w))
        .collect();
    if samples.len() < 4 {
        anyhow::bail!("RC 열회로망 추출을 위해 최소 4개 이상의 과도 타임스텝이 필요합니다");
    }

    let foster_stages: Vec<RcThermalStage> = fit_foster(&samples, z_end, n_stages.clamp(2, 5))
        .into_iter()
        .enumerate()
        .map(|(i, (r, tau))| RcThermalStage {
            stage: i + 1,
            r_k_w: r,
            c_j_k: tau / r,
            tau_s: tau,
        })
        .collect();
    if foster_stages.is_empty() {
        anyhow::bail!("RC 열회로망 피팅에 실패했습니다 / The RC network could not be fitted");
    }

    let r_theta_total_k_w: f64 = foster_stages.iter().map(|s| s.r_k_w).sum();
    let mut sq_err_sum = 0.0;
    let mut fit_curve = vec![(0.0, 0.0, 0.0)];
    for &(t, z_obs) in &samples {
        let z_fit: f64 = foster_stages
            .iter()
            .map(|st| st.r_k_w * (1.0 - (-t / st.tau_s).exp()))
            .sum();
        sq_err_sum += ((z_obs - z_fit) * power_w).powi(2);
        fit_curve.push((t, z_obs, z_fit));
    }
    let fit_rmse_c = (sq_err_sum / samples.len() as f64).sqrt();
    let cauer_stages = foster_to_cauer(&foster_stages);
    let t_ambient_c = base_scene.coolant_reference_k() - 273.15;
    let spice_netlist = generate_spice_netlist(
        &base_scene.title,
        &foster_stages,
        &cauer_stages,
        t_ambient_c,
    );

    let summary_ko = format!(
        "Foster/Cauer {}단 RC 추출 완료 | 총 R_th={:.3} K/W | 피팅 RMSE={:.2}°C",
        foster_stages.len(),
        r_theta_total_k_w,
        fit_rmse_c
    );
    let summary_en = format!(
        "Extracted {}-stage Foster/Cauer RC | R_th={:.3} K/W | Fit RMSE={:.2}°C",
        foster_stages.len(),
        r_theta_total_k_w,
        fit_rmse_c
    );

    Ok(ThermalRcNetwork {
        model_name: base_scene.title.clone(),
        power_step_w: power_w,
        t_ambient_c,
        r_theta_total_k_w,
        fit_rmse_c,
        foster_stages,
        cauer_stages,
        fit_curve,
        spice_netlist,
        summary_ko,
        summary_en,
    })
}

pub fn export_spice_netlist(path: &Path, rc: &ThermalRcNetwork) -> anyhow::Result<()> {
    std::fs::write(path, &rc.spice_netlist)?;
    Ok(())
}

// ============================================================================
// 2. Inverse Experimental Thermocouple CSV Calibration (Fits h_conv & TIM R''_c)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeasuredProbePoint {
    pub name: String,
    pub pos_m: [f32; 3],
    pub measured_t_c: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeCalibrationResidual {
    pub name: String,
    pub measured_t_c: f64,
    pub simulated_t_c: f64,
    pub error_c: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InverseCalibrationResult {
    pub initial_h_w_m2_k: f64,
    pub initial_contact_r_m2_k_w: f64,
    pub fitted_h_w_m2_k: f64,
    pub fitted_contact_r_m2_k_w: f64,
    pub initial_rmse_c: f64,
    pub fitted_rmse_c: f64,
    pub evaluations: usize,
    /// Whether the measurements determine `R''_c` separately from `h`. `false` means that another pair
    /// of values fits as well, e.g. with a single probe or with probes on one side of the joint only.
    #[serde(default)]
    pub contact_r_determined: bool,
    pub residuals: Vec<ProbeCalibrationResidual>,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Parses experimental thermocouple CSV lines: `name,x_mm,y_mm,z_mm,temp_c`. Lines without five
/// usable values, such as headers, are skipped.
pub fn parse_measured_probes_csv(csv_text: &str) -> Vec<MeasuredProbePoint> {
    let mut out = Vec::new();
    for line in csv_text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = l.split(',').map(str::trim).collect();
        if cols.len() < 5 {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z), Ok(tc)) = (
            cols[1].parse::<f32>(),
            cols[2].parse::<f32>(),
            cols[3].parse::<f32>(),
            cols[4].parse::<f64>(),
        ) else {
            continue;
        };
        if ![x, y, z].iter().all(|v| v.is_finite()) || !tc.is_finite() {
            continue;
        }
        out.push(MeasuredProbePoint {
            name: cols[0].to_string(),
            pos_m: [x * 1e-3, y * 1e-3, z * 1e-3],
            measured_t_c: tc,
        });
    }
    out
}

/// Auto-fits global convection coefficient `h_conv` [W/(m²·K)] and default TIM interfacial resistance
/// `R''_c` [m²·K/W] to minimize RMSE against experimental thermocouple measurements.
///
/// The channel-flow model is switched off, because it would replace the fitted `h_conv`.
pub fn calibrate_thermal_model(
    base_scene: &ThermalScene3D,
    measured: &[MeasuredProbePoint],
    grid_resolution: usize,
) -> anyhow::Result<InverseCalibrationResult> {
    if measured.is_empty() {
        anyhow::bail!("역보정할 실험 열전대 측정 데이터가 비어 있습니다");
    }
    if let Some(m) = measured
        .iter()
        .find(|m| !m.measured_t_c.is_finite() || m.pos_m.iter().any(|v| !v.is_finite()))
    {
        anyhow::bail!("측정값이 숫자가 아닙니다 / Not a number: {}", m.name);
    }
    let mut sc = base_scene.clone();
    sc.grid_resolution = grid_resolution.clamp(16, 32);
    sc.transient_duration_s = 0.0;
    sc.cfd.enabled = false;
    sc.probes = measured
        .iter()
        .map(|m| ThermalProbe {
            name: m.name.clone(),
            pos_m: m.pos_m,
        })
        .collect();

    // Unknowns: ln h, which makes the temperature rise nearly linear, and R''_c in units of 1e-5.
    const RC_UNIT: f64 = 1e-5;
    let lower = [2.0_f64.ln(), 0.0];
    let upper = [2000.0_f64.ln(), 5e-4 / RC_UNIT];
    let mut evals = 0usize;
    let mut eval = |x: [f64; 2]| -> anyhow::Result<Vec<f64>> {
        evals += 1;
        let mut s = sc.clone();
        s.h_conv_w_m2_k = x[0].exp();
        s.default_contact_resistance_m2_k_w = x[1] * RC_UNIT;
        let sol = solve_thermal_3d(&s)?;
        measured
            .iter()
            .zip(&sol.probe_readings)
            .map(|(m, p)| {
                if sample_solution_at_point(&sol, m.pos_m).is_none() {
                    let [x, y, z] = m.pos_m.map(|v| v * 1e3);
                    anyhow::bail!(
                        "측정점 '{}' ({x:.1}, {y:.1}, {z:.1} mm)가 모델의 고체 밖에 있습니다 / Probe '{}' is outside every solid",
                        m.name,
                        m.name
                    );
                }
                Ok(p.t_c - m.measured_t_c)
            })
            .collect()
    };
    let rmse = |r: &[f64]| (r.iter().map(|e| e * e).sum::<f64>() / r.len() as f64).sqrt();

    let init_h = base_scene.h_conv_w_m2_k;
    let init_rc = base_scene.default_contact_resistance_m2_k_w;
    let mut x = [
        init_h.max(1e-3).ln().clamp(lower[0], upper[0]),
        (init_rc / RC_UNIT).clamp(lower[1], upper[1]),
    ];
    let mut res = eval(x)?;
    let init_rmse = rmse(&res);
    let mut contact_r_determined = false;
    let mut damping = 1e-3;

    // Gauss-Newton with Levenberg-Marquardt damping; four iterations are typical.
    for _iter in 0..10 {
        let step = [0.05, 0.5];
        let mut jac = [Vec::new(), Vec::new()];
        for (k, col) in jac.iter_mut().enumerate() {
            let mut y = x;
            // Differentiate into the allowed range
            let d = if x[k] + step[k] <= upper[k] {
                step[k]
            } else {
                -step[k]
            };
            y[k] += d;
            *col = eval(y)?
                .iter()
                .zip(&res)
                .map(|(a, b)| (a - b) / d)
                .collect::<Vec<f64>>();
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
        let (hh, hr, rr) = (
            dot(&jac[0], &jac[0]),
            dot(&jac[0], &jac[1]),
            dot(&jac[1], &jac[1]),
        );
        let gradient = [dot(&jac[0], &res), dot(&jac[1], &res)];
        // Independent of h, and at least 0.02 K for a change of 10 mm2 K/W
        contact_r_determined = hr * hr < 0.9999 * hh * rr && rr > 0.02_f64.powi(2);

        let old = rmse(&res);
        let mut improved = false;
        for _ in 0..8 {
            let a = vec![
                vec![hh * (1.0 + damping) + 1e-12, hr],
                vec![hr, rr * (1.0 + damping) + 1e-12],
            ];
            let mut d = solve_small_linear(a, vec![-gradient[0], -gradient[1]]);
            if !contact_r_determined {
                d = vec![-gradient[0] / (hh * (1.0 + damping) + 1e-12), 0.0];
            }
            // At a bound that the step points out of, only the other unknown moves.
            if (x[1] <= lower[1] && d[1] < 0.0) || (x[1] >= upper[1] && d[1] > 0.0) {
                d = vec![-gradient[0] / (hh * (1.0 + damping) + 1e-12), 0.0];
            }
            let trial = [
                (x[0] + d[0].clamp(-1.5, 1.5)).clamp(lower[0], upper[0]),
                (x[1] + d[1]).clamp(lower[1], upper[1]),
            ];
            if (trial[0] - x[0]).abs() < 1e-5 && (trial[1] - x[1]).abs() < 1e-4 {
                break;
            }
            let r = eval(trial)?;
            if rmse(&r) < old {
                (x, res) = (trial, r);
                damping = (damping * 0.1).max(1e-9);
                improved = true;
                break;
            }
            damping *= 10.0;
        }
        if !improved || rmse(&res) < 1e-3 || old - rmse(&res) < 1e-4 * old {
            break;
        }
    }
    let best_rmse = rmse(&res);
    let (best_h, best_rc) = (x[0].exp(), x[1] * RC_UNIT);
    let residuals = measured
        .iter()
        .zip(&res)
        .map(|(m, e)| ProbeCalibrationResidual {
            name: m.name.clone(),
            measured_t_c: m.measured_t_c,
            simulated_t_c: m.measured_t_c + e,
            error_c: *e,
        })
        .collect();

    let mut summary_ko = format!(
        "역보정 완료 ({evals}회 해석): RMSE {:.2}°C → {:.2}°C | 보정 h={:.1} W/(m²·K), TIM R''_c={:.1} mm²·K/W",
        init_rmse,
        best_rmse,
        best_h,
        best_rc * 1e6
    );
    let mut summary_en = format!(
        "Calibration Complete ({evals} evals): RMSE {:.2}°C -> {:.2}°C | h={:.1} W/(m²·K), TIM={:.1} mm²·K/W",
        init_rmse,
        best_rmse,
        best_h,
        best_rc * 1e6
    );
    if !contact_r_determined {
        summary_ko.push_str(" | 주의: 이 측정점만으로는 TIM 저항을 h와 구분할 수 없습니다");
        summary_en.push_str(" | Note: these probes cannot tell the TIM resistance from h");
    }

    Ok(InverseCalibrationResult {
        initial_h_w_m2_k: init_h,
        initial_contact_r_m2_k_w: init_rc,
        fitted_h_w_m2_k: best_h,
        fitted_contact_r_m2_k_w: best_rc,
        initial_rmse_c: init_rmse,
        fitted_rmse_c: best_rmse,
        evaluations: evals,
        contact_r_determined,
        residuals,
        summary_ko,
        summary_en,
    })
}

// ============================================================================
// 3. Fan P-Q Curve Operating Point Matcher
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FanCurvePreset {
    Compact40mm,
    Server80mmHighStatic,
    Desktop120mmQuiet,
    IndustrialBlower,
}

impl FanCurvePreset {
    pub const ALL: [Self; 4] = [
        Self::Compact40mm,
        Self::Server80mmHighStatic,
        Self::Desktop120mmQuiet,
        Self::IndustrialBlower,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::Compact40mm => "40mm 소형 팬 (8 CFM / 45 Pa)",
            Self::Server80mmHighStatic => "80mm 서버 고풍압 팬 (48 CFM / 220 Pa)",
            Self::Desktop120mmQuiet => "120mm 저소음 팬 (62 CFM / 32 Pa)",
            Self::IndustrialBlower => "산업용 원심 블로워 (95 CFM / 480 Pa)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Compact40mm => "40mm Compact Fan (8 CFM / 45 Pa)",
            Self::Server80mmHighStatic => "80mm High-Static Server Fan (48 CFM / 220 Pa)",
            Self::Desktop120mmQuiet => "120mm Quiet Case Fan (62 CFM / 32 Pa)",
            Self::IndustrialBlower => "Industrial Centrifugal Blower (95 CFM / 480 Pa)",
        }
    }

    /// `(q_max_cfm, dp_max_pa, fan_area_m2, rated_electric_w)`
    pub fn specs(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Compact40mm => (8.0, 45.0, 0.0012, 1.2),
            Self::Server80mmHighStatic => (48.0, 220.0, 0.0046, 9.5),
            Self::Desktop120mmQuiet => (62.0, 32.0, 0.0105, 2.4),
            Self::IndustrialBlower => (95.0, 480.0, 0.0064, 28.0),
        }
    }

    /// Evaluates fan static pressure delivery `Delta P_fan(Q_cfm)` [Pa].
    pub fn static_pressure_pa(self, q_cfm: f64) -> f64 {
        let (q_max, dp_max, _, _) = self.specs();
        let x = (q_cfm / q_max).clamp(0.0, 1.0);
        // Realistic axial/blower P-Q curve with mild mid-flow inflection
        dp_max * (1.0 - 0.55 * x - 0.45 * x * x).max(0.0)
    }

    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "40" | "compact40mm" | "40mm" => Self::Compact40mm,
            "120" | "desktop120mmquiet" | "120mm" => Self::Desktop120mmQuiet,
            "blower" | "industrialblower" => Self::IndustrialBlower,
            _ => Self::Server80mmHighStatic,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FanOperatingPointResult {
    pub fan_name_ko: String,
    pub fan_name_en: String,
    pub operating_flow_cfm: f64,
    pub operating_flow_m3_s: f64,
    pub operating_velocity_m_s: f64,
    pub operating_dp_pa: f64,
    pub aerodynamic_power_w: f64,
    pub fan_electric_power_w: f64,
    /// `(q_cfm, dp_fan_pa, dp_sys_pa)` curve points for plotting the P-Q intersection.
    pub pq_curve: Vec<(f64, f64, f64)>,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Intersects a fan's P-Q curve with the pressure loss of the scene's flow channel.
///
/// The whole fan flow passes the duct cross-section that the channel model uses, so the returned
/// velocity can be entered as its inlet velocity. A liquid coolant is replaced by air.
pub fn solve_fan_operating_point(
    scene: &ThermalScene3D,
    fan: FanCurvePreset,
) -> anyhow::Result<FanOperatingPointResult> {
    const CFM_TO_M3_S: f64 = 0.000_471_947_443_2;
    let (q_max_cfm, _, _, elec_w) = fan.specs();
    let is_gas = state_pt(scene.cfd.fluid, scene.cfd.pressure_pa, scene.cfd.t_inlet_k)
        .is_ok_and(|s| s.rho_kg_m3 < 50.0);
    let fluid = if is_gas {
        scene.cfd.fluid
    } else {
        FluidKind::Air
    };
    let channel = ChannelImpedance::new(scene, fluid)?;
    let sys_dp = |q_cfm: f64| channel.pressure_drop_pa(q_cfm * CFM_TO_M3_S);

    // The fan curve falls and the system curve rises, so there is exactly one intersection.
    let mut lo = 0.0_f64;
    let mut hi = q_max_cfm;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if fan.static_pressure_pa(mid) > sys_dp(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let q_op_cfm = 0.5 * (lo + hi);
    let q_op_m3_s = q_op_cfm * CFM_TO_M3_S;
    let dp_op_pa = fan.static_pressure_pa(q_op_cfm);
    let v_op_m_s = q_op_m3_s / channel.frontal_area_m2();
    let aero_w = q_op_m3_s * dp_op_pa;

    let pq_curve = (0..=16)
        .map(|k| q_max_cfm * (k as f64 / 16.0))
        .map(|q| (q, fan.static_pressure_pa(q), sys_dp(q)))
        .collect();

    let summary_ko = format!(
        "팬 운전점 [{}]: Q={:.1} CFM | 채널 유속 {:.2} m/s | 정압 ΔP={:.1} Pa",
        fan.label_ko(),
        q_op_cfm,
        v_op_m_s,
        dp_op_pa
    );
    let summary_en = format!(
        "Fan Operating Point [{}]: Q={:.1} CFM | v={:.2} m/s | dP={:.1} Pa",
        fan.label_en(),
        q_op_cfm,
        v_op_m_s,
        dp_op_pa
    );

    Ok(FanOperatingPointResult {
        fan_name_ko: fan.label_ko().into(),
        fan_name_en: fan.label_en().into(),
        operating_flow_cfm: q_op_cfm,
        operating_flow_m3_s: q_op_m3_s,
        operating_velocity_m_s: v_op_m_s,
        operating_dp_pa: dp_op_pa,
        aerodynamic_power_w: aero_w,
        fan_electric_power_w: elec_w,
        pq_curve,
        summary_ko,
        summary_en,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh3d::ThermalPreset3D;

    #[test]
    fn foster_cauer_rc_extraction_and_spice_netlist_work() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let rc = extract_rc_thermal_network(&scene, 4).expect("RC extraction");
        assert!(!rc.foster_stages.is_empty());
        assert_eq!(rc.foster_stages.len(), rc.cauer_stages.len());
        assert!(rc.fit_rmse_c < 2.5, "RMSE too high: {}", rc.fit_rmse_c);
        assert!(rc.spice_netlist.contains(".SUBCKT"));
        assert!(rc.spice_netlist.contains("_FOSTER"));
        assert!(rc.spice_netlist.contains("_CAUER"));
    }

    #[test]
    fn inverse_calibration_recovers_convection_and_reduces_rmse() {
        let mut truth = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        truth.grid_resolution = 18;
        truth.h_conv_w_m2_k = 42.0;
        truth.default_contact_resistance_m2_k_w = 45e-6;
        let sol_truth = solve_thermal_3d(&truth).expect("truth solve");
        let measured: Vec<MeasuredProbePoint> = sol_truth
            .probe_readings
            .iter()
            .map(|p| MeasuredProbePoint {
                name: p.name.clone(),
                pos_m: p.pos_m,
                measured_t_c: p.t_c,
            })
            .collect();
        assert!(!measured.is_empty());

        let mut guess = truth.clone();
        guess.h_conv_w_m2_k = 18.0;
        guess.default_contact_resistance_m2_k_w = 0.0;
        let cal = calibrate_thermal_model(&guess, &measured, 18).expect("calibration");
        assert!(
            cal.fitted_rmse_c < cal.initial_rmse_c * 0.25,
            "Calibration did not converge: init={} fitted={}",
            cal.initial_rmse_c,
            cal.fitted_rmse_c
        );
    }

    #[test]
    fn fan_pq_operating_point_finds_exact_intersection() {
        let scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        let op = solve_fan_operating_point(&scene, FanCurvePreset::Server80mmHighStatic).unwrap();
        assert!(op.operating_flow_cfm > 1.0 && op.operating_flow_cfm < 48.0);
        assert!(op.operating_dp_pa > 0.5 && op.operating_dp_pa < 220.0);
        assert!(op.operating_velocity_m_s > 0.2);
    }

    fn stage(r: f64, tau: f64) -> RcThermalStage {
        RcThermalStage {
            stage: 0,
            r_k_w: r,
            c_j_k: tau / r,
            tau_s: tau,
        }
    }

    #[test]
    fn cauer_ladder_has_exactly_the_impedance_of_the_foster_chain() {
        let foster_z = |s: f64, f: &[RcThermalStage]| -> f64 {
            f.iter().map(|x| x.r_k_w / (1.0 + s * x.tau_s)).sum()
        };
        // Continued fraction, evaluated from the ambient end
        let cauer_z = |s: f64, c: &[RcThermalStage]| -> f64 {
            c.iter()
                .rev()
                .fold(0.0, |z, x| 1.0 / (s * x.c_j_k + 1.0 / (x.r_k_w + z)))
        };
        for foster in [
            vec![stage(0.4, 3.0)],
            vec![stage(0.1, 0.01), stage(0.5, 40.0)],
            vec![
                stage(0.03, 2e-4),
                stage(0.08, 0.02),
                stage(0.2, 1.5),
                stage(0.5, 60.0),
                stage(0.3, 900.0),
            ],
        ] {
            let cauer = foster_to_cauer(&foster);
            assert_eq!(cauer.len(), foster.len());
            assert!(
                cauer.iter().all(|c| c.r_k_w > 0.0 && c.c_j_k > 0.0),
                "{cauer:?}"
            );
            for e in -8..=8 {
                let s = 10f64.powf(e as f64 * 0.75);
                let (a, b) = (foster_z(s, &foster), cauer_z(s, &cauer));
                assert!((a / b - 1.0).abs() < 1e-9, "s={s}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn foster_fit_recovers_a_known_network() {
        let truth = [(0.05, 0.004), (0.2, 0.9), (0.6, 150.0)];
        let samples: Vec<(f64, f64)> = (0..60)
            .map(|i| 1e-4 * 1.3f64.powi(i))
            .map(|t| {
                (
                    t,
                    truth
                        .iter()
                        .map(|(r, tau)| r * (1.0 - (-t / tau).exp()))
                        .sum(),
                )
            })
            .collect();
        let fit = fit_foster(&samples, 0.85, 3);
        assert_eq!(fit.len(), 3);
        for (f, t) in fit.iter().zip(&truth) {
            assert!(
                (f.0 / t.0 - 1.0).abs() < 1e-3 && (f.1 / t.1 - 1.0).abs() < 1e-3,
                "{fit:?}"
            );
        }
    }

    #[test]
    fn rc_network_matches_steady_state_and_a_transient_solve() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.grid_resolution = 22;
        scene.enable_radiation = false;
        // Far below 1 W, where the power used to be replaced by 1 W
        scene
            .bodies
            .iter_mut()
            .for_each(|b| b.heat_power_w *= 0.005);
        let steady = solve_thermal_3d(&scene).unwrap();
        let rc = extract_rc_thermal_network(&scene, 4).unwrap();
        let total: f64 = scene.bodies.iter().map(|b| b.heat_power_w).sum();
        assert!((rc.power_step_w - total).abs() < 1e-12 && total < 1.0);
        let r = (steady.t_max_k - scene.coolant_reference_k()) / total;
        assert!(
            (rc.r_theta_total_k_w / r - 1.0).abs() < 0.01,
            "{} vs {r}",
            rc.r_theta_total_k_w
        );

        scene.transient_duration_s = 60.0;
        scene.transient_dt_s = 1.0;
        scene.initial_temperature_k = scene.t_ambient_k;
        let sol = solve_thermal_3d(&scene).unwrap();
        for f in sol.transient_frames.iter().filter(|f| f.time_s >= 1.0) {
            let z = (f.t_max_k - scene.t_ambient_k) / total;
            let fit: f64 = rc
                .foster_stages
                .iter()
                .map(|s| s.r_k_w * (1.0 - (-f.time_s / s.tau_s).exp()))
                .sum();
            assert!((fit - z).abs() < 0.03 * r, "t={}: {fit} vs {z}", f.time_s);
        }
    }

    #[test]
    fn spice_values_keep_their_digits_and_names_are_valid() {
        let f = [stage(2.5e-7, 1e-9)];
        let net = generate_spice_netlist("3D 방열판", &f, &foster_to_cauer(&f), 25.0);
        assert!(net.contains(".SUBCKT M_3D_FOSTER TJ TAMB"), "{net}");
        assert!(net.contains("R_F1 TJ TAMB 2.500000e-7"), "{net}");
        assert!(
            generate_spice_netlist("방열판", &f, &f, 25.0).contains(".SUBCKT KTHERMO_MODEL_CAUER")
        );
    }

    #[test]
    fn calibration_recovers_the_true_parameters() {
        let mut truth = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        truth.cfd.enabled = false;
        truth.h_conv_w_m2_k = 42.0;
        truth.default_contact_resistance_m2_k_w = 45e-6;
        truth.grid_resolution = 18;
        let sol = solve_thermal_3d(&truth).unwrap();
        let probe = |b: usize| {
            let (lo, hi) = truth.bodies[b].mesh.bounds();
            let pos_m = std::array::from_fn(|a| lo[a] + 0.2 * (hi[a] - lo[a]));
            sample_solution_at_point(&sol, pos_m).map(|t| MeasuredProbePoint {
                name: format!("P{b}"),
                pos_m,
                measured_t_c: t - 273.15,
            })
        };
        let measured: Vec<_> = (0..truth.bodies.len()).filter_map(probe).collect();
        assert!(measured.len() >= 2);
        let mut guess = truth.clone();
        guess.h_conv_w_m2_k = 12.0;
        guess.default_contact_resistance_m2_k_w = 0.0;
        let cal = calibrate_thermal_model(&guess, &measured, 18).unwrap();
        assert!(cal.contact_r_determined);
        assert!(
            (cal.fitted_h_w_m2_k / 42.0 - 1.0).abs() < 0.01,
            "{}",
            cal.summary_en
        );
        assert!(
            (cal.fitted_contact_r_m2_k_w / 45e-6 - 1.0).abs() < 0.02,
            "{}",
            cal.summary_en
        );
        assert!(cal.evaluations <= 25, "{}", cal.evaluations);

        // One probe cannot determine two unknowns, and a probe in the air is refused.
        let one = calibrate_thermal_model(&guess, &measured[..1], 18).unwrap();
        assert!(!one.contact_r_determined && one.fitted_rmse_c < 0.05);
        let mut air = measured[..1].to_vec();
        air[0].pos_m = [1.0, 1.0, 1.0];
        assert!(calibrate_thermal_model(&guess, &air, 18).is_err());
        assert!(parse_measured_probes_csv("name,x,y,z,t\nA,1,2,3,NaN\nB,1,2,3,40\n").len() == 1);
    }

    #[test]
    fn fan_velocity_reproduces_flow_and_pressure_in_the_channel_model() {
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::CpuFinnedHeatsink);
        scene.cfd.enabled = true;
        // Without heating the air keeps its inlet density, as the fan matching assumes
        scene.bodies.iter_mut().for_each(|b| b.heat_power_w = 0.0);
        for fan in FanCurvePreset::ALL {
            let op = solve_fan_operating_point(&scene, fan).unwrap();
            scene.cfd.inlet_velocity_m_s = op.operating_velocity_m_s;
            let cfd = solve_thermal_3d(&scene).unwrap().cfd_result.unwrap();
            let q = cfd.volume_flow_m3_s / op.operating_flow_m3_s;
            let dp = cfd.pressure_drop_pa / op.operating_dp_pa;
            assert!(
                (q - 1.0).abs() < 1e-3 && (dp - 1.0).abs() < 1e-2,
                "{fan:?}: {q} {dp}"
            );
        }
    }
}
