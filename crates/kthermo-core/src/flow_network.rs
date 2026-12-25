//! 1D Parallel Cooling Manifold & Multi-Branch Hydraulic-Thermal Flow Network Solver
//! (EV battery cold-plates, multi-channel liquid cooling loops, parallel server manifolds).

use serde::{Deserialize, Serialize};

use crate::fluids::{saturation_temperature, state_pt, FluidKind, Phase};

/// Specification of a single cooling channel branch inside a parallel manifold network.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoolingBranchSpec {
    pub name: String,
    /// Hydraulic diameter `D_h` [m].
    pub diameter_m: f64,
    /// Flow channel length `L` [m].
    pub length_m: f64,
    /// Local minor loss coefficient sum `K_minor` (elbows, entrance/exit contractions).
    pub minor_loss_k: f64,
    /// Applied heat load absorbed along this branch `Q_branch` [W].
    pub heat_load_w: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoolingBranchResult {
    pub name: String,
    pub mass_flow_kg_s: f64,
    pub volume_flow_lpm: f64,
    pub velocity_m_s: f64,
    pub reynolds: f64,
    pub friction_factor: f64,
    pub pressure_drop_pa: f64,
    pub h_conv_w_m2_k: f64,
    pub t_outlet_c: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParallelFlowNetworkResult {
    pub fluid_name: String,
    pub t_inlet_c: f64,
    pub total_mass_flow_kg_s: f64,
    pub total_volume_flow_lpm: f64,
    pub manifold_dp_pa: f64,
    pub pumping_power_w: f64,
    /// Percentage deviation between max and min branch flow rate relative to average flow.
    pub flow_maldistribution_pct: f64,
    pub mixed_outlet_temp_c: f64,
    pub branches: Vec<CoolingBranchResult>,
    /// Operating conditions outside the single-phase liquid model, e.g. boiling (Korean / English).
    #[serde(default)]
    pub warnings_ko: Vec<String>,
    #[serde(default)]
    pub warnings_en: Vec<String>,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Coolant loop pressure used for the property evaluation [Pa].
const P_COOLANT_PA: f64 = 200_000.0;
const RE_LAMINAR: f64 = 2300.0;
const RE_TURBULENT: f64 = 4000.0;

/// Bulk coolant properties shared by all branches.
#[derive(Clone, Copy)]
struct Coolant {
    rho: f64,
    mu: f64,
    cp: f64,
    k: f64,
}

/// Blends a laminar and a turbulent value linearly over `2300 < Re < 4000` (Gnielinski 2013). A jump at
/// Re = 2300 would leave a band of pressure drops that no flow rate can produce.
fn blend_transition(re: f64, laminar: impl Fn(f64) -> f64, turbulent: impl Fn(f64) -> f64) -> f64 {
    if re <= RE_LAMINAR {
        laminar(re)
    } else if re >= RE_TURBULENT {
        turbulent(re)
    } else {
        let g = (re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR);
        (1.0 - g) * laminar(RE_LAMINAR) + g * turbulent(RE_TURBULENT)
    }
}

/// Darcy friction factor of a smooth circular tube: `64/Re`, Konakov above Re = 4000 (the form the
/// VDI Heat Atlas pairs with the Gnielinski equation).
fn friction_factor(re: f64) -> f64 {
    blend_transition(re, |re| 64.0 / re, |re| (1.8 * re.log10() - 1.5).powi(-2))
}

/// Mean Nusselt number of a uniformly heated tube including the thermal entrance: VDI Heat Atlas G1
/// (laminar, `4.36` when fully developed) and Gnielinski with the entrance term (turbulent).
fn tube_nusselt(re: f64, pr: f64, d_over_l: f64) -> f64 {
    let laminar = |re: f64| {
        let entrance = (1.953 * (re * pr * d_over_l).cbrt() - 0.6).max(0.0);
        (4.364_f64.powi(3) + 0.6_f64.powi(3) + entrance.powi(3)).cbrt()
    };
    let turbulent = |re: f64| {
        let f8 = friction_factor(re) / 8.0;
        f8 * (re - 1000.0) * pr / (1.0 + 12.7 * f8.sqrt() * (pr.powf(2.0 / 3.0) - 1.0))
            * (1.0 + d_over_l.powf(2.0 / 3.0))
    };
    blend_transition(re, laminar, turbulent)
}

/// Friction + minor-loss pressure drop for one branch at mass flow `m_dot` [kg/s]: `(ΔP, V, Re, f)`.
fn branch_dp(b: &CoolingBranchSpec, m_dot: f64, c: &Coolant) -> (f64, f64, f64, f64) {
    let d = b.diameter_m;
    let vel = m_dot / (c.rho * 0.25 * std::f64::consts::PI * d * d);
    let re = c.rho * vel * d / c.mu;
    let f = friction_factor(re);
    let dp = (f * (b.length_m / d) + b.minor_loss_k) * 0.5 * c.rho * vel * vel;
    (dp, vel, re, f)
}

/// Root of an increasing function on `lo..=hi` (both positive), by the Illinois variant of regula falsi
/// in `ln x` — pressure drop is close to a power law of the flow, i.e. nearly straight in log space.
fn solve_increasing(lo: f64, hi: f64, ln_f: impl Fn(f64) -> f64) -> f64 {
    let (mut a, mut b) = (lo.ln(), hi.ln());
    let (mut fa, mut fb) = (ln_f(lo), ln_f(hi));
    if fa >= 0.0 {
        return lo;
    }
    if fb <= 0.0 {
        return hi;
    }
    for _ in 0..200 {
        let x = (a * fb - b * fa) / (fb - fa);
        let fx = ln_f(x.exp());
        if fx.abs() < 1e-14 || b - a < 1e-14 {
            return x.exp();
        }
        if fx > 0.0 {
            (b, fb) = (x, fx);
            fa *= 0.5;
        } else {
            (a, fa) = (x, fx);
            fb *= 0.5;
        }
    }
    (0.5 * (a + b)).exp()
}

/// Solves for the mass flow `m_dot` in a single branch given a target manifold pressure drop `dp_target` [Pa].
fn solve_branch_flow_for_dp(
    b: &CoolingBranchSpec,
    dp_target: f64,
    m_guess: f64,
    c: &Coolant,
) -> f64 {
    let dp = |m: f64| branch_dp(b, m, c).0;
    let (mut lo, mut hi) = (m_guess, m_guess);
    while dp(lo) > dp_target {
        lo *= 0.25;
    }
    while dp(hi) < dp_target {
        hi *= 4.0;
    }
    solve_increasing(lo, hi, |m| (dp(m) / dp_target).ln())
}

/// Distributes `m_total` over the branches so that all have the same pressure drop; returns that drop.
fn balance_branches(branches: &[CoolingBranchSpec], m_total: f64, c: &Coolant) -> (f64, Vec<f64>) {
    // Some branch carries at least and some at most the average flow, which brackets the common ΔP.
    let m_avg = m_total / branches.len() as f64;
    let dps = branches.iter().map(|b| branch_dp(b, m_avg, c).0);
    let (dp_lo, dp_hi) = dps.fold((f64::INFINITY, 0.0_f64), |(lo, hi), dp| {
        (lo.min(dp), hi.max(dp))
    });
    let flows = |dp: f64| -> Vec<f64> {
        branches
            .iter()
            .map(|b| solve_branch_flow_for_dp(b, dp, m_avg, c))
            .collect()
    };
    let dp = solve_increasing(dp_lo, dp_hi, |dp| {
        (flows(dp).iter().sum::<f64>() / m_total).ln()
    });
    (dp, flows(dp))
}

/// Solves a parallel multi-branch cooling network given total mass flow `total_mass_flow_kg_s` [kg/s],
/// balancing Darcy-Weisbach pressure drop equally across all parallel branches.
///
/// Properties are taken at 200 kPa and the mean bulk temperature of the network. Non-positive flow or
/// geometry is an error.
pub fn solve_parallel_flow_network(
    fluid: FluidKind,
    t_inlet_k: f64,
    total_mass_flow_kg_s: f64,
    branches: &[CoolingBranchSpec],
) -> anyhow::Result<ParallelFlowNetworkResult> {
    if branches.is_empty() {
        anyhow::bail!("병렬 유로 네트워크에 최소 1개 이상의 분기 채널이 필요합니다");
    }
    if !(total_mass_flow_kg_s.is_finite() && total_mass_flow_kg_s > 0.0) {
        anyhow::bail!(
            "총 유량은 0보다 커야 합니다: {total_mass_flow_kg_s} kg/s (total mass flow must be positive)"
        );
    }
    for b in branches {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !(positive(b.diameter_m) && positive(b.length_m)) {
            anyhow::bail!(
                "분기 '{}'의 직경·길이는 0보다 커야 합니다: D = {} m, L = {} m (diameter and length must be positive)",
                b.name,
                b.diameter_m,
                b.length_m
            );
        }
        if !(b.minor_loss_k.is_finite() && b.minor_loss_k >= 0.0 && b.heat_load_w.is_finite()) {
            anyhow::bail!(
                "분기 '{}'의 국부손실계수 또는 열부하가 올바르지 않습니다: K = {}, Q = {} W (invalid minor-loss coefficient or heat load)",
                b.name,
                b.minor_loss_k,
                b.heat_load_w
            );
        }
    }
    let m_total = total_mass_flow_kg_s;
    let inlet = state_pt(fluid, P_COOLANT_PA, t_inlet_k)?;
    let t_boil = saturation_temperature(fluid, P_COOLANT_PA).ok();
    let is_liquid = inlet.phase == Phase::SubcooledLiquid;

    // Properties at the mean bulk temperature: viscosity of water drops by a third over 20 K.
    let q_total: f64 = branches.iter().map(|b| b.heat_load_w).sum();
    let (t_lo, t_hi) = match t_boil {
        Some(t) if is_liquid => (fluid.spec().t_min_k, t - 0.01),
        Some(t) => (t + 0.01, fluid.spec().t_max_k),
        None => (fluid.spec().t_min_k, fluid.spec().t_max_k),
    };
    let mut st = inlet;
    for _ in 0..4 {
        let t_mean = t_inlet_k + 0.5 * q_total / (m_total * st.cp_j_kg_k);
        st = state_pt(fluid, P_COOLANT_PA, t_mean.clamp(t_lo, t_hi))?;
    }
    let coolant = Coolant {
        rho: st.rho_kg_m3,
        mu: st.mu_pa_s,
        cp: st.cp_j_kg_k,
        k: st.k_w_m_k,
    };
    let (rho, cp) = (coolant.rho, coolant.cp);
    let (dp_common, flows) = balance_branches(branches, m_total, &coolant);

    let mut out_branches = Vec::with_capacity(branches.len());
    let mut m_min = f64::INFINITY;
    let mut m_max = 0.0_f64;
    let mut h_out_weighted = 0.0;
    let mut m_actual_sum = 0.0;
    let mut boiling = Vec::new();

    for (b, m_i) in branches.iter().zip(flows) {
        let (dp_i, vel, re, f) = branch_dp(b, m_i, &coolant);
        let nu = tube_nusselt(re, st.prandtl, b.diameter_m / b.length_m);
        let t_out_k = t_inlet_k + b.heat_load_w / (m_i * cp);
        let t_out_c = t_out_k - 273.15;
        if is_liquid && t_boil.is_some_and(|t| t_out_k > t) {
            boiling.push(b.name.clone());
        }
        m_min = m_min.min(m_i);
        m_max = m_max.max(m_i);
        m_actual_sum += m_i;
        h_out_weighted += m_i * t_out_c;

        out_branches.push(CoolingBranchResult {
            name: b.name.clone(),
            mass_flow_kg_s: m_i,
            volume_flow_lpm: (m_i / rho) * 60_000.0,
            velocity_m_s: vel,
            reynolds: re,
            friction_factor: f,
            pressure_drop_pa: dp_i,
            h_conv_w_m2_k: nu * coolant.k / b.diameter_m,
            t_outlet_c: t_out_c,
        });
    }

    let m_avg = m_actual_sum / branches.len() as f64;
    let maldist_pct = ((m_max - m_min) / m_avg) * 100.0;
    let mixed_t_out_c = h_out_weighted / m_actual_sum;
    let vol_lpm = (m_actual_sum / rho) * 60_000.0;
    let pump_w = (m_actual_sum / rho) * dp_common;

    let (mut warnings_ko, mut warnings_en) = (Vec::new(), Vec::new());
    if !boiling.is_empty() {
        let t = t_boil.unwrap_or(f64::NAN) - 273.15;
        let names = boiling.join(", ");
        warnings_ko.push(format!(
            "비등 발생: {names} 출구가 포화온도 {t:.0}°C를 초과 (단상 모델 범위 밖, 유량을 늘리세요)"
        ));
        warnings_en.push(format!(
            "Boiling: {names} outlet above the {t:.0}°C saturation temperature (single-phase model invalid)"
        ));
    }
    if !is_liquid && t_boil.is_some() {
        warnings_ko.push("200 kPa에서 냉각수가 기체 상태로 유입됩니다".into());
        warnings_en.push("The coolant enters as vapor at 200 kPa".into());
    }
    let note = |w: &[String]| w.iter().map(|w| format!(" | ⚠ {w}")).collect::<String>();

    let mut summary_ko = format!(
        "병렬 유로 네트워크 ({}분기, {}): 매니폴드 ΔP={:.0} Pa | 유량 편차 {:.1}% | 혼합 출구온도 {:.1}°C",
        branches.len(),
        fluid.label_ko(),
        dp_common,
        maldist_pct,
        mixed_t_out_c
    );
    let mut summary_en = format!(
        "Parallel Flow Network ({} branches, {}): dP={:.0} Pa | Maldistribution {:.1}% | T_out={:.1}°C",
        branches.len(),
        fluid.label_en(),
        dp_common,
        maldist_pct,
        mixed_t_out_c
    );

    summary_ko += &note(&warnings_ko);
    summary_en += &note(&warnings_en);

    Ok(ParallelFlowNetworkResult {
        fluid_name: fluid.label_en().into(),
        t_inlet_c: t_inlet_k - 273.15,
        total_mass_flow_kg_s: m_actual_sum,
        total_volume_flow_lpm: vol_lpm,
        manifold_dp_pa: dp_common,
        pumping_power_w: pump_w,
        flow_maldistribution_pct: maldist_pct,
        mixed_outlet_temp_c: mixed_t_out_c,
        branches: out_branches,
        warnings_ko,
        warnings_en,
        summary_ko,
        summary_en,
    })
}

/// Default 4-channel EV battery cold-plate parallel manifold preset.
pub fn default_ev_manifold_branches() -> Vec<CoolingBranchSpec> {
    vec![
        CoolingBranchSpec {
            name: "Ch1_InletSide".into(),
            diameter_m: 0.006,
            length_m: 0.28,
            minor_loss_k: 1.4,
            heat_load_w: 120.0,
        },
        CoolingBranchSpec {
            name: "Ch2_CenterA".into(),
            diameter_m: 0.006,
            length_m: 0.34,
            minor_loss_k: 1.8,
            heat_load_w: 160.0,
        },
        CoolingBranchSpec {
            name: "Ch3_CenterB".into(),
            diameter_m: 0.006,
            length_m: 0.38,
            minor_loss_k: 2.0,
            heat_load_w: 160.0,
        },
        CoolingBranchSpec {
            name: "Ch4_FarEnd".into(),
            diameter_m: 0.0055,
            length_m: 0.44,
            minor_loss_k: 2.4,
            heat_load_w: 120.0,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_flow_network_balances_pressure_drop_and_conserves_mass() {
        let branches = default_ev_manifold_branches();
        let res = solve_parallel_flow_network(FluidKind::Water, 295.15, 0.08, &branches)
            .expect("flow network");
        assert!((res.total_mass_flow_kg_s - 0.08).abs() < 1e-4);
        // Shorter/wider Ch1 must get more flow than longer/narrower Ch4
        assert!(res.branches[0].mass_flow_kg_s > res.branches[3].mass_flow_kg_s);
        // All branches share equal manifold pressure drop
        for b in &res.branches {
            assert!((b.pressure_drop_pa - res.manifold_dp_pa).abs() < 1.0);
        }
        assert!(res.mixed_outlet_temp_c > res.t_inlet_c);
    }

    fn tube(name: &str, diameter_m: f64, length_m: f64, minor_loss_k: f64) -> CoolingBranchSpec {
        CoolingBranchSpec {
            name: name.into(),
            diameter_m,
            length_m,
            minor_loss_k,
            heat_load_w: 50.0,
        }
    }

    /// Mass is conserved and every branch sees the manifold ΔP from creeping to fully turbulent flow,
    /// in particular while some branch crosses Re = 2300.
    #[test]
    fn mass_and_pressure_balance_hold_at_every_flow_rate() {
        let branches = default_ev_manifold_branches();
        let mut prev_dp = 0.0;
        for i in 0..120 {
            let m = 1.0e-6 * 10.0_f64.powf(i as f64 / 119.0 * 7.5);
            let mut cold = branches.clone();
            cold.iter_mut().for_each(|b| b.heat_load_w = 0.0);
            let res = solve_parallel_flow_network(FluidKind::Water, 295.15, m, &cold).unwrap();
            let sum: f64 = res.branches.iter().map(|b| b.mass_flow_kg_s).sum();
            assert!((sum / m - 1.0).abs() < 1e-9, "m {m}: branches carry {sum}");
            for b in &res.branches {
                assert!(
                    (b.pressure_drop_pa / res.manifold_dp_pa - 1.0).abs() < 1e-9,
                    "m {m}: {} drops {} of {} Pa at Re {:.0}",
                    b.name,
                    b.pressure_drop_pa,
                    res.manifold_dp_pa,
                    b.reynolds
                );
            }
            assert!(res.manifold_dp_pa > prev_dp);
            prev_dp = res.manifold_dp_pa;
        }
    }

    /// Hagen-Poiseuille: parallel laminar tubes share the flow as D⁴/L.
    #[test]
    fn laminar_split_follows_hagen_poiseuille() {
        let branches = [tube("a", 0.004, 1.0, 0.0), tube("b", 0.002, 0.5, 0.0)];
        let res = solve_parallel_flow_network(FluidKind::Water, 293.15, 1.0e-3, &branches).unwrap();
        let ratio = res.branches[0].mass_flow_kg_s / res.branches[1].mass_flow_kg_s;
        assert!((ratio - 8.0).abs() < 1e-6, "{ratio}");
        let water = state_pt(
            FluidKind::Water,
            P_COOLANT_PA,
            293.15 + 100.0 / (2.0 * 1.0e-3 * 4184.0),
        )
        .unwrap();
        let volume_flow = res.branches[0].mass_flow_kg_s / water.rho_kg_m3;
        let dp = 128.0 * water.mu_pa_s * volume_flow / (std::f64::consts::PI * 0.004_f64.powi(4));
        assert!(
            (res.manifold_dp_pa / dp - 1.0).abs() < 1e-3,
            "{} vs {dp}",
            res.manifold_dp_pa
        );
    }

    /// Smooth-pipe friction against the implicit Prandtl-Kármán law `1/√f = 2 log₁₀(Re √f) - 0.8`.
    #[test]
    fn friction_and_nusselt_match_reference_correlations() {
        for re in [4.0e3, 1.0e4, 1.0e5, 1.0e6, 5.0e6] {
            let mut f: f64 = 0.02;
            for _ in 0..60 {
                f = (2.0 * (re * f.sqrt()).log10() - 0.8).powi(-2);
            }
            let got = friction_factor(re);
            assert!((got / f - 1.0).abs() < 0.03, "Re {re}: {got} vs {f}");
        }
        for re in [2299.0, 3999.0] {
            assert!((friction_factor(re) / friction_factor(re + 2.0) - 1.0).abs() < 2e-3);
            assert!(
                (tube_nusselt(re, 6.0, 0.02) / tube_nusselt(re + 2.0, 6.0, 0.02) - 1.0).abs()
                    < 5e-3
            );
        }
        assert!((tube_nusselt(100.0, 1.0, 1e-9) - 4.364).abs() < 0.005);
        // Length-averaged Graetz series for uniform heat flux, x* = (L/D)/(Re Pr) (own numerical
        // solution; eigenvalues 25.68, 83.86, 174.2 as tabulated by Kays).
        for (x_star, nu) in [(0.001, 18.912), (0.01, 8.896), (0.05, 5.748), (0.2, 4.724)] {
            let got = tube_nusselt(1000.0, 1.0, 1.0 / (1000.0 * x_star));
            assert!((got / nu - 1.0).abs() < 0.01, "x* {x_star}: {got} vs {nu}");
        }
    }

    #[test]
    fn invalid_network_input_is_rejected_and_boiling_is_flagged() {
        let good = default_ev_manifold_branches();
        let solve = |m: f64, b: &[CoolingBranchSpec]| {
            solve_parallel_flow_network(FluidKind::Water, 295.15, m, b)
        };
        for m in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(solve(m, &good).is_err(), "total flow {m}");
        }
        for (d, l, k) in [(0.0, 0.3, 1.0), (0.006, -0.3, 1.0), (0.006, 0.3, f64::NAN)] {
            assert!(solve(0.08, &[tube("bad", d, l, k)]).is_err(), "{d} {l} {k}");
        }
        assert!(solve(0.08, &good).unwrap().warnings_en.is_empty());
        let mut hot = good.clone();
        hot[3].heat_load_w = 20_000.0;
        let res = solve(0.08, &hot).unwrap();
        assert!(
            res.warnings_en[0].contains("Ch4_FarEnd"),
            "{:?}",
            res.warnings_en
        );
        assert!(res.summary_ko.contains("비등"));
    }
}
