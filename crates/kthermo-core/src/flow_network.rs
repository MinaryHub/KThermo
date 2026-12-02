//! 1D Parallel Cooling Manifold & Multi-Branch Hydraulic-Thermal Flow Network Solver
//! (EV battery cold-plates, multi-channel liquid cooling loops, parallel server manifolds).

use serde::{Deserialize, Serialize};

use crate::fluids::{state_pt, FluidKind};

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
    pub summary_ko: String,
    pub summary_en: String,
}

/// Computes Darcy-Weisbach friction factor + minor-loss pressure drop for one branch at mass flow `m_dot` [kg/s].
fn branch_dp(b: &CoolingBranchSpec, m_dot: f64, rho: f64, mu: f64) -> (f64, f64, f64, f64) {
    let d = b.diameter_m.max(1e-4);
    let area = 0.25 * std::f64::consts::PI * d * d;
    let vel = (m_dot / (rho * area)).max(1e-6);
    let re = (rho * vel * d / mu.max(1e-7)).max(1.0);
    let f = if re < 2300.0 {
        64.0 / re
    } else {
        // Petukhov / Colebrook smooth-pipe correlation
        (0.790 * re.ln() - 1.64).powi(-2).clamp(0.008, 0.1)
    };
    let dp = (f * (b.length_m / d) + b.minor_loss_k.max(0.0)) * 0.5 * rho * vel * vel;
    (dp, vel, re, f)
}

/// Solves for the mass flow `m_dot` in a single branch given a target manifold pressure drop `dp_target` [Pa].
fn solve_branch_flow_for_dp(b: &CoolingBranchSpec, dp_target: f64, rho: f64, mu: f64) -> f64 {
    if dp_target <= 1e-6 {
        return 0.0;
    }
    let mut lo = 1e-7_f64;
    let mut hi = 5.0_f64;
    while branch_dp(b, hi, rho, mu).0 < dp_target && hi < 500.0 {
        hi *= 2.0;
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if branch_dp(b, mid, rho, mu).0 < dp_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Solves a parallel multi-branch cooling network given total mass flow `total_mass_flow_kg_s` [kg/s],
/// balancing Darcy-Weisbach pressure drop equally across all parallel branches.
pub fn solve_parallel_flow_network(
    fluid: FluidKind,
    t_inlet_k: f64,
    total_mass_flow_kg_s: f64,
    branches: &[CoolingBranchSpec],
) -> anyhow::Result<ParallelFlowNetworkResult> {
    if branches.is_empty() {
        anyhow::bail!("병렬 유로 네트워크에 최소 1개 이상의 분기 채널이 필요합니다");
    }
    let m_total = total_mass_flow_kg_s.max(1e-5);
    let st = state_pt(fluid, 200_000.0, t_inlet_k)?;
    let rho = st.rho_kg_m3.max(0.1);
    let mu = st.mu_pa_s.max(1e-6);
    let cp = st.cp_j_kg_k.max(200.0);
    let k_f = st.k_w_m_k.max(0.01);
    let pr = (cp * mu / k_f).clamp(0.5, 500.0);

    // Outer bisection over common manifold Delta P so that sum_i m_dot_i(dP) == m_total
    let mut dp_lo = 1e-3_f64;
    let mut dp_hi = 10_000.0_f64;
    loop {
        let sum_hi: f64 = branches
            .iter()
            .map(|b| solve_branch_flow_for_dp(b, dp_hi, rho, mu))
            .sum();
        if sum_hi >= m_total || dp_hi > 1e7 {
            break;
        }
        dp_hi *= 2.5;
    }
    for _ in 0..48 {
        let mid = 0.5 * (dp_lo + dp_hi);
        let sum_m: f64 = branches
            .iter()
            .map(|b| solve_branch_flow_for_dp(b, mid, rho, mu))
            .sum();
        if sum_m < m_total {
            dp_lo = mid;
        } else {
            dp_hi = mid;
        }
    }
    let dp_common = 0.5 * (dp_lo + dp_hi);

    let mut out_branches = Vec::with_capacity(branches.len());
    let mut m_min = f64::INFINITY;
    let mut m_max = 0.0_f64;
    let mut h_out_weighted = 0.0;
    let mut m_actual_sum = 0.0;

    for b in branches {
        let m_i = solve_branch_flow_for_dp(b, dp_common, rho, mu);
        let (dp_i, vel, re, f) = branch_dp(b, m_i, rho, mu);
        let nu = if re < 2300.0 {
            4.36
        } else {
            // Gnielinski correlation
            let num = (f / 8.0) * (re - 1000.0) * pr;
            let den = 1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0);
            (num / den.max(0.1)).max(4.36)
        };
        let h_conv = nu * k_f / b.diameter_m.max(1e-4);
        let dt_c = b.heat_load_w / (m_i * cp).max(1e-6);
        let t_out_c = (t_inlet_k - 273.15) + dt_c;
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
            h_conv_w_m2_k: h_conv,
            t_outlet_c: t_out_c,
        });
    }

    let m_avg = (m_actual_sum / branches.len() as f64).max(1e-9);
    let maldist_pct = ((m_max - m_min) / m_avg) * 100.0;
    let mixed_t_out_c = h_out_weighted / m_actual_sum.max(1e-9);
    let vol_lpm = (m_actual_sum / rho) * 60_000.0;
    let pump_w = (m_actual_sum / rho) * dp_common;

    let summary_ko = format!(
        "병렬 유로 네트워크 ({}분기, {}): 매니폴드 ΔP={:.0} Pa | 유량 편차 {:.1}% | 혼합 출구온도 {:.1}°C",
        branches.len(),
        fluid.label_ko(),
        dp_common,
        maldist_pct,
        mixed_t_out_c
    );
    let summary_en = format!(
        "Parallel Flow Network ({} branches, {}): dP={:.0} Pa | Maldistribution {:.1}% | T_out={:.1}°C",
        branches.len(),
        fluid.label_en(),
        dp_common,
        maldist_pct,
        mixed_t_out_c
    );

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
}
