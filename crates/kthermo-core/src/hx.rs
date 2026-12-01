//! Heat Exchanger Designer (`\varepsilon`-NTU & LMTD) and Parametric Finned Heatsink Optimizer.

use serde::{Deserialize, Serialize};

use crate::fluids::{estimate_convection_h, FluidKind};
use crate::materials::{SolidMaterial, SolidMaterialId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HxFlowArrangement {
    CounterFlow,
    ParallelFlow,
    ShellAndTube1_2,
    CrossFlowUnmixed,
}

impl HxFlowArrangement {
    pub const ALL: [HxFlowArrangement; 4] = [
        HxFlowArrangement::CounterFlow,
        HxFlowArrangement::ParallelFlow,
        HxFlowArrangement::ShellAndTube1_2,
        HxFlowArrangement::CrossFlowUnmixed,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::CounterFlow => "대향류 (Counter-Flow)",
            Self::ParallelFlow => "평행류 (Parallel-Flow)",
            Self::ShellAndTube1_2 => "셸앤튜브 1-2패스 (Shell & Tube)",
            Self::CrossFlowUnmixed => "직교류 비혼합 (Cross-Flow)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::CounterFlow => "Counter-Flow",
            Self::ParallelFlow => "Parallel-Flow",
            Self::ShellAndTube1_2 => "Shell & Tube (1-2 Pass)",
            Self::CrossFlowUnmixed => "Cross-Flow (Both Unmixed)",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatExchangerSpec {
    pub arrangement: HxFlowArrangement,
    pub t_hot_in_k: f64,
    pub m_dot_hot_kg_s: f64,
    pub cp_hot_j_kg_k: f64,
    pub t_cold_in_k: f64,
    pub m_dot_cold_kg_s: f64,
    pub cp_cold_j_kg_k: f64,
    /// Overall heat transfer coefficient `U` [W/(m^2·K)].
    pub u_overall_w_m2_k: f64,
    /// Heat transfer surface area `A` [m^2].
    pub area_m2: f64,
}

impl Default for HeatExchangerSpec {
    fn default() -> Self {
        Self {
            arrangement: HxFlowArrangement::CounterFlow,
            t_hot_in_k: 363.15, // 90 °C
            m_dot_hot_kg_s: 1.2,
            cp_hot_j_kg_k: 4184.0,
            t_cold_in_k: 293.15, // 20 °C
            m_dot_cold_kg_s: 1.5,
            cp_cold_j_kg_k: 4184.0,
            u_overall_w_m2_k: 850.0,
            area_m2: 8.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatExchangerResult {
    pub effectiveness: f64,
    pub ntu: f64,
    pub capacity_ratio_cr: f64,
    pub q_dot_w: f64,
    pub q_max_w: f64,
    pub t_hot_out_k: f64,
    pub t_cold_out_k: f64,
    pub lmtd_k: f64,
    pub pinch_dt_k: f64,
}

/// Solves a heat exchanger rating problem via exact `\varepsilon`-NTU relations.
pub fn solve_heat_exchanger(spec: &HeatExchangerSpec) -> HeatExchangerResult {
    let c_hot = (spec.m_dot_hot_kg_s * spec.cp_hot_j_kg_k).max(1e-3);
    let c_cold = (spec.m_dot_cold_kg_s * spec.cp_cold_j_kg_k).max(1e-3);
    let c_min = c_hot.min(c_cold);
    let c_max = c_hot.max(c_cold);
    let cr = (c_min / c_max).clamp(0.0, 1.0);
    let ua = (spec.u_overall_w_m2_k * spec.area_m2).max(0.0);
    let ntu = ua / c_min;

    let eps = if ntu <= 1e-9 {
        0.0
    } else if cr < 1e-6 {
        1.0 - (-ntu).exp()
    } else {
        match spec.arrangement {
            HxFlowArrangement::CounterFlow => {
                if (1.0 - cr).abs() < 1e-5 {
                    ntu / (1.0 + ntu)
                } else {
                    let e = (-ntu * (1.0 - cr)).exp();
                    (1.0 - e) / (1.0 - cr * e)
                }
            }
            HxFlowArrangement::ParallelFlow => (1.0 - (-ntu * (1.0 + cr)).exp()) / (1.0 + cr),
            HxFlowArrangement::ShellAndTube1_2 => {
                let s = (1.0 + cr * cr).sqrt();
                let e = (-ntu * s).exp();
                2.0 / (1.0 + cr + s * (1.0 + e) / (1.0 - e).max(1e-12))
            }
            HxFlowArrangement::CrossFlowUnmixed => {
                // Kays & London correlation for unmixed-unmixed crossflow
                let n22 = ntu.powf(0.22);
                1.0 - ((1.0 / cr) * n22 * ((-cr * ntu.powf(0.78)).exp() - 1.0)).exp()
            }
        }
    }
    .clamp(0.0, 0.9999);

    let q_max = c_min * (spec.t_hot_in_k - spec.t_cold_in_k);
    let q_dot = eps * q_max;
    let t_hot_out = spec.t_hot_in_k - q_dot / c_hot;
    let t_cold_out = spec.t_cold_in_k + q_dot / c_cold;

    let (dt1, dt2) = match spec.arrangement {
        HxFlowArrangement::ParallelFlow => {
            (spec.t_hot_in_k - spec.t_cold_in_k, t_hot_out - t_cold_out)
        }
        _ => (spec.t_hot_in_k - t_cold_out, t_hot_out - spec.t_cold_in_k),
    };
    let lmtd = if (dt1 - dt2).abs() < 1e-4 {
        dt1.abs()
    } else if dt1 * dt2 > 0.0 {
        (dt1 - dt2) / (dt1 / dt2).ln()
    } else {
        0.5 * (dt1.abs() + dt2.abs())
    };
    let pinch = dt1.abs().min(dt2.abs());

    HeatExchangerResult {
        effectiveness: eps,
        ntu,
        capacity_ratio_cr: cr,
        q_dot_w: q_dot,
        q_max_w: q_max,
        t_hot_out_k: t_hot_out,
        t_cold_out_k: t_cold_out,
        lmtd_k: lmtd,
        pinch_dt_k: pinch,
    }
}

/// Parametric finned plate heatsink specification (also used to build 3D geometry & push to Kreate!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatsinkParams {
    /// Base width `X` [m].
    pub base_width_m: f64,
    /// Flow-direction length `Y` [m].
    pub base_length_m: f64,
    /// Base plate thickness `Z` [m].
    pub base_thickness_m: f64,
    /// Fin height `Z` [m].
    pub fin_height_m: f64,
    /// Single fin thickness [m].
    pub fin_thickness_m: f64,
    /// Number of parallel fins.
    pub fin_count: usize,
    pub material: SolidMaterialId,
    /// Total heat dissipation from heat source [W].
    pub heat_load_w: f64,
    /// Ambient coolant temperature [K].
    pub t_ambient_k: f64,
    /// Approach air/coolant velocity [m/s] (`0` = natural convection).
    pub air_velocity_m_s: f64,
}

impl Default for HeatsinkParams {
    fn default() -> Self {
        Self {
            base_width_m: 0.080,     // 80 mm
            base_length_m: 0.080,    // 80 mm
            base_thickness_m: 0.005, // 5 mm
            fin_height_m: 0.032,     // 32 mm
            fin_thickness_m: 0.0018, // 1.8 mm
            fin_count: 11,
            material: SolidMaterialId::Aluminum6063,
            heat_load_w: 65.0,
            t_ambient_k: 298.15, // 25 °C
            air_velocity_m_s: 2.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeatsinkRating {
    pub r_theta_k_w: f64,
    pub t_base_max_k: f64,
    pub fin_efficiency: f64,
    pub overall_surface_efficiency: f64,
    pub h_conv_w_m2_k: f64,
    pub total_area_m2: f64,
    pub fin_spacing_mm: f64,
    pub mass_kg: f64,
    pub recommendation_ko: String,
    pub recommendation_en: String,
}

/// Evaluates analytical fin-array performance (Teertstra / Bar-Cohen channel correlation + hyperbolic fin efficiency).
pub fn evaluate_heatsink(p: &HeatsinkParams) -> HeatsinkRating {
    let mat = SolidMaterial::preset(p.material);
    let k_s = mat.conductivity_at(p.t_ambient_k + 30.0);
    let n = p.fin_count.max(2) as f64;
    let tf = p.fin_thickness_m.max(0.0004);
    let spacing = ((p.base_width_m - n * tf) / (n - 1.0).max(1.0)).max(0.0005);
    let d_hyd = 2.0 * spacing * p.fin_height_m / (spacing + p.fin_height_m).max(1e-5);

    let conv = estimate_convection_h(
        FluidKind::Air,
        101_325.0,
        p.t_ambient_k,
        p.t_ambient_k + 30.0,
        p.air_velocity_m_s,
        p.base_length_m.min(d_hyd * 3.0).max(0.004),
        p.air_velocity_m_s > 0.3,
    );
    // Penalize overly tight fin spacing where boundary layers merge (Bar-Cohen / Rohsenow pinch)
    let spacing_factor = if p.air_velocity_m_s < 0.1 {
        // Natural convection optimum spacing ~ 6..9 mm
        let ratio = spacing / 0.0065;
        (ratio.powi(3) / (1.0 + ratio.powi(3))).powf(0.45)
    } else {
        // Forced convection boundary layer merge below ~1.2 mm
        let ratio = spacing / 0.0014;
        (ratio.powi(2) / (1.0 + ratio.powi(2))).sqrt()
    };
    let h = (conv.h_w_m2_k * spacing_factor).max(2.0);

    // Fin efficiency: eta_f = tanh(m * Lc) / (m * Lc)
    let perim = 2.0 * (p.base_length_m + tf);
    let a_cross = (p.base_length_m * tf).max(1e-9);
    let m_fin = (h * perim / (k_s * a_cross)).sqrt();
    let lc = p.fin_height_m + 0.5 * tf;
    let ml = (m_fin * lc).max(1e-6);
    let eta_f = ml.tanh() / ml;

    let a_single_fin = 2.0 * p.base_length_m * lc + 2.0 * p.fin_height_m * tf;
    let a_fins = n * a_single_fin;
    let a_unfinned = ((n - 1.0) * spacing * p.base_length_m).max(0.0)
        + 2.0 * (p.base_width_m + p.base_length_m) * p.base_thickness_m;
    let a_total = (a_fins + a_unfinned).max(1e-6);
    let eta_o = 1.0 - (a_fins / a_total) * (1.0 - eta_f);

    let r_conv = 1.0 / (eta_o * h * a_total).max(1e-5);
    let r_cond = p.base_thickness_m / (k_s * p.base_width_m * p.base_length_m).max(1e-6);
    let r_total = r_conv + r_cond;
    let t_max = p.t_ambient_k + p.heat_load_w * r_total;

    let vol = p.base_width_m * p.base_length_m * p.base_thickness_m
        + n * p.base_length_m * tf * p.fin_height_m;
    let mass = vol * mat.rho_kg_m3;

    let rec_ko = if spacing < 0.0015 && p.air_velocity_m_s < 1.0 {
        format!(
            "핀 간격({:.1} mm)이 좁아 공기 경계층이 겹칩니다. 핀 개수를 줄이거나 팬 풍속을 높이세요.",
            spacing * 1e3
        )
    } else if t_max - 273.15 > 85.0 {
        format!(
            "예상 최고온도({:.1}°C)가 85°C를 초과합니다. 핀 높이 증가, 구리 재질 변경 또는 강제대류 풍속 상향을 권장합니다.",
            t_max - 273.15
        )
    } else {
        format!(
            "양호: 열저항 {:.3} K/W, 핀 효율 {:.1}%, 예상 최고온도 {:.1}°C로 안정적입니다.",
            r_total,
            eta_f * 100.0,
            t_max - 273.15
        )
    };
    let rec_en = format!(
        "R_th = {:.3} K/W | Fin Eff {:.1}% | Peak Base Temp {:.1}°C | Spacing {:.2} mm",
        r_total,
        eta_f * 100.0,
        t_max - 273.15,
        spacing * 1e3
    );

    HeatsinkRating {
        r_theta_k_w: r_total,
        t_base_max_k: t_max,
        fin_efficiency: eta_f,
        overall_surface_efficiency: eta_o,
        h_conv_w_m2_k: h,
        total_area_m2: a_total,
        fin_spacing_mm: spacing * 1e3,
        mass_kg: mass,
        recommendation_ko: rec_ko,
        recommendation_en: rec_en,
    }
}

/// Sweeps fin count & thickness to find the minimum thermal resistance `R_theta` for a target footprint.
pub fn optimize_heatsink(base: &HeatsinkParams) -> (HeatsinkParams, HeatsinkRating) {
    let mut best_params = base.clone();
    let mut best_rating = evaluate_heatsink(base);

    for n_fins in 4..=36 {
        for &tf in &[0.0010, 0.0014, 0.0018, 0.0022, 0.0028] {
            if n_fins as f64 * tf >= base.base_width_m * 0.82 {
                continue;
            }
            let mut cand = base.clone();
            cand.fin_count = n_fins;
            cand.fin_thickness_m = tf;
            let rating = evaluate_heatsink(&cand);
            if rating.r_theta_k_w < best_rating.r_theta_k_w {
                best_rating = rating;
                best_params = cand;
            }
        }
    }
    (best_params, best_rating)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counterflow_beats_parallel_flow_effectiveness() {
        let mut s = HeatExchangerSpec {
            arrangement: HxFlowArrangement::CounterFlow,
            ..Default::default()
        };
        let cf = solve_heat_exchanger(&s);
        s.arrangement = HxFlowArrangement::ParallelFlow;
        let pf = solve_heat_exchanger(&s);
        assert!(cf.effectiveness > pf.effectiveness);
        assert!(cf.q_dot_w > pf.q_dot_w);
    }

    #[test]
    fn heatsink_optimizer_reduces_or_matches_thermal_resistance() {
        let init = HeatsinkParams {
            fin_count: 4,
            ..Default::default()
        };
        let r0 = evaluate_heatsink(&init);
        let (_opt_p, r_opt) = optimize_heatsink(&init);
        assert!(r_opt.r_theta_k_w < r0.r_theta_k_w);
    }
}
