//! Heat Exchanger Designer (`\varepsilon`-NTU & LMTD) and Parametric Finned Heatsink Optimizer.

use serde::{Deserialize, Serialize};

use crate::fluids::{state_pt, thermal_expansion_per_k, FluidKind};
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
    /// Log-mean temperature difference of the stream end temperatures. For shell-and-tube and
    /// cross-flow units this is the counter-flow value, i.e. before the correction factor `F`.
    pub lmtd_k: f64,
    pub pinch_dt_k: f64,
}

/// Effectiveness of a single-pass cross-flow exchanger with both fluids unmixed: Mason's exact series
/// (1955), `ε = 1/(Cr·NTU) Σₙ P(N₁>n) P(N₂>n)` with Poisson variables of mean `NTU` and `Cr·NTU`.
fn cross_flow_unmixed_effectiveness(ntu: f64, cr: f64) -> f64 {
    let a = ntu.min(1.0e4);
    let b = cr * a;
    let terms = (b + 12.0 * b.sqrt() + 60.0) as usize;
    let (mut ln_pa, mut ln_pb) = (-a, -b);
    let (mut cdf_a, mut cdf_b) = (0.0, 0.0);
    let mut sum = 0.0;
    for n in 0..terms {
        if n > 0 {
            let ln_n = (n as f64).ln();
            ln_pa += a.ln() - ln_n;
            ln_pb += b.ln() - ln_n;
        }
        cdf_a += ln_pa.exp();
        cdf_b += ln_pb.exp();
        sum += (1.0 - cdf_a).max(0.0) * (1.0 - cdf_b).max(0.0);
    }
    sum / b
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
            HxFlowArrangement::CrossFlowUnmixed => cross_flow_unmixed_effectiveness(ntu, cr),
        }
    }
    .clamp(0.0, 1.0);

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
    let pure_counter_or_parallel = matches!(
        spec.arrangement,
        HxFlowArrangement::CounterFlow | HxFlowArrangement::ParallelFlow
    );
    let lmtd = if pure_counter_or_parallel && ntu > 1e-9 {
        // Identical to the logarithmic mean, but immune to round-off in a nearly closed pinch.
        q_dot / ua
    } else if dt1 * dt2 <= 0.0 {
        0.0
    } else {
        let x = (dt1 - dt2) / dt2;
        if x.abs() < 1e-8 {
            0.5 * (dt1 + dt2)
        } else {
            (dt1 - dt2) / x.ln_1p()
        }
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
    /// Undisturbed air velocity along the fins [m/s] (`0` = natural convection, fins vertical).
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

/// Average Nusselt number `h b / k` of a plate-fin channel in forced laminar flow, based on the
/// wall-to-inlet temperature difference. Composite of the fully developed (heat-capacity) limit and
/// the developing boundary layer: Teertstra, Yovanovich & Culham, J. Electronics Manufacturing 10
/// (2000) 253. `re_star = U b² / (ν L)`.
fn plate_fin_forced_nusselt(re_star: f64, pr: f64) -> f64 {
    let developed = 0.5 * re_star * pr;
    let root = re_star.sqrt();
    let developing = 0.664 * root * pr.cbrt() * (1.0 + 3.65 / root).sqrt();
    (developed.powi(-3) + developing.powi(-3)).powf(-1.0 / 3.0)
}

/// Average Nusselt number `h b / k` between isothermal vertical plates in natural convection, based on
/// the wall-to-ambient temperature difference: Bar-Cohen & Rohsenow, J. Heat Transfer 106 (1984) 116.
/// `el = g β ΔT b⁴ / (ν α L)`.
fn plate_fin_natural_nusselt(el: f64) -> f64 {
    (576.0 / (el * el) + 2.87 / el.sqrt()).recip().sqrt()
}

/// Mean velocity between the fins of a heat sink standing in an open stream of velocity `v`.
///
/// The air is free to flow around the sink, so only the free-stream dynamic pressure drives it
/// through (Bejan & Sciubba 1992): `v² = u² (1 + K_c + 4 f_app L / D_h)`, with the apparent friction
/// of a developing rectangular duct and `K_c` from Culham & Muzychka, IEEE CPT 24 (2001) 159.
fn fin_channel_velocity(
    v: f64,
    spacing: f64,
    height: f64,
    length: f64,
    sigma: f64,
    nu: f64,
) -> f64 {
    let d_h = 2.0 * spacing * height / (spacing + height);
    let a = spacing.min(height) / spacing.max(height);
    let f_re = 24.0 + a * (-32.527 + a * (46.721 + a * (-40.829 + a * (22.954 - 6.089 * a))));
    let k_c = 0.42 * (1.0 - sigma * sigma);
    let head_ratio = |u: f64| {
        let re = u * d_h / nu;
        let l_star = length / (d_h * re);
        let f_app = (3.44 * 3.44 / l_star + f_re * f_re).sqrt() / re;
        1.0 + k_c + 4.0 * f_app * length / d_h
    };
    let (mut lo, mut hi) = (0.0, v);
    for _ in 0..50 {
        let u = 0.5 * (lo + hi);
        if u * u * head_ratio(u) < v * v {
            lo = u;
        } else {
            hi = u;
        }
    }
    0.5 * (lo + hi)
}

/// Evaluates analytical fin-array performance (Teertstra forced / Bar-Cohen natural channel
/// correlations + hyperbolic fin efficiency). Radiation is not included.
///
/// The faces between the fins use the channel correlations; the envelope (outer fin faces, tips, edges
/// and base rim) uses their isolated-plate limits, so an over-dense array degrades to a solid block.
/// `h_conv_w_m2_k` is the area average and refers to the wall-to-ambient temperature difference.
pub fn evaluate_heatsink(p: &HeatsinkParams) -> HeatsinkRating {
    let mat = SolidMaterial::preset(p.material);
    let n = p.fin_count.max(2) as f64;
    let tf = p.fin_thickness_m.max(1.0e-5);
    let gap_total = p.base_width_m - n * tf;
    let feasible = gap_total > 0.0 && p.fin_count >= 2;
    let spacing = (gap_total / (n - 1.0)).max(1.0e-5);
    let (length, height) = (p.base_length_m.max(1.0e-4), p.fin_height_m.max(1.0e-5));
    let sigma = ((n - 1.0) * spacing / p.base_width_m.max(1.0e-4)).min(1.0);
    let velocity = p.air_velocity_m_s.max(0.0);

    let lc = height + 0.5 * tf;
    let a_single_fin = 2.0 * length * lc + 2.0 * height * tf;
    let a_fins = n * a_single_fin;
    let a_unfinned = (n - 1.0) * spacing * length
        + 2.0 * (p.base_width_m + p.base_length_m) * p.base_thickness_m;
    let a_total = a_fins + a_unfinned;
    let a_channel = (n - 1.0) * (2.0 * height + spacing) * length;
    let a_envelope = a_total - a_channel;

    // h depends on the base temperature through buoyancy and air properties: fixed-point iteration.
    let mut dt = 30.0;
    let (mut h, mut eta_f, mut eta_o, mut r_total) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    for _ in 0..60 {
        let t_film = (p.t_ambient_k + 0.5 * dt).clamp(150.0, 1500.0);
        let Ok(air) = state_pt(FluidKind::Air, 101_325.0, t_film) else {
            break;
        };
        let nu_air = air.mu_pa_s / air.rho_kg_m3;
        let (forced, forced_plate) = if velocity > 0.0 {
            let u = fin_channel_velocity(velocity, spacing, height, length, sigma, nu_air);
            let re_star = u * spacing * spacing / (nu_air * length);
            let re_length = velocity * length / nu_air;
            (
                plate_fin_forced_nusselt(re_star, air.prandtl),
                0.664 * re_length.sqrt() * air.prandtl.cbrt(),
            )
        } else {
            (0.0, 0.0)
        };
        let ra = |l: f64| {
            9.80665 * thermal_expansion_per_k(&air) * dt * l.powi(3) / (nu_air * nu_air)
                * air.prandtl
        };
        let natural = plate_fin_natural_nusselt(ra(spacing) * spacing / length);
        let natural_plate = ra(length).powf(0.25) / 2.87_f64.sqrt();
        // Assisting mixed convection, continuous down to still air.
        let mixed = |a: f64, b: f64| (a.powi(3) + b.powi(3)).cbrt();
        let h_channel = mixed(forced, natural) * air.k_w_m_k / spacing;
        let h_envelope = mixed(forced_plate, natural_plate) * air.k_w_m_k / length;
        h = (h_channel * a_channel + h_envelope * a_envelope) / a_total;

        // Fin efficiency: eta_f = tanh(m * Lc) / (m * Lc)
        let k_s = mat.conductivity_at(p.t_ambient_k + dt);
        let ml = (2.0 * h * (length + tf) / (k_s * length * tf)).sqrt() * lc;
        eta_f = if ml > 1e-6 { ml.tanh() / ml } else { 1.0 };
        eta_o = 1.0 - (a_fins / a_total) * (1.0 - eta_f);
        let r_cond = p.base_thickness_m / (k_s * p.base_width_m * p.base_length_m).max(1e-9);
        r_total = 1.0 / (eta_o * h * a_total) + r_cond;
        let dt_new = (p.heat_load_w * r_total).clamp(0.5, 1.0e4);
        let change = dt_new - dt;
        // h ∝ ΔT^¼..¹: plain substitution oscillates at most weakly, averaging settles it.
        dt += 0.6 * change;
        if change.abs() < 1e-7 * dt {
            break;
        }
    }
    let t_max = p.t_ambient_k + p.heat_load_w * r_total;

    let vol = p.base_width_m * p.base_length_m * p.base_thickness_m
        + n * p.base_length_m * tf * p.fin_height_m;
    let mass = vol * mat.rho_kg_m3;

    let rec_ko = if !feasible {
        format!(
            "제작 불가: 핀 {}개 × 두께 {:.2} mm가 베이스 폭 {:.1} mm에 들어가지 않습니다 (핀 2개 이상, 간격 > 0 필요).",
            p.fin_count,
            tf * 1e3,
            p.base_width_m * 1e3
        )
    } else if spacing < 0.0015 && p.air_velocity_m_s < 1.0 {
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
    let rec_en = if feasible {
        format!(
            "R_th = {:.3} K/W | Fin Eff {:.1}% | Peak Base Temp {:.1}°C | Spacing {:.2} mm",
            r_total,
            eta_f * 100.0,
            t_max - 273.15,
            spacing * 1e3
        )
    } else {
        format!(
            "Not buildable: {} fins of {:.2} mm do not fit a {:.1} mm base (needs at least 2 fins and a gap)",
            p.fin_count,
            tf * 1e3,
            p.base_width_m * 1e3
        )
    };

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

    // At least 2.5 mm pitch; wide bases need more than the 36 fins that suit an 80 mm one.
    let n_max = ((base.base_width_m / 0.0025) as usize).clamp(36, 120);
    for n_fins in 4..=n_max {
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

    /// Exact both-unmixed values from Baclic's Bessel-function solution (evaluated with SciPy);
    /// the Kays-London fit is off by up to 3.3 % here (NTU 0.5, Cr 1: 0.3154).
    #[test]
    fn cross_flow_effectiveness_matches_the_exact_solution() {
        for (ntu, cr, eps) in [
            (0.5, 1.0, 0.326_329_98),
            (1.0, 1.0, 0.476_222_39),
            (2.0, 1.0, 0.614_247_24),
            (5.0, 1.0, 0.750_903_98),
            (1.0, 0.5, 0.547_489_83),
            (3.0, 0.5, 0.819_708_28),
            (3.0, 0.75, 0.749_406_40),
            (10.0, 0.9, 0.858_593_19),
            (50.0, 1.0, 0.920_311_47),
        ] {
            let spec = HeatExchangerSpec {
                arrangement: HxFlowArrangement::CrossFlowUnmixed,
                m_dot_hot_kg_s: cr,
                m_dot_cold_kg_s: 1.0,
                cp_hot_j_kg_k: 1000.0,
                cp_cold_j_kg_k: 1000.0,
                u_overall_w_m2_k: ntu * cr * 1000.0,
                area_m2: 1.0,
                ..Default::default()
            };
            let got = solve_heat_exchanger(&spec).effectiveness;
            assert!(
                (got - eps).abs() < 1e-7,
                "NTU {ntu} Cr {cr}: {got} vs {eps}"
            );
        }
        let limit = cross_flow_unmixed_effectiveness(1.0e6, 0.5);
        assert!((limit - 1.0).abs() < 1e-9, "{limit}");
    }

    /// `Q = U A LMTD` must hold exactly for counter- and parallel flow, up to a closed pinch.
    #[test]
    fn effectiveness_and_lmtd_methods_agree() {
        for arrangement in [
            HxFlowArrangement::CounterFlow,
            HxFlowArrangement::ParallelFlow,
        ] {
            for area in [0.1, 2.0, 8.5, 60.0] {
                for m_cold in [0.4, 1.2, 1.2 + 1e-7, 5.0] {
                    let spec = HeatExchangerSpec {
                        arrangement,
                        area_m2: area,
                        m_dot_cold_kg_s: m_cold,
                        ..Default::default()
                    };
                    let r = solve_heat_exchanger(&spec);
                    // Log-mean of the reported outlet temperatures.
                    let (a, b) = if arrangement == HxFlowArrangement::CounterFlow {
                        (
                            spec.t_hot_in_k - r.t_cold_out_k,
                            r.t_hot_out_k - spec.t_cold_in_k,
                        )
                    } else {
                        (
                            spec.t_hot_in_k - spec.t_cold_in_k,
                            r.t_hot_out_k - r.t_cold_out_k,
                        )
                    };
                    if b < 1e-6 || a < 1e-6 {
                        continue;
                    }
                    let lmtd = if (a / b - 1.0).abs() < 1e-6 {
                        a
                    } else {
                        (a - b) / (a / b).ln()
                    };
                    let tag = format!("{arrangement:?} A {area} m {m_cold}");
                    assert!(
                        (r.lmtd_k / lmtd - 1.0).abs() < 1e-5,
                        "{tag}: {} vs {lmtd}",
                        r.lmtd_k
                    );
                    let q = spec.u_overall_w_m2_k * area * lmtd;
                    assert!((q / r.q_dot_w - 1.0).abs() < 1e-5, "{tag}: UA·LMTD {q}");
                }
            }
        }
        // Infinite area: all of Q_max, and no fictitious temperature difference is left over.
        let r = solve_heat_exchanger(&HeatExchangerSpec {
            area_m2: 1.0e6,
            ..Default::default()
        });
        assert!((r.q_dot_w / r.q_max_w - 1.0).abs() < 1e-12);
        assert!(r.lmtd_k < 0.05 && r.pinch_dt_k < 1e-9, "{r:?}");
    }

    #[test]
    fn plate_fin_correlations_reach_their_analytical_limits() {
        // Heat-capacity limit Nu = Re* Pr / 2: the air leaves at wall temperature.
        assert!((plate_fin_forced_nusselt(1e-3, 0.7) / 3.5e-4 - 1.0).abs() < 1e-6);
        // Isolated plate limit: Pohlhausen 0.664 Re^½ Pr^⅓.
        let nu = plate_fin_forced_nusselt(1.0e8, 0.7);
        assert!((nu / (0.664 * 1.0e4 * 0.7_f64.cbrt()) - 1.0).abs() < 1e-3);
        // Fully developed natural convection Nu = El/24, isolated plate 0.59 El^¼, and the optimum of
        // Bar-Cohen & Rohsenow for symmetric isothermal plates: El = 54.3, Nu = 1.31.
        assert!((plate_fin_natural_nusselt(1e-2) * 24.0 / 1e-2 - 1.0).abs() < 1e-3);
        assert!((plate_fin_natural_nusselt(1e8) / (0.59 * 100.0) - 1.0).abs() < 2e-3);
        assert!((plate_fin_natural_nusselt(54.3) - 1.31).abs() < 0.01);
        let per_width = |b: f64| plate_fin_natural_nusselt(b.powi(4)) / (b * b);
        let b_opt = 54.3_f64.powf(0.25);
        assert!(per_width(b_opt) > per_width(0.97 * b_opt).max(per_width(1.03 * b_opt)));
    }

    /// Free-stream optimum spacing of parallel plates, Bejan & Sciubba (1992):
    /// `b/L = 2.73 Be^-¼` with `Be = ½ρv² L² / (μα)`.
    #[test]
    fn forced_convection_optimum_spacing_matches_bejan_sciubba() {
        let air = state_pt(FluidKind::Air, 101_325.0, 310.0).unwrap();
        let nu = air.mu_pa_s / air.rho_kg_m3;
        let length = 0.08;
        for v in [1.5, 3.0, 6.0] {
            let conductance = |b: f64| {
                let u = fin_channel_velocity(v, b, 10.0, length, 1.0, nu);
                plate_fin_forced_nusselt(u * b * b / (nu * length), air.prandtl) / (b * b)
            };
            let best = (1..2000)
                .map(|i| 5.0e-6 * i as f64)
                .max_by(|a, b| conductance(*a).total_cmp(&conductance(*b)))
                .unwrap();
            let be = 0.5 * (v * length / nu).powi(2) * air.prandtl;
            let bejan = 2.73 * length * be.powf(-0.25);
            assert!(
                (best / bejan - 1.0).abs() < 0.15,
                "v {v}: optimum {:.2} mm vs {:.2} mm",
                best * 1e3,
                bejan * 1e3
            );
        }
    }

    #[test]
    fn heatsink_resistance_is_physical_across_velocity_and_fin_count() {
        let rate = |fins: usize, v: f64| {
            evaluate_heatsink(&HeatsinkParams {
                fin_count: fins,
                air_velocity_m_s: v,
                ..Default::default()
            })
        };
        // More air never cools worse, and there is no switch-over jump at any velocity.
        for fins in [4, 11, 20, 30] {
            let mut prev = rate(fins, 0.0).r_theta_k_w;
            for i in 1..=60 {
                let r = rate(fins, 0.05 * i as f64).r_theta_k_w;
                assert!(
                    r <= prev * (1.0 + 1e-6) && r > 0.8 * prev,
                    "{fins} fins: {prev} -> {r}"
                );
                prev = r;
            }
        }
        // The air through 0.9 mm gaps at 0.29 m/s can carry away less than 0.9 W/K, whatever h is.
        let capacity = 1.18 * 1007.0 * 0.29 * 0.08 * 0.032;
        assert!(1.0 / rate(30, 0.29).r_theta_k_w < capacity);
        // Natural convection has its optimum near 6 mm, so tripling the fins makes it worse.
        assert!(rate(30, 0.0).r_theta_k_w > 2.0 * rate(11, 0.0).r_theta_k_w);
        let still = HeatsinkParams {
            air_velocity_m_s: 0.0,
            ..Default::default()
        };
        let (_, best) = optimize_heatsink(&still);
        assert!(
            (4.5..8.0).contains(&best.fin_spacing_mm),
            "{} mm",
            best.fin_spacing_mm
        );
    }

    #[test]
    fn impossible_fin_geometry_is_reported() {
        let r = evaluate_heatsink(&HeatsinkParams {
            fin_count: 50, // 50 x 1.8 mm = 90 mm on an 80 mm base
            ..Default::default()
        });
        assert!(
            r.recommendation_en.contains("Not buildable"),
            "{}",
            r.recommendation_en
        );
        assert!(r.recommendation_ko.contains("제작 불가"));
        assert!(r.r_theta_k_w.is_finite() && r.t_base_max_k.is_finite());
        // An undefined ambient must not look like a perfect heat sink.
        let undefined = evaluate_heatsink(&HeatsinkParams {
            t_ambient_k: f64::NAN,
            ..Default::default()
        });
        assert!(undefined.r_theta_k_w.is_nan(), "{}", undefined.r_theta_k_w);
    }
}
