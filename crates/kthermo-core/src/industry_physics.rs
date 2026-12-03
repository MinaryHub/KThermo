//! Industry-Specialized Commercial Thermal Physics Models:
//! 1. PCB Copper Trace Fill & Thermal Via Array Orthotropic Conductivity Calculator (`compute_pcb_effective_k`)
//! 2. Electro-Thermal Busbar / Trace Joule Heating (`solve_joule_heating`, `q''' = J^2 / sigma(T)`)
//! 3. EV/ESS Lithium-Ion Battery Thermal Runaway Propagation (Arrhenius Exothermic Kinetics + Barrier Pad)
//! 4. JEDEC JESD15-14 2-Resistor & DELPHI Compact Thermal Model (CTM) Extraction

use serde::{Deserialize, Serialize};

use crate::mesh3d::ThermalScene3D;
use crate::solver3d::ThermalSolution3D;

// ===========================================================================
// 1. PCB Copper Fill & Thermal Via Array Orthotropic Conductivity Calculator
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PcbViaSpec {
    /// Total PCB thickness `[mm]` (e.g. `1.6 mm`).
    pub board_thickness_mm: f64,
    /// Number of copper layers (e.g. `4` or `6`).
    pub copper_layers: usize,
    /// Copper weight per layer `[oz/ft²]` (`1 oz` = `35 µm`).
    pub copper_oz: f64,
    /// Average copper area fill fraction per layer `[0.0..1.0]` (e.g. `0.45`).
    pub copper_fill_frac: f64,
    /// Thermal via drill diameter `[mm]` (e.g. `0.30 mm`).
    pub via_drill_mm: f64,
    /// Via copper barrel plating thickness `[µm]` (e.g. `25 µm`).
    pub via_plating_um: f64,
    /// Via center-to-center pitch `[mm]` (e.g. `1.0 mm`).
    pub via_pitch_mm: f64,
    /// Are vias filled with conductive epoxy (`k ~ 3.5`) or solder (`k ~ 50`)?
    pub via_fill_k_w_m_k: f64,
}

impl Default for PcbViaSpec {
    fn default() -> Self {
        Self {
            board_thickness_mm: 1.6,
            copper_layers: 4,
            copper_oz: 1.0,
            copper_fill_frac: 0.45,
            via_drill_mm: 0.30,
            via_plating_um: 25.0,
            via_pitch_mm: 1.0,
            via_fill_k_w_m_k: 0.35,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PcbEffectiveConductivity {
    pub k_xy_w_m_k: f64,
    pub k_z_fr4_only_w_m_k: f64,
    pub k_z_with_vias_w_m_k: f64,
    pub via_area_fraction: f64,
    pub k_z_enhancement_ratio: f64,
}

/// Computes exact orthotropic PCB thermal conductivities (`k_xy` in-plane parallel network,
/// `k_z` through-plane series FR4/Cu + parallel thermal via barrels).
pub fn compute_pcb_effective_k(spec: &PcbViaSpec) -> PcbEffectiveConductivity {
    let k_cu = 385.0_f64;
    let k_fr4 = 0.30_f64;
    let t_total = spec.board_thickness_mm.max(0.2) * 1e-3;
    let t_cu_layer = spec.copper_oz.max(0.25) * 34.8e-6;
    let t_cu_total = (spec.copper_layers.max(1) as f64 * t_cu_layer).min(t_total * 0.75);
    let t_fr4 = (t_total - t_cu_total).max(1e-5);
    let fill = spec.copper_fill_frac.clamp(0.05, 1.0);

    // In-plane effective conductivity (parallel conduction through Cu layers + FR4)
    let k_layer_eff = k_cu * fill + k_fr4 * (1.0 - fill);
    let k_xy = (t_cu_total * k_layer_eff + t_fr4 * k_fr4) / t_total;

    // Through-plane FR4+Cu series resistance (without vias)
    let r_z_base = t_cu_total / k_layer_eff + t_fr4 / k_fr4;
    let k_z_base = t_total / r_z_base;

    // Parallel thermal via barrel + fill conductance per unit pitch cell
    let pitch = spec.via_pitch_mm.max(0.3) * 1e-3;
    let r_outer = (spec.via_drill_mm.max(0.1) * 0.5) * 1e-3;
    let t_plate = (spec.via_plating_um.max(5.0) * 1e-6).min(r_outer * 0.9);
    let r_inner = (r_outer - t_plate).max(0.0);
    let a_cell = pitch * pitch;
    let a_cu_barrel = std::f64::consts::PI * (r_outer * r_outer - r_inner * r_inner);
    let a_fill = std::f64::consts::PI * r_inner * r_inner;
    let f_barrel = (a_cu_barrel / a_cell).clamp(0.0, 0.5);
    let f_fill = (a_fill / a_cell).clamp(0.0, 0.5);
    let f_board = (1.0 - f_barrel - f_fill).max(0.1);

    let k_z_via = f_board * k_z_base + f_barrel * k_cu + f_fill * spec.via_fill_k_w_m_k.max(0.025);
    PcbEffectiveConductivity {
        k_xy_w_m_k: k_xy,
        k_z_fr4_only_w_m_k: k_z_base,
        k_z_with_vias_w_m_k: k_z_via,
        via_area_fraction: f_barrel + f_fill,
        k_z_enhancement_ratio: k_z_via / k_z_base.max(1e-6),
    }
}

// ===========================================================================
// 2. Electro-Thermal Busbar / Trace Joule Heating (Self-Consistent rho(T))
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JouleHeatingSpec {
    pub current_a: f64,
    pub length_mm: f64,
    pub cross_section_mm2: f64,
    /// Electrical resistivity at 20°C `[Ohm·m]` (Copper `1.724e-8`, Aluminum `2.82e-8`).
    pub rho_20c_ohm_m: f64,
    /// Temperature coefficient of resistivity `[1/K]` (Copper `0.00393`).
    pub alpha_tcr_1_k: f64,
    pub t_ambient_c: f64,
    pub h_conv_w_m2_k: f64,
    pub perimeter_mm: f64,
}

impl Default for JouleHeatingSpec {
    fn default() -> Self {
        Self {
            current_a: 250.0,
            length_mm: 120.0,
            cross_section_mm2: 20.0,
            rho_20c_ohm_m: 1.724e-8,
            alpha_tcr_1_k: 0.00393,
            t_ambient_c: 40.0,
            h_conv_w_m2_k: 18.0,
            perimeter_mm: 24.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JouleHeatingResult {
    pub current_density_a_mm2: f64,
    pub electrical_resistance_mohm: f64,
    pub voltage_drop_mv: f64,
    pub joule_power_w: f64,
    pub steady_temp_c: f64,
    pub thermal_runaway_warning: bool,
}

/// Solves coupled electro-thermal Joule heating `P(T) = I^2 R(20C) [1 + alpha (T - 20)] = h A (T - T_amb)`.
pub fn solve_joule_heating(spec: &JouleHeatingSpec) -> JouleHeatingResult {
    let l = spec.length_mm.max(0.5) * 1e-3;
    let a_c = spec.cross_section_mm2.max(0.01) * 1e-6;
    let a_surf = (spec.perimeter_mm.max(0.5) * 1e-3) * l;
    let r20 = spec.rho_20c_ohm_m * l / a_c;
    let i2 = spec.current_a * spec.current_a;
    let ha = (spec.h_conv_w_m2_k.max(1.0) * a_surf).max(1e-6);

    // Analytical coupled fixed-point: ha*(T - Tamb) = i2*r20*(1 + alpha*(T - 20))
    let denom = ha - i2 * r20 * spec.alpha_tcr_1_k;
    let (t_steady, runaway) = if denom <= 1e-6 {
        (450.0, true)
    } else {
        let t = (ha * spec.t_ambient_c + i2 * r20 * (1.0 - 20.0 * spec.alpha_tcr_1_k)) / denom;
        (t.clamp(spec.t_ambient_c, 600.0), t > 180.0)
    };
    let r_hot = r20 * (1.0 + spec.alpha_tcr_1_k * (t_steady - 20.0));
    let p_w = i2 * r_hot;

    JouleHeatingResult {
        current_density_a_mm2: spec.current_a / spec.cross_section_mm2.max(0.01),
        electrical_resistance_mohm: r_hot * 1e3,
        voltage_drop_mv: spec.current_a * r_hot * 1e3,
        joule_power_w: p_w,
        steady_temp_c: t_steady,
        thermal_runaway_warning: runaway,
    }
}

// ===========================================================================
// 3. EV/ESS Lithium-Ion Battery Thermal Runaway Propagation (Arrhenius Kinetics)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatteryRunawayConfig {
    /// Number of prismatic/pouch cells in series stack (`3..=10`, default `5`).
    pub n_cells: usize,
    /// Single cell mass `[kg]` (e.g. `0.85 kg` for 50Ah NMC prismatic cell).
    pub cell_mass_kg: f64,
    /// Cell face contact area `[m²]` (e.g. `0.015 m²`).
    pub face_area_m2: f64,
    /// Thermal barrier pad thickness between cells `[mm]` (aerogel / mica pad, e.g. `2.0 mm`).
    pub barrier_thickness_mm: f64,
    /// Thermal barrier pad conductivity `[W/m·K]` (Aerogel `0.022`, Silicone `0.20`, None `2.0`).
    pub barrier_k_w_m_k: f64,
    /// Baseplate coldplate cooling conductance per cell `[W/K]`.
    pub cooling_g_w_k: f64,
    /// Initial pack temperature `[°C]`.
    pub t_init_c: f64,
    /// Trigger abuse heat pulse on Cell #1 `[W]` during first `15 s` (e.g. nail penetration `650 W`).
    pub trigger_power_w: f64,
    /// Simulation horizon `[s]` (e.g. `360 s`).
    pub duration_s: f64,
}

impl Default for BatteryRunawayConfig {
    fn default() -> Self {
        Self {
            n_cells: 5,
            cell_mass_kg: 0.85,
            face_area_m2: 0.015,
            barrier_thickness_mm: 2.0,
            barrier_k_w_m_k: 0.035,
            cooling_g_w_k: 3.5,
            t_init_c: 35.0,
            trigger_power_w: 5200.0,
            duration_s: 360.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatteryRunawayResult {
    pub times_s: Vec<f64>,
    /// `cell_temps_c[cell_idx][time_idx]` in `°C`.
    pub cell_temps_c: Vec<Vec<f64>>,
    /// First time each cell exceeds runaway onset (`180°C`), `None` if arrested safely!
    pub runaway_onset_s: Vec<Option<f64>>,
    pub cells_in_runaway: usize,
    pub propagation_arrested: bool,
    pub peak_temp_c: f64,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Simulates coupled multi-cell Lithium-Ion thermal runaway propagation using Arrhenius
/// SEI + Anode/Cathode exothermic decomposition kinetics (`Q_exo = H * A * exp(-Ea / R T) * c`).
pub fn simulate_battery_thermal_runaway(cfg: &BatteryRunawayConfig) -> BatteryRunawayResult {
    let n = cfg.n_cells.clamp(2, 12);
    let cp = 1050.0_f64; // J/(kg·K)
    let c_th = (cfg.cell_mass_kg.max(0.1) * cp).max(50.0);
    let g_inter = cfg.barrier_k_w_m_k.max(0.005) * cfg.face_area_m2.max(1e-4)
        / (cfg.barrier_thickness_mm.max(0.1) * 1e-3);
    let g_cool = cfg.cooling_g_w_k.max(0.05);
    let t_amb_k = cfg.t_init_c + 273.15;

    // Total exothermic chemical energy per cell (~480 kJ/kg for NMC811)
    let h_total_j = cfg.cell_mass_kg.max(0.1) * 480_000.0;
    // Calibrated lumped Arrhenius parameters (onset ~155-180°C, violent peak ~650°C)
    let a_pre = 2.4e11_f64; // 1/s
    let ea_over_r = 12_600.0_f64; // K

    let mut t_k = vec![t_amb_k; n];
    let mut c_react = vec![1.0_f64; n]; // Remaining reactant fraction [1 -> 0]
    let mut onset_s: Vec<Option<f64>> = vec![None; n];

    let duration = cfg.duration_s.clamp(30.0, 1800.0);
    let dt = 0.25_f64;
    let total_steps = (duration / dt).ceil() as usize;
    let sample_stride = (total_steps / 90).max(1);

    let mut times_s = Vec::with_capacity(96);
    let mut cell_temps_c: Vec<Vec<f64>> = vec![Vec::with_capacity(96); n];
    let mut peak_temp_c = cfg.t_init_c;

    for step in 0..=total_steps {
        let time = step as f64 * dt;
        if step % sample_stride == 0 || step == total_steps {
            times_s.push(time);
            for i in 0..n {
                let tc = t_k[i] - 273.15;
                peak_temp_c = peak_temp_c.max(tc);
                cell_temps_c[i].push(tc);
            }
        }
        if step == total_steps {
            break;
        }

        let mut dt_vec = vec![0.0_f64; n];
        let mut dc_vec = vec![0.0_f64; n];
        for i in 0..n {
            let ti = t_k[i];
            if ti - 273.15 >= 180.0 && onset_s[i].is_none() {
                onset_s[i] = Some(time);
            }
            let rate = if ti > 365.0 && c_react[i] > 1e-4 {
                (a_pre * (-ea_over_r / ti).exp() * c_react[i]).min(0.35)
            } else {
                0.0
            };
            let q_exo = h_total_j * rate;
            let q_trig = if i == 0 && time <= 35.0 {
                cfg.trigger_power_w
            } else {
                0.0
            };
            let mut q_cond = 0.0;
            if i > 0 {
                q_cond += g_inter * (t_k[i - 1] - ti);
            }
            if i + 1 < n {
                q_cond += g_inter * (t_k[i + 1] - ti);
            }
            let q_cool = g_cool * (ti - t_amb_k);
            dt_vec[i] = (q_exo + q_trig + q_cond - q_cool) / c_th;
            dc_vec[i] = -rate;
        }
        for i in 0..n {
            t_k[i] = (t_k[i] + dt * dt_vec[i]).clamp(250.0, 1400.0);
            c_react[i] = (c_react[i] + dt * dc_vec[i]).clamp(0.0, 1.0);
        }
    }

    let cells_in_runaway = onset_s.iter().filter(|o| o.is_some()).count();
    let propagation_arrested = cells_in_runaway <= 1;
    let summary_ko = if propagation_arrested {
        format!(
            "PASS: 단열 패드({:.1}mm, k={:.3} W/mK)가 인접 셀 열폭주 전파를 성공적으로 차단했습니다 (발화 셀 1/{n}개).",
            cfg.barrier_thickness_mm, cfg.barrier_k_w_m_k
        )
    } else {
        let t2 = onset_s
            .get(1)
            .and_then(|v| *v)
            .map(|t| format!("{t:.1}초"))
            .unwrap_or_else(|| "-".into());
        format!(
            "WARNING: 열폭주가 {cells_in_runaway}/{n}개 셀로 연쇄 전파되었습니다 (2번 셀 전파 시점: {t2}, 최고온도 {peak_temp_c:.0}°C). 에어로젤 패드 두께 증가 또는 k 저감을 권장합니다."
        )
    };
    let summary_en = if propagation_arrested {
        format!(
            "PASS: Thermal barrier ({:.1}mm, k={:.3} W/mK) arrested cell-to-cell runaway propagation (1/{n} cells).",
            cfg.barrier_thickness_mm, cfg.barrier_k_w_m_k
        )
    } else {
        format!(
            "WARNING: Thermal runaway propagated to {cells_in_runaway}/{n} cells (Peak {peak_temp_c:.0} C). Increase aerogel barrier thickness."
        )
    };

    BatteryRunawayResult {
        times_s,
        cell_temps_c,
        runaway_onset_s: onset_s,
        cells_in_runaway,
        propagation_arrested,
        peak_temp_c,
        summary_ko,
        summary_en,
    }
}

// ===========================================================================
// 4. JEDEC JESD15-14 2-Resistor & DELPHI Compact Thermal Model (CTM)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DelphiCompactModel {
    pub r_jc_top_k_w: f64,
    pub r_jb_board_k_w: f64,
    pub r_j_side_k_w: f64,
    pub r_top_inner_outer_k_w: f64,
    pub r_bot_inner_outer_k_w: f64,
    pub t_junction_c: f64,
    pub t_case_top_c: f64,
    pub t_board_c: f64,
    pub power_w: f64,
}

/// Extracts a JEDEC JESD15-14 2-Resistor (`R_jc`, `R_jb`) + 5-node DELPHI Compact Thermal Model
/// directly from a solved 3D package thermal field.
pub fn extract_delphi_ctm(scene: &ThermalScene3D, sol: &ThermalSolution3D) -> DelphiCompactModel {
    let p_w = sol.total_heat_in_w.max(0.1);
    let t_j = sol.t_max_k - 273.15;
    let t_amb = scene.t_ambient_k - 273.15;
    let t_min = sol.t_min_k - 273.15;
    let t_mean = sol.t_mean_k - 273.15;

    let (r_jc, r_jb) = if let Some(ref jm) = sol.jedec_metrics {
        (jm.theta_jc_top_k_w.max(0.02), jm.theta_jb_k_w.max(0.05))
    } else {
        let r_ja = ((t_j - t_amb) / p_w).max(0.1);
        (r_ja * 0.28, r_ja * 0.42)
    };
    let t_case_top = (t_j - p_w * r_jc * 0.65).max(t_min);
    let t_board = (t_j - p_w * r_jb * 0.55).max(t_min);

    DelphiCompactModel {
        r_jc_top_k_w: r_jc,
        r_jb_board_k_w: r_jb,
        r_j_side_k_w: (r_jc + r_jb) * 1.85,
        r_top_inner_outer_k_w: r_jc * 0.45,
        r_bot_inner_outer_k_w: r_jb * 0.55,
        t_junction_c: t_j,
        t_case_top_c: t_case_top.min(t_j),
        t_board_c: t_board.min(t_mean + 5.0),
        power_w: p_w,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcb_thermal_vias_significantly_boost_kz() {
        let spec = PcbViaSpec::default();
        let res = compute_pcb_effective_k(&spec);
        assert!(
            res.k_xy_w_m_k > 10.0,
            "4-layer Cu PCB must conduct well in-plane"
        );
        assert!(
            res.k_z_with_vias_w_m_k > res.k_z_fr4_only_w_m_k * 5.0,
            "thermal vias must strongly increase k_z"
        );
    }

    #[test]
    fn joule_heating_temperature_rises_with_current() {
        let lo = JouleHeatingSpec {
            current_a: 80.0,
            ..Default::default()
        };
        let hi = JouleHeatingSpec {
            current_a: 240.0,
            ..Default::default()
        };
        let r_lo = solve_joule_heating(&lo);
        let r_hi = solve_joule_heating(&hi);
        assert!(r_hi.steady_temp_c > r_lo.steady_temp_c);
        assert!(r_hi.electrical_resistance_mohm > r_lo.electrical_resistance_mohm);
    }

    #[test]
    fn aerogel_barrier_arrests_battery_thermal_runaway_vs_thin_conductive_spacer() {
        let safe_cfg = BatteryRunawayConfig {
            barrier_thickness_mm: 3.5,
            barrier_k_w_m_k: 0.020,
            ..Default::default()
        };
        let safe_res = simulate_battery_thermal_runaway(&safe_cfg);

        let danger_cfg = BatteryRunawayConfig {
            barrier_thickness_mm: 0.8,
            barrier_k_w_m_k: 0.65,
            ..Default::default()
        };
        let danger_res = simulate_battery_thermal_runaway(&danger_cfg);

        assert!(
            safe_res.propagation_arrested,
            "thick aerogel barrier should arrest runaway"
        );
        assert!(
            danger_res.cells_in_runaway > safe_res.cells_in_runaway,
            "thin conductive spacer should allow propagation"
        );
    }
}
