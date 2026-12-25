//! Industry-Specialized Commercial Thermal Physics Models:
//! 1. PCB Copper Trace Fill & Thermal Via Array Orthotropic Conductivity Calculator (`compute_pcb_effective_k`)
//! 2. Electro-Thermal Busbar / Trace Joule Heating (`solve_joule_heating`, `q''' = J^2 / sigma(T)`)
//! 3. EV/ESS Lithium-Ion Battery Thermal Runaway Propagation (Arrhenius Exothermic Kinetics + Barrier Pad)
//! 4. JEDEC 2-Resistor (JESD15-3) & DELPHI (JESD15-4) Compact Thermal Model (CTM) Extraction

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

/// Computes orthotropic PCB thermal conductivities (`k_xy` in-plane parallel network, `k_z` through-plane
/// series FR4/Cu + parallel thermal via barrels).
///
/// Etched layers count as `fill * k_Cu + (1 - fill) * k_FR4`, the upper bound for patterned copper: isolated
/// traces crossing the heat path conduct less.
pub fn compute_pcb_effective_k(spec: &PcbViaSpec) -> PcbEffectiveConductivity {
    let k_cu = 385.0_f64;
    let k_fr4 = 0.30_f64;
    let t_total = spec.board_thickness_mm.max(1e-3) * 1e-3;
    let t_cu_total = (spec.copper_layers as f64 * spec.copper_oz.max(0.0) * 34.8e-6).min(t_total);
    let t_fr4 = t_total - t_cu_total;
    let fill = spec.copper_fill_frac.clamp(0.0, 1.0);

    // In-plane effective conductivity (parallel conduction through Cu layers + FR4)
    let k_layer_eff = k_cu * fill + k_fr4 * (1.0 - fill);
    let k_xy = (t_cu_total * k_layer_eff + t_fr4 * k_fr4) / t_total;

    // Through-plane FR4+Cu series resistance (without vias)
    let r_z_base = t_cu_total / k_layer_eff + t_fr4 / k_fr4;
    let k_z_base = t_total / r_z_base;

    // Parallel thermal via barrel + fill conductance per unit pitch cell (vias at most touching)
    let drill = spec.via_drill_mm.max(0.0) * 1e-3;
    let pitch = (spec.via_pitch_mm.max(1e-3) * 1e-3).max(drill);
    let r_outer = 0.5 * drill;
    let r_inner = (r_outer - spec.via_plating_um.max(0.0) * 1e-6).max(0.0);
    let a_cell = pitch * pitch;
    let f_barrel = std::f64::consts::PI * (r_outer * r_outer - r_inner * r_inner) / a_cell;
    let f_fill = std::f64::consts::PI * r_inner * r_inner / a_cell;
    let f_board = 1.0 - f_barrel - f_fill;

    let k_z_via = f_board * k_z_base + f_barrel * k_cu + f_fill * spec.via_fill_k_w_m_k.max(0.0);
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
    /// Steady conductor temperature, at most the melting point of copper (`1084.6 °C`).
    pub steady_temp_c: f64,
    /// Above `180 °C`, or no steady state at all.
    pub thermal_runaway_warning: bool,
    /// `false` when `I^2 dR/dT >= h A`: the heating outgrows the cooling and the temperature rises until the
    /// conductor fails. The other values then describe the conductor at `steady_temp_c`.
    #[serde(default)]
    pub steady_state_exists: bool,
}

/// Temperatures above the melting point of copper are not reported `[°C]`.
const CONDUCTOR_T_LIMIT_C: f64 = 1084.6;

/// Solves coupled electro-thermal Joule heating `P(T) = I^2 R(20C) [1 + alpha (T - 20)] = h A (T - T_amb)`.
pub fn solve_joule_heating(spec: &JouleHeatingSpec) -> JouleHeatingResult {
    let l = spec.length_mm.max(1e-6) * 1e-3;
    let a_c = spec.cross_section_mm2.max(1e-9) * 1e-6;
    let a_surf = spec.perimeter_mm.max(0.0) * 1e-3 * l;
    let r20 = spec.rho_20c_ohm_m * l / a_c;
    let i2 = spec.current_a * spec.current_a;
    let ha = spec.h_conv_w_m2_k.max(0.0) * a_surf;

    // ha (T - Tamb) = P(Tamb) + i2 r20 alpha (T - Tamb), solvable only while `cooling` stays positive
    let p_amb = i2 * r20 * (1.0 + spec.alpha_tcr_1_k * (spec.t_ambient_c - 20.0));
    let cooling = ha - i2 * r20 * spec.alpha_tcr_1_k;
    let (t_raw, exists) = if p_amb <= 0.0 {
        (spec.t_ambient_c, true)
    } else if cooling > 0.0 {
        (spec.t_ambient_c + p_amb / cooling, true)
    } else {
        (f64::INFINITY, false)
    };
    let t_steady = t_raw.min(CONDUCTOR_T_LIMIT_C.max(spec.t_ambient_c));
    let runaway = t_raw > 180.0;
    let r_hot = r20 * (1.0 + spec.alpha_tcr_1_k * (t_steady - 20.0));
    let p_w = i2 * r_hot;

    JouleHeatingResult {
        current_density_a_mm2: spec.current_a / spec.cross_section_mm2.max(1e-9),
        electrical_resistance_mohm: r_hot * 1e3,
        voltage_drop_mv: spec.current_a * r_hot * 1e3,
        joule_power_w: p_w,
        steady_temp_c: t_steady,
        thermal_runaway_warning: runaway,
        steady_state_exists: exists,
    }
}

// ===========================================================================
// 3. EV/ESS Lithium-Ion Battery Thermal Runaway Propagation (Arrhenius Kinetics)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatteryRunawayConfig {
    /// Number of prismatic/pouch cells in series stack (`1..=200`, default `5`).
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
    /// Trigger abuse heat pulse on Cell #1 `[W]` during the first `35 s` (e.g. heater or nail penetration).
    pub trigger_power_w: f64,
    /// Recorded time span `[s]` (`30..=86400`, e.g. `360 s`). The verdict looks beyond it, see
    /// [`BatteryRunawayResult::runaway_onset_s`].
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
    /// First time each cell exceeds runaway onset (`180°C`), `None` if arrested safely! The simulation goes on
    /// after the recorded span until no further cell can ignite, so a time may lie beyond `times_s`.
    pub runaway_onset_s: Vec<Option<f64>>,
    pub cells_in_runaway: usize,
    pub propagation_arrested: bool,
    pub peak_temp_c: f64,
    pub summary_ko: String,
    pub summary_en: String,
}

/// Heat of the trigger pulse is applied to the first cell for this long `[s]`.
const TRIGGER_S: f64 = 35.0;
/// Runaway onset `[K]` (`180 °C`).
const ONSET_K: f64 = 453.15;
/// Below this temperature the lumped decomposition reaction is switched off `[K]`.
const REACTION_START_K: f64 = 365.0;
/// Largest reaction rate, limited by gas venting `[1/s]`.
const MAX_RATE: f64 = 0.35;

/// Arrhenius rate constant of the lumped decomposition reaction `[1/s]`, calibrated for an onset around
/// `155-180 °C`.
fn reaction_k(t: f64) -> f64 {
    if t > REACTION_START_K {
        2.4e11 * (-12_600.0 / t).exp()
    } else {
        0.0
    }
}

/// Reactant left after `dt` of `dc/dt = -min(k c, MAX_RATE)`: linear while venting limits the rate, then
/// exponential. Exact for constant `k`, so it never uses more than there is.
fn reactant_after(c: f64, k: f64, dt: f64) -> f64 {
    let c_switch = MAX_RATE / k.max(1e-300);
    if c <= c_switch {
        return c * (-k * dt).exp();
    }
    let t_linear = (c - c_switch) / MAX_RATE;
    if dt <= t_linear {
        c - MAX_RATE * dt
    } else {
        c_switch * (-k * (dt - t_linear)).exp()
    }
}

/// Heat capacity and conductances of the cell stack.
struct CellStack {
    /// Heat capacity of one cell `[J/K]`.
    c_th: f64,
    /// Conductance of one barrier `[W/K]`.
    g_inter: f64,
    /// Cooling conductance per cell `[W/K]`.
    g_cool: f64,
    t_amb_k: f64,
}

impl CellStack {
    /// Net heat flowing into cell `i` from its neighbours and the cooling plate `[W]`.
    fn inflow(&self, t: &[f64], i: usize) -> f64 {
        let mut q = self.g_cool * (self.t_amb_k - t[i]);
        if i > 0 {
            q += self.g_inter * (t[i - 1] - t[i]);
        }
        if i + 1 < t.len() {
            q += self.g_inter * (t[i + 1] - t[i]);
        }
        q
    }

    /// Backward-Euler step of conduction and cooling with the heat `heat_j` `[J]` released in each cell
    /// (tridiagonal solve). Stable for any barrier; between the cells it conserves energy exactly.
    fn step(&self, t: &mut [f64], heat_j: &[f64], dt: f64, upper: &mut [f64]) {
        let n = t.len();
        let c = self.c_th / dt;
        for i in 0..n {
            let neighbours = usize::from(i > 0) + usize::from(i + 1 < n);
            let mut diag = c + self.g_cool + neighbours as f64 * self.g_inter;
            let mut rhs = c * t[i] + heat_j[i] / dt + self.g_cool * self.t_amb_k;
            if i > 0 {
                diag -= self.g_inter * upper[i - 1];
                rhs += self.g_inter * t[i - 1];
            }
            upper[i] = self.g_inter / diag;
            t[i] = rhs / diag;
        }
        for i in (0..n.saturating_sub(1)).rev() {
            t[i] += upper[i] * t[i + 1];
        }
    }
}

/// Simulates coupled multi-cell Lithium-Ion thermal runaway propagation using Arrhenius
/// SEI + Anode/Cathode exothermic decomposition kinetics (`Q_exo = H * A * exp(-Ea / R T) * c`).
///
/// Time steps adapt so that no cell changes by more than about 1 K per step; conduction and cooling are
/// implicit, and the reaction heat is exactly the consumed share of the stored energy.
pub fn simulate_battery_thermal_runaway(cfg: &BatteryRunawayConfig) -> BatteryRunawayResult {
    let d = BatteryRunawayConfig::default();
    let finite = |v: f64, default: f64| if v.is_finite() { v } else { default };
    let n = cfg.n_cells.clamp(1, 200);
    let mass = finite(cfg.cell_mass_kg, d.cell_mass_kg).max(1e-3);
    let stack = CellStack {
        c_th: mass * 1050.0, // cp [J/(kg·K)]
        g_inter: finite(cfg.barrier_k_w_m_k, d.barrier_k_w_m_k).max(0.0)
            * finite(cfg.face_area_m2, d.face_area_m2).max(0.0)
            / (finite(cfg.barrier_thickness_mm, d.barrier_thickness_mm).max(1e-3) * 1e-3),
        g_cool: finite(cfg.cooling_g_w_k, d.cooling_g_w_k).max(0.0),
        t_amb_k: (finite(cfg.t_init_c, d.t_init_c) + 273.15).max(1.0),
    };
    let t_amb_k = stack.t_amb_k;
    let p_trigger = finite(cfg.trigger_power_w, d.trigger_power_w).max(0.0);
    let duration = finite(cfg.duration_s, d.duration_s).clamp(30.0, 86_400.0);

    // Total exothermic chemical energy per cell (~480 kJ/kg for NMC811)
    let h_total_j = mass * 480_000.0;

    let mut t_k = vec![t_amb_k; n];
    let mut c_react = vec![1.0_f64; n]; // Remaining reactant fraction [1 -> 0]
    let mut onset_s: Vec<Option<f64>> = vec![None; n];
    let mut peak_k = t_amb_k;

    const SAMPLES: usize = 120;
    let mut times_s = vec![0.0];
    let mut cell_temps_c: Vec<Vec<f64>> = vec![vec![t_amb_k - 273.15]; n];

    let mut time = 0.0_f64;
    let (mut heat, mut work) = (vec![0.0_f64; n], vec![0.0_f64; n]);
    // Neighbours warm up slowly behind a good barrier: go on for up to six more hours
    let t_stop = duration + 21_600.0;
    while time < t_stop {
        let recording = times_s.len() <= SAMPLES;
        let hottest = t_k.iter().copied().fold(0.0, f64::max);
        // Once everything is cold or has reacted, no further cell can ignite
        if !recording && (hottest < REACTION_START_K || onset_s.iter().all(|o| o.is_some())) {
            break;
        }
        let next_sample = if recording {
            duration * times_s.len() as f64 / SAMPLES as f64
        } else {
            t_stop
        };
        let trigger_on = time < TRIGGER_S;
        let mut dt = if recording { 0.25_f64 } else { 1.0 };
        for i in 0..n {
            let rate = (reaction_k(t_k[i]) * c_react[i]).min(MAX_RATE);
            let trigger = if i == 0 && trigger_on { p_trigger } else { 0.0 };
            // Heating rate [K/s] at the start of the step
            work[i] = (h_total_j * rate + trigger + stack.inflow(&t_k, i)) / stack.c_th;
            dt = dt.min(1.0 / work[i].abs().max(1e-9)).max(1e-3);
        }
        let event = if trigger_on {
            next_sample.min(TRIGGER_S)
        } else {
            next_sample
        };
        if time + dt >= event {
            dt = event - time;
            time = event;
        } else {
            time += dt;
        }
        for i in 0..n {
            // Rate constant at the predicted mid-step temperature
            let after = reactant_after(c_react[i], reaction_k(t_k[i] + 0.5 * dt * work[i]), dt);
            let trigger = if i == 0 && trigger_on { p_trigger } else { 0.0 };
            heat[i] = h_total_j * (c_react[i] - after) + trigger * dt;
            c_react[i] = after;
        }
        stack.step(&mut t_k, &heat, dt, &mut work);
        for i in 0..n {
            peak_k = peak_k.max(t_k[i]);
            if t_k[i] >= ONSET_K && onset_s[i].is_none() {
                onset_s[i] = Some(time);
            }
        }
        if recording && time >= next_sample {
            times_s.push(time);
            for (row, t) in cell_temps_c.iter_mut().zip(&t_k) {
                row.push(t - 273.15);
            }
        }
    }
    let peak_temp_c = peak_k - 273.15;

    let cells_in_runaway = onset_s.iter().filter(|o| o.is_some()).count();
    let propagation_arrested = cells_in_runaway <= 1;
    let late = onset_s.iter().flatten().filter(|t| **t > duration).count();
    let (pad_mm, pad_k) = (cfg.barrier_thickness_mm, cfg.barrier_k_w_m_k);
    let summary_ko = if cells_in_runaway == 0 {
        format!(
            "PASS: 열폭주가 시작되지 않았습니다 (발화 셀 0/{n}개, 최고온도 {peak_temp_c:.0}°C)."
        )
    } else if propagation_arrested {
        format!(
            "PASS: 단열 패드({pad_mm:.1}mm, k={pad_k:.3} W/mK)가 인접 셀 열폭주 전파를 성공적으로 차단했습니다 (발화 셀 1/{n}개)."
        )
    } else {
        let t2 = onset_s
            .get(1)
            .and_then(|v| *v)
            .map(|t| format!("{t:.1}초"))
            .unwrap_or_else(|| "-".into());
        let after = if late > 0 {
            format!(" 이 중 {late}개 셀은 기록 구간({duration:.0}초) 이후에 발화합니다.")
        } else {
            String::new()
        };
        format!(
            "WARNING: 열폭주가 {cells_in_runaway}/{n}개 셀로 연쇄 전파되었습니다 (2번 셀 전파 시점: {t2}, 최고온도 {peak_temp_c:.0}°C).{after} 에어로젤 패드 두께 증가 또는 k 저감을 권장합니다."
        )
    };
    let summary_en = if cells_in_runaway == 0 {
        format!("PASS: No thermal runaway was triggered (0/{n} cells, peak {peak_temp_c:.0} C).")
    } else if propagation_arrested {
        format!(
            "PASS: Thermal barrier ({pad_mm:.1}mm, k={pad_k:.3} W/mK) arrested cell-to-cell runaway propagation (1/{n} cells)."
        )
    } else {
        let after = if late > 0 {
            format!(" {late} of them ignite after the recorded {duration:.0} s.")
        } else {
            String::new()
        };
        format!(
            "WARNING: Thermal runaway propagated to {cells_in_runaway}/{n} cells (Peak {peak_temp_c:.0} C).{after} Increase aerogel barrier thickness."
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
// 4. JEDEC 2-Resistor (JESD15-3) & DELPHI (JESD15-4) Compact Thermal Model (CTM)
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

/// Extracts a JEDEC 2-Resistor (`R_jc`, `R_jb`) + 5-node DELPHI Compact Thermal Model from a solved 3D
/// package thermal field.
///
/// `R_jc`, `R_jb` and the node temperatures come from the JEDEC metrics of the field. The side and the
/// inner/outer resistances are fixed ratios of them, not a fit over the DELPHI boundary-condition set.
pub fn extract_delphi_ctm(scene: &ThermalScene3D, sol: &ThermalSolution3D) -> DelphiCompactModel {
    let t_amb = scene.t_ambient_k - 273.15;
    let (r_jc, r_jb, t_j, t_case, t_board, p_w) = if let Some(ref jm) = sol.jedec_metrics {
        (
            jm.theta_jc_top_k_w,
            jm.theta_jb_k_w,
            jm.t_junction_c,
            jm.t_case_top_c,
            jm.t_board_c,
            jm.power_w,
        )
    } else {
        // No package metrics: split the junction-to-ambient rise
        let t_j = sol.t_max_k - 273.15;
        let p_w = sol.total_heat_in_w;
        let r_ja = if p_w > 0.0 {
            (t_j - t_amb).max(0.0) / p_w
        } else {
            0.0
        };
        let (r_jc, r_jb) = (0.28 * r_ja, 0.42 * r_ja);
        (r_jc, r_jb, t_j, t_j - p_w * r_jc, t_j - p_w * r_jb, p_w)
    };

    DelphiCompactModel {
        r_jc_top_k_w: r_jc,
        r_jb_board_k_w: r_jb,
        r_j_side_k_w: (r_jc + r_jb) * 1.85,
        r_top_inner_outer_k_w: r_jc * 0.45,
        r_bot_inner_outer_k_w: r_jb * 0.55,
        t_junction_c: t_j,
        t_case_top_c: t_case,
        t_board_c: t_board,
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

    #[test]
    fn pcb_limits_are_bare_laminate_and_solid_copper_and_vias_add_in_parallel() {
        let bare = PcbViaSpec {
            copper_layers: 0,
            via_drill_mm: 0.0,
            ..Default::default()
        };
        let r = compute_pcb_effective_k(&bare);
        // FR4 alone: k = 0.30 W/mK both ways
        assert!((r.k_xy_w_m_k - 0.30).abs() < 1e-9, "k_xy {}", r.k_xy_w_m_k);
        assert!((r.k_z_with_vias_w_m_k - 0.30).abs() < 1e-9);
        assert_eq!(r.via_area_fraction, 0.0);
        let etched = PcbViaSpec {
            copper_fill_frac: 0.0,
            via_drill_mm: 0.0,
            ..Default::default()
        };
        let r = compute_pcb_effective_k(&etched);
        assert!((r.k_xy_w_m_k - 0.30).abs() < 1e-9, "k_xy {}", r.k_xy_w_m_k);

        // Flex board, 0.1 mm thick with two 1 oz planes: (69.6 um * 385 + 30.4 um * 0.3) / 100 um
        let flex = PcbViaSpec {
            board_thickness_mm: 0.1,
            copper_layers: 2,
            copper_fill_frac: 1.0,
            ..Default::default()
        };
        let r = compute_pcb_effective_k(&flex);
        assert!(
            (r.k_xy_w_m_k / 268.05 - 1.0).abs() < 1e-3,
            "{}",
            r.k_xy_w_m_k
        );

        // 0.1 mm microvias, 20 um plating, 0.25 mm pitch:
        // barrel area pi (50^2 - 30^2) um2 = 5026.5 um2 of 62500 um2, fill 2827.4 um2
        let micro = PcbViaSpec {
            copper_layers: 0,
            via_drill_mm: 0.1,
            via_plating_um: 20.0,
            via_pitch_mm: 0.25,
            via_fill_k_w_m_k: 0.35,
            ..Default::default()
        };
        let exact: f64 = 385.0 * 5026.548 / 62500.0
            + 0.35 * 2827.433 / 62500.0
            + 0.30 * (62500.0 - 7853.982) / 62500.0;
        let k = compute_pcb_effective_k(&micro).k_z_with_vias_w_m_k;
        assert!(
            (k / exact - 1.0).abs() < 1e-5,
            "k_z {k}, hand value {exact}"
        );
    }

    #[test]
    fn joule_heating_balances_and_stays_monotonic_through_the_runaway_limit() {
        // P = I^2 R(T) = h A (T - Ta) has a solution only below I_crit^2 = h A / (R20 alpha)
        let base = JouleHeatingSpec::default();
        let ha = base.h_conv_w_m2_k * base.perimeter_mm * 1e-3 * base.length_mm * 1e-3;
        let r20 = base.rho_20c_ohm_m * base.length_mm * 1e-3 / (base.cross_section_mm2 * 1e-6);
        let i_crit = (ha / (r20 * base.alpha_tcr_1_k)).sqrt();
        let mut last = base.t_ambient_c;
        for k in 0..=60 {
            let spec = JouleHeatingSpec {
                current_a: i_crit * k as f64 / 40.0,
                ..base.clone()
            };
            let r = solve_joule_heating(&spec);
            assert!(r.steady_temp_c.is_finite());
            assert!(
                r.steady_temp_c >= last - 1e-9,
                "{} A: {} C after {last} C",
                spec.current_a,
                r.steady_temp_c
            );
            last = r.steady_temp_c;
            if k < 25 {
                let out = ha * (r.steady_temp_c - spec.t_ambient_c);
                assert!((r.joule_power_w - out).abs() < 1e-9 * out.max(1.0));
            }
            if k >= 40 {
                assert!(r.thermal_runaway_warning);
            }
        }
    }

    #[test]
    fn small_traces_are_not_rounded_up_or_flagged() {
        // 0.5 mm long bond trace, 35 um x 0.2 mm, perimeter 0.47 mm, idle
        let spec = JouleHeatingSpec {
            current_a: 0.0,
            length_mm: 0.5,
            cross_section_mm2: 0.007,
            perimeter_mm: 0.47,
            h_conv_w_m2_k: 4.0,
            ..Default::default()
        };
        let r = solve_joule_heating(&spec);
        assert!(!r.thermal_runaway_warning);
        assert!(
            (r.steady_temp_c - 40.0).abs() < 1e-9,
            "{} C",
            r.steady_temp_c
        );
        // R(40 C) = 1.724e-8 * 0.5e-3 / 7e-9 * (1 + 0.00393 * 20) = 1.3282 mOhm
        assert!((r.electrical_resistance_mohm / 1.32823 - 1.0).abs() < 1e-4);
    }

    /// Reference integration of the documented cell model: classical RK4 with 2 ms steps. Returns onset
    /// times and the peak temperature.
    fn reference_runaway(cfg: &BatteryRunawayConfig) -> (Vec<Option<f64>>, f64) {
        let n = cfg.n_cells;
        let c_th = cfg.cell_mass_kg * 1050.0;
        let h_tot = cfg.cell_mass_kg * 480_000.0;
        let g = cfg.barrier_k_w_m_k * cfg.face_area_m2 / (cfg.barrier_thickness_mm * 1e-3);
        let ta = cfg.t_init_c + 273.15;
        let rhs = |time: f64, y: &[f64]| -> Vec<f64> {
            let mut d = vec![0.0; 2 * n];
            for i in 0..n {
                let (t, c) = (y[i], y[n + i].max(0.0));
                let rate = if t > 365.0 {
                    (2.4e11 * (-12_600.0 / t).exp() * c).min(0.35)
                } else {
                    0.0
                };
                let mut q = h_tot * rate - cfg.cooling_g_w_k * (t - ta);
                if i == 0 && time < 35.0 {
                    q += cfg.trigger_power_w;
                }
                if i > 0 {
                    q += g * (y[i - 1] - t);
                }
                if i + 1 < n {
                    q += g * (y[i + 1] - t);
                }
                d[i] = q / c_th;
                d[n + i] = -rate;
            }
            d
        };
        let mut y = vec![ta; n];
        y.extend(vec![1.0; n]);
        let mut onset = vec![None; n];
        let mut peak = ta;
        let dt = 2e-3;
        for step in 0..(cfg.duration_s / dt) as usize {
            let time = step as f64 * dt;
            let at = |k: &[f64], f: f64| -> Vec<f64> {
                y.iter().zip(k).map(|(a, b)| a + f * dt * b).collect()
            };
            let k1 = rhs(time, &y);
            let k2 = rhs(time, &at(&k1, 0.5));
            let k3 = rhs(time, &at(&k2, 0.5));
            let k4 = rhs(time, &at(&k3, 1.0));
            for i in 0..2 * n {
                y[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            for i in 0..n {
                peak = f64::max(peak, y[i]);
                if y[i] >= 453.15 && onset[i].is_none() {
                    onset[i] = Some(time + dt);
                }
            }
        }
        (onset, peak - 273.15)
    }

    #[test]
    fn runaway_matches_a_fine_reference_integration() {
        for (thickness, k) in [(2.0, 0.035), (1.0, 0.45), (0.8, 0.65), (0.3, 1.5)] {
            let cfg = BatteryRunawayConfig {
                barrier_thickness_mm: thickness,
                barrier_k_w_m_k: k,
                ..Default::default()
            };
            let r = simulate_battery_thermal_runaway(&cfg);
            let (onset, peak) = reference_runaway(&cfg);
            assert!(
                (r.peak_temp_c - peak).abs() < 3.0,
                "k={k}: peak {} C, reference {peak} C",
                r.peak_temp_c
            );
            for (i, (a, b)) in r.runaway_onset_s.iter().zip(&onset).enumerate() {
                if let Some(b) = b {
                    let a = a.unwrap_or(f64::NAN);
                    assert!(
                        (a - b).abs() < 0.3,
                        "k={k} cell {i}: onset {a} s, reference {b} s"
                    );
                }
            }
        }
    }

    #[test]
    fn runaway_never_releases_more_than_the_stored_energy() {
        // Adiabatic stack without barrier: everything reacts, so the final heat content is the trigger
        // energy plus 480 kJ/kg per cell, cp = 1050 J/kgK
        let cfg = BatteryRunawayConfig {
            n_cells: 4,
            barrier_thickness_mm: 0.5,
            barrier_k_w_m_k: 1.0,
            cooling_g_w_k: 0.0,
            duration_s: 900.0,
            ..Default::default()
        };
        let r = simulate_battery_thermal_runaway(&cfg);
        assert_eq!(r.cells_in_runaway, 4);
        let stored: f64 = r
            .cell_temps_c
            .iter()
            .map(|t| (t.last().unwrap() - cfg.t_init_c) * cfg.cell_mass_kg * 1050.0)
            .sum();
        let supplied = cfg.trigger_power_w * 35.0 + 4.0 * cfg.cell_mass_kg * 480_000.0;
        assert!(
            (stored / supplied - 1.0).abs() < 2e-3,
            "{stored} J of {supplied} J"
        );
    }

    #[test]
    fn verdict_does_not_depend_on_the_plotted_horizon() {
        let long = BatteryRunawayConfig {
            barrier_thickness_mm: 1.0,
            barrier_k_w_m_k: 0.45,
            ..Default::default()
        };
        let full = simulate_battery_thermal_runaway(&long);
        assert!(!full.propagation_arrested);
        let second = full.runaway_onset_s[1].unwrap();
        let short = BatteryRunawayConfig {
            duration_s: second - 10.0,
            ..long
        };
        let r = simulate_battery_thermal_runaway(&short);
        assert!((r.times_s.last().unwrap() - short.duration_s).abs() < 1e-9);
        assert!(!r.propagation_arrested, "{}", r.summary_en);
        assert!(!r.summary_en.contains("PASS"));
        assert_eq!(r.cells_in_runaway, full.cells_in_runaway);

        // No trigger, no runaway: the summary must not claim that one cell ignited
        let idle = simulate_battery_thermal_runaway(&BatteryRunawayConfig {
            trigger_power_w: 0.0,
            ..Default::default()
        });
        assert_eq!(idle.cells_in_runaway, 0);
        assert!(idle.summary_en.contains("0/5") && idle.summary_ko.contains("0/5"));
    }

    #[test]
    fn extreme_or_invalid_battery_inputs_stay_finite() {
        let d = BatteryRunawayConfig::default();
        let cases = [
            BatteryRunawayConfig {
                cell_mass_kg: f64::NAN,
                ..d.clone()
            },
            BatteryRunawayConfig {
                t_init_c: f64::NAN,
                ..d.clone()
            },
            BatteryRunawayConfig {
                duration_s: f64::INFINITY,
                ..d.clone()
            },
            BatteryRunawayConfig {
                trigger_power_w: f64::NAN,
                ..d.clone()
            },
            // Metal contact between light cells: explicit 0.25 s steps oscillate here
            BatteryRunawayConfig {
                cell_mass_kg: 0.05,
                barrier_k_w_m_k: 200.0,
                barrier_thickness_mm: 0.1,
                trigger_power_w: 100.0,
                ..d.clone()
            },
            BatteryRunawayConfig { n_cells: 0, ..d },
        ];
        for cfg in cases {
            let r = simulate_battery_thermal_runaway(&cfg);
            assert!(r.peak_temp_c.is_finite());
            for t in r.cell_temps_c.iter().flatten() {
                assert!(
                    t.is_finite() && *t > 0.0 && *t < 2000.0,
                    "{t} C from {cfg:?}"
                );
            }
            assert!(r.cell_temps_c.iter().all(|c| c.len() == r.times_s.len()));
        }
    }

    #[test]
    fn delphi_nodes_satisfy_their_own_resistance_definitions() {
        use crate::mesh3d::ThermalPreset3D;
        let mut scene = ThermalScene3D::from_preset(ThermalPreset3D::MultiChipPcb);
        scene.grid_resolution = 24;
        let sol = crate::solver3d::solve_thermal_3d(&scene).unwrap();
        let jm = sol.jedec_metrics.clone().unwrap();
        let m = extract_delphi_ctm(&scene, &sol);
        // The compact model must report the temperatures its resistances were derived from
        assert!(
            (m.t_case_top_c - jm.t_case_top_c).abs() < 1e-9,
            "{} vs {}",
            m.t_case_top_c,
            jm.t_case_top_c
        );
        assert!(
            (m.t_board_c - jm.t_board_c).abs() < 1e-9,
            "{} vs {}",
            m.t_board_c,
            jm.t_board_c
        );
        assert!((m.t_junction_c - jm.t_junction_c).abs() < 1e-9);
        assert!(
            (m.power_w - jm.power_w).abs() < 1e-9,
            "{} vs {}",
            m.power_w,
            jm.power_w
        );
    }
}
