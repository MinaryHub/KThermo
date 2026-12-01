//! Expert ASHRAE Psychrometrics & HVAC Moist-Air Process Solver:
//! - Exact IAPWS-95/Wagner water-vapor saturation pressure `P_ws(T)` via `kthermo_core::fluids`
//! - Evaluates humidity ratio `W`, dew-point `T_dp`, wet-bulb `T_wb` (exact adiabatic saturation root),
//!   moist-air enthalpy `h [J/kg_da]`, specific volume `v [m^3/kg_da]`, and ASHRAE 55 thermal comfort check
//! - HVAC cooling & dehumidification coil (ADP + bypass factor -> sensible/latent load, SHR, condensate kg/h)
//! - Adiabatic two-stream air mixing (outdoor fresh air + return air)

use serde::{Deserialize, Serialize};

use crate::fluids::{saturation_at_t, FluidKind};

/// Molecular weight ratio `M_water / M_dry_air`.
const MOL_RATIO: f64 = 0.621_945;

/// Water vapor saturation pressure [Pa] for moist air (`-20 °C .. 95 °C`).
pub fn water_psat_pa(t_k: f64) -> f64 {
    let tc = (t_k - 273.15).clamp(-40.0, 120.0);
    if tc >= 0.01 {
        if let Ok(sat) = saturation_at_t(FluidKind::Water, tc + 273.15) {
            return sat.p_sat_pa;
        }
    }
    // Magnus-Tetens fallback for sub-freezing moist air
    610.94 * (17.625 * tc / (tc + 243.04)).exp()
}

/// Dew-point temperature [K] from vapor partial pressure `pv_pa` via bisection on `water_psat_pa`.
fn dew_point_from_pv(pv_pa: f64) -> f64 {
    if pv_pa <= 1.0 {
        return 233.15;
    }
    let mut lo = 233.15;
    let mut hi = 373.15;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if water_psat_pa(mid) < pv_pa {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Adiabatic saturation wet-bulb temperature [K] solving ASHRAE exact energy balance.
fn solve_wet_bulb_k(t_db_k: f64, w_target: f64, p_total_pa: f64) -> f64 {
    let t_db_c = t_db_k - 273.15;
    let residual = |twb_c: f64| -> f64 {
        let pws = water_psat_pa(twb_c + 273.15).min(p_total_pa * 0.99);
        let ws = MOL_RATIO * pws / (p_total_pa - pws).max(1.0);
        // ASHRAE Handbook Fundamentals Eq. (35):
        let w_calc = ((2501.0 - 2.326 * twb_c) * ws - 1.006 * (t_db_c - twb_c))
            / (2501.0 + 1.86 * t_db_c - 4.186 * twb_c).max(100.0);
        w_calc - w_target
    };
    let mut lo = -35.0_f64;
    let mut hi = t_db_c;
    if residual(hi) <= 0.0 {
        return t_db_k;
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi) + 273.15
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PsychroState {
    pub p_total_pa: f64,
    pub t_db_k: f64,
    pub t_wb_k: f64,
    pub t_dp_k: f64,
    /// Relative humidity `0.0..=1.0`.
    pub rh: f64,
    /// Humidity ratio `W` [kg_water / kg_dry_air].
    pub humidity_ratio_kg_kg: f64,
    pub vapor_pressure_pa: f64,
    pub sat_vapor_pressure_pa: f64,
    /// Moist-air specific enthalpy [J/kg_dry_air] (0 °C dry air reference).
    pub enthalpy_j_kg_da: f64,
    /// Specific volume [m^3/kg_dry_air].
    pub specific_volume_m3_kg_da: f64,
    /// Moist-air bulk density [kg_moist_air / m^3].
    pub density_kg_m3: f64,
    pub degree_of_saturation: f64,
    pub in_ashrae55_comfort: bool,
}

impl PsychroState {
    pub fn t_db_c(&self) -> f64 {
        self.t_db_k - 273.15
    }
    pub fn t_wb_c(&self) -> f64 {
        self.t_wb_k - 273.15
    }
    pub fn t_dp_c(&self) -> f64 {
        self.t_dp_k - 273.15
    }
    pub fn w_g_per_kg(&self) -> f64 {
        self.humidity_ratio_kg_kg * 1e3
    }
    pub fn h_kj_per_kg(&self) -> f64 {
        self.enthalpy_j_kg_da * 1e-3
    }
}

/// Evaluates moist-air state from Dry-Bulb Temperature `T_db` [K], Relative Humidity `rh` (0..1), and Total Pressure `P` [Pa].
pub fn psychro_from_tdb_rh(t_db_k: f64, rh: f64, p_total_pa: f64) -> PsychroState {
    let p_tot = p_total_pa.max(30_000.0);
    let t_k = t_db_k.clamp(233.15, 368.15);
    let rh_c = rh.clamp(0.001, 1.0);
    let p_ws = water_psat_pa(t_k).min(p_tot * 0.98);
    let p_v = (rh_c * p_ws).min(p_tot * 0.98);
    let w = (MOL_RATIO * p_v / (p_tot - p_v).max(1.0)).max(0.0);
    let w_sat = (MOL_RATIO * p_ws / (p_tot - p_ws).max(1.0)).max(1e-9);
    let t_c = t_k - 273.15;
    let h_j_kg = (1.006 * t_c + w * (2501.0 + 1.86 * t_c)) * 1e3;
    let v_m3_kg = 287.042 * t_k * (1.0 + 1.607_858 * w) / p_tot;
    let rho = (1.0 + w) / v_m3_kg.max(1e-6);
    let t_dp_k = dew_point_from_pv(p_v);
    let t_wb_k = solve_wet_bulb_k(t_k, w, p_tot);
    let comfort = (20.0..=26.5).contains(&t_c) && (0.30..=0.65).contains(&rh_c) && w <= 0.0125;

    PsychroState {
        p_total_pa: p_tot,
        t_db_k: t_k,
        t_wb_k,
        t_dp_k,
        rh: rh_c,
        humidity_ratio_kg_kg: w,
        vapor_pressure_pa: p_v,
        sat_vapor_pressure_pa: p_ws,
        enthalpy_j_kg_da: h_j_kg,
        specific_volume_m3_kg_da: v_m3_kg,
        density_kg_m3: rho,
        degree_of_saturation: (w / w_sat).clamp(0.0, 1.0),
        in_ashrae55_comfort: comfort,
    }
}

/// Evaluates moist-air state from Dry-Bulb `T_db` [K] and Humidity Ratio `W` [kg/kg_da].
pub fn psychro_from_tdb_w(t_db_k: f64, w_kg_kg: f64, p_total_pa: f64) -> PsychroState {
    let p_tot = p_total_pa.max(30_000.0);
    let t_k = t_db_k.clamp(233.15, 368.15);
    let p_ws = water_psat_pa(t_k).min(p_tot * 0.98);
    let w = w_kg_kg.max(0.0);
    let p_v = (p_tot * w / (MOL_RATIO + w)).min(p_ws);
    let rh = (p_v / p_ws.max(1.0)).clamp(0.001, 1.0);
    psychro_from_tdb_rh(t_k, rh, p_tot)
}

/// Evaluates moist-air state from Dry-Bulb `T_db` [K] and Wet-Bulb `T_wb` [K].
pub fn psychro_from_tdb_twb(t_db_k: f64, t_wb_k: f64, p_total_pa: f64) -> PsychroState {
    let p_tot = p_total_pa.max(30_000.0);
    let t_db_c = (t_db_k - 273.15).clamp(-35.0, 95.0);
    let t_wb_c = (t_wb_k - 273.15).clamp(-35.0, t_db_c);
    let pws_wb = water_psat_pa(t_wb_c + 273.15).min(p_tot * 0.98);
    let ws_wb = MOL_RATIO * pws_wb / (p_tot - pws_wb).max(1.0);
    let w = (((2501.0 - 2.326 * t_wb_c) * ws_wb - 1.006 * (t_db_c - t_wb_c))
        / (2501.0 + 1.86 * t_db_c - 4.186 * t_wb_c).max(100.0))
    .max(0.0);
    psychro_from_tdb_w(t_db_c + 273.15, w, p_tot)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HvacCoilResult {
    pub inlet: PsychroState,
    pub coil_adp: PsychroState,
    pub outlet: PsychroState,
    pub dry_air_mass_flow_kg_s: f64,
    pub q_total_w: f64,
    pub q_sensible_w: f64,
    pub q_latent_w: f64,
    pub sensible_heat_ratio: f64,
    /// Condensed water removal rate [kg/h] (positive for dehumidification).
    pub condensate_kg_h: f64,
}

/// Models an HVAC cooling/dehumidification or sensible heating coil using Apparatus Dew Point (ADP) + Bypass Factor (BF).
pub fn solve_hvac_coil(
    inlet: &PsychroState,
    t_coil_surface_k: f64,
    bypass_factor: f64,
    air_flow_m3_s: f64,
) -> HvacCoilResult {
    let bf = bypass_factor.clamp(0.02, 0.95);
    let m_da = (air_flow_m3_s.max(0.01) / inlet.specific_volume_m3_kg_da.max(0.1)).max(1e-4);
    let coil_adp = psychro_from_tdb_rh(t_coil_surface_k, 1.0, inlet.p_total_pa);

    let t_out_k = coil_adp.t_db_k + bf * (inlet.t_db_k - coil_adp.t_db_k);
    // Dehumidification occurs only when coil surface is below inlet dew point
    let w_out = if t_coil_surface_k < inlet.t_dp_k {
        coil_adp.humidity_ratio_kg_kg
            + bf * (inlet.humidity_ratio_kg_kg - coil_adp.humidity_ratio_kg_kg)
    } else {
        inlet.humidity_ratio_kg_kg
    };
    let outlet = psychro_from_tdb_w(t_out_k, w_out, inlet.p_total_pa);

    let q_total = m_da * (inlet.enthalpy_j_kg_da - outlet.enthalpy_j_kg_da);
    let cp_m = 1006.0 + 1860.0 * inlet.humidity_ratio_kg_kg;
    let q_sensible = m_da * cp_m * (inlet.t_db_k - outlet.t_db_k);
    let q_latent = q_total - q_sensible;
    let shr = if q_total.abs() > 1.0 {
        (q_sensible / q_total).clamp(-2.0, 2.0)
    } else {
        1.0
    };
    let condensate_kg_h =
        (m_da * (inlet.humidity_ratio_kg_kg - outlet.humidity_ratio_kg_kg) * 3600.0).max(0.0);

    HvacCoilResult {
        inlet: inlet.clone(),
        coil_adp,
        outlet,
        dry_air_mass_flow_kg_s: m_da,
        q_total_w: q_total,
        q_sensible_w: q_sensible,
        q_latent_w: q_latent,
        sensible_heat_ratio: shr,
        condensate_kg_h,
    }
}

/// Adiabatic mixing of two moist-air streams `(a, m_da_a)` and `(b, m_da_b)`.
pub fn solve_hvac_adiabatic_mixing(
    a: &PsychroState,
    m_da_a: f64,
    b: &PsychroState,
    m_da_b: f64,
) -> PsychroState {
    let ma = m_da_a.max(0.0);
    let mb = m_da_b.max(0.0);
    let mt = (ma + mb).max(1e-6);
    let w_mix = (ma * a.humidity_ratio_kg_kg + mb * b.humidity_ratio_kg_kg) / mt;
    let h_mix_kj = ((ma * a.enthalpy_j_kg_da + mb * b.enthalpy_j_kg_da) / mt) * 1e-3;
    let t_mix_c = (h_mix_kj - 2501.0 * w_mix) / (1.006 + 1.86 * w_mix);
    psychro_from_tdb_w(t_mix_c + 273.15, w_mix, 0.5 * (a.p_total_pa + b.p_total_pa))
}

/// Generates `(T_db_C, W_g_per_kg)` curve points for a constant relative humidity line.
pub fn psychro_rh_curve(
    t_min_c: f64,
    t_max_c: f64,
    rh: f64,
    p_total_pa: f64,
    n_pts: usize,
) -> Vec<(f64, f64)> {
    let n = n_pts.max(8);
    (0..=n)
        .map(|i| {
            let tc = t_min_c + (t_max_c - t_min_c) * (i as f64 / n as f64);
            let st = psychro_from_tdb_rh(tc + 273.15, rh, p_total_pa);
            (tc, st.w_g_per_kg())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_air_25c_50rh_matches_ashrae_tables() {
        let st = psychro_from_tdb_rh(298.15, 0.50, 101_325.0);
        // ASHRAE 25°C, 50% RH at 101.325 kPa: W ≈ 9.88 g/kg, Tdp ≈ 13.8°C, Twb ≈ 17.8°C, h ≈ 50.3 kJ/kg
        assert!(
            (st.w_g_per_kg() - 9.88).abs() < 0.25,
            "W={}",
            st.w_g_per_kg()
        );
        assert!((st.t_dp_c() - 13.8).abs() < 0.4, "Tdp={}", st.t_dp_c());
        assert!((st.t_wb_c() - 17.8).abs() < 0.4, "Twb={}", st.t_wb_c());
        assert!(
            (st.h_kj_per_kg() - 50.3).abs() < 0.8,
            "h={}",
            st.h_kj_per_kg()
        );
        assert!(st.in_ashrae55_comfort);

        // Roundtrip from T_db + T_wb
        let rt = psychro_from_tdb_twb(st.t_db_k, st.t_wb_k, st.p_total_pa);
        assert!((rt.rh - 0.50).abs() < 0.01, "rt rh={}", rt.rh);
    }

    #[test]
    fn hvac_dehumidification_coil_removes_moisture_and_sensible_heat() {
        let hot_humid = psychro_from_tdb_rh(306.15, 0.70, 101_325.0); // 33°C, 70% RH summer air
        let coil = solve_hvac_coil(&hot_humid, 283.15, 0.15, 1.5); // 10°C coil ADP, BF=0.15
        assert!(coil.q_total_w > 30_000.0);
        assert!(coil.q_sensible_w > 10_000.0);
        assert!(coil.q_latent_w > 10_000.0);
        assert!(coil.condensate_kg_h > 20.0);
        assert!(coil.sensible_heat_ratio > 0.3 && coil.sensible_heat_ratio < 0.8);
    }
}
