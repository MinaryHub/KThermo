//! Expert ASHRAE Psychrometrics & HVAC Moist-Air Process Solver:
//! - Water-vapor saturation pressure over liquid (IAPWS Wagner equation) and over ice (IAPWS R14-08)
//! - Evaluates humidity ratio `W`, dew/frost point `T_dp`, wet/ice-bulb `T_wb` (adiabatic saturation root),
//!   moist-air enthalpy `h [J/kg_da]`, specific volume `v [m^3/kg_da]`, and ASHRAE 55 thermal comfort check
//! - HVAC cooling & dehumidification coil (ADP + bypass factor -> sensible/latent load, SHR, condensate kg/h)
//! - Adiabatic two-stream air mixing (outdoor fresh air + return air), including fog formation
//!
//! Equations: ASHRAE Handbook — Fundamentals (2017), Chapter 1, valid from -100 °C to 200 °C. Inputs
//! outside that range are limited to it; the returned state always holds the values actually used.

use serde::{Deserialize, Serialize};

use crate::fluids::{ice_sublimation_pressure, water_vapor_pressure};

/// Molecular weight ratio `M_water / M_dry_air`.
const MOL_RATIO: f64 = 0.621_945;
const T_MIN_K: f64 = 173.15;
const T_MAX_K: f64 = 473.15;
/// Vapor pressure is capped at this share of the total pressure (boiling, `W -> ∞`).
const PV_MAX: f64 = 0.98;

/// Water vapor saturation pressure [Pa] for moist air: over ice below 0.01 °C, over liquid above.
pub fn water_psat_pa(t_k: f64) -> f64 {
    let t = t_k.clamp(T_MIN_K, T_MAX_K);
    if t < 273.16 {
        ice_sublimation_pressure(t)
    } else {
        water_vapor_pressure(t)
    }
}

/// Root of the increasing function `f` on `lo..=hi`; NaN when `f` is undefined.
fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    if f(hi).is_nan() {
        return f64::NAN;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Dew-point (frost-point below 0 °C) temperature [K] from vapor partial pressure `pv_pa`.
fn dew_point_from_pv(pv_pa: f64) -> f64 {
    bisect(T_MIN_K, T_MAX_K, |t| water_psat_pa(t) - pv_pa)
}

fn humidity_ratio(pv_pa: f64, p_total_pa: f64) -> f64 {
    let pv = pv_pa.clamp(0.0, PV_MAX * p_total_pa);
    MOL_RATIO * pv / (p_total_pa - pv)
}

fn saturation_humidity_ratio(t_k: f64, p_total_pa: f64) -> f64 {
    humidity_ratio(water_psat_pa(t_k), p_total_pa)
}

/// Moist-air enthalpy [kJ/kg_da] at `t_c` [°C] (ASHRAE Eq. 30).
fn moist_air_enthalpy_kj(t_c: f64, w: f64) -> f64 {
    1.006 * t_c + w * (2501.0 + 1.86 * t_c)
}

/// Enthalpy of condensed water [kJ/kg]: liquid above 0 °C, ice below (0 °C liquid reference).
fn condensate_enthalpy_kj(t_c: f64) -> f64 {
    if t_c >= 0.0 {
        4.186 * t_c
    } else {
        -333.4 + 2.1 * t_c
    }
}

/// Humidity ratio from dry-bulb and wet-bulb temperatures [°C]: ASHRAE Eq. (33) for a liquid wick,
/// Eq. (35) for an ice-covered one.
fn humidity_ratio_from_wet_bulb(t_db_c: f64, t_wb_c: f64, p_total_pa: f64) -> f64 {
    let ws = saturation_humidity_ratio(t_wb_c + 273.15, p_total_pa);
    if t_wb_c >= 0.0 {
        ((2501.0 - 2.326 * t_wb_c) * ws - 1.006 * (t_db_c - t_wb_c))
            / (2501.0 + 1.86 * t_db_c - 4.186 * t_wb_c)
    } else {
        ((2830.0 - 0.24 * t_wb_c) * ws - 1.006 * (t_db_c - t_wb_c))
            / (2830.0 + 1.86 * t_db_c - 2.1 * t_wb_c)
    }
}

/// Adiabatic saturation wet-bulb temperature [K] solving ASHRAE exact energy balance.
fn solve_wet_bulb_k(t_db_k: f64, w_target: f64, p_total_pa: f64) -> f64 {
    let t_db_c = t_db_k - 273.15;
    let residual = |t: f64| humidity_ratio_from_wet_bulb(t_db_c, t, p_total_pa) - w_target;
    if residual(t_db_c) <= 0.0 {
        return t_db_k;
    }
    // The liquid and ice equations overlap slightly at 0 °C; the liquid solution is preferred.
    let (lo, hi) = if t_db_c > 0.0 && residual(0.0) <= 0.0 {
        (0.0, t_db_c)
    } else {
        (T_MIN_K - 273.15, t_db_c.min(-1e-9))
    };
    bisect(lo, hi, residual) + 273.15
}

/// Limits of the ASHRAE 55 graphic comfort zone: dry-bulb temperature [°C], relative humidity and the
/// largest humidity ratio [kg/kg].
pub const COMFORT_T_C: (f64, f64) = (20.0, 26.5);
pub const COMFORT_RH: (f64, f64) = (0.30, 0.65);
pub const COMFORT_W_MAX: f64 = 0.012;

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
    /// Suspended liquid water or ice (fog) [kg/kg_da] on top of `humidity_ratio_kg_kg`; only mixing
    /// two streams or an over-saturated coil outlet produces it. Its enthalpy is not in
    /// `enthalpy_j_kg_da`.
    #[serde(default)]
    pub condensed_water_kg_kg: f64,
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
    let p_tot = p_total_pa.max(1_000.0);
    let t_k = t_db_k.clamp(T_MIN_K, T_MAX_K);
    let rh_c = if p_total_pa.is_nan() {
        f64::NAN
    } else {
        rh.clamp(0.0, 1.0)
    };
    let p_ws = water_psat_pa(t_k);
    let p_v = (rh_c * p_ws).clamp(0.0, PV_MAX * p_tot);
    let w = humidity_ratio(p_v, p_tot);
    let w_sat = humidity_ratio(p_ws, p_tot);
    let t_c = t_k - 273.15;
    // `clamp` keeps NaN, `min` would replace it by the dry-bulb temperature.
    let t_max_dp = if t_k.is_nan() { f64::INFINITY } else { t_k };
    let v_m3_kg = 287.042 * t_k * (1.0 + 1.607_858 * w) / p_tot;
    let comfort = (COMFORT_T_C.0..=COMFORT_T_C.1).contains(&t_c)
        && (COMFORT_RH.0..=COMFORT_RH.1).contains(&rh_c)
        && w <= COMFORT_W_MAX;

    PsychroState {
        p_total_pa: p_tot,
        t_db_k: t_k,
        t_wb_k: solve_wet_bulb_k(t_k, w, p_tot),
        t_dp_k: dew_point_from_pv(p_v).clamp(0.0, t_max_dp),
        rh: rh_c,
        humidity_ratio_kg_kg: w,
        vapor_pressure_pa: p_v,
        sat_vapor_pressure_pa: p_ws,
        enthalpy_j_kg_da: moist_air_enthalpy_kj(t_c, w) * 1e3,
        specific_volume_m3_kg_da: v_m3_kg,
        density_kg_m3: (1.0 + w) / v_m3_kg,
        degree_of_saturation: (w / w_sat).clamp(0.0, 1.0),
        in_ashrae55_comfort: comfort,
        condensed_water_kg_kg: 0.0,
    }
}

/// Evaluates moist-air state from Dry-Bulb `T_db` [K] and Humidity Ratio `W` [kg/kg_da].
///
/// Water beyond saturation is reported in `condensed_water_kg_kg` at the same temperature.
pub fn psychro_from_tdb_w(t_db_k: f64, w_kg_kg: f64, p_total_pa: f64) -> PsychroState {
    let p_tot = p_total_pa.max(1_000.0);
    let w = w_kg_kg.clamp(0.0, f64::INFINITY);
    let p_v = p_tot * w / (MOL_RATIO + w);
    let mut st = psychro_from_tdb_rh(t_db_k, p_v / water_psat_pa(t_db_k), p_total_pa);
    st.condensed_water_kg_kg = (w - st.humidity_ratio_kg_kg).max(0.0);
    if st.condensed_water_kg_kg < 1e-12 * w {
        st.condensed_water_kg_kg = 0.0;
    }
    st
}

/// Evaluates moist-air state from Dry-Bulb `T_db` [K] and Wet-Bulb `T_wb` [K].
///
/// A wet bulb above the dry bulb is read as saturated air, one below the dry-air limit as `W = 0`.
pub fn psychro_from_tdb_twb(t_db_k: f64, t_wb_k: f64, p_total_pa: f64) -> PsychroState {
    let p_tot = p_total_pa.max(1_000.0);
    let t_db_c = t_db_k.clamp(T_MIN_K, T_MAX_K) - 273.15;
    let t_wb_c = t_wb_k.clamp(T_MIN_K, T_MAX_K) - 273.15;
    let w = humidity_ratio_from_wet_bulb(t_db_c, t_wb_c.min(t_db_c), p_tot);
    psychro_from_tdb_w(t_db_k, w, p_total_pa)
}

/// State of 1 kg dry air with total water `w` and enthalpy `h_kj` [kJ/kg_da]. When the vapor cannot
/// hold all the water, the excess stays suspended as fog at the (saturated) equilibrium temperature.
fn psychro_from_enthalpy_and_water(h_kj: f64, w: f64, p_total_pa: f64) -> PsychroState {
    let t_c = (h_kj - 2501.0 * w) / (1.006 + 1.86 * w);
    let clear = psychro_from_tdb_w(t_c + 273.15, w, p_total_pa);
    if clear.condensed_water_kg_kg == 0.0 {
        return clear;
    }
    // Condensation releases latent heat: h_mix = h_sat(T) + (W - Ws(T)) h_w(T). A mixture that is only
    // partly frozen settles at 0 °C, where h_w steps by the heat of fusion.
    let excess_enthalpy = |t: f64| {
        let ws = saturation_humidity_ratio(t + 273.15, clear.p_total_pa).min(w);
        moist_air_enthalpy_kj(t, ws) + (w - ws) * condensate_enthalpy_kj(t) - h_kj
    };
    let t_fog = bisect(t_c, T_MAX_K - 273.15, excess_enthalpy);
    psychro_from_tdb_w(t_fog + 273.15, w, p_total_pa)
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
///
/// Loads are positive for cooling. The condensate drains at the coil surface temperature, so
/// `q_total = m_da [(h1 - h2) - (W1 - W2) h_w]` (ASHRAE Handbook, Ch. 1, Eq. 40-41).
pub fn solve_hvac_coil(
    inlet: &PsychroState,
    t_coil_surface_k: f64,
    bypass_factor: f64,
    air_flow_m3_s: f64,
) -> HvacCoilResult {
    let bf = bypass_factor.clamp(0.0, 1.0);
    let m_da = air_flow_m3_s.max(0.0) / inlet.specific_volume_m3_kg_da;
    let coil_adp = psychro_from_tdb_rh(t_coil_surface_k, 1.0, inlet.p_total_pa);
    let bypass = |adp: f64, inlet: f64| adp + bf * (inlet - adp);

    // Dehumidification occurs only when coil surface is below inlet dew point
    let outlet = if coil_adp.t_db_k < inlet.t_dp_k {
        psychro_from_enthalpy_and_water(
            bypass(coil_adp.enthalpy_j_kg_da, inlet.enthalpy_j_kg_da) * 1e-3,
            bypass(coil_adp.humidity_ratio_kg_kg, inlet.humidity_ratio_kg_kg),
            inlet.p_total_pa,
        )
    } else {
        psychro_from_tdb_w(
            bypass(coil_adp.t_db_k, inlet.t_db_k),
            inlet.humidity_ratio_kg_kg,
            inlet.p_total_pa,
        )
    };

    let dw = inlet.humidity_ratio_kg_kg - outlet.humidity_ratio_kg_kg;
    let h_condensate = condensate_enthalpy_kj(coil_adp.t_db_c()) * 1e3;
    let q_total = m_da * (inlet.enthalpy_j_kg_da - outlet.enthalpy_j_kg_da - dw * h_condensate);
    let cp_m = 1006.0 + 1860.0 * inlet.humidity_ratio_kg_kg;
    let q_sensible = m_da * cp_m * (inlet.t_db_k - outlet.t_db_k);
    let q_latent = q_total - q_sensible;
    let shr = if q_total.abs() > 1e-6 {
        (q_sensible / q_total).clamp(-2.0, 2.0)
    } else {
        1.0
    };

    HvacCoilResult {
        inlet: inlet.clone(),
        coil_adp,
        outlet,
        dry_air_mass_flow_kg_s: m_da,
        q_total_w: q_total,
        q_sensible_w: q_sensible,
        q_latent_w: q_latent,
        sensible_heat_ratio: shr,
        condensate_kg_h: (m_da * dw * 3600.0).max(0.0),
    }
}

/// Adiabatic mixing of two moist-air streams `(a, m_da_a)` and `(b, m_da_b)`.
///
/// When the mixing line crosses the saturation curve the result is saturated air with the excess
/// water in `condensed_water_kg_kg`.
pub fn solve_hvac_adiabatic_mixing(
    a: &PsychroState,
    m_da_a: f64,
    b: &PsychroState,
    m_da_b: f64,
) -> PsychroState {
    let ma = m_da_a.max(0.0);
    let mb = m_da_b.max(0.0);
    let mt = ma + mb;
    if mt <= 0.0 {
        return a.clone();
    }
    let water = |st: &PsychroState| st.humidity_ratio_kg_kg + st.condensed_water_kg_kg;
    let enthalpy_kj = |st: &PsychroState| {
        st.h_kj_per_kg() + st.condensed_water_kg_kg * condensate_enthalpy_kj(st.t_db_c())
    };
    let w_mix = (ma * water(a) + mb * water(b)) / mt;
    let h_mix_kj = (ma * enthalpy_kj(a) + mb * enthalpy_kj(b)) / mt;
    psychro_from_enthalpy_and_water(h_mix_kj, w_mix, 0.5 * (a.p_total_pa + b.p_total_pa))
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

    /// PsychroLib 2.5 (ASHRAE Handbook 2017 equations), including the ice region.
    #[test]
    fn states_match_psychrolib_above_and_below_freezing() {
        #[rustfmt::skip]
        let cases = [
            // t °C, rh, p Pa, p_ws Pa, W kg/kg, Tdp °C, Twb °C, h kJ/kg, v m³/kg
            (-20.0, 0.80, 101_325.0, 103.260, 0.000_507_47, -22.304, -20.306, -18.870, 0.717_73),
            (-10.0, 0.50, 101_325.0, 259.903, 0.000_798_68, -17.581, -11.638, -8.077, 0.746_43),
            (-5.0, 0.90, 101_325.0, 401.764, 0.002_227_42, -6.227, -5.439, 0.520, 0.762_36),
            (5.0, 0.30, 101_325.0, 872.487, 0.001_610_79, -9.920, -0.575, 9.074, 0.790_01),
            (10.0, 0.60, 84_556.0, 1227.995, 0.005_467_09, 2.600, 6.162, 23.835, 0.969_66),
            (25.0, 0.50, 101_325.0, 3169.216, 0.009_881_04, 13.864, 17.889, 50.322, 0.858_04),
            (35.0, 0.40, 101_325.0, 5627.819, 0.014_131_65, 19.385, 23.934, 71.473, 0.892_79),
            (40.0, 0.05, 101_325.0, 7383.460, 0.002_274_31, -5.986, 16.649, 46.097, 0.890_36),
            (60.0, 0.10, 101_325.0, 19_943.76, 0.012_487_51, 17.453, 28.991, 92.985, 0.962_72),
            (90.0, 0.30, 101_325.0, 70_180.0, 0.163_127_82, 61.175, 62.704, 525.830, 1.298_59),
        ];
        for (t, rh, p, pws, w, tdp, twb, h, v) in cases {
            let st = psychro_from_tdb_rh(t + 273.15, rh, p);
            let tag = format!("{t} °C, {rh}");
            assert!(
                (st.sat_vapor_pressure_pa / pws - 1.0).abs() < 1e-3,
                "{tag}: {st:?}"
            );
            assert!(
                (st.humidity_ratio_kg_kg / w - 1.0).abs() < 1.5e-3,
                "{tag}: {st:?}"
            );
            assert!(
                (st.t_dp_c() - tdp).abs() < 0.03,
                "{tag}: Tdp {}",
                st.t_dp_c()
            );
            assert!(
                (st.t_wb_c() - twb).abs() < 0.03,
                "{tag}: Twb {}",
                st.t_wb_c()
            );
            assert!(
                (st.h_kj_per_kg() - h).abs() < 0.3e-3 * h.abs().max(50.0),
                "{tag}: h"
            );
            assert!(
                (st.specific_volume_m3_kg_da / v - 1.0).abs() < 1e-3,
                "{tag}: v"
            );
        }
    }

    #[test]
    fn wet_bulb_and_humidity_ratio_round_trip() {
        for t in [-40.0, -15.0, -1.0, 0.0, 0.5, 3.0, 20.0, 45.0, 90.0, 120.0] {
            for rh in [0.0, 0.02, 0.3, 0.7, 1.0] {
                let st = psychro_from_tdb_rh(t + 273.15, rh, 101_325.0);
                assert!(
                    st.t_dp_k <= st.t_wb_k + 1e-6 && st.t_wb_k <= st.t_db_k + 1e-9,
                    "{st:?}"
                );
                let wb = psychro_from_tdb_twb(st.t_db_k, st.t_wb_k, st.p_total_pa);
                let w = st.humidity_ratio_kg_kg;
                assert!(
                    (wb.humidity_ratio_kg_kg - w).abs() < 1e-7 + 1e-6 * w,
                    "{t} °C {rh}: {} vs {w}",
                    wb.humidity_ratio_kg_kg
                );
                let tw = psychro_from_tdb_w(st.t_db_k, w, st.p_total_pa);
                assert!(
                    (tw.humidity_ratio_kg_kg - w).abs() < 1e-9 && tw.condensed_water_kg_kg < 1e-9
                );
            }
        }
        // Dry air really is dry: no 0.1 % humidity floor.
        assert_eq!(
            psychro_from_tdb_w(300.0, 0.0, 101_325.0).humidity_ratio_kg_kg,
            0.0
        );
    }

    /// Water and energy balance of a mixing process that forms fog (cold and warm saturated air).
    #[test]
    fn supersaturated_mixing_conserves_water_and_energy() {
        let cold = psychro_from_tdb_rh(263.15, 1.0, 101_325.0);
        let warm = psychro_from_tdb_rh(303.15, 1.0, 101_325.0);
        for share in [0.2, 0.5, 0.8] {
            let mix = solve_hvac_adiabatic_mixing(&cold, share, &warm, 1.0 - share);
            assert!(
                mix.condensed_water_kg_kg > 1e-4 && mix.rh > 0.999_999,
                "{mix:?}"
            );
            let w = share * cold.humidity_ratio_kg_kg + (1.0 - share) * warm.humidity_ratio_kg_kg;
            let total = mix.humidity_ratio_kg_kg + mix.condensed_water_kg_kg;
            assert!((total - w).abs() < 1e-9, "water {total} vs {w}");
            let h = share * cold.enthalpy_j_kg_da + (1.0 - share) * warm.enthalpy_j_kg_da;
            let h_fog = mix.condensed_water_kg_kg * condensate_enthalpy_kj(mix.t_db_c()) * 1e3;
            let h_out = mix.enthalpy_j_kg_da + h_fog;
            assert!((h_out - h).abs() < 1.0, "enthalpy {h_out} vs {h} J/kg");
        }
        // Without fog the mixed state is the weighted mean, and no flow leaves stream `a` unchanged.
        let a = psychro_from_tdb_rh(308.15, 0.4, 101_325.0);
        let b = psychro_from_tdb_rh(297.15, 0.5, 101_325.0);
        let mix = solve_hvac_adiabatic_mixing(&a, 1.0, &b, 3.0);
        assert_eq!(mix.condensed_water_kg_kg, 0.0);
        let h = 0.25 * a.enthalpy_j_kg_da + 0.75 * b.enthalpy_j_kg_da;
        assert!((mix.enthalpy_j_kg_da - h).abs() < 0.1);
        assert_eq!(
            solve_hvac_adiabatic_mixing(&a, 0.0, &b, 0.0).t_db_k,
            a.t_db_k
        );
    }

    /// Moist air at 30 °C, 50 % RH leaves saturated at 10 °C (BF = 0). Hand balance
    /// q = m[(h1 - h2) - (W1 - W2) h_w2] with W, h and v from PsychroLib.
    #[test]
    fn coil_load_accounts_for_drained_condensate() {
        let inlet = psychro_from_tdb_rh(303.15, 0.50, 101_325.0);
        let coil = solve_hvac_coil(&inlet, 283.15, 0.0, 5.0);
        let dw = 0.013_310_2 - 0.007_630_1;
        let (h1, h2) = (64.212, 29.285);
        let m_da = 5.0 / 0.877_17;
        let q = m_da * ((h1 - h2) - dw * 41.86);
        assert!(
            (coil.q_total_w * 1e-3 - q).abs() < 0.05,
            "{} kW vs {q}",
            coil.q_total_w * 1e-3
        );
        assert!((coil.condensate_kg_h - m_da * dw * 3600.0).abs() < 0.5);
        assert!((coil.q_sensible_w + coil.q_latent_w - coil.q_total_w).abs() < 1e-6);
        // Latent load is the condensation enthalpy of the removed water, ~2.48 MJ/kg.
        let h_fg = coil.q_latent_w / (coil.condensate_kg_h / 3600.0);
        assert!((h_fg - 2.478e6).abs() < 1.0e4, "{h_fg} J/kg");
    }

    /// Steam-laden air into deep-frozen air releases enough latent heat to warm the mix by over 60 K.
    #[test]
    fn mixing_of_extreme_streams_conserves_enthalpy() {
        let cold = psychro_from_tdb_rh(211.15, 1.0, 101_325.0);
        for t_warm in [350.0, 364.5, 370.0] {
            let warm = psychro_from_tdb_rh(t_warm, 1.0, 101_325.0);
            for share in [0.6, 0.8, 0.93] {
                let mix = solve_hvac_adiabatic_mixing(&cold, share, &warm, 1.0 - share);
                let h = share * cold.h_kj_per_kg() + (1.0 - share) * warm.h_kj_per_kg();
                let fog = mix.condensed_water_kg_kg * condensate_enthalpy_kj(mix.t_db_c());
                let h_out = mix.h_kj_per_kg() + fog;
                assert!(
                    (h_out - h).abs() < 1e-3,
                    "{t_warm} K {share}: {h_out} vs {h} kJ/kg"
                );
            }
        }
    }

    #[test]
    fn undefined_inputs_stay_undefined() {
        for (t, rh, p) in [
            (f64::NAN, 0.5, 101_325.0),
            (300.0, f64::NAN, 101_325.0),
            (300.0, 0.5, f64::NAN),
        ] {
            let st = psychro_from_tdb_rh(t, rh, p);
            assert!(
                st.humidity_ratio_kg_kg.is_nan() && st.t_dp_k.is_nan(),
                "{st:?}"
            );
            assert!(st.t_wb_k.is_nan() && st.enthalpy_j_kg_da.is_nan(), "{st:?}");
        }
        assert!(psychro_from_tdb_w(300.0, f64::NAN, 101_325.0).rh.is_nan());
    }
}
