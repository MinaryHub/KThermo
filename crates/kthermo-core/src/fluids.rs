//! Real-fluid Equation of State (Peng-Robinson + Wagner/IAPWS saturation correlations),
//! thermodynamic flash solvers (`PT`, `PH`, `PS`, `PX`, `TX`), exergy calculation,
//! saturation dome generation, and convective Nusselt correlations.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Universal gas constant [J/(mol·K)].
pub const R_UNIVERSAL: f64 = 8.314_462_618;
/// Reference dead-state temperature [K] (25 °C).
pub const T0_DEAD_K: f64 = 298.15;
/// Reference dead-state pressure [Pa] (1 atm).
pub const P0_DEAD_PA: f64 = 101_325.0;

#[derive(Debug, Error)]
pub enum ThermoError {
    #[error("온도 범위 초과: {0:.2} K")]
    TemperatureOutOfRange(f64),
    #[error("압력 범위 초과: {0:.2} Pa")]
    PressureOutOfRange(f64),
    #[error("건도(Quality)는 0.0 ~ 1.0 사이여야 합니다: {0:.4}")]
    InvalidQuality(f64),
    #[error("초임계 영역(T >= Tc 또는 P >= Pc)에서는 포화 상태가 존재하지 않습니다")]
    AboveCriticalPoint,
    #[error("수치 수렴 실패: {0}")]
    ConvergenceFailed(String),
}

/// Supported working fluids for cycle & heat-transfer analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FluidKind {
    Water,
    Air,
    R134a,
    R410A,
    R1234yf,
    CO2,
    Ammonia,
    Nitrogen,
    Hydrogen,
    Methane,
}

impl FluidKind {
    pub const ALL: [FluidKind; 10] = [
        FluidKind::Water,
        FluidKind::Air,
        FluidKind::R134a,
        FluidKind::R410A,
        FluidKind::R1234yf,
        FluidKind::CO2,
        FluidKind::Ammonia,
        FluidKind::Nitrogen,
        FluidKind::Hydrogen,
        FluidKind::Methane,
    ];

    pub fn code(self) -> &'static str {
        match self {
            FluidKind::Water => "Water",
            FluidKind::Air => "Air",
            FluidKind::R134a => "R134a",
            FluidKind::R410A => "R410A",
            FluidKind::R1234yf => "R1234yf",
            FluidKind::CO2 => "CO2",
            FluidKind::Ammonia => "Ammonia",
            FluidKind::Nitrogen => "Nitrogen",
            FluidKind::Hydrogen => "Hydrogen",
            FluidKind::Methane => "Methane",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        let norm = s.trim().to_ascii_lowercase().replace(['-', '_', ' '], "");
        match norm.as_str() {
            "water" | "steam" | "h2o" | "물" | "수증기" => Some(FluidKind::Water),
            "air" | "dryair" | "공기" => Some(FluidKind::Air),
            "r134a" | "hfc134a" => Some(FluidKind::R134a),
            "r410a" => Some(FluidKind::R410A),
            "r1234yf" | "hfo1234yf" => Some(FluidKind::R1234yf),
            "co2" | "r744" | "carbondioxide" | "이산화탄소" => Some(FluidKind::CO2),
            "ammonia" | "nh3" | "r717" | "암모니아" => Some(FluidKind::Ammonia),
            "nitrogen" | "n2" | "질소" => Some(FluidKind::Nitrogen),
            "hydrogen" | "h2" | "수소" => Some(FluidKind::Hydrogen),
            "methane" | "ch4" | "메탄" => Some(FluidKind::Methane),
            _ => None,
        }
    }

    pub fn label_ko(self) -> &'static str {
        match self {
            FluidKind::Water => "물 / 수증기 (H₂O)",
            FluidKind::Air => "건조 공기 (Air)",
            FluidKind::R134a => "냉매 R-134a",
            FluidKind::R410A => "냉매 R-410A",
            FluidKind::R1234yf => "친환경 냉매 R-1234yf",
            FluidKind::CO2 => "이산화탄소 (R-744 / CO₂)",
            FluidKind::Ammonia => "암모니아 (R-717 / NH₃)",
            FluidKind::Nitrogen => "질소 (N₂)",
            FluidKind::Hydrogen => "수소 (H₂)",
            FluidKind::Methane => "메탄 (CH₄ / LNG)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            FluidKind::Water => "Water / Steam (H₂O)",
            FluidKind::Air => "Dry Air",
            FluidKind::R134a => "Refrigerant R-134a",
            FluidKind::R410A => "Refrigerant R-410A",
            FluidKind::R1234yf => "Low-GWP R-1234yf",
            FluidKind::CO2 => "Carbon Dioxide (R-744)",
            FluidKind::Ammonia => "Ammonia (R-717)",
            FluidKind::Nitrogen => "Nitrogen (N₂)",
            FluidKind::Hydrogen => "Hydrogen (H₂)",
            FluidKind::Methane => "Methane (CH₄)",
        }
    }

    pub fn spec(self) -> FluidSpec {
        match self {
            FluidKind::Water => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.018_015_28,
                t_crit_k: 647.096,
                p_crit_pa: 22_064_000.0,
                rho_crit_kg_m3: 322.0,
                t_triple_k: 273.16,
                t_min_k: 273.16,
                t_max_k: 2200.0,
                acentric: 0.3443,
                // Ideal gas cp0(T)/R = c0 + c1*T + c2*T^2 + c3*T^3 (300..2000 K fit for H2O vapor)
                cp_r_poly: [3.857, 1.018e-3, 3.200e-7, -1.050e-10],
                rho_liq_ref: 997.0,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 4184.0,
                h_fg_nbp: 2_256_400.0,
                t_nbp_k: 373.124,
                mu_vap_ref: 1.25e-5,
                k_vap_ref: 0.025,
                mu_liq_ref: 8.90e-4,
                k_liq_ref: 0.607,
            },
            FluidKind::Air => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.028_965_4,
                t_crit_k: 132.53,
                p_crit_pa: 3_786_000.0,
                rho_crit_kg_m3: 342.7,
                t_triple_k: 59.75,
                t_min_k: 70.0,
                t_max_k: 2800.0,
                acentric: 0.0335,
                cp_r_poly: [3.460, -1.60e-4, 7.25e-7, -2.65e-10],
                rho_liq_ref: 875.0,
                t_liq_ref_k: 78.8,
                cp_liq_ref: 1960.0,
                h_fg_nbp: 205_000.0,
                t_nbp_k: 78.8,
                mu_vap_ref: 1.846e-5,
                k_vap_ref: 0.0262,
                mu_liq_ref: 1.7e-4,
                k_liq_ref: 0.145,
            },
            FluidKind::R134a => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.102_032,
                t_crit_k: 374.21,
                p_crit_pa: 4_059_280.0,
                rho_crit_kg_m3: 511.9,
                t_triple_k: 169.85,
                t_min_k: 190.0,
                t_max_k: 650.0,
                acentric: 0.32684,
                cp_r_poly: [2.340, 2.95e-2, -1.25e-5, 1.80e-9],
                rho_liq_ref: 1206.7,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 1425.0,
                h_fg_nbp: 217_000.0,
                t_nbp_k: 247.08,
                mu_vap_ref: 1.19e-5,
                k_vap_ref: 0.0138,
                mu_liq_ref: 1.95e-4,
                k_liq_ref: 0.0811,
            },
            FluidKind::R410A => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.072_585,
                t_crit_k: 344.51,
                p_crit_pa: 4_901_200.0,
                rho_crit_kg_m3: 459.5,
                t_triple_k: 155.0,
                t_min_k: 185.0,
                t_max_k: 600.0,
                acentric: 0.296,
                cp_r_poly: [2.520, 2.02e-2, -8.2e-6, 1.2e-9],
                rho_liq_ref: 1062.0,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 1680.0,
                h_fg_nbp: 273_000.0,
                t_nbp_k: 221.71,
                mu_vap_ref: 1.30e-5,
                k_vap_ref: 0.0148,
                mu_liq_ref: 1.20e-4,
                k_liq_ref: 0.089,
            },
            FluidKind::R1234yf => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.114_042,
                t_crit_k: 367.85,
                p_crit_pa: 3_382_200.0,
                rho_crit_kg_m3: 475.55,
                t_triple_k: 122.0,
                t_min_k: 195.0,
                t_max_k: 600.0,
                acentric: 0.276,
                cp_r_poly: [2.950, 3.25e-2, -1.42e-5, 2.1e-9],
                rho_liq_ref: 1092.0,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 1392.0,
                h_fg_nbp: 180_200.0,
                t_nbp_k: 243.7,
                mu_vap_ref: 1.12e-5,
                k_vap_ref: 0.014,
                mu_liq_ref: 1.55e-4,
                k_liq_ref: 0.064,
            },
            FluidKind::CO2 => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.044_009_5,
                t_crit_k: 304.128,
                p_crit_pa: 7_377_300.0,
                rho_crit_kg_m3: 467.6,
                t_triple_k: 216.59,
                t_min_k: 217.0,
                t_max_k: 1800.0,
                acentric: 0.22394,
                cp_r_poly: [2.980, 5.95e-3, -3.50e-6, 7.45e-10],
                rho_liq_ref: 773.0,
                t_liq_ref_k: 293.15,
                cp_liq_ref: 2450.0,
                h_fg_nbp: 347_000.0,
                t_nbp_k: 216.6,
                mu_vap_ref: 1.49e-5,
                k_vap_ref: 0.0166,
                mu_liq_ref: 7.0e-5,
                k_liq_ref: 0.085,
            },
            FluidKind::Ammonia => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.017_030_5,
                t_crit_k: 405.40,
                p_crit_pa: 11_333_000.0,
                rho_crit_kg_m3: 225.0,
                t_triple_k: 195.49,
                t_min_k: 200.0,
                t_max_k: 900.0,
                acentric: 0.25601,
                cp_r_poly: [3.320, 3.12e-3, 4.10e-7, -4.8e-10],
                rho_liq_ref: 602.8,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 4798.0,
                h_fg_nbp: 1_369_000.0,
                t_nbp_k: 239.82,
                mu_vap_ref: 1.01e-5,
                k_vap_ref: 0.0247,
                mu_liq_ref: 1.35e-4,
                k_liq_ref: 0.477,
            },
            FluidKind::Nitrogen => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.028_013_4,
                t_crit_k: 126.192,
                p_crit_pa: 3_395_800.0,
                rho_crit_kg_m3: 313.3,
                t_triple_k: 63.15,
                t_min_k: 65.0,
                t_max_k: 2500.0,
                acentric: 0.0372,
                cp_r_poly: [3.510, -1.25e-4, 5.10e-7, -1.80e-10],
                rho_liq_ref: 806.1,
                t_liq_ref_k: 77.36,
                cp_liq_ref: 2041.0,
                h_fg_nbp: 199_200.0,
                t_nbp_k: 77.36,
                mu_vap_ref: 1.78e-5,
                k_vap_ref: 0.0258,
                mu_liq_ref: 1.58e-4,
                k_liq_ref: 0.139,
            },
            FluidKind::Hydrogen => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.002_015_88,
                t_crit_k: 33.145,
                p_crit_pa: 1_296_400.0,
                rho_crit_kg_m3: 31.26,
                t_triple_k: 13.957,
                t_min_k: 15.0,
                t_max_k: 2500.0,
                acentric: -0.219,
                cp_r_poly: [3.430, 8.20e-5, 1.40e-7, -5.0e-11],
                rho_liq_ref: 70.85,
                t_liq_ref_k: 20.28,
                cp_liq_ref: 9668.0,
                h_fg_nbp: 445_600.0,
                t_nbp_k: 20.28,
                mu_vap_ref: 8.9e-6,
                k_vap_ref: 0.186,
                mu_liq_ref: 1.32e-5,
                k_liq_ref: 0.103,
            },
            FluidKind::Methane => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.016_042_5,
                t_crit_k: 190.564,
                p_crit_pa: 4_599_200.0,
                rho_crit_kg_m3: 162.66,
                t_triple_k: 90.69,
                t_min_k: 92.0,
                t_max_k: 2000.0,
                acentric: 0.01142,
                cp_r_poly: [2.620, 5.15e-3, 1.85e-6, -1.10e-9],
                rho_liq_ref: 422.4,
                t_liq_ref_k: 111.67,
                cp_liq_ref: 3481.0,
                h_fg_nbp: 510_800.0,
                t_nbp_k: 111.67,
                mu_vap_ref: 1.11e-5,
                k_vap_ref: 0.0341,
                mu_liq_ref: 1.17e-4,
                k_liq_ref: 0.184,
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FluidSpec {
    pub kind: FluidKind,
    pub molar_mass_kg_mol: f64,
    pub t_crit_k: f64,
    pub p_crit_pa: f64,
    pub rho_crit_kg_m3: f64,
    pub t_triple_k: f64,
    pub t_min_k: f64,
    pub t_max_k: f64,
    pub acentric: f64,
    pub cp_r_poly: [f64; 4],
    pub rho_liq_ref: f64,
    pub t_liq_ref_k: f64,
    pub cp_liq_ref: f64,
    pub h_fg_nbp: f64,
    pub t_nbp_k: f64,
    pub mu_vap_ref: f64,
    pub k_vap_ref: f64,
    pub mu_liq_ref: f64,
    pub k_liq_ref: f64,
}

impl FluidSpec {
    #[inline]
    pub fn r_specific(&self) -> f64 {
        R_UNIVERSAL / self.molar_mass_kg_mol
    }
}

/// Thermodynamic phase region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    SubcooledLiquid,
    TwoPhase,
    SuperheatedVapor,
    Supercritical,
}

impl Phase {
    pub fn label_ko(self) -> &'static str {
        match self {
            Phase::SubcooledLiquid => "과냉각 액체",
            Phase::TwoPhase => "포화 2상 혼합물",
            Phase::SuperheatedVapor => "과열 증기 / 기체",
            Phase::Supercritical => "초임계 유체",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Phase::SubcooledLiquid => "Subcooled Liquid",
            Phase::TwoPhase => "Two-Phase Mixture",
            Phase::SuperheatedVapor => "Superheated Vapor / Gas",
            Phase::Supercritical => "Supercritical Fluid",
        }
    }
}

/// Complete resolved thermodynamic & transport state at a point.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FluidState {
    pub fluid: FluidKind,
    pub p_pa: f64,
    pub t_k: f64,
    pub v_m3_kg: f64,
    pub rho_kg_m3: f64,
    pub u_j_kg: f64,
    pub h_j_kg: f64,
    pub s_j_kg_k: f64,
    pub cp_j_kg_k: f64,
    pub cv_j_kg_k: f64,
    pub z_factor: f64,
    pub quality: Option<f64>,
    pub phase: Phase,
    pub sound_speed_m_s: f64,
    pub exergy_j_kg: f64,
    pub mu_pa_s: f64,
    pub k_w_m_k: f64,
    pub prandtl: f64,
}

impl FluidState {
    pub fn t_celsius(&self) -> f64 {
        self.t_k - 273.15
    }

    pub fn p_kpa(&self) -> f64 {
        self.p_pa * 1e-3
    }

    pub fn p_bar(&self) -> f64 {
        self.p_pa * 1e-5
    }
}

/// Saturation properties at a given saturation temperature or pressure.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaturationPair {
    pub t_sat_k: f64,
    pub p_sat_pa: f64,
    pub liquid: FluidState,
    pub vapor: FluidState,
}

/// Wagner / IAPWS-95 / Lee-Kesler high-accuracy saturation pressure `Psat(T)` [Pa].
pub fn saturation_pressure(fluid: FluidKind, t_k: f64) -> Result<f64, ThermoError> {
    let spec = fluid.spec();
    if t_k >= spec.t_crit_k {
        return Err(ThermoError::AboveCriticalPoint);
    }
    if t_k < spec.t_triple_k * 0.90 {
        return Err(ThermoError::TemperatureOutOfRange(t_k));
    }

    if fluid == FluidKind::Water {
        // Exact IAPWS-95 6-term Wagner correlation for Water/Steam
        let tau = 1.0 - t_k / spec.t_crit_k;
        let a1 = -7.859_517_83;
        let a2 = 1.844_082_59;
        let a3 = -11.786_649_7;
        let a4 = 22.680_741_1;
        let a5 = -15.961_871_9;
        let a6 = 1.801_225_02;
        let poly = a1 * tau
            + a2 * tau.powf(1.5)
            + a3 * tau.powi(3)
            + a4 * tau.powf(3.5)
            + a5 * tau.powi(4)
            + a6 * tau.powf(7.5);
        return Ok(spec.p_crit_pa * ((spec.t_crit_k / t_k) * poly).exp());
    }

    // Lee-Kesler 2-parameter generalized Pitzer vapor-pressure equation:
    // ln(Pr) = f0(Tr) + omega * f1(Tr)
    let tr = (t_k / spec.t_crit_k).clamp(0.30, 0.999_999);
    let f0 = 5.92714 - 6.09648 / tr - 1.28862 * tr.ln() + 0.169347 * tr.powi(6);
    let f1 = 15.2518 - 15.6875 / tr - 13.4721 * tr.ln() + 0.43577 * tr.powi(6);
    Ok((spec.p_crit_pa * (f0 + spec.acentric * f1).exp()).max(1.0))
}

/// Inverse saturation temperature `Tsat(P)` [K] via Newton-bisection on `saturation_pressure`.
pub fn saturation_temperature(fluid: FluidKind, p_pa: f64) -> Result<f64, ThermoError> {
    let spec = fluid.spec();
    if p_pa >= spec.p_crit_pa {
        return Err(ThermoError::AboveCriticalPoint);
    }
    let p_min = saturation_pressure(fluid, spec.t_min_k)?;
    if p_pa < p_min * 0.5 {
        return Err(ThermoError::PressureOutOfRange(p_pa));
    }
    let mut lo = spec.t_min_k * 0.95;
    let mut hi = spec.t_crit_k * 0.999_99;
    let target_ln = p_pa.max(1.0).ln();
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let p_mid = saturation_pressure(fluid, mid)?;
        let err = p_mid.ln() - target_ln;
        if err.abs() < 1e-10 || (hi - lo) < 1e-9 {
            return Ok(mid);
        }
        if err < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Ideal-gas heat capacity `cp0(T)` [J/(kg·K)].
fn cp_ideal(spec: &FluidSpec, t_k: f64) -> f64 {
    let t = t_k.clamp(50.0, 3500.0);
    let [c0, c1, c2, c3] = spec.cp_r_poly;
    let cp_over_r = c0 + c1 * t + c2 * t * t + c3 * t * t * t;
    (cp_over_r * spec.r_specific()).max(1.2 * spec.r_specific())
}

/// Integral `\int_{T_ref}^T cp0(T') dT'` [J/kg].
fn int_cp_dt(spec: &FluidSpec, t_ref: f64, t_k: f64) -> f64 {
    let [c0, c1, c2, c3] = spec.cp_r_poly;
    let antideriv =
        |t: f64| c0 * t + 0.5 * c1 * t * t + (c2 / 3.0) * t.powi(3) + 0.25 * c3 * t.powi(4);
    spec.r_specific() * (antideriv(t_k) - antideriv(t_ref))
}

/// Integral `\int_{T_ref}^T (cp0(T') / T') dT'` [J/(kg·K)].
fn int_cp_over_t_dt(spec: &FluidSpec, t_ref: f64, t_k: f64) -> f64 {
    let [c0, c1, c2, c3] = spec.cp_r_poly;
    let antideriv = |t: f64| c0 * t.ln() + c1 * t + 0.5 * c2 * t * t + (c3 / 3.0) * t.powi(3);
    spec.r_specific() * (antideriv(t_k) - antideriv(t_ref))
}

/// Peng-Robinson EOS parameters `(a(T), da_dT, b)` in molar SI units.
fn pr_params(spec: &FluidSpec, t_k: f64) -> (f64, f64, f64) {
    let tc = spec.t_crit_k;
    let pc = spec.p_crit_pa;
    let w = spec.acentric;
    let kappa = if w <= 0.491 {
        0.37464 + 1.54226 * w - 0.26992 * w * w
    } else {
        0.379642 + 1.48503 * w - 0.164423 * w * w + 0.016666 * w * w * w
    };
    let tr = (t_k / tc).max(0.05);
    let sqrt_tr = tr.sqrt();
    let root_alpha = 1.0 + kappa * (1.0 - sqrt_tr);
    let alpha = root_alpha * root_alpha;
    let a_crit = 0.45723553 * R_UNIVERSAL * R_UNIVERSAL * tc * tc / pc;
    let b = 0.07779607 * R_UNIVERSAL * tc / pc;
    let a = a_crit * alpha;
    // da/dT = a_crit * 2 * root_alpha * (-kappa / (2 * sqrt(T * Tc)))
    let da_dt = -a_crit * kappa * root_alpha / (t_k * tc).max(1e-9).sqrt();
    (a, da_dt, b)
}

/// Solves cubic `z^3 + c2*z^2 + c1*z + c0 = 0` returning sorted positive real roots.
fn solve_pr_cubic(a_dim: f64, b_dim: f64) -> Vec<f64> {
    let c2 = -(1.0 - b_dim);
    let c1 = a_dim - 3.0 * b_dim * b_dim - 2.0 * b_dim;
    let c0 = -(a_dim * b_dim - b_dim * b_dim - b_dim * b_dim * b_dim);

    // Depressed cubic: z = y - c2/3 => y^3 + p*y + q = 0
    let p = c1 - c2 * c2 / 3.0;
    let q = 2.0 * c2.powi(3) / 27.0 - c1 * c2 / 3.0 + c0;
    let disc = 0.25 * q * q + p.powi(3) / 27.0;
    let shift = -c2 / 3.0;
    let min_z = b_dim * 1.000_01;

    let mut roots = Vec::with_capacity(3);
    if disc > 1e-16 {
        let sqrt_d = disc.sqrt();
        let u = (-0.5 * q + sqrt_d).cbrt();
        let v = (-0.5 * q - sqrt_d).cbrt();
        let z = u + v + shift;
        if z > min_z {
            roots.push(z);
        }
    } else {
        let r = (-p / 3.0).max(0.0).sqrt();
        let cos_arg = if r > 1e-15 {
            (-0.5 * q / r.powi(3)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let phi = cos_arg.acos();
        for k in 0..3 {
            let z = 2.0 * r * ((phi + 2.0 * std::f64::consts::PI * k as f64) / 3.0).cos() + shift;
            if z > min_z {
                roots.push(z);
            }
        }
        roots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    if roots.is_empty() {
        roots.push((1.0_f64).max(min_z * 1.05));
    }
    roots
}

/// Vapor-phase real-gas departure functions `(h_dep [J/kg], s_dep [J/(kg·K)], z)` from Peng-Robinson.
fn pr_vapor_properties(spec: &FluidSpec, p_pa: f64, t_k: f64) -> (f64, f64, f64) {
    let (a, da_dt, b) = pr_params(spec, t_k);
    let rt = R_UNIVERSAL * t_k;
    let a_dim = (a * p_pa / (rt * rt)).max(0.0);
    let b_dim = (b * p_pa / rt).clamp(1e-12, 0.45);
    let roots = solve_pr_cubic(a_dim, b_dim);
    let z = (*roots.last().unwrap_or(&1.0)).max(b_dim * 1.001);

    let sqrt2 = std::f64::consts::SQRT_2;
    let log_num = z + (1.0 + sqrt2) * b_dim;
    let log_den = (z + (1.0 - sqrt2) * b_dim).max(1e-12);
    let log_term = (log_num / log_den).max(1e-12).ln();

    // Molar departure enthalpy & entropy
    let h_dep_mol = rt * (z - 1.0) + ((t_k * da_dt - a) / (2.0 * sqrt2 * b)) * log_term;
    let s_dep_mol =
        R_UNIVERSAL * (z - b_dim).max(1e-12).ln() + (da_dt / (2.0 * sqrt2 * b)) * log_term;

    (
        h_dep_mol / spec.molar_mass_kg_mol,
        s_dep_mol / spec.molar_mass_kg_mol,
        z,
    )
}

/// Rackett / Yen-Woods saturated liquid density `rho_f(T)` [kg/m^3].
fn saturated_liquid_density(spec: &FluidSpec, t_k: f64) -> f64 {
    let tr = (t_k / spec.t_crit_k).clamp(0.2, 0.9999);
    let tau = 1.0 - tr;
    if spec.kind == FluidKind::Water {
        // Exact IAPWS-95 saturated liquid density correlation
        let b1 = 1.992_740_64;
        let b2 = 1.099_653_42;
        let b3 = -0.510_839_303;
        let b4 = -1.754_934_79;
        let b5 = -45.517_035_2;
        let b6 = -6.746_944_50e5;
        let factor = 1.0
            + b1 * tau.cbrt()
            + b2 * tau.powf(2.0 / 3.0)
            + b3 * tau.powf(5.0 / 3.0)
            + b4 * tau.powf(16.0 / 3.0)
            + b5 * tau.powf(43.0 / 3.0)
            + b6 * tau.powf(110.0 / 3.0);
        return (spec.rho_crit_kg_m3 * factor).max(spec.rho_crit_kg_m3);
    }
    // Rackett generalized liquid density anchored to (t_liq_ref_k, rho_liq_ref) and rho_crit
    let tr_ref = (spec.t_liq_ref_k / spec.t_crit_k).clamp(0.2, 0.98);
    let z_ra = (0.29056 - 0.08775 * spec.acentric).clamp(0.22, 0.31);
    let exp_cur = -(1.0 - tr).powf(2.0 / 7.0);
    let exp_ref = -(1.0 - tr_ref).powf(2.0 / 7.0);
    let ratio = z_ra.powf(exp_cur - exp_ref);
    (spec.rho_liq_ref * ratio).clamp(spec.rho_crit_kg_m3, spec.rho_liq_ref * 1.4)
}

/// Watson correlation for latent heat of vaporization `h_fg(T)` [J/kg], exact-anchored at NBP.
fn latent_heat_hfg(spec: &FluidSpec, t_k: f64) -> f64 {
    if t_k >= spec.t_crit_k {
        return 0.0;
    }
    let tau = (1.0 - t_k / spec.t_crit_k).max(1e-8);
    let tau_nbp = (1.0 - spec.t_nbp_k / spec.t_crit_k).max(0.05);
    let exponent = if spec.kind == FluidKind::Water {
        0.354 + 0.055 * (1.0 - tau)
    } else {
        0.38
    };
    spec.h_fg_nbp * (tau / tau_nbp).powf(exponent)
}

/// Anchor vapor reference state so that at `T_nbp` saturated vapor matches `h_f + h_fg` and `s_f + h_fg/T_nbp`.
/// Reference convention: Saturated liquid at `T_triple` (for Water: 273.16 K, IIR/IAPWS style) or `T_min` has `h = 0, s = 0`
/// (for refrigerants IIR reference 200 kJ/kg, 1.0 kJ/(kg·K) at 0 °C liquid where applicable).
fn liquid_reference_base(spec: &FluidSpec) -> (f64, f64, f64) {
    match spec.kind {
        FluidKind::Water => (273.16, 0.0, 0.0),
        FluidKind::R134a
        | FluidKind::R410A
        | FluidKind::R1234yf
        | FluidKind::CO2
        | FluidKind::Ammonia => (273.15, 200_000.0, 1_000.0),
        _ => (spec.t_nbp_k, 0.0, 0.0),
    }
}

/// Saturated liquid enthalpy `h_f(T)` [J/kg] and entropy `s_f(T)` [J/(kg·K)].
fn saturated_liquid_hs(spec: &FluidSpec, t_k: f64, p_sat: f64) -> (f64, f64, f64) {
    let (t_base, h_base, s_base) = liquid_reference_base(spec);
    let p_base =
        saturation_pressure(spec.kind, t_base.min(spec.t_crit_k * 0.95)).unwrap_or(101_325.0);
    // Integrate temperature-dependent liquid cp (rising gently near critical point)
    let n_steps = 16;
    let dt = (t_k - t_base) / n_steps as f64;
    let mut dh = 0.0;
    let mut ds = 0.0;
    for i in 0..n_steps {
        let tm = t_base + (i as f64 + 0.5) * dt;
        let cp_l = liquid_cp_at(spec, tm);
        dh += cp_l * dt;
        ds += cp_l * dt / tm.max(10.0);
    }
    let rho_avg = 0.5
        * (saturated_liquid_density(spec, t_k)
            + saturated_liquid_density(spec, t_base.min(spec.t_crit_k * 0.98)));
    let poynting = (p_sat - p_base) / rho_avg.max(50.0);
    let cp_now = liquid_cp_at(spec, t_k);
    (h_base + dh + poynting, s_base + ds, cp_now)
}

fn liquid_cp_at(spec: &FluidSpec, t_k: f64) -> f64 {
    let tr = (t_k / spec.t_crit_k).clamp(0.2, 0.992);
    // Mild divergence near critical point
    let enhance =
        1.0 + 0.14 * (tr / (1.0 - tr).max(0.02)).powf(0.65) - 0.14 * (0.65_f64 / 0.35).powf(0.65);
    (spec.cp_liq_ref * enhance.clamp(0.88, 2.8)).max(spec.cp_liq_ref * 0.85)
}

/// Calibration offset so superheated vapor EOS seamlessly joins `h_g(T_anchor), s_g(T_anchor)` across the saturation vapor curve.
fn vapor_anchor_offsets(spec: &FluidSpec, t_anchor: f64) -> (f64, f64) {
    let t_a = t_anchor.clamp(spec.t_min_k * 1.02, spec.t_crit_k * 0.985);
    let p_sat = saturation_pressure(spec.kind, t_a).unwrap_or(101_325.0);
    let (h_f, s_f, _) = saturated_liquid_hs(spec, t_a, p_sat);
    let h_fg = latent_heat_hfg(spec, t_a);
    let h_g_target = h_f + h_fg;
    let s_g_target = s_f + h_fg / t_a;

    let (h_dep, s_dep, _) = pr_vapor_properties(spec, p_sat, t_a);
    let h_ig = int_cp_dt(spec, 298.15, t_a);
    let s_ig = int_cp_over_t_dt(spec, 298.15, t_a) - spec.r_specific() * (p_sat / P0_DEAD_PA).ln();
    (h_g_target - (h_ig + h_dep), s_g_target - (s_ig + s_dep))
}

fn transport_props(
    spec: &FluidSpec,
    t_k: f64,
    phase: Phase,
    quality: Option<f64>,
    cp: f64,
) -> (f64, f64, f64) {
    let t_ratio = (t_k / 298.15).max(0.15);
    let mu_v = spec.mu_vap_ref * t_ratio.powf(0.72);
    let k_v = spec.k_vap_ref * t_ratio.powf(0.80);
    let t_l_ratio = (t_k / spec.t_liq_ref_k.max(20.0)).clamp(0.4, 2.2);
    let mu_l = spec.mu_liq_ref * (-1.65 * (t_l_ratio - 1.0)).exp().clamp(0.08, 6.0);
    let k_l = spec.k_liq_ref * (1.0 - 0.18 * (t_l_ratio - 1.0)).clamp(0.45, 1.35);

    let (mu, k) = match phase {
        Phase::SubcooledLiquid => (mu_l, k_l),
        Phase::SuperheatedVapor | Phase::Supercritical => (mu_v, k_v),
        Phase::TwoPhase => {
            let x = quality.unwrap_or(0.5).clamp(0.0, 1.0);
            ((1.0 - x) * mu_l + x * mu_v, (1.0 - x) * k_l + x * k_v)
        }
    };
    let pr = (cp * mu / k.max(1e-6)).clamp(0.1, 500.0);
    (mu, k, pr)
}

fn dead_state_hs(fluid: FluidKind) -> (f64, f64) {
    let spec = fluid.spec();
    if T0_DEAD_K > spec.t_crit_k {
        let (h_off, s_off) = vapor_anchor_offsets(&spec, spec.t_nbp_k);
        let (h_dep, s_dep, _) = pr_vapor_properties(&spec, P0_DEAD_PA, T0_DEAD_K);
        let h0 = int_cp_dt(&spec, 298.15, T0_DEAD_K) + h_dep + h_off;
        let s0 = int_cp_over_t_dt(&spec, 298.15, T0_DEAD_K) + s_dep + s_off;
        return (h0, s0);
    }
    if let Ok(p_sat0) = saturation_pressure(fluid, T0_DEAD_K) {
        if P0_DEAD_PA >= p_sat0 {
            let (h_f, s_f, _) = saturated_liquid_hs(&spec, T0_DEAD_K, p_sat0);
            let rho = saturated_liquid_density(&spec, T0_DEAD_K);
            return (h_f + (P0_DEAD_PA - p_sat0) / rho, s_f);
        }
    }
    let (h_off, s_off) = vapor_anchor_offsets(&spec, T0_DEAD_K.min(spec.t_crit_k * 0.95));
    let (h_dep, s_dep, _) = pr_vapor_properties(&spec, P0_DEAD_PA, T0_DEAD_K);
    let h0 = int_cp_dt(&spec, 298.15, T0_DEAD_K) + h_dep + h_off;
    let s0 = int_cp_over_t_dt(&spec, 298.15, T0_DEAD_K) + s_dep + s_off;
    (h0, s0)
}

fn build_liquid_state(fluid: FluidKind, p_pa: f64, t_k: f64, is_sat: bool) -> FluidState {
    let spec = fluid.spec();
    let p_sat = saturation_pressure(fluid, t_k.min(spec.t_crit_k * 0.999)).unwrap_or(p_pa);
    let rho_f = saturated_liquid_density(&spec, t_k);
    // Weak liquid compressibility
    let compressibility = 5.0e-10;
    let rho = (rho_f * (1.0 + compressibility * (p_pa - p_sat).max(0.0))).max(rho_f);
    let v = 1.0 / rho;
    let (h_f, s_f, cp) = saturated_liquid_hs(&spec, t_k, p_sat);
    let dp = (p_pa - p_sat).max(0.0);
    let h = h_f + v * dp;
    let s = s_f;
    let u = h - p_pa * v;
    let cv = (cp * 0.96).max(100.0);
    let z = p_pa * v / (spec.r_specific() * t_k);
    let phase = if is_sat {
        Phase::TwoPhase
    } else {
        Phase::SubcooledLiquid
    };
    let quality = if is_sat { Some(0.0) } else { None };
    let sound_speed = (1.0 / (rho * compressibility)).sqrt().clamp(300.0, 2000.0);
    let (h0, s0) = dead_state_hs(fluid);
    let exergy = (h - h0) - T0_DEAD_K * (s - s0);
    let (mu, k, pr) = transport_props(&spec, t_k, phase, quality, cp);

    FluidState {
        fluid,
        p_pa,
        t_k,
        v_m3_kg: v,
        rho_kg_m3: rho,
        u_j_kg: u,
        h_j_kg: h,
        s_j_kg_k: s,
        cp_j_kg_k: cp,
        cv_j_kg_k: cv,
        z_factor: z,
        quality,
        phase,
        sound_speed_m_s: sound_speed,
        exergy_j_kg: exergy,
        mu_pa_s: mu,
        k_w_m_k: k,
        prandtl: pr,
    }
}

fn build_vapor_or_supercritical_state(
    fluid: FluidKind,
    p_pa: f64,
    t_k: f64,
    is_sat: bool,
) -> FluidState {
    let spec = fluid.spec();
    let t_anchor = if p_pa < spec.p_crit_pa {
        saturation_temperature(fluid, p_pa).unwrap_or(spec.t_nbp_k)
    } else {
        spec.t_crit_k * 0.96
    };
    let (h_off, s_off) = vapor_anchor_offsets(&spec, t_anchor);
    let (h_dep, s_dep, z) = pr_vapor_properties(&spec, p_pa, t_k);

    let r = spec.r_specific();
    let v = (z * r * t_k / p_pa.max(1.0)).max(1.0 / (spec.rho_liq_ref * 1.3));
    let rho = 1.0 / v;
    let h_ig = int_cp_dt(&spec, 298.15, t_k);
    let s_ig = int_cp_over_t_dt(&spec, 298.15, t_k) - r * (p_pa.max(1.0) / P0_DEAD_PA).ln();
    let h = h_ig + h_dep + h_off;
    let s = s_ig + s_dep + s_off;
    let u = h - p_pa * v;

    // Finite-difference real-gas cp = (dh/dT)_P
    let dt = 0.25;
    let (h_dep_p, _, _) = pr_vapor_properties(&spec, p_pa, t_k + dt);
    let cp = (cp_ideal(&spec, t_k) + (h_dep_p - h_dep) / dt).max(1.05 * r);
    let cv = (cp - r * z).max(0.5 * r);
    let gamma = (cp / cv).clamp(1.05, 1.70);
    let sound_speed = (gamma * z * r * t_k).max(100.0).sqrt();

    let phase = if is_sat {
        Phase::TwoPhase
    } else if t_k >= spec.t_crit_k && p_pa >= spec.p_crit_pa {
        Phase::Supercritical
    } else {
        Phase::SuperheatedVapor
    };
    let quality = if is_sat { Some(1.0) } else { None };
    let (h0, s0) = dead_state_hs(fluid);
    let exergy = (h - h0) - T0_DEAD_K * (s - s0);
    let (mu, k, pr) = transport_props(&spec, t_k, phase, quality, cp);

    FluidState {
        fluid,
        p_pa,
        t_k,
        v_m3_kg: v,
        rho_kg_m3: rho,
        u_j_kg: u,
        h_j_kg: h,
        s_j_kg_k: s,
        cp_j_kg_k: cp,
        cv_j_kg_k: cv,
        z_factor: z,
        quality,
        phase,
        sound_speed_m_s: sound_speed,
        exergy_j_kg: exergy,
        mu_pa_s: mu,
        k_w_m_k: k,
        prandtl: pr,
    }
}

/// Evaluates saturated liquid and saturated vapor states at pressure `p_pa`.
pub fn saturation_at_p(fluid: FluidKind, p_pa: f64) -> Result<SaturationPair, ThermoError> {
    let t_sat = saturation_temperature(fluid, p_pa)?;
    let liquid = build_liquid_state(fluid, p_pa, t_sat, true);
    let vapor = build_vapor_or_supercritical_state(fluid, p_pa, t_sat, true);
    Ok(SaturationPair {
        t_sat_k: t_sat,
        p_sat_pa: p_pa,
        liquid,
        vapor,
    })
}

/// Evaluates saturated liquid and saturated vapor states at temperature `t_k`.
pub fn saturation_at_t(fluid: FluidKind, t_k: f64) -> Result<SaturationPair, ThermoError> {
    let p_sat = saturation_pressure(fluid, t_k)?;
    let liquid = build_liquid_state(fluid, p_sat, t_k, true);
    let vapor = build_vapor_or_supercritical_state(fluid, p_sat, t_k, true);
    Ok(SaturationPair {
        t_sat_k: t_k,
        p_sat_pa: p_sat,
        liquid,
        vapor,
    })
}

/// Flash solver `(P, x)` for two-phase / saturated state (`0.0 <= quality <= 1.0`).
pub fn state_px(fluid: FluidKind, p_pa: f64, quality: f64) -> Result<FluidState, ThermoError> {
    if !(0.0..=1.0).contains(&quality) {
        return Err(ThermoError::InvalidQuality(quality));
    }
    let sat = saturation_at_p(fluid, p_pa)?;
    Ok(blend_two_phase(&sat.liquid, &sat.vapor, quality))
}

/// Flash solver `(T, x)` for two-phase / saturated state (`0.0 <= quality <= 1.0`).
pub fn state_tx(fluid: FluidKind, t_k: f64, quality: f64) -> Result<FluidState, ThermoError> {
    if !(0.0..=1.0).contains(&quality) {
        return Err(ThermoError::InvalidQuality(quality));
    }
    let sat = saturation_at_t(fluid, t_k)?;
    Ok(blend_two_phase(&sat.liquid, &sat.vapor, quality))
}

fn blend_two_phase(liq: &FluidState, vap: &FluidState, x: f64) -> FluidState {
    let x = x.clamp(0.0, 1.0);
    let v = (1.0 - x) * liq.v_m3_kg + x * vap.v_m3_kg;
    let rho = 1.0 / v.max(1e-12);
    let u = (1.0 - x) * liq.u_j_kg + x * vap.u_j_kg;
    let h = (1.0 - x) * liq.h_j_kg + x * vap.h_j_kg;
    let s = (1.0 - x) * liq.s_j_kg_k + x * vap.s_j_kg_k;
    let cp = (1.0 - x) * liq.cp_j_kg_k + x * vap.cp_j_kg_k;
    let cv = (1.0 - x) * liq.cv_j_kg_k + x * vap.cv_j_kg_k;
    let spec = liq.fluid.spec();
    let z = liq.p_pa * v / (spec.r_specific() * liq.t_k);
    let (h0, s0) = dead_state_hs(liq.fluid);
    let exergy = (h - h0) - T0_DEAD_K * (s - s0);
    let (mu, k, pr) = transport_props(&spec, liq.t_k, Phase::TwoPhase, Some(x), cp);
    let sound_speed = (1.0 - x) * liq.sound_speed_m_s + x * vap.sound_speed_m_s;

    FluidState {
        fluid: liq.fluid,
        p_pa: liq.p_pa,
        t_k: liq.t_k,
        v_m3_kg: v,
        rho_kg_m3: rho,
        u_j_kg: u,
        h_j_kg: h,
        s_j_kg_k: s,
        cp_j_kg_k: cp,
        cv_j_kg_k: cv,
        z_factor: z,
        quality: Some(x),
        phase: Phase::TwoPhase,
        sound_speed_m_s: sound_speed,
        exergy_j_kg: exergy,
        mu_pa_s: mu,
        k_w_m_k: k,
        prandtl: pr,
    }
}

/// Flash solver `(P, T)` across subcooled liquid, superheated vapor, and supercritical regimes.
pub fn state_pt(fluid: FluidKind, p_pa: f64, t_k: f64) -> Result<FluidState, ThermoError> {
    let spec = fluid.spec();
    if t_k < spec.t_min_k * 0.8 || t_k > spec.t_max_k * 1.2 {
        return Err(ThermoError::TemperatureOutOfRange(t_k));
    }
    if p_pa <= 0.0 || p_pa > 500_000_000.0 {
        return Err(ThermoError::PressureOutOfRange(p_pa));
    }

    if t_k < spec.t_crit_k {
        if let Ok(p_sat) = saturation_pressure(fluid, t_k) {
            if p_pa > p_sat * 1.0001 {
                return Ok(build_liquid_state(fluid, p_pa, t_k, false));
            }
        }
    } else if p_pa > spec.p_crit_pa && t_k < spec.t_crit_k * 1.02 {
        return Ok(build_vapor_or_supercritical_state(fluid, p_pa, t_k, false));
    }
    Ok(build_vapor_or_supercritical_state(fluid, p_pa, t_k, false))
}

/// Flash solver `(P, h)` — resolves subcooled liquid, two-phase quality `x`, superheated vapor, or supercritical fluid.
pub fn state_ph(fluid: FluidKind, p_pa: f64, h_j_kg: f64) -> Result<FluidState, ThermoError> {
    let spec = fluid.spec();
    if p_pa < spec.p_crit_pa {
        if let Ok(sat) = saturation_at_p(fluid, p_pa) {
            if h_j_kg >= sat.liquid.h_j_kg && h_j_kg <= sat.vapor.h_j_kg {
                let denom = (sat.vapor.h_j_kg - sat.liquid.h_j_kg).max(1.0);
                let x = ((h_j_kg - sat.liquid.h_j_kg) / denom).clamp(0.0, 1.0);
                return Ok(blend_two_phase(&sat.liquid, &sat.vapor, x));
            }
            if h_j_kg < sat.liquid.h_j_kg {
                let mut lo = spec.t_min_k * 0.90;
                let mut hi = sat.t_sat_k;
                for _ in 0..56 {
                    let mid = 0.5 * (lo + hi);
                    let st = build_liquid_state(fluid, p_pa, mid, false);
                    if (st.h_j_kg - h_j_kg).abs() < 1e-2 || (hi - lo) < 1e-7 {
                        return Ok(st);
                    }
                    if st.h_j_kg < h_j_kg {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Ok(build_liquid_state(fluid, p_pa, 0.5 * (lo + hi), false));
            }
            // Superheated above Tsat
            let mut lo = sat.t_sat_k;
            let mut hi = spec.t_max_k * 1.15;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                let st = build_vapor_or_supercritical_state(fluid, p_pa, mid, false);
                if (st.h_j_kg - h_j_kg).abs() < 1e-2 || (hi - lo) < 1e-7 {
                    return Ok(st);
                }
                if st.h_j_kg < h_j_kg {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Ok(build_vapor_or_supercritical_state(
                fluid,
                p_pa,
                0.5 * (lo + hi),
                false,
            ));
        }
    }

    // Supercritical or permanent-gas pressure regime
    let mut lo = spec.t_min_k;
    let mut hi = spec.t_max_k * 1.15;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let st = state_pt(fluid, p_pa, mid)?;
        if (st.h_j_kg - h_j_kg).abs() < 1e-2 || (hi - lo) < 1e-7 {
            return Ok(st);
        }
        if st.h_j_kg < h_j_kg {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    state_pt(fluid, p_pa, 0.5 * (lo + hi))
}

/// Flash solver `(P, s)` — essential for isentropic compression/expansion steps.
pub fn state_ps(fluid: FluidKind, p_pa: f64, s_j_kg_k: f64) -> Result<FluidState, ThermoError> {
    let spec = fluid.spec();
    if p_pa < spec.p_crit_pa {
        if let Ok(sat) = saturation_at_p(fluid, p_pa) {
            if s_j_kg_k >= sat.liquid.s_j_kg_k && s_j_kg_k <= sat.vapor.s_j_kg_k {
                let denom = (sat.vapor.s_j_kg_k - sat.liquid.s_j_kg_k).max(1e-6);
                let x = ((s_j_kg_k - sat.liquid.s_j_kg_k) / denom).clamp(0.0, 1.0);
                return Ok(blend_two_phase(&sat.liquid, &sat.vapor, x));
            }
            if s_j_kg_k < sat.liquid.s_j_kg_k {
                let mut lo = spec.t_min_k * 0.90;
                let mut hi = sat.t_sat_k;
                for _ in 0..56 {
                    let mid = 0.5 * (lo + hi);
                    let st = build_liquid_state(fluid, p_pa, mid, false);
                    if (st.s_j_kg_k - s_j_kg_k).abs() < 1e-5 || (hi - lo) < 1e-7 {
                        return Ok(st);
                    }
                    if st.s_j_kg_k < s_j_kg_k {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Ok(build_liquid_state(fluid, p_pa, 0.5 * (lo + hi), false));
            }
            let mut lo = sat.t_sat_k;
            let mut hi = spec.t_max_k * 1.15;
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                let st = build_vapor_or_supercritical_state(fluid, p_pa, mid, false);
                if (st.s_j_kg_k - s_j_kg_k).abs() < 1e-5 || (hi - lo) < 1e-7 {
                    return Ok(st);
                }
                if st.s_j_kg_k < s_j_kg_k {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Ok(build_vapor_or_supercritical_state(
                fluid,
                p_pa,
                0.5 * (lo + hi),
                false,
            ));
        }
    }

    let mut lo = spec.t_min_k;
    let mut hi = spec.t_max_k * 1.15;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let st = state_pt(fluid, p_pa, mid)?;
        if (st.s_j_kg_k - s_j_kg_k).abs() < 1e-5 || (hi - lo) < 1e-7 {
            return Ok(st);
        }
        if st.s_j_kg_k < s_j_kg_k {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    state_pt(fluid, p_pa, 0.5 * (lo + hi))
}

/// Generates a smooth saturation dome `(liquid_curve, vapor_curve)` for plotting `T-s`, `P-h`, `P-v`, `h-s`.
pub fn saturation_dome(fluid: FluidKind, n_points: usize) -> (Vec<FluidState>, Vec<FluidState>) {
    let spec = fluid.spec();
    let n = n_points.clamp(16, 200);
    let t_start = spec.t_min_k.max(spec.t_triple_k * 1.002);
    let t_end = spec.t_crit_k * 0.996;
    let mut liq = Vec::with_capacity(n + 1);
    let mut vap = Vec::with_capacity(n + 1);

    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        // Cosine clustering near critical point for smooth dome apex
        let shaped = 1.0 - (1.0 - frac).powf(1.35);
        let t = t_start + shaped * (t_end - t_start);
        if let Ok(sat) = saturation_at_t(fluid, t) {
            liq.push(sat.liquid);
            vap.push(sat.vapor);
        }
    }
    (liq, vap)
}

/// Convective boundary condition correlation result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConvectionEstimate {
    pub h_w_m2_k: f64,
    pub reynolds: f64,
    pub prandtl: f64,
    pub nusselt: f64,
    pub correlation_name: &'static str,
}

/// Computes convective heat transfer coefficient `h` [W/(m^2·K)] using Nusselt correlations.
pub fn estimate_convection_h(
    fluid: FluidKind,
    p_pa: f64,
    t_bulk_k: f64,
    t_surface_k: f64,
    velocity_m_s: f64,
    char_length_m: f64,
    internal_pipe: bool,
) -> ConvectionEstimate {
    let t_film = (0.5 * (t_bulk_k + t_surface_k)).clamp(fluid.spec().t_min_k, fluid.spec().t_max_k);
    let st = state_pt(fluid, p_pa, t_film)
        .unwrap_or_else(|_| build_vapor_or_supercritical_state(fluid, p_pa, t_film, false));
    let l = char_length_m.max(0.002);
    let pr = st.prandtl.max(0.1);

    if velocity_m_s.abs() < 0.05 {
        // Churchill-Chu Natural Convection correlation
        let g = 9.80665;
        let beta = (1.0 / t_film).max(1e-4);
        let dt = (t_surface_k - t_bulk_k).abs().max(0.5);
        let nu = (st.mu_pa_s / st.rho_kg_m3.max(1e-4)).max(1e-8);
        let gr = g * beta * dt * l.powi(3) / (nu * nu);
        let ra = (gr * pr).max(1.0);
        let denom = (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0);
        let nu_num = (0.825 + 0.387 * ra.powf(1.0 / 6.0) / denom).powi(2);
        let h = (nu_num * st.k_w_m_k / l).clamp(2.5, 50_000.0);
        return ConvectionEstimate {
            h_w_m2_k: h,
            reynolds: 0.0,
            prandtl: pr,
            nusselt: nu_num,
            correlation_name: "Churchill-Chu (Natural Convection)",
        };
    }

    let re = (st.rho_kg_m3 * velocity_m_s.abs() * l / st.mu_pa_s.max(1e-9)).max(1.0);
    let (nusselt, corr_name) = if internal_pipe {
        if re < 2300.0 {
            // Sieder-Tate developing laminar entry + fully developed 3.66
            let gz = re * pr * (0.01 / l).min(0.2);
            (
                3.66 + 0.0668 * gz / (1.0 + 0.04 * gz.powf(2.0 / 3.0)),
                "Laminar Pipe (Graetz)",
            )
        } else {
            // Gnielinski turbulent pipe correlation
            let f = (0.790 * re.ln() - 1.64).powi(-2);
            let nu_g = ((f / 8.0) * (re - 1000.0) * pr)
                / (1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0));
            (nu_g.max(4.36), "Gnielinski (Turbulent Internal)")
        }
    } else if re < 5.0e5 {
        (
            0.664 * re.sqrt() * pr.cbrt(),
            "Pohlhausen (Laminar External)",
        )
    } else {
        (
            (0.037 * re.powf(0.8) - 871.0) * pr.cbrt(),
            "Colburn-Mixed (Turbulent External)",
        )
    };

    let h = (nusselt * st.k_w_m_k / l).clamp(3.0, 120_000.0);
    ConvectionEstimate {
        h_w_m2_k: h,
        reynolds: re,
        prandtl: pr,
        nusselt,
        correlation_name: corr_name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_saturation_at_1atm_is_100c() {
        let t_sat = saturation_temperature(FluidKind::Water, 101_325.0).unwrap();
        let c = t_sat - 273.15;
        assert!((c - 99.97).abs() < 0.15, "Tsat at 1 atm = {c:.3} °C");

        let sat = saturation_at_p(FluidKind::Water, 101_325.0).unwrap();
        let h_fg_kj = (sat.vapor.h_j_kg - sat.liquid.h_j_kg) * 1e-3;
        assert!(
            (h_fg_kj - 2256.4).abs() < 15.0,
            "Water latent heat at 1 atm = {h_fg_kj:.1} kJ/kg"
        );
    }

    #[test]
    fn flash_ph_and_ps_roundtrip_across_all_regimes() {
        for (fluid, p, t) in [
            (FluidKind::Water, 8_000_000.0, 773.15), // Superheated steam 8 MPa, 500°C
            (FluidKind::Water, 8_000_000.0, 320.0),  // Subcooled feedwater
            (FluidKind::R134a, 900_000.0, 330.0),    // Superheated R134a
            (FluidKind::CO2, 9_500_000.0, 325.0),    // Supercritical CO2
            (FluidKind::Air, 1_200_000.0, 1350.0),   // Gas turbine combustor outlet
        ] {
            let s0 = state_pt(fluid, p, t).unwrap();
            let s_ph = state_ph(fluid, p, s0.h_j_kg).unwrap();
            let s_ps = state_ps(fluid, p, s0.s_j_kg_k).unwrap();
            assert!(
                (s_ph.t_k - t).abs() < 0.05,
                "{fluid:?} PH roundtrip T: got {}, want {t}",
                s_ph.t_k
            );
            assert!(
                (s_ps.t_k - t).abs() < 0.05,
                "{fluid:?} PS roundtrip T: got {}, want {t}",
                s_ps.t_k
            );
        }
    }

    #[test]
    fn two_phase_quality_flash_is_consistent() {
        let s_wet = state_px(FluidKind::R134a, 300_000.0, 0.35).unwrap();
        assert_eq!(s_wet.phase, Phase::TwoPhase);
        let back_h = state_ph(FluidKind::R134a, 300_000.0, s_wet.h_j_kg).unwrap();
        assert!((back_h.quality.unwrap() - 0.35).abs() < 1e-4);
        let back_s = state_ps(FluidKind::R134a, 300_000.0, s_wet.s_j_kg_k).unwrap();
        assert!((back_s.quality.unwrap() - 0.35).abs() < 1e-4);
    }
}
