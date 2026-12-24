//! Real-fluid reference equations of state (multiparameter Helmholtz energy: IAPWS-95, Span-Wagner,
//! Tillner-Roth, Leachman, …), thermodynamic flash solvers (`PT`, `PH`, `PS`, `PX`, `TX`, `TV`, `VS`,
//! `VU`), exergy calculation, saturation dome generation, and convective Nusselt correlations.

use std::sync::OnceLock;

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
    #[error("비체적 범위 초과: {0:.6e} m³/kg")]
    SpecificVolumeOutOfRange(f64),
    #[error("이 압력에서 도달할 수 없는 엔탈피/내부에너지입니다: {0:.1} J/kg")]
    EnthalpyOutOfRange(f64),
    #[error("이 압력에서 도달할 수 없는 엔트로피입니다: {0:.3} J/(kg·K)")]
    EntropyOutOfRange(f64),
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
                // Cubic fit of the EOS ideal-gas cp0(T)/R, 250..1800 K, max. deviation 0.7 %
                cp_r_poly: [3.866, 1.974e-4, 1.339e-6, -4.455e-10],
                rho_liq_ref: 997.0,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 4184.0,
                h_fg_nbp: 2_256_400.0,
                t_nbp_k: 373.124,
                mu_vap_ref: 9.71e-6,
                k_vap_ref: 0.0184,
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
                t_min_k: 60.0,
                t_max_k: 2800.0,
                acentric: 0.0335,
                cp_r_poly: [3.361, 2.526e-4, 5.996e-7, -2.536e-10],
                rho_liq_ref: 875.0,
                t_liq_ref_k: 78.8,
                cp_liq_ref: 1932.0,
                h_fg_nbp: 202_700.0,
                t_nbp_k: 78.9,
                mu_vap_ref: 1.846e-5,
                k_vap_ref: 0.0262,
                mu_liq_ref: 1.7e-4,
                k_liq_ref: 0.140,
            },
            FluidKind::R134a => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.102_032,
                t_crit_k: 374.21,
                p_crit_pa: 4_059_280.0,
                rho_crit_kg_m3: 511.9,
                t_triple_k: 169.85,
                t_min_k: 170.0,
                t_max_k: 650.0,
                acentric: 0.32684,
                cp_r_poly: [2.378, 3.163e-2, -2.058e-5, 9.253e-9],
                rho_liq_ref: 1206.7,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 1425.0,
                h_fg_nbp: 217_000.0,
                t_nbp_k: 247.08,
                mu_vap_ref: 1.19e-5,
                k_vap_ref: 0.0134,
                mu_liq_ref: 1.95e-4,
                k_liq_ref: 0.0811,
            },
            FluidKind::R410A => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.072_585,
                t_crit_k: 344.494,
                p_crit_pa: 4_901_200.0,
                rho_crit_kg_m3: 459.03,
                t_triple_k: 200.0,
                t_min_k: 200.0,
                t_max_k: 600.0,
                acentric: 0.296,
                cp_r_poly: [3.374, 9.590e-3, 1.427e-5, -1.736e-8],
                rho_liq_ref: 1058.9,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 1708.0,
                h_fg_nbp: 273_000.0,
                t_nbp_k: 221.71,
                mu_vap_ref: 1.30e-5,
                k_vap_ref: 0.0132,
                mu_liq_ref: 1.20e-4,
                k_liq_ref: 0.0879,
            },
            FluidKind::R1234yf => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.114_042,
                t_crit_k: 367.85,
                p_crit_pa: 3_384_400.0,
                rho_crit_kg_m3: 476.69,
                t_triple_k: 121.6,
                t_min_k: 195.0,
                t_max_k: 600.0,
                acentric: 0.276,
                cp_r_poly: [1.826, 4.358e-2, -3.040e-5, 3.885e-9],
                rho_liq_ref: 1092.0,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 1392.0,
                h_fg_nbp: 180_800.0,
                t_nbp_k: 243.7,
                mu_vap_ref: 1.15e-5,
                k_vap_ref: 0.014,
                mu_liq_ref: 1.53e-4,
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
                cp_r_poly: [2.653, 7.373e-3, -4.465e-6, 9.878e-10],
                rho_liq_ref: 773.0,
                t_liq_ref_k: 293.15,
                cp_liq_ref: 4264.0,
                h_fg_nbp: 350_400.0,
                t_nbp_k: 216.6,
                mu_vap_ref: 1.49e-5,
                k_vap_ref: 0.0166,
                mu_liq_ref: 6.68e-5,
                k_liq_ref: 0.085,
            },
            FluidKind::Ammonia => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.017_030_5,
                t_crit_k: 405.56,
                p_crit_pa: 11_363_400.0,
                rho_crit_kg_m3: 233.25,
                t_triple_k: 195.49,
                t_min_k: 196.0,
                t_max_k: 900.0,
                acentric: 0.25601,
                cp_r_poly: [3.388, 2.274e-3, 2.965e-6, -1.873e-9],
                rho_liq_ref: 602.8,
                t_liq_ref_k: 298.15,
                cp_liq_ref: 4798.0,
                h_fg_nbp: 1_369_000.0,
                t_nbp_k: 239.82,
                mu_vap_ref: 1.01e-5,
                k_vap_ref: 0.0247,
                mu_liq_ref: 1.27e-4,
                k_liq_ref: 0.470,
            },
            FluidKind::Nitrogen => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.028_013_4,
                t_crit_k: 126.192,
                p_crit_pa: 3_395_800.0,
                rho_crit_kg_m3: 313.3,
                t_triple_k: 63.15,
                t_min_k: 63.2,
                t_max_k: 2500.0,
                acentric: 0.0372,
                cp_r_poly: [3.451, -1.361e-4, 9.511e-7, -3.495e-10],
                rho_liq_ref: 806.1,
                t_liq_ref_k: 77.36,
                cp_liq_ref: 2041.0,
                h_fg_nbp: 199_200.0,
                t_nbp_k: 77.36,
                mu_vap_ref: 1.78e-5,
                k_vap_ref: 0.0258,
                mu_liq_ref: 1.59e-4,
                k_liq_ref: 0.143,
            },
            FluidKind::Hydrogen => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.002_015_88,
                t_crit_k: 33.145,
                p_crit_pa: 1_296_400.0,
                rho_crit_kg_m3: 31.26,
                t_triple_k: 13.957,
                t_min_k: 14.0,
                t_max_k: 2500.0,
                acentric: -0.219,
                cp_r_poly: [3.476, -6.545e-5, 2.538e-7, -2.133e-11],
                rho_liq_ref: 70.85,
                t_liq_ref_k: 20.28,
                cp_liq_ref: 9723.0,
                h_fg_nbp: 448_700.0,
                t_nbp_k: 20.37,
                mu_vap_ref: 8.9e-6,
                k_vap_ref: 0.186,
                mu_liq_ref: 1.36e-5,
                k_liq_ref: 0.103,
            },
            FluidKind::Methane => FluidSpec {
                kind: self,
                molar_mass_kg_mol: 0.016_042_5,
                t_crit_k: 190.564,
                p_crit_pa: 4_599_200.0,
                rho_crit_kg_m3: 162.66,
                t_triple_k: 90.69,
                t_min_k: 90.7,
                t_max_k: 2000.0,
                acentric: 0.01142,
                cp_r_poly: [2.543, 5.121e-3, 2.998e-6, -1.897e-9],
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

/// Catalog data of a working fluid (limits, critical point, reference-point values).
///
/// The property routines do not use the `*_ref`, `h_fg_nbp` and `cp_r_poly` entries: they evaluate the
/// reference equation of state. These are rounded values of that same equation for display and quick
/// hand calculations (`cp_r_poly`: `cp0/R = c0 + c1 T + c2 T² + c3 T³`, 250 K to 1500 K).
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
///
/// Zero points of `h` and `s`: water — saturated liquid at the triple point (`h = s = 0`); R-134a,
/// R-410A, R-1234yf, CO₂, NH₃ — IIR (`h = 200 kJ/kg`, `s = 1 kJ/(kg·K)` for saturated liquid at 0 °C);
/// air, N₂, H₂, CH₄ — saturated liquid at the normal boiling point (`h = s = 0`).
/// `exergy_j_kg` is the flow exergy relative to `T0_DEAD_K`, `P0_DEAD_PA`.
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

// ---------------------------------------------------------------------------
// Reference multiparameter equations of state (reduced Helmholtz energy).
//
//   a(T,ρ)/(R·T) = α⁰(τ,δ) + αʳ(τ,δ),   τ = T_red/T,  δ = ρ/ρ_red
//
// Every property (p, h, s, u, cv, cp, w, and the saturation line through the equal-pressure /
// equal-Gibbs-energy condition) is a derivative of this single function, so the Maxwell relations,
// the Clapeyron equation, `dh = T ds + v dp` and the 1st/2nd-law balances of a cycle close exactly.
// ---------------------------------------------------------------------------

enum TransportModel {
    /// IAPWS R12-08(2008) viscosity and R15-11(2011) thermal conductivity.
    IapwsWater,
    /// Residual-entropy scaling (see `EntropyScaling::evaluate`).
    EntropyScaling(&'static EntropyScaling),
}

struct EntropyScaling {
    /// Dilute-gas viscosity / conductivity: `ln(y/√T) = Σ cᵢ (ln T/T_red)^i`.
    mu_dilute: [f64; 6],
    k_dilute: [f64; 6],
    /// Fitted range of `ln(T/T_red)`; linearly extrapolated (in the logarithm) outside.
    dilute_ln_tr: [f64; 2],
    mu_residual: [f64; 6],
    k_residual: [f64; 6],
}

/// Reduced-Helmholtz equation of state plus auxiliary (initial guess, transport) coefficients.
struct Eos {
    /// Gas constant adopted by the EOS authors [J/(mol·K)].
    gas_r: f64,
    molar_mass: f64,
    t_red: f64,
    rho_red: f64,
    /// Critical point of the EOS itself (`∂p/∂ρ = ∂²p/∂ρ² = 0`).
    t_crit: f64,
    p_crit: f64,
    rho_crit: f64,
    t_triple: f64,
    /// Upper pressure limit of validity stated by the EOS authors [Pa].
    p_max: f64,
    /// `n δ^d τ^t exp(-δ^l)` as `(n, d, t, l)`; `l = 0` means no exponential.
    power: &'static [(f64, f64, f64, u8)],
    /// `n δ^d τ^t exp(-η(δ-ε)² - β(τ-γ)²)` as `[n, d, t, η, β, γ, ε]`.
    gauss: &'static [[f64; 7]],
    /// `n δ^d τ^t exp(η(δ-ε)² + 1/(β(τ-γ)² + b))` as `[n, d, t, η, β, γ, ε, b]` (Gao et al., NH₃).
    gao_b: &'static [[f64; 8]],
    /// `n Δ^b δ ψ` critical-region terms as `[n, a, b, β, A, B, C, D]` (IAPWS-95, Span-Wagner).
    non_analytic: &'static [[f64; 8]],
    ideal_lead: [f64; 2],
    ideal_log_tau: f64,
    /// `n τ^t`.
    ideal_power: &'static [(f64, f64)],
    /// `n ln(1 - exp(-θτ))`.
    planck_einstein: &'static [(f64, f64)],
    /// `n ln(c + d exp(θτ))` as `[n, θ, c, d]`.
    planck_einstein_general: &'static [[f64; 4]],
    /// Saturation-line auxiliary equations fitted to the EOS (Newton starting values only).
    anc_p: [f64; 8],
    anc_rho_l: [f64; 8],
    anc_rho_v: [f64; 8],
    transport: TransportModel,
    /// Simplified Olchowy-Sengers critical enhancement `[q_D, ζ₀, Γ, R₀, γ, T_ref]`.
    k_critical: Option<[f64; 6]>,
}

const ANC_P_EXP: [f64; 8] = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5];
const ANC_L_EXP: [f64; 8] = [
    1.0 / 3.0,
    2.0 / 3.0,
    1.0,
    4.0 / 3.0,
    5.0 / 3.0,
    2.5,
    4.0,
    6.0,
];
const ANC_V_EXP: [f64; 8] = [1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 2.0, 3.5, 6.0, 9.0];

/// Residual reduced Helmholtz energy and its scaled derivatives
/// (`d = δ αʳ_δ`, `dd = δ² αʳ_δδ`, `t = τ αʳ_τ`, `tt = τ² αʳ_ττ`, `dt = δτ αʳ_δτ`).
#[derive(Clone, Copy, Debug, Default)]
struct Residual {
    a: f64,
    d: f64,
    dd: f64,
    t: f64,
    tt: f64,
    dt: f64,
}

/// Single-phase point of the EOS, all quantities per unit mass (EOS reference state for `h`, `s`).
#[derive(Clone, Copy, Debug)]
struct Point {
    t: f64,
    rho: f64,
    p: f64,
    h: f64,
    s: f64,
    cv: f64,
    cp: f64,
    w: f64,
    /// `(∂p/∂ρ)_T` [Pa·m³/kg] and `(∂p/∂T)_ρ` [Pa/K].
    dp_drho: f64,
    dp_dt: f64,
    res: Residual,
}

impl Point {
    /// Thermal and mechanical stability of the fluid phase (`cv > 0`, `(∂p/∂ρ)_T >= 0`).
    fn is_stable(&self) -> bool {
        self.cv > 0.0 && self.dp_drho >= 0.0
    }
}

#[derive(Clone, Copy, Debug)]
struct SatPoint {
    t: f64,
    p: f64,
    rho_l: f64,
    rho_v: f64,
}

/// Which side of the vapor dome a sub-critical density root is searched on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Branch {
    Liquid,
    Vapor,
    /// `T >= T_crit`: the isotherm is monotonic, any density is reachable.
    Supercritical,
}

impl Eos {
    #[inline]
    fn r_mass(&self) -> f64 {
        self.gas_r / self.molar_mass
    }

    fn residual(&self, tau: f64, delta: f64) -> Residual {
        let ln_t = tau.ln();
        let ln_d = delta.ln();
        let mut pow = [0.0_f64; 7];
        pow[1] = delta;
        for i in 2..7 {
            pow[i] = pow[i - 1] * delta;
        }
        let mut r = Residual::default();
        for &(n, d, t, l) in self.power {
            // pow[0] = 0 doubles as "no exponential" for l = 0.
            let u = pow[l as usize];
            let lf = f64::from(l);
            let v = n * (d * ln_d + t * ln_t - u).exp();
            let g = d - lf * u;
            r.a += v;
            r.d += v * g;
            r.dd += v * (g * (g - 1.0) - lf * lf * u);
            r.t += v * t;
            r.tt += v * t * (t - 1.0);
            r.dt += v * t * g;
        }
        for &[n, d, t, eta, beta, gamma, eps] in self.gauss {
            let (dd, dt) = (delta - eps, tau - gamma);
            let v = n * (d * ln_d + t * ln_t - eta * dd * dd - beta * dt * dt).exp();
            let gd = d - 2.0 * eta * delta * dd;
            let gt = t - 2.0 * beta * tau * dt;
            r.a += v;
            r.d += v * gd;
            r.dd += v * (gd * gd - d - 2.0 * eta * delta * delta);
            r.t += v * gt;
            r.tt += v * (gt * gt - t - 2.0 * beta * tau * tau);
            r.dt += v * gd * gt;
        }
        for &[n, d, t, eta, beta, gamma, eps, b] in self.gao_b {
            let (dd, dt) = (delta - eps, tau - gamma);
            let q = 1.0 / (beta * dt * dt + b);
            let v = n * (d * ln_d + t * ln_t + eta * dd * dd + q).exp();
            let gd = d + 2.0 * eta * delta * dd;
            // d(q)/dτ = -2β(τ-γ) q²
            let q1 = -2.0 * beta * dt * q * q;
            let q2 = -2.0 * beta * q * q + 8.0 * beta * beta * dt * dt * q * q * q;
            let gt = t + tau * q1;
            r.a += v;
            r.d += v * gd;
            r.dd += v * (gd * gd - d + 2.0 * eta * delta * delta);
            r.t += v * gt;
            r.tt += v * (gt * gt - t + tau * tau * q2);
            r.dt += v * gd * gt;
        }
        for c in self.non_analytic {
            r.add_non_analytic(c, tau, delta);
        }
        r
    }

    /// Ideal-gas part `(α⁰, τ α⁰_τ, τ² α⁰_ττ)`.
    fn ideal(&self, tau: f64, delta: f64) -> (f64, f64, f64) {
        let ln_t = tau.ln();
        let mut a =
            self.ideal_lead[0] + self.ideal_lead[1] * tau + delta.ln() + self.ideal_log_tau * ln_t;
        let mut t = self.ideal_lead[1] * tau + self.ideal_log_tau;
        let mut tt = -self.ideal_log_tau;
        for &(n, k) in self.ideal_power {
            let v = n * (k * ln_t).exp();
            a += v;
            t += v * k;
            tt += v * k * (k - 1.0);
        }
        for &(n, theta) in self.planck_einstein {
            let x = theta * tau;
            let e = (-x).exp();
            let q = 1.0 - e;
            a += n * q.ln();
            t += n * x * e / q;
            tt -= n * x * x * e / (q * q);
        }
        for &[n, theta, c, d] in self.planck_einstein_general {
            let x = theta * tau;
            let e = c * (-x).exp();
            let q = e + d;
            a += n * (x + q.ln());
            t += n * x * d / q;
            tt += n * x * x * d * e / (q * q);
        }
        (a, t, tt)
    }

    fn point_from_residual(&self, t: f64, rho: f64, res: Residual) -> Point {
        let r = self.r_mass();
        let (a0, t0, tt0) = self.ideal(self.t_red / t, rho / self.rho_red);
        let rt = r * t;
        let p = rho * rt * (1.0 + res.d);
        let cv = -r * (tt0 + res.tt);
        let k_t = 1.0 + 2.0 * res.d + res.dd;
        let g = 1.0 + res.d - res.dt;
        // cp and w diverge / vanish only at the critical point itself; keep them finite there.
        let cp = cv + r * g * g / k_t.max(1e-7);
        let w2 = rt * (k_t.max(0.0) - g * g / (tt0 + res.tt));
        Point {
            t,
            rho,
            p,
            h: rt * (1.0 + t0 + res.t + res.d),
            s: r * (t0 + res.t - a0 - res.a),
            cv,
            cp,
            w: w2.max(0.0).sqrt(),
            dp_drho: rt * k_t,
            dp_dt: rho * r * g,
            res,
        }
    }

    fn point(&self, t: f64, rho: f64) -> Point {
        self.point_from_residual(t, rho, self.residual(self.t_red / t, rho / self.rho_red))
    }

    /// Auxiliary saturation line `(p, ρ', ρ'')` — accurate to < 0.1 % in `p` and < 1 % in density.
    fn ancillary(&self, t: f64) -> SatPoint {
        let theta = (1.0 - t / self.t_crit).max(0.0);
        let sum = |c: &[f64; 8], e: &[f64; 8]| -> f64 {
            c.iter().zip(e).map(|(c, e)| c * theta.powf(*e)).sum()
        };
        SatPoint {
            t,
            p: self.p_crit * (self.t_crit / t * sum(&self.anc_p, &ANC_P_EXP)).exp(),
            rho_l: self.rho_crit * (1.0 + sum(&self.anc_rho_l, &ANC_L_EXP)),
            rho_v: self.rho_crit * sum(&self.anc_rho_v, &ANC_V_EXP).exp(),
        }
    }

    /// Phase equilibrium at `t` (equal pressure and Gibbs energy; Akasaka's Newton scheme, 2008).
    fn saturation_t(&self, t: f64) -> SatPoint {
        let anc = self.ancillary(t);
        if 1.0 - t / self.t_crit < 1e-8 {
            return SatPoint {
                t,
                p: self.p_crit,
                rho_l: self.rho_crit,
                rho_v: self.rho_crit,
            };
        }
        let tau = self.t_red / t;
        let mut dl = anc.rho_l / self.rho_red;
        let mut dv = anc.rho_v / self.rho_red;
        for _ in 0..40 {
            let (l, v) = (self.residual(tau, dl), self.residual(tau, dv));
            // J = δ(1 + δαʳ_δ) ∝ p,   K = δαʳ_δ + αʳ + ln δ ∝ g
            let (jl, jv) = (dl * (1.0 + l.d), dv * (1.0 + v.d));
            let (kl, kv) = (l.d + l.a + dl.ln(), v.d + v.a + dv.ln());
            let (jl1, jv1) = (1.0 + 2.0 * l.d + l.dd, 1.0 + 2.0 * v.d + v.dd);
            // K' = J'/δ
            let (kl1, kv1) = (jl1 / dl, jv1 / dv);
            let det = jv1 * kl1 - jl1 * kv1;
            let (fj, fk) = (jv - jl, kv - kl);
            let mut sl = (fk * jv1 - fj * kv1) / det;
            let mut sv = (fk * jl1 - fj * kl1) / det;
            if !(sl.is_finite() && sv.is_finite()) {
                break;
            }
            let damp = (0.3 * dl / sl.abs().max(1e-300))
                .min(0.4 * dv / sv.abs().max(1e-300))
                .min(1.0);
            sl *= damp;
            sv *= damp;
            dl += sl;
            dv += sv;
            if dl <= dv {
                break;
            }
            if sl.abs() < 1e-9 * dl && sv.abs() < 1e-9 * dv {
                let rho_v = dv * self.rho_red;
                let p = rho_v * self.r_mass() * t * (1.0 + self.residual(tau, dv).d);
                return SatPoint {
                    t,
                    p,
                    rho_l: dl * self.rho_red,
                    rho_v,
                };
            }
        }
        // Only reachable within ~1e-6·T_crit of the critical point: use the fitted saturation line.
        anc
    }

    /// Saturation temperature on the auxiliary line (monotonic in `t`), `p < p_crit`.
    fn ancillary_t(&self, p: f64, t_lo: f64) -> f64 {
        let (mut lo, mut hi) = (t_lo * 0.98, self.t_crit);
        // ln p is close to linear in 1/T: secant on (1/T, ln p) from the critical point.
        let target = p.ln();
        let mut t = 0.8 * self.t_crit;
        for _ in 0..60 {
            let f = self.ancillary(t).p.ln() - target;
            if f.abs() < 1e-9 {
                break;
            }
            if f > 0.0 {
                hi = t;
            } else {
                lo = t;
            }
            let slope =
                (self.ancillary(t).p.ln() - self.p_crit.ln()) / (1.0 / t - 1.0 / self.t_crit);
            let tn = 1.0 / (1.0 / t - f / slope);
            t = if tn > lo && tn < hi {
                tn
            } else {
                0.5 * (lo + hi)
            };
        }
        t
    }

    /// Phase equilibrium at `p`; Newton on `T` with the Clapeyron slope `dp/dT = Δs/Δv`.
    fn saturation_p(&self, p: f64, t_lo: f64) -> Option<SatPoint> {
        let t_max = self.t_crit * (1.0 - 1e-9);
        let mut t = self.ancillary_t(p, t_lo).min(t_max);
        let mut sat = self.saturation_t(t);
        for _ in 0..25 {
            let err = p - sat.p;
            if err.abs() <= 1e-11 * p {
                return Some(SatPoint { p, ..sat });
            }
            let (l, v) = (self.point(t, sat.rho_l), self.point(t, sat.rho_v));
            let dv = 1.0 / sat.rho_v - 1.0 / sat.rho_l;
            let slope = if dv > 1e-9 {
                (v.h - l.h) / (t * dv)
            } else {
                // Critical isochore slope as the Clapeyron limit.
                v.dp_dt
            };
            let tn = (t + err / slope).clamp(t_lo * 0.9, t_max);
            if (tn - t).abs() < 1e-13 * t {
                return Some(SatPoint { p, ..sat });
            }
            t = tn;
            sat = self.saturation_t(t);
        }
        ((sat.p - p).abs() < 1e-6 * p).then_some(SatPoint { p, ..sat })
    }

    /// Density root at `(t, p)` on the requested branch, starting from `guess`.
    fn density(&self, t: f64, p: f64, branch: Branch, guess: Option<f64>) -> Option<Point> {
        let (mut lo, mut hi, start) = match branch {
            Branch::Supercritical => (0.0, f64::INFINITY, None),
            Branch::Liquid | Branch::Vapor => {
                let theta = 1.0 - t / self.t_crit;
                let sat = if theta < 2e-3 {
                    self.saturation_t(t)
                } else {
                    self.ancillary(t)
                };
                // The stable root lies outside the dome. Deep inside it the EOS has spurious loops, so
                // the bracket only leaves room for the error of the auxiliary density equations.
                if branch == Branch::Liquid {
                    let margin = (0.02 * sat.rho_l).min(0.3 * (sat.rho_l - self.rho_crit));
                    (sat.rho_l - margin, f64::INFINITY, Some(sat.rho_l))
                } else {
                    let margin = (0.03 * sat.rho_v).min(0.3 * (self.rho_crit - sat.rho_v));
                    let hi = sat.rho_v + margin;
                    let pr = self.cubic_gas_density(t, p);
                    // The cubic may already have condensed close to saturation.
                    (
                        0.0,
                        hi,
                        Some(if pr < hi {
                            pr
                        } else {
                            sat.rho_v.min(p / (self.r_mass() * t))
                        }),
                    )
                }
            }
        };
        let rt = self.r_mass() * t;
        let tau = self.t_red / t;
        let mut x = guess
            .or(start)
            .unwrap_or_else(|| self.cubic_gas_density(t, p));
        if !(x > lo && x < hi) {
            x = start.unwrap_or(p / rt);
        }
        for _ in 0..120 {
            let r = self.residual(tau, x / self.rho_red);
            let f = x * rt * (1.0 + r.d) - p;
            if f > 0.0 {
                hi = x;
            } else {
                lo = x;
            }
            let slope = rt * (1.0 + 2.0 * r.d + r.dd);
            let mut xn = if slope > 0.0 { x - f / slope } else { f64::NAN };
            if hi.is_infinite() {
                xn = if xn.is_finite() {
                    xn.min(1.6 * x)
                } else {
                    1.3 * x
                };
            }
            if !(xn > lo && xn < hi) {
                if (hi - lo) <= 1e-13 * hi {
                    return Some(self.point(t, x));
                }
                xn = 0.5 * (lo + hi);
            }
            if (xn - x).abs() < 1e-8 * x {
                return Some(self.point(t, xn));
            }
            if xn > 8.0 * self.rho_red {
                return None;
            }
            x = xn;
        }
        None
    }

    /// Largest (gas-like) Peng-Robinson density root — starting value for the EOS density solver.
    fn cubic_gas_density(&self, t: f64, p: f64) -> f64 {
        let (tr, pr) = (t / self.t_crit, p / self.p_crit);
        // Pitzer's definition of the acentric factor evaluated on the EOS vapor-pressure line.
        let w = -(self.ancillary(0.7 * self.t_crit).p / self.p_crit).log10() - 1.0;
        let kappa = 0.37464 + 1.54226 * w - 0.26992 * w * w;
        let alpha = (1.0 + kappa * (1.0 - tr.sqrt())).powi(2);
        let a = 0.457_235_53 * alpha * pr / (tr * tr);
        let b = 0.077_796_07 * pr / tr;
        let c2 = b - 1.0;
        let c1 = a - 3.0 * b * b - 2.0 * b;
        let c0 = -(a * b - b * b - b * b * b);
        // Newton from above the largest real root (cubic is convex and increasing there).
        let mut z = 1.0_f64.max(1.0 - c2) + 4.0 * b;
        for _ in 0..60 {
            let f = ((z + c2) * z + c1) * z + c0;
            let df = (3.0 * z + 2.0 * c2) * z + c1;
            if df <= 0.0 {
                break;
            }
            let dz = f / df;
            z -= dz;
            if dz.abs() < 1e-6 * z {
                break;
            }
        }
        p / (z.max(1.05 * b).max(1e-6) * self.r_mass() * t)
    }

    /// Temperature at which `value(T) = target` along the isobar `p` (`h` and `s` rise with `T`).
    #[allow(clippy::too_many_arguments)]
    fn temperature_on_isobar(
        &self,
        p: f64,
        target: f64,
        var: FlashVar,
        t_range: (f64, f64),
        t_guess: f64,
        branch_of: impl Fn(f64) -> Branch,
    ) -> Option<Point> {
        let (t_lo, t_hi) = t_range;
        let (mut lo, mut hi) = (t_lo, t_hi);
        let (mut lo_open, mut hi_open) = (true, true);
        let mut t = t_guess.clamp(t_lo, t_hi);
        let mut last: Option<Point> = None;
        for _ in 0..200 {
            let branch = branch_of(t);
            let guess = last
                .filter(|q| branch != Branch::Vapor && branch == branch_of(q.t))
                .map(|q| {
                    // First-order isobaric expansion of the previous solution.
                    let drho_dt = -q.dp_dt / q.dp_drho.max(1e-6);
                    (q.rho + drho_dt * (t - q.t))
                        .max(0.5 * q.rho)
                        .min(2.0 * q.rho)
                });
            let q = self.density(t, p, branch, guess)?;
            let (val, slope) = match var {
                FlashVar::Enthalpy => (q.h, q.cp),
                FlashVar::Entropy => (q.s, q.cp / t),
            };
            let f = val - target;
            if f > 0.0 {
                hi = t;
                hi_open = false;
            } else {
                lo = t;
                lo_open = false;
            }
            let step = -f / slope;
            let closed = !lo_open && !hi_open;
            if step.abs() < 1e-11 * t || (closed && (hi - lo) < 1e-12 * t) {
                return Some(q);
            }
            let mut tn = t + step;
            if tn >= hi {
                // The bound itself has to be tested once before the target is declared unreachable.
                if hi_open && t < t_hi {
                    tn = t_hi;
                } else if hi_open {
                    // Round-off on a target that is exactly the end-point value.
                    return (step.abs() < 1e-8 * t).then_some(q);
                } else {
                    tn = 0.5 * (lo + hi);
                }
            } else if tn <= lo {
                if lo_open && t > t_lo {
                    tn = t_lo;
                } else if lo_open {
                    return (step.abs() < 1e-8 * t).then_some(q);
                } else {
                    tn = 0.5 * (lo + hi);
                }
            }
            last = Some(q);
            t = tn;
        }
        None
    }

    /// Viscosity [Pa·s] and thermal conductivity [W/(m·K)].
    fn transport(&self, q: &Point) -> (f64, f64) {
        let xi = self.critical_correlation_length(q);
        let (mu, k) = match &self.transport {
            TransportModel::IapwsWater => {
                let (mu, k) = iapws_water_transport(q.t, q.rho);
                (mu * iapws_critical_viscosity_factor(xi), k)
            }
            TransportModel::EntropyScaling(c) => {
                let s_plus = q.res.a - q.res.t;
                c.evaluate(self.molar_mass, q.t, q.t / self.t_red, q.rho, s_plus)
            }
        };
        (mu, k + self.critical_conductivity(q, mu, xi))
    }

    /// Correlation length ξ [m] of the critical density fluctuations (0 outside the critical region).
    fn critical_correlation_length(&self, q: &Point) -> f64 {
        let Some([_, xi0, gamma0, _, gamma, t_ref]) = self.k_critical else {
            return 0.0;
        };
        if q.t >= t_ref || q.rho < 1e-3 * self.rho_red {
            return 0.0;
        }
        let r = self.residual(self.t_red / t_ref, q.rho / self.rho_red);
        let dp_ref = self.r_mass() * t_ref * (1.0 + 2.0 * r.d + r.dd);
        let scale = self.p_crit * q.rho / (self.rho_crit * self.rho_crit);
        let chi = scale / q.dp_drho.max(1e-3) - scale / dp_ref * t_ref / q.t;
        if chi <= 0.0 {
            return 0.0;
        }
        xi0 * (chi / gamma0).powf(0.63 / gamma)
    }

    /// Critical enhancement of the conductivity (simplified Olchowy-Sengers crossover model).
    fn critical_conductivity(&self, q: &Point, mu: f64, xi: f64) -> f64 {
        const K_B: f64 = 1.380_649e-23;
        let Some([q_d, _, _, r0, _, _]) = self.k_critical else {
            return 0.0;
        };
        let y = q_d * xi;
        if y < 1e-6 {
            return 0.0;
        }
        let kv = q.cv / q.cp;
        let two_pi = std::f64::consts::FRAC_2_PI;
        let om = two_pi * ((1.0 - kv) * y.atan() + kv * y);
        let rr = self.rho_crit / q.rho;
        let om0 = two_pi * (1.0 - (-1.0 / (1.0 / y + y * y / 3.0 * rr * rr)).exp());
        let k = q.rho * q.cp * r0 * K_B * q.t / (6.0 * std::f64::consts::PI * mu * xi);
        (k * (om - om0)).max(0.0)
    }
}

impl EntropyScaling {
    /// `μ = μ₀(T) + ρ_N^⅔ √(m k_B T) s⁺^-⅔ [exp(Σ nᵢ φᵢ) - 1]`,
    /// `λ = λ₀(T) + ρ_N^⅔ k_B √(k_B T/m) s⁺^-⅔ Σ gᵢ φᵢ`,
    /// `φ = {s⁺, s⁺^1.5, s⁺², s⁺^2.5, s⁺ ln Tᵣ, s⁺² ln Tᵣ}` with `s⁺ = -s_res/R`
    ///
    /// (functional form: Bell, PNAS 116, 4070 (2019); Yang et al., Ind. Eng. Chem. Res. 60, 13052
    /// (2021)). The coefficients are regressed on ~1900 `(T, p)` points per fluid, triple point to
    /// `T_max` and 0.02–60 MPa, generated from the reference correlations (Lemmon-Jacobsen 2004,
    /// Huber 2003, Laesecke-Muzny 2017, Monogenidou 2018, Muzny 2013, …). Mean deviation 0.5–2 % in
    /// viscosity (hydrogen 4 %) and 0.1–1.7 % in conductivity; up to ~15 % at the critical point.
    fn evaluate(&self, molar_mass: f64, t: f64, tr: f64, rho: f64, s: f64) -> (f64, f64) {
        const K_B: f64 = 1.380_649e-23;
        const N_A: f64 = 6.022_140_76e23;
        let m = molar_mass / N_A;
        let ln_tr = tr.ln();
        let poly = |c: &[f64; 6]| -> f64 {
            let [x0, x1] = self.dilute_ln_tr;
            let x = ln_tr.clamp(x0, x1);
            let y = c.iter().rev().fold(0.0, |acc, c| acc * x + c);
            let dy = (1..6).rev().fold(0.0, |acc, i| acc * x + i as f64 * c[i]);
            (y + dy * (ln_tr - x)).exp() * t.sqrt()
        };
        let (mu0, k0) = (poly(&self.mu_dilute), poly(&self.k_dilute));
        if s <= 1e-12 {
            return (mu0, k0);
        }
        let n23 = (rho / m).cbrt().powi(2) / s.cbrt().powi(2);
        let rs = s.sqrt();
        let phi = [s, s * rs, s * s, s * s * rs, s * ln_tr, s * s * ln_tr];
        let dot = |c: &[f64; 6]| -> f64 { c.iter().zip(&phi).map(|(a, b)| a * b).sum() };
        let kt = K_B * t;
        let mu = mu0 + n23 * (m * kt).sqrt() * dot(&self.mu_residual).min(40.0).exp_m1();
        let k = k0 + n23 * K_B * (kt / m).sqrt() * dot(&self.k_residual);
        (mu.max(0.2 * mu0), k.max(0.2 * k0))
    }
}

/// Critical viscosity enhancement `μ̄₂` of water (IAPWS R12-08, Eqs. 14-21) for a correlation length ξ [m].
fn iapws_critical_viscosity_factor(xi: f64) -> f64 {
    let xi = xi * 1e9;
    let (qx, dx) = (xi / 1.9, xi / 1.1);
    let y = if xi <= 0.381_701_641_6 {
        qx / 5.0 * dx.powi(5) * (1.0 - qx + qx * qx - 765.0 / 504.0 * dx * dx)
    } else {
        let psi = (1.0 + dx * dx).sqrt().recip().acos();
        let w = ((qx - 1.0) / (qx + 1.0)).abs().sqrt() * (0.5 * psi).tan();
        let l = if qx > 1.0 {
            ((1.0 + w) / (1.0 - w)).ln()
        } else {
            2.0 * w.abs().atan()
        };
        let q2 = qx * qx;
        (3.0 * psi).sin() / 12.0 - (2.0 * psi).sin() / (4.0 * qx)
            + (1.0 - 1.25 * q2) / q2 * psi.sin()
            - ((1.0 - 1.5 * q2) * psi - (q2 - 1.0).abs().powf(1.5) * l) / (q2 * qx)
    };
    (0.068 * y).exp()
}

/// IAPWS R12-08 viscosity `μ̄₀ μ̄₁` and IAPWS R15-11 conductivity `λ̄₀ λ̄₁` (no critical enhancement).
fn iapws_water_transport(t: f64, rho: f64) -> (f64, f64) {
    const MU0: [f64; 4] = [1.677_52, 2.204_62, 0.636_656_4, -0.241_605];
    // Rows: powers of (1/T̄ - 1); columns: powers of (ρ̄ - 1).
    #[rustfmt::skip]
    const MU1: [[f64; 7]; 6] = [
        [0.520094, 0.222531, -0.281378, 0.161913, -0.0325372, 0.0, 0.0],
        [0.0850895, 0.999115, -0.906851, 0.257399, 0.0, 0.0, 0.0],
        [-1.08374, 1.88797, -0.772479, 0.0, 0.0, 0.0, 0.0],
        [-0.289555, 1.26613, -0.489837, 0.0, 0.0698452, 0.0, -0.00435673],
        [0.0, 0.0, -0.257040, 0.0, 0.0, 0.00872102, 0.0],
        [0.0, 0.120573, 0.0, 0.0, 0.0, 0.0, -0.000593264],
    ];
    const K0: [f64; 5] = [
        2.443_221e-3,
        1.323_095e-2,
        6.770_357e-3,
        -3.454_586e-3,
        4.096_266e-4,
    ];
    #[rustfmt::skip]
    const K1: [[f64; 6]; 5] = [
        [1.60397357, -0.646013523, 0.111443906, 0.102997357, -0.0504123634, 0.00609859258],
        [2.33771842, -2.78843778, 1.53616167, -0.463045512, 0.0832827019, -0.00719201245],
        [2.19650529, -4.54580785, 3.55777244, -1.40944978, 0.275418278, -0.0205938816],
        [-1.21051378, 1.60812989, -0.621178141, 0.0716373224, 0.0, 0.0],
        [-2.7203370, 4.57586331, -3.18369245, 1.1168348, -0.19268305, 0.012913842],
    ];
    let horner = |c: &[f64], x: f64| c.iter().rev().fold(0.0, |acc, c| acc * x + c);
    let (tb, rb) = (t / 647.096, rho / 322.0);
    let (x, y) = (1.0 / tb - 1.0, rb - 1.0);
    let sum_mu = MU1
        .iter()
        .rev()
        .fold(0.0, |acc, row| acc * x + horner(row, y));
    let sum_k = K1
        .iter()
        .rev()
        .fold(0.0, |acc, row| acc * x + horner(row, y));
    let mu = 1e-4 * tb.sqrt() / horner(&MU0, 1.0 / tb) * (rb * sum_mu).exp();
    let k = 1e-3 * tb.sqrt() / horner(&K0, 1.0 / tb) * (rb * sum_k).exp();
    (mu, k)
}

impl Residual {
    /// Non-analytic critical-region term `n Δ^b δ ψ` (IAPWS R6-95(2018), Table 5).
    fn add_non_analytic(&mut self, c: &[f64; 8], tau: f64, delta: f64) {
        let &[n, a, b, beta, ca, cb, cc, cd] = c;
        // The term is singular (but finite) exactly on δ = 1.
        let mut d1 = delta - 1.0;
        if d1.abs() < 1e-8 {
            d1 = if d1 < 0.0 { -1e-8 } else { 1e-8 };
        }
        let t1 = tau - 1.0;
        let d2 = d1 * d1;
        let arg = cc * d2 + cd * t1 * t1;
        if arg > 45.0 {
            return;
        }
        let psi = (-arg).exp();
        let e = 0.5 / beta;
        let pe1 = d2.powf(e - 1.0);
        let pa1 = d2.powf(a - 1.0);
        let theta = -t1 + ca * pe1 * d2;
        let del = theta * theta + cb * pa1 * d2;
        let del_d = d1 * (ca * theta * (2.0 / beta) * pe1 + 2.0 * cb * a * pa1);
        let del_dd = del_d / d1
            + 4.0 * cb * a * (a - 1.0) * pa1
            + 2.0 * ca * ca / (beta * beta) * d2 * pe1 * pe1
            + ca * theta * (4.0 / beta) * (e - 1.0) * pe1;
        let db = del.powf(b);
        let db1 = db / del;
        let db2 = db1 / del;
        let b_d = b * db1 * del_d;
        let b_dd = b * (db1 * del_dd + (b - 1.0) * db2 * del_d * del_d);
        let b_t = -2.0 * theta * b * db1;
        let b_tt = 2.0 * b * db1 + 4.0 * theta * theta * b * (b - 1.0) * db2;
        let b_dt =
            -ca * b * (2.0 / beta) * db1 * d1 * pe1 - 2.0 * theta * b * (b - 1.0) * db2 * del_d;
        let p_d = -2.0 * cc * d1 * psi;
        let p_dd = (2.0 * cc * d2 - 1.0) * 2.0 * cc * psi;
        let p_t = -2.0 * cd * t1 * psi;
        let p_tt = (2.0 * cd * t1 * t1 - 1.0) * 2.0 * cd * psi;
        let p_dt = 4.0 * cc * cd * d1 * t1 * psi;
        let dl = delta;
        self.a += n * db * dl * psi;
        self.d += n * dl * (db * (psi + dl * p_d) + b_d * dl * psi);
        self.dd += n
            * dl
            * dl
            * (db * (2.0 * p_d + dl * p_dd) + 2.0 * b_d * (psi + dl * p_d) + b_dd * dl * psi);
        self.t += n * tau * dl * (b_t * psi + db * p_t);
        self.tt += n * tau * tau * dl * (b_tt * psi + 2.0 * b_t * p_t + db * p_tt);
        self.dt += n
            * tau
            * dl
            * (db * (p_t + dl * p_dt) + dl * b_d * p_t + b_t * (psi + dl * p_d) + b_dt * dl * psi);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlashVar {
    Enthalpy,
    Entropy,
}

fn eos(fluid: FluidKind) -> &'static Eos {
    match fluid {
        FluidKind::Water => &EOS_WATER,
        FluidKind::Air => &EOS_AIR,
        FluidKind::R134a => &EOS_R134A,
        FluidKind::R410A => &EOS_R410A,
        FluidKind::R1234yf => &EOS_R1234YF,
        FluidKind::CO2 => &EOS_CO2,
        FluidKind::Ammonia => &EOS_AMMONIA,
        FluidKind::Nitrogen => &EOS_NITROGEN,
        FluidKind::Hydrogen => &EOS_HYDROGEN,
        FluidKind::Methane => &EOS_METHANE,
    }
}

/// Offsets that move the EOS zero point to the reference state documented on [`FluidState`], and the
/// `(h0, s0)` of the exergy dead state (`T0_DEAD_K`, `P0_DEAD_PA`), both evaluated once per fluid.
#[derive(Clone, Copy, Debug)]
struct Reference {
    h_shift: f64,
    s_shift: f64,
    h_dead: f64,
    s_dead: f64,
}

fn reference(fluid: FluidKind) -> &'static Reference {
    static CACHE: [OnceLock<Reference>; 10] = [const { OnceLock::new() }; 10];
    CACHE[fluid as usize].get_or_init(|| {
        let e = eos(fluid);
        let (t_ref, h_ref, s_ref) = match fluid {
            FluidKind::Water => (e.t_triple, 0.0, 0.0),
            FluidKind::R134a
            | FluidKind::R410A
            | FluidKind::R1234yf
            | FluidKind::CO2
            | FluidKind::Ammonia => (273.15, 200_000.0, 1_000.0),
            _ => (fluid.spec().t_nbp_k, 0.0, 0.0),
        };
        let q = e.point(t_ref, e.saturation_t(t_ref).rho_l);
        let (h_shift, s_shift) = (h_ref - q.h, s_ref - q.s);
        let branch = branch_at(e, P0_DEAD_PA, T0_DEAD_K);
        let dead = e
            .density(T0_DEAD_K, P0_DEAD_PA, branch, None)
            .unwrap_or_else(|| e.point(T0_DEAD_K, P0_DEAD_PA / (e.r_mass() * T0_DEAD_K)));
        Reference {
            h_shift,
            s_shift,
            h_dead: dead.h + h_shift,
            s_dead: dead.s + s_shift,
        }
    })
}

/// Stable phase at `(p, t)`; a state on the saturation line itself counts as vapor.
fn branch_at(e: &Eos, p: f64, t: f64) -> Branch {
    if t >= e.t_crit {
        return Branch::Supercritical;
    }
    let mut p_sat = e.ancillary(t).p;
    if (p / p_sat - 1.0).abs() < 5e-3 {
        p_sat = e.saturation_t(t).p;
    }
    // Tolerance keeps `state_pt(p, saturation_temperature(p))` on the vapor side.
    if p > p_sat * (1.0 + 1e-8) {
        Branch::Liquid
    } else {
        Branch::Vapor
    }
}

/// Lowest temperature at which a liquid (and hence a saturation line) is accepted. Water may be
/// supercooled: IAPWS-95 stays within experimental uncertainty there.
fn liquid_t_min(fluid: FluidKind) -> f64 {
    match fluid {
        FluidKind::Water => 253.15,
        _ => fluid.spec().t_min_k,
    }
}

/// Solid-vapor equilibrium pressure below the triple point, where a published equation is available.
fn sublimation_pressure(fluid: FluidKind, t_k: f64) -> Option<f64> {
    match fluid {
        FluidKind::Water => Some(ice_sublimation_pressure(t_k)),
        FluidKind::CO2 => {
            // Span & Wagner (1996), Eq. 3.12.
            let x = 1.0 - t_k / 216.592;
            let s = -14.740_846 * x + 2.432_701_5 * x.powf(1.9) - 5.306_177_8 * x.powf(2.9);
            Some(517_950.0 * (216.592 / t_k * s).exp())
        }
        _ => None,
    }
}

/// Sublimation pressure of ordinary ice [Pa], `50 K <= t <= 273.16 K` (IAPWS R14-08(2011), Eq. 6).
pub fn ice_sublimation_pressure(t_k: f64) -> f64 {
    let th = t_k / 273.16;
    let s = -21.214_400_6 * th.powf(0.003_333_333_33) + 27.320_381_9 * th.powf(1.206_666_67)
        - 6.105_981_3 * th.powf(1.703_333_33);
    611.657 * (s / th).exp()
}

/// Vapor pressure of (possibly supercooled) liquid water [Pa] (IAPWS SR1-86(1992), Wagner form).
///
/// Closed form for callers that evaluate it many times (psychrometrics); it agrees with the
/// phase-equilibrium solution of IAPWS-95 returned by [`saturation_pressure`] to 0.02 %.
pub fn water_vapor_pressure(t_k: f64) -> f64 {
    let t = t_k.clamp(200.0, 647.096);
    let tau = 1.0 - t / 647.096;
    let poly = -7.859_517_83 * tau + 1.844_082_59 * tau.powf(1.5) - 11.786_649_7 * tau.powi(3)
        + 22.680_741_1 * tau.powf(3.5)
        - 15.961_871_9 * tau.powi(4)
        + 1.801_225_02 * tau.powf(7.5);
    22_064_000.0 * (647.096 / t * poly).exp()
}

/// Saturation pressure `Psat(T)` [Pa] from the phase-equilibrium condition of the reference EOS.
///
/// Air and R-410A are treated as pseudo-pure fluids: one pressure between their (slightly different)
/// bubble and dew pressures, consistent with `h_fg = T s_fg`.
pub fn saturation_pressure(fluid: FluidKind, t_k: f64) -> Result<f64, ThermoError> {
    Ok(saturation_point_t(fluid, t_k)?.p)
}

fn saturation_point_t(fluid: FluidKind, t_k: f64) -> Result<SatPoint, ThermoError> {
    let e = eos(fluid);
    if !(t_k.is_finite() && t_k >= liquid_t_min(fluid)) {
        return Err(ThermoError::TemperatureOutOfRange(t_k));
    }
    if t_k >= e.t_crit {
        return Err(ThermoError::AboveCriticalPoint);
    }
    Ok(e.saturation_t(t_k))
}

fn saturation_point_p(fluid: FluidKind, p_pa: f64) -> Result<SatPoint, ThermoError> {
    let e = eos(fluid);
    if !(p_pa.is_finite() && p_pa > 0.0) {
        return Err(ThermoError::PressureOutOfRange(p_pa));
    }
    if p_pa >= e.p_crit {
        return Err(ThermoError::AboveCriticalPoint);
    }
    let t_lo = liquid_t_min(fluid);
    if p_pa < 0.95 * e.ancillary(t_lo).p {
        return Err(ThermoError::PressureOutOfRange(p_pa));
    }
    let sat = e
        .saturation_p(p_pa, t_lo)
        .ok_or_else(|| ThermoError::ConvergenceFailed(format!("Tsat(P = {p_pa:.1} Pa)")))?;
    if sat.t < t_lo - 1e-6 {
        return Err(ThermoError::PressureOutOfRange(p_pa));
    }
    Ok(sat)
}

/// Inverse saturation temperature `Tsat(P)` [K].
pub fn saturation_temperature(fluid: FluidKind, p_pa: f64) -> Result<f64, ThermoError> {
    Ok(saturation_point_p(fluid, p_pa)?.t)
}

/// Builds the public state from a converged single-phase EOS point.
fn build_state(
    fluid: FluidKind,
    p_pa: f64,
    q: &Point,
    phase: Phase,
    quality: Option<f64>,
) -> FluidState {
    let e = eos(fluid);
    let reference = reference(fluid);
    let v = 1.0 / q.rho;
    let h = q.h + reference.h_shift;
    let s = q.s + reference.s_shift;
    let (mu, k) = e.transport(q);
    FluidState {
        fluid,
        p_pa,
        t_k: q.t,
        v_m3_kg: v,
        rho_kg_m3: q.rho,
        u_j_kg: h - p_pa * v,
        h_j_kg: h,
        s_j_kg_k: s,
        cp_j_kg_k: q.cp,
        cv_j_kg_k: q.cv,
        z_factor: p_pa * v / (e.r_mass() * q.t),
        quality,
        phase,
        sound_speed_m_s: q.w,
        exergy_j_kg: (h - reference.h_dead) - T0_DEAD_K * (s - reference.s_dead),
        mu_pa_s: mu,
        k_w_m_k: k,
        prandtl: q.cp * mu / k,
    }
}

fn single_phase_label(e: &Eos, p_pa: f64, t_k: f64, branch: Branch) -> Phase {
    match branch {
        Branch::Liquid => Phase::SubcooledLiquid,
        Branch::Vapor => Phase::SuperheatedVapor,
        Branch::Supercritical if p_pa >= e.p_crit && t_k >= e.t_crit => Phase::Supercritical,
        Branch::Supercritical => Phase::SuperheatedVapor,
    }
}

fn saturation_pair(fluid: FluidKind, sat: SatPoint) -> SaturationPair {
    let e = eos(fluid);
    let state = |rho: f64, x: f64| {
        build_state(fluid, sat.p, &e.point(sat.t, rho), Phase::TwoPhase, Some(x))
    };
    SaturationPair {
        t_sat_k: sat.t,
        p_sat_pa: sat.p,
        liquid: state(sat.rho_l, 0.0),
        vapor: state(sat.rho_v, 1.0),
    }
}

/// Evaluates saturated liquid and saturated vapor states at pressure `p_pa`.
pub fn saturation_at_p(fluid: FluidKind, p_pa: f64) -> Result<SaturationPair, ThermoError> {
    Ok(saturation_pair(fluid, saturation_point_p(fluid, p_pa)?))
}

/// Evaluates saturated liquid and saturated vapor states at temperature `t_k`.
pub fn saturation_at_t(fluid: FluidKind, t_k: f64) -> Result<SaturationPair, ThermoError> {
    Ok(saturation_pair(fluid, saturation_point_t(fluid, t_k)?))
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

/// Lever-rule mixture. `cp`, `cv` and the transport properties are mass-weighted phase averages
/// (the equilibrium `cp` of a two-phase mixture is infinite); the sound speed follows Wood's equation.
fn blend_two_phase(liq: &FluidState, vap: &FluidState, x: f64) -> FluidState {
    let x = x.clamp(0.0, 1.0);
    if x == 0.0 {
        return liq.clone();
    }
    if x == 1.0 {
        return vap.clone();
    }
    let mix = |l: f64, v: f64| (1.0 - x) * l + x * v;
    let v = mix(liq.v_m3_kg, vap.v_m3_kg);
    let h = mix(liq.h_j_kg, vap.h_j_kg);
    let s = mix(liq.s_j_kg_k, vap.s_j_kg_k);
    let cp = mix(liq.cp_j_kg_k, vap.cp_j_kg_k);
    let mu = mix(liq.mu_pa_s, vap.mu_pa_s);
    let k = mix(liq.k_w_m_k, vap.k_w_m_k);
    let reference = reference(liq.fluid);
    // Wood (1930): the mixture compressibility is the volume-weighted sum of the phase values.
    // (v/w)² = Σ xᵢ (vᵢ/wᵢ)²
    let compliance = |st: &FluidState| (st.v_m3_kg / st.sound_speed_m_s.max(1e-3)).powi(2);
    let sound_speed = v / mix(compliance(liq), compliance(vap)).sqrt();

    FluidState {
        fluid: liq.fluid,
        p_pa: liq.p_pa,
        t_k: liq.t_k,
        v_m3_kg: v,
        rho_kg_m3: 1.0 / v,
        u_j_kg: h - liq.p_pa * v,
        h_j_kg: h,
        s_j_kg_k: s,
        cp_j_kg_k: cp,
        cv_j_kg_k: mix(liq.cv_j_kg_k, vap.cv_j_kg_k),
        z_factor: liq.p_pa * v / (eos(liq.fluid).r_mass() * liq.t_k),
        quality: Some(x),
        phase: Phase::TwoPhase,
        sound_speed_m_s: sound_speed,
        exergy_j_kg: (h - reference.h_dead) - T0_DEAD_K * (s - reference.s_dead),
        mu_pa_s: mu,
        k_w_m_k: k,
        prandtl: cp * mu / k,
    }
}

fn check_pressure(fluid: FluidKind, p_pa: f64) -> Result<(), ThermoError> {
    if p_pa.is_finite() && p_pa > 0.0 && p_pa <= eos(fluid).p_max {
        Ok(())
    } else {
        Err(ThermoError::PressureOutOfRange(p_pa))
    }
}

/// Flash solver `(P, T)` across subcooled liquid, superheated vapor, and supercritical regimes.
///
/// Below the triple point only the vapor is a fluid; a state inside the solid region is rejected.
pub fn state_pt(fluid: FluidKind, p_pa: f64, t_k: f64) -> Result<FluidState, ThermoError> {
    let e = eos(fluid);
    if !t_k.is_finite() || t_k > fluid.spec().t_max_k {
        return Err(ThermoError::TemperatureOutOfRange(t_k));
    }
    check_pressure(fluid, p_pa)?;
    let branch = if t_k < liquid_t_min(fluid) {
        match sublimation_pressure(fluid, t_k.max(50.0)) {
            Some(p_sub) if t_k > 0.6 * e.t_triple && p_pa <= p_sub => Branch::Vapor,
            _ => return Err(ThermoError::TemperatureOutOfRange(t_k)),
        }
    } else {
        branch_at(e, p_pa, t_k)
    };
    let q = e.density(t_k, p_pa, branch, None).ok_or_else(|| {
        ThermoError::ConvergenceFailed(format!("ρ(P = {p_pa:.1} Pa, T = {t_k:.3} K)"))
    })?;
    if !q.is_stable() {
        // Extreme pressure far beyond the melting line, where the EOS is a meaningless extrapolation.
        return Err(ThermoError::PressureOutOfRange(p_pa));
    }
    let phase = single_phase_label(e, p_pa, t_k, branch);
    Ok(build_state(fluid, p_pa, &q, phase, None))
}

/// Lowest vapor temperature on the isobar `p` when no liquid exists at that pressure.
fn coldest_vapor_t(fluid: FluidKind, p_pa: f64) -> f64 {
    let e = eos(fluid);
    let t_hi = liquid_t_min(fluid);
    let t_lo = 0.6 * e.t_triple;
    match sublimation_pressure(fluid, t_lo.max(50.0)) {
        None => t_hi,
        Some(_) => {
            let (mut lo, mut hi) = (t_lo, t_hi);
            for _ in 0..50 {
                let mid = 0.5 * (lo + hi);
                if sublimation_pressure(fluid, mid).is_some_and(|ps| ps < p_pa) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            hi
        }
    }
}

/// Common `(P, h)` / `(P, s)` flash. Fails (instead of returning the nearest state) when no fluid
/// state between the triple point and `T_max` has the requested value.
fn flash_isobar(
    fluid: FluidKind,
    p_pa: f64,
    target: f64,
    var: FlashVar,
) -> Result<FluidState, ThermoError> {
    let out_of_range = || match var {
        FlashVar::Enthalpy => ThermoError::EnthalpyOutOfRange(target),
        FlashVar::Entropy => ThermoError::EntropyOutOfRange(target),
    };
    if !target.is_finite() {
        return Err(out_of_range());
    }
    check_pressure(fluid, p_pa)?;
    let e = eos(fluid);
    let reference = reference(fluid);
    let (shift, value): (f64, fn(&Point) -> f64) = match var {
        FlashVar::Enthalpy => (reference.h_shift, |q| q.h),
        FlashVar::Entropy => (reference.s_shift, |q| q.s),
    };
    let goal = target - shift;
    let slope = |q: &Point| match var {
        FlashVar::Enthalpy => q.cp,
        FlashVar::Entropy => q.cp / q.t,
    };
    let t_max = fluid.spec().t_max_k;
    let t_min = liquid_t_min(fluid);

    let (range, guess, branch) = if p_pa >= e.p_crit {
        let q = e.point(e.t_crit, e.rho_crit);
        let guess = if goal > value(&q) { 1.3 } else { 0.9 } * e.t_crit;
        ((t_min, t_max), guess, None)
    } else {
        match saturation_point_p(fluid, p_pa) {
            Ok(sat) => {
                let (l, v) = (e.point(sat.t, sat.rho_l), e.point(sat.t, sat.rho_v));
                let (yl, yv) = (value(&l), value(&v));
                if goal >= yl && goal <= yv {
                    let x = if yv > yl {
                        (goal - yl) / (yv - yl)
                    } else {
                        0.5
                    };
                    let pair = saturation_pair(fluid, sat);
                    return Ok(blend_two_phase(&pair.liquid, &pair.vapor, x));
                }
                if goal < yl {
                    let guess = sat.t + (goal - yl) / slope(&l);
                    ((t_min, sat.t), guess, Some(Branch::Liquid))
                } else {
                    let guess = sat.t + (goal - yv) / slope(&v);
                    ((sat.t, t_max), guess, Some(Branch::Vapor))
                }
            }
            // Below the lowest saturation pressure only the vapor remains.
            Err(ThermoError::PressureOutOfRange(_)) => {
                let t_lo = coldest_vapor_t(fluid, p_pa);
                ((t_lo, t_max), 1.5 * t_lo, Some(Branch::Vapor))
            }
            Err(err) => return Err(err),
        }
    };
    let branch_of = |t: f64| match branch {
        _ if t >= e.t_crit => Branch::Supercritical,
        Some(b) => b,
        None => Branch::Liquid,
    };
    let q = e
        .temperature_on_isobar(p_pa, goal, var, range, guess, branch_of)
        .filter(Point::is_stable)
        .ok_or_else(out_of_range)?;
    let phase = single_phase_label(e, p_pa, q.t, branch_of(q.t));
    Ok(build_state(fluid, p_pa, &q, phase, None))
}

/// Flash solver `(P, h)` — resolves subcooled liquid, two-phase quality `x`, superheated vapor, or supercritical fluid.
pub fn state_ph(fluid: FluidKind, p_pa: f64, h_j_kg: f64) -> Result<FluidState, ThermoError> {
    flash_isobar(fluid, p_pa, h_j_kg, FlashVar::Enthalpy)
}

/// Flash solver `(P, s)` — essential for isentropic compression/expansion steps.
pub fn state_ps(fluid: FluidKind, p_pa: f64, s_j_kg_k: f64) -> Result<FluidState, ThermoError> {
    flash_isobar(fluid, p_pa, s_j_kg_k, FlashVar::Entropy)
}

/// Flash solver `(T, v)` — explicit in the EOS; resolves the two-phase quality inside the dome.
pub fn state_tv(fluid: FluidKind, t_k: f64, v_m3_kg: f64) -> Result<FluidState, ThermoError> {
    let e = eos(fluid);
    if !(t_k.is_finite() && t_k >= liquid_t_min(fluid) && t_k <= fluid.spec().t_max_k) {
        return Err(ThermoError::TemperatureOutOfRange(t_k));
    }
    if !(v_m3_kg.is_finite() && v_m3_kg > 0.0 && v_m3_kg * e.rho_red > 0.12) {
        return Err(ThermoError::SpecificVolumeOutOfRange(v_m3_kg));
    }
    let rho = 1.0 / v_m3_kg;
    let mut branch = Branch::Supercritical;
    if t_k < e.t_crit {
        let sat = e.saturation_t(t_k);
        if rho < sat.rho_l && rho > sat.rho_v {
            let pair = saturation_pair(fluid, sat);
            let (vl, vv) = (1.0 / sat.rho_l, 1.0 / sat.rho_v);
            let x = (v_m3_kg - vl) / (vv - vl);
            return Ok(blend_two_phase(&pair.liquid, &pair.vapor, x));
        }
        branch = if rho >= sat.rho_l {
            Branch::Liquid
        } else {
            Branch::Vapor
        };
    }
    let q = e.point(t_k, rho);
    check_pressure(fluid, q.p)?;
    if !q.is_stable() {
        return Err(ThermoError::SpecificVolumeOutOfRange(v_m3_kg));
    }
    let phase = single_phase_label(e, q.p, t_k, branch);
    Ok(build_state(fluid, q.p, &q, phase, None))
}

/// Rigid-volume flash: finds `T` such that `value(state_tv(T, v)) = target`, `value` rising with `T`.
fn flash_isochore(
    fluid: FluidKind,
    v_m3_kg: f64,
    target: f64,
    value: fn(&FluidState) -> f64,
    slope: fn(&FluidState) -> f64,
    err: ThermoError,
) -> Result<FluidState, ThermoError> {
    let (mut lo, mut hi) = (liquid_t_min(fluid), fluid.spec().t_max_k);
    // Shrink the upper end until the pressure is inside the EOS range.
    let mut t = (2.0 * eos(fluid).t_crit).clamp(lo * 1.2, 0.5 * hi);
    for _ in 0..200 {
        let st = match state_tv(fluid, t, v_m3_kg) {
            Ok(st) => st,
            Err(ThermoError::PressureOutOfRange(_)) => {
                hi = t;
                t = 0.5 * (lo + hi);
                if hi - lo < 1e-9 * hi {
                    return Err(err);
                }
                continue;
            }
            Err(e) => return Err(e),
        };
        let f = value(&st) - target;
        if f > 0.0 {
            hi = t;
        } else {
            lo = t;
        }
        let step = -f / slope(&st);
        if st.phase != Phase::TwoPhase && step.abs() < 1e-11 * t {
            return Ok(st);
        }
        if hi - lo < 1e-11 * hi {
            // Converged on a bracket end: accept only if the equation is actually satisfied.
            return if (f / slope(&st)).abs() < 1e-6 * t {
                Ok(st)
            } else {
                Err(err)
            };
        }
        let tn = t + step;
        t = if tn > lo && tn < hi && st.phase != Phase::TwoPhase {
            tn
        } else {
            0.5 * (lo + hi)
        };
    }
    Err(err)
}

/// Flash solver `(v, s)` — isentropic compression / expansion of a closed system.
pub fn state_vs(fluid: FluidKind, v_m3_kg: f64, s_j_kg_k: f64) -> Result<FluidState, ThermoError> {
    flash_isochore(
        fluid,
        v_m3_kg,
        s_j_kg_k,
        |st| st.s_j_kg_k,
        |st| st.cv_j_kg_k / st.t_k,
        ThermoError::EntropyOutOfRange(s_j_kg_k),
    )
}

/// Flash solver `(v, u)` — closed-system energy balance at fixed volume.
pub fn state_vu(fluid: FluidKind, v_m3_kg: f64, u_j_kg: f64) -> Result<FluidState, ThermoError> {
    flash_isochore(
        fluid,
        v_m3_kg,
        u_j_kg,
        |st| st.u_j_kg,
        |st| st.cv_j_kg_k,
        ThermoError::EnthalpyOutOfRange(u_j_kg),
    )
}

/// Generates a smooth saturation dome `(liquid_curve, vapor_curve)` for plotting `T-s`, `P-h`, `P-v`, `h-s`.
///
/// Both curves end in the same critical-point state, so the dome is closed.
pub fn saturation_dome(fluid: FluidKind, n_points: usize) -> (Vec<FluidState>, Vec<FluidState>) {
    let e = eos(fluid);
    let n = n_points.clamp(16, 200);
    let t_start = fluid.spec().t_min_k;
    let mut liq = Vec::with_capacity(n + 1);
    let mut vap = Vec::with_capacity(n + 1);

    for i in 0..n {
        // Densities open as √(1 - T/Tc) below the critical point: cluster the points quadratically
        // so the apex stays smooth.
        let left = 1.0 - i as f64 / n as f64;
        let t = e.t_crit - left.powf(2.2) * (e.t_crit - t_start);
        if let Ok(sat) = saturation_at_t(fluid, t) {
            liq.push(sat.liquid);
            vap.push(sat.vapor);
        }
    }
    let crit = e.point(e.t_crit, e.rho_crit);
    let apex = build_state(fluid, e.p_crit, &crit, Phase::TwoPhase, Some(0.0));
    vap.push(FluidState {
        quality: Some(1.0),
        ..apex.clone()
    });
    liq.push(apex);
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

/// Volumetric thermal expansion coefficient `β = -(1/ρ)(∂ρ/∂T)_p` [1/K] at a single-phase state.
pub fn thermal_expansion_per_k(st: &FluidState) -> f64 {
    let q = eos(st.fluid).point(st.t_k, st.rho_kg_m3);
    q.dp_dt / (q.rho * q.dp_drho.max(1e-6))
}

/// Computes convective heat transfer coefficient `h` [W/(m^2·K)] using Nusselt correlations.
///
/// External flow combines the forced and natural contributions as `Nu³ = Nu_F³ + Nu_N³` (Incropera
/// Eq. 9.64), so the estimate is continuous down to still fluid. `char_length_m` is the plate length,
/// or the hydraulic diameter when `internal_pipe` is set; since no pipe length is passed, laminar
/// pipe flow uses the fully developed limit `Nu = 3.66` (constant wall temperature).
pub fn estimate_convection_h(
    fluid: FluidKind,
    p_pa: f64,
    t_bulk_k: f64,
    t_surface_k: f64,
    velocity_m_s: f64,
    char_length_m: f64,
    internal_pipe: bool,
) -> ConvectionEstimate {
    let spec = fluid.spec();
    let t_film = (0.5 * (t_bulk_k + t_surface_k)).clamp(spec.t_min_k, spec.t_max_k);
    let st = state_pt(fluid, p_pa.clamp(1.0, eos(fluid).p_max), t_film).unwrap_or_else(|_| {
        // Non-finite input: fall back to the ambient state instead of panicking.
        state_pt(fluid, P0_DEAD_PA, T0_DEAD_K).expect("dead state lies inside every EOS range")
    });
    let l = char_length_m.max(1e-6);
    let pr = st.prandtl;
    let nu = st.mu_pa_s / st.rho_kg_m3;
    let re = velocity_m_s.abs() * l / nu;

    // Churchill-Chu natural convection (vertical plate, all Ra)
    let natural = || {
        let dt = (t_surface_k - t_bulk_k).abs();
        let ra = 9.80665 * thermal_expansion_per_k(&st).abs() * dt * l.powi(3) / (nu * nu) * pr;
        let denom = (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0);
        (0.825 + 0.387 * ra.powf(1.0 / 6.0) / denom).powi(2)
    };
    let (nusselt, corr_name) = if internal_pipe && re > 0.0 {
        let gnielinski = |re: f64| {
            let f = (0.790 * re.ln() - 1.64).powi(-2);
            ((f / 8.0) * (re - 1000.0) * pr)
                / (1.0 + 12.7 * (f / 8.0).sqrt() * (pr.powf(2.0 / 3.0) - 1.0))
        };
        if re < 2300.0 {
            (3.66, "Laminar Pipe (Fully Developed)")
        } else if re < 4000.0 {
            // Linear intermittency between the laminar and turbulent limits (Gnielinski 2013).
            let g = (re - 2300.0) / 1700.0;
            (
                (1.0 - g) * 3.66 + g * gnielinski(4000.0),
                "Gnielinski (Transitional Internal)",
            )
        } else {
            (gnielinski(re), "Gnielinski (Turbulent Internal)")
        }
    } else {
        let (forced, name) = if re < 5.0e5 {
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
        let free = natural();
        let name = if free > forced {
            "Churchill-Chu (Natural Convection)"
        } else {
            name
        };
        ((forced.powi(3) + free.powi(3)).cbrt(), name)
    };

    ConvectionEstimate {
        h_w_m2_k: nusselt * st.k_w_m_k / l,
        reynolds: re,
        prandtl: pr,
        nusselt,
        correlation_name: corr_name,
    }
}

// Coefficients exactly as published by the cited authors; auxiliary saturation lines and transport
// coefficients are fits to those equations (see `Eos`).
#[rustfmt::skip]
mod tables {
use super::{EntropyScaling, Eos, TransportModel};

/// IAPWS-95 (Wagner & Pruß, J. Phys. Chem. Ref. Data 31, 387, 2002).
pub(super) static EOS_WATER: Eos = Eos {
    gas_r: 8.314371357587, molar_mass: 0.018015268, t_red: 647.096, rho_red: 322.0,
    t_crit: 647.096, p_crit: 22_064_000.0, rho_crit: 322.0, t_triple: 273.16, p_max: 1_000_000_000.0,
    power: &[(0.012533547935523, 1.0, -0.5, 0), (7.8957634722828, 1.0, 0.875, 0), (-8.7803203303561, 1.0, 1.0, 0),
        (0.31802509345418, 2.0, 0.5, 0), (-0.26145533859358, 2.0, 0.75, 0), (-0.0078199751687981, 3.0, 0.375, 0),
        (0.0088089493102134, 4.0, 1.0, 0), (-0.66856572307965, 1.0, 4.0, 1), (0.20433810950965, 1.0, 6.0, 1),
        (-6.6212605039687e-5, 1.0, 12.0, 1), (-0.19232721156002, 2.0, 1.0, 1), (-0.25709043003438, 2.0, 5.0, 1),
        (0.16074868486251, 3.0, 4.0, 1), (-0.040092828925807, 4.0, 2.0, 1), (3.9343422603254e-7, 4.0, 13.0, 1),
        (-7.5941377088144e-6, 5.0, 9.0, 1), (0.00056250979351888, 7.0, 3.0, 1), (-1.5608652257135e-5, 9.0, 4.0, 1),
        (1.1537996422951e-9, 10.0, 11.0, 1), (3.6582165144204e-7, 11.0, 4.0, 1), (-1.3251180074668e-12, 13.0, 13.0,
        1), (-6.2639586912454e-10, 15.0, 1.0, 1), (-0.10793600908932, 1.0, 7.0, 2), (0.017611491008752, 2.0, 1.0, 2),
        (0.22132295167546, 2.0, 9.0, 2), (-0.40247669763528, 2.0, 10.0, 2), (0.58083399985759, 3.0, 10.0, 2),
        (0.0049969146990806, 4.0, 3.0, 2), (-0.031358700712549, 4.0, 7.0, 2), (-0.74315929710341, 4.0, 10.0, 2),
        (0.4780732991548, 5.0, 10.0, 2), (0.020527940895948, 6.0, 6.0, 2), (-0.13636435110343, 6.0, 10.0, 2),
        (0.014180634400617, 7.0, 10.0, 2), (0.0083326504880713, 9.0, 1.0, 2), (-0.029052336009585, 9.0, 2.0, 2),
        (0.038615085574206, 9.0, 3.0, 2), (-0.020393486513704, 9.0, 4.0, 2), (-0.0016554050063734, 9.0, 8.0, 2),
        (0.0019955571979541, 10.0, 6.0, 2), (0.00015870308324157, 10.0, 9.0, 2), (-1.638856834253e-5, 12.0, 8.0, 2),
        (0.043613615723811, 3.0, 16.0, 3), (0.034994005463765, 4.0, 22.0, 3), (-0.076788197844621, 4.0, 23.0, 3),
        (0.022446277332006, 5.0, 23.0, 3), (-6.2689710414685e-5, 14.0, 10.0, 4), (-5.5711118565645e-10, 3.0, 50.0, 6),
        (-0.19905718354408, 6.0, 44.0, 6), (0.31777497330738, 6.0, 46.0, 6), (-0.11841182425981, 6.0, 50.0, 6)],
    gauss: &[[-31.306260323435, 3.0, 0.0, 20.0, 150.0, 1.21, 1.0], [31.546140237781, 3.0, 1.0, 20.0, 150.0, 1.21,
        1.0], [-2521.3154341695, 3.0, 4.0, 20.0, 250.0, 1.25, 1.0]],
    gao_b: &[],
    non_analytic: &[[-0.14874640856724, 3.5, 0.85, 0.3, 0.32, 0.2, 28.0, 700.0], [0.31806110878444, 3.5, 0.95,
        0.3, 0.32, 0.2, 32.0, 800.0]],
    ideal_lead: [-8.3204464837497, 6.6832105275932], ideal_log_tau: 3.00632,
    ideal_power: &[],
    planck_einstein: &[(0.012436, 1.28728967), (0.97315, 3.53734222), (1.2795, 7.74073708), (0.96956, 9.24437796),
        (0.24873, 27.5075105)],
    planck_einstein_general: &[],
    anc_p: [-7.82315879, 1.06516807, 5.85529233, -20.486281, 22.7709038, -17.9218169, 7.65996577, -1.27212211],
    anc_rho_l: [2.02260004, -0.0286726327, 9.88980827, -32.2348196, 37.2003257, -25.3247775, 22.5769725, -20.5552797],
    anc_rho_v: [-2.02093303, -2.75960656, 0.0156458482, -4.70924994, -3.2268693, -20.289658, -20.8324802, -58.1456017],
    transport: TransportModel::IapwsWater,
    k_critical: Some([2_500_000_000.0, 1.3e-10, 0.06, 1.01, 1.239, 970.644]),
};

/// Lemmon, Jacobsen, Penoncello & Friend, J. Phys. Chem. Ref. Data 29, 331 (2000), pseudo-pure fluid.
pub(super) static EOS_AIR: Eos = Eos {
    gas_r: 8.31451, molar_mass: 0.02896546, t_red: 132.6312, rho_red: 302.622436442,
    t_crit: 131.864725, p_crit: 3_668_918.2, rho_crit: 322.167, t_triple: 59.75, p_max: 2_000_000_000.0,
    power: &[(0.118160747229, 1.0, 0.0, 0), (0.713116392079, 1.0, 0.33, 0), (-1.61824192067, 1.0, 1.01, 0),
        (0.0714140178971, 2.0, 0.0, 0), (-0.0865421396646, 3.0, 0.0, 0), (0.134211176704, 3.0, 0.15, 0),
        (0.0112626704218, 4.0, 0.0, 0), (-0.0420533228842, 4.0, 0.2, 0), (0.0349008431982, 4.0, 0.35, 0),
        (0.000164957183186, 6.0, 1.35, 0), (-0.101365037912, 1.0, 1.6, 1), (-0.17381369097, 3.0, 0.8, 1),
        (-0.0472103183731, 5.0, 0.95, 1), (-0.0122523554253, 6.0, 1.25, 1), (-0.146629609713, 1.0, 3.6, 2),
        (-0.0316055879821, 3.0, 6.0, 2), (0.000233594806142, 11.0, 3.25, 2), (0.0148287891978, 1.0, 3.5, 3),
        (-0.00938782884667, 3.0, 15.0, 3)],
    gauss: &[],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [0.0, 0.0], ideal_log_tau: 2.490888032,
    ideal_power: &[(6.057194e-8, -3.0), (-2.10274769e-5, -2.0), (-0.000158860716, -1.0), (-13.841928076, 0.0),
        (17.275266575, 1.0), (-0.00019536342, 1.5)],
    planck_einstein: &[(0.791309509, 25.36365), (0.212236768, 16.90741)],
    planck_einstein_general: &[[-0.197938904, 87.31279, 0.6666666666666666, 1.0]],
    anc_p: [-5.89085437, -1.57937921, 15.0290004, -38.1242049, 39.6667303, -25.9569126, 11.9770776, -2.91352821],
    anc_rho_l: [0.180250095, 23.4881707, -113.366432, 248.832329, -216.071425, 87.6024665, -47.4709297, 27.2159092],
    anc_rho_v: [-0.601250711, -9.33607263, 23.6292104, -33.8984599, 18.0121461, -29.9667613, 15.1781181, -89.8359454],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.0333, 0.41948673, -0.0868241037, -0.00203186099, 0.00330999999, 1.18294187e-12], k_dilute:
        [-6.82696502, 0.491553862, -0.10175062, 0.00819440219, 0.00220979633, -6.15815133e-5],
    dilute_ln_tr: [-0.793227782, 3.04980235],
    mu_residual: [-0.0156186802, 0.242170188, 0.0995518208, -0.031091132, -0.0087194027, -0.00257656757],
        k_residual: [1.28672948, -1.24958191, 2.2257167, -0.153592184, -0.199393619, 0.00885150169],
    }),
    k_critical: Some([3_225_806_450.0, 1.1e-10, 0.055, 1.01, 1.2415, 265.262]),
};

/// Tillner-Roth & Baehr, J. Phys. Chem. Ref. Data 23, 657 (1994) / ISO 17584.
pub(super) static EOS_R134A: Eos = Eos {
    gas_r: 8.314471, molar_mass: 0.102032, t_red: 374.18, rho_red: 508.0000000075,
    t_crit: 374.211967, p_crit: 4_059_276.4, rho_crit: 511.9451, t_triple: 169.85, p_max: 70_000_000.0,
    power: &[(0.05586817, 2.0, -0.5, 0), (0.498223, 1.0, 0.0, 0), (0.02458698, 3.0, 0.0, 0), (0.0008570145, 6.0,
        0.0, 0), (0.0004788584, 6.0, 1.5, 0), (-1.800808, 1.0, 1.5, 0), (0.2671641, 1.0, 2.0, 0), (-0.04781652, 2.0,
        2.0, 0), (0.01423987, 5.0, 1.0, 1), (0.3324062, 2.0, 3.0, 1), (-0.007485907, 2.0, 5.0, 1), (0.0001017263, 4.0,
        1.0, 2), (-0.5184567, 1.0, 5.0, 2), (-0.08692288, 4.0, 5.0, 2), (0.2057144, 1.0, 6.0, 2), (-0.005000457, 2.0,
        10.0, 2), (0.0004603262, 4.0, 10.0, 2), (-0.003497836, 1.0, 10.0, 3), (0.006995038, 5.0, 18.0, 3),
        (-0.01452184, 3.0, 22.0, 3), (-0.0001285458, 10.0, 50.0, 4)],
    gauss: &[],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [-1.019535, 9.047135], ideal_log_tau: -1.629789,
    ideal_power: &[(-9.723916, -0.5), (-3.92717, -0.75)],
    planck_einstein: &[],
    planck_einstein_general: &[],
    anc_p: [-7.73901029, 2.77323735, -3.8218765, 4.17872682, -5.32838162, 2.85283101, -5.79524475, 2.10239799],
    anc_rho_l: [1.12242865, 11.5132595, -58.9909604, 142.332866, -133.958483, 63.1487458, -39.6311506, 25.0929961],
    anc_rho_v: [-1.30288827, -9.70582496, 29.826149, -48.1927316, 30.1812101, -51.2958786, 30.984699, -158.82672],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.0877533, 0.452854935, -0.0257353004, 5.59904595e-10, 5.93604918e-10, 1.48380306e-9], k_dilute:
        [-6.90228874, 1.03527202, -0.447786092, 0.460591957, 0.741602341, 1.32379156],
    dilute_ln_tr: [-0.759950991, 0.195560454],
    mu_residual: [-0.190063272, 0.443258069, -0.0790273469, 0.0109193688, 0.166398869, -0.00049510499],
        k_residual: [0.985717907, -1.90237934, 2.9374524, -0.437771194, 1.04453829, -0.211230676],
    }),
    k_critical: Some([1_892_020_000.0, 1.94e-10, 0.0496, 1.03, 1.239, 561.27]),
};

/// Lemmon, Int. J. Thermophys. 24, 991 (2003), pseudo-pure fluid.
pub(super) static EOS_R410A: Eos = Eos {
    gas_r: 8.314472, molar_mass: 0.07258540000000001, t_red: 344.494, rho_red: 459.0300696,
    t_crit: 344.446232, p_crit: 4_896_300.5, rho_crit: 465.5755, t_triple: 200.0, p_max: 50_000_000.0,
    power: &[(0.987252, 1.0, 0.44, 0), (-1.03017, 1.0, 1.2, 0), (1.17666, 1.0, 2.97, 0), (-0.138991, 2.0, 2.95,
        0), (0.00302373, 5.0, 0.2, 0), (-2.53639, 1.0, 1.93, 1), (-1.9668, 2.0, 1.78, 1), (-0.83048, 3.0, 3.0, 1),
        (0.172477, 5.0, 0.2, 1), (-0.261116, 5.0, 0.74, 1), (-0.0745473, 5.0, 3.0, 1), (0.679757, 1.0, 2.1, 2),
        (-0.652431, 1.0, 4.3, 2), (0.0553849, 4.0, 0.25, 2), (-0.071097, 4.0, 7.0, 2), (-0.000875332, 9.0, 4.7, 2),
        (0.020076, 2.0, 13.0, 3), (-0.0139761, 2.0, 16.0, 3), (-0.018511, 4.0, 25.0, 3), (0.0171939, 5.0, 17.0, 3),
        (-0.00482049, 6.0, 7.4, 3)],
    gauss: &[],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [36.8871, 7.15807], ideal_log_tau: -1.0,
    ideal_power: &[(-46.87575, -0.1)],
    planck_einstein: &[(2.0623, 2.02326), (5.9751, 5.00154), (1.5612, 11.2484)],
    planck_einstein_general: &[],
    anc_p: [-7.28228908, -1.1327598, 15.5065071, -44.7430327, 51.1976701, -43.7348834, 26.9600298, -13.1712277],
    anc_rho_l: [0.221826638, 24.1843669, -110.440347, 239.276112, -210.131091, 93.1943952, -65.4935644, 58.1820281],
    anc_rho_v: [-0.60339178, -11.5517077, 29.7212121, -44.3938857, 27.5353243, -56.1456776, 102.859272, -528.86588],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.0330936, 0.511275356, -0.174691089, 0.00388509581, -0.0320667954, 0.000874383126], k_dilute:
        [-7.01619145, 1.03295826, -0.401093691, 0.272879822, -0.265004895, 0.210126404],
    dilute_ln_tr: [-0.543759307, 0.554852981],
    mu_residual: [0.0429015783, -0.0622217653, 0.272877863, -0.0679076275, 0.186935004, -0.0117050207],
        k_residual: [2.94139392, -4.071507, 3.91518767, -0.595633399, 0.624691784, -0.0529903263],
    }),
    k_critical: None,
};

/// Lemmon & Akasaka, Int. J. Thermophys. 43, 119 (2022).
pub(super) static EOS_R1234YF: Eos = Eos {
    gas_r: 8.314462618, molar_mass: 0.1140416, t_red: 367.85, rho_red: 476.693888,
    t_crit: 367.85, p_crit: 3_384_373.7, rho_crit: 476.6939, t_triple: 121.6, p_max: 100_000_000.0,
    power: &[(0.0340387, 4.0, 1.0, 0), (1.912859, 1.0, 0.222, 0), (-2.1984719881617, 1.0, 0.61, 0),
        (-0.8147645305033, 2.0, 1.122, 0), (0.2288282, 3.0, 0.5, 0), (-1.65436, 1.0, 2.14, 2), (-1.446628, 3.0, 2.284,
        2), (0.5961722, 2.0, 1.05, 1), (-0.6148209, 2.0, 2.33, 2), (-0.0180069, 7.0, 0.778, 1)],
    gauss: &[[0.2845275, 1.0, 1.0, 28.1, 1016.0, 1.061, 0.96], [-0.3050809, 1.0, 2.0, 28.0, 1000.0, 1.062, 0.96],
        [2.198935, 1.0, 1.236, 1.307, 1.16, 1.3, 0.853], [-0.4270329, 1.0, 1.6, 1.96, 1.2, 1.04, 1.15], [-0.4015581,
        1.0, 1.85, 1.25, 1.26, 1.0, 1.3], [0.1179587, 1.0, 0.7, 1.0, 1.6, 1.14, 1.5], [-0.3141002, 1.0, 1.75, 2.2,
        0.87, 1.1, 0.762]],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [-12.081525543189, 8.52896238365], ideal_log_tau: 3.0,
    ideal_power: &[],
    planck_einstein: &[(8.65, 1.3918716868288703), (9.75, 4.268044039690091), (2.11, 12.233247247519369)],
    planck_einstein_general: &[],
    anc_p: [-7.59116524, 3.71011946, -8.18497359, 13.1507581, -11.6783363, 2.46905113, -2.36938922, -0.788543346],
    anc_rho_l: [0.524724623, 19.8650123, -101.845749, 237.273278, -215.746047, 93.6719859, -51.7524948, 28.0669698],
    anc_rho_v: [-0.561870446, -16.5082983, 52.6188078, -75.5440845, 46.0286021, -56.9658136, 31.2739174, -131.569682],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.1065864, 0.481382325, -0.246882604, 0.336513593, -0.16180947, 0.420763191], k_dilute:
        [-6.88124683, 1.0666894, -0.408822371, 0.248570197, -0.107697904, 0.527488683],
    dilute_ln_tr: [-0.634675688, 0.306932852],
    mu_residual: [-0.0711808353, 0.113041011, 0.200367655, -0.0635382938, 0.0952502285, -0.019781503], k_residual:
        [1.37874214, -2.77886257, 3.8190089, -0.70318539, 2.82047054, -0.662974397],
    }),
    k_critical: Some([1_713_796_060.0, 1.94e-10, 0.0496, 1.03, 1.239, 551.775]),
};

/// Span & Wagner, J. Phys. Chem. Ref. Data 25, 1509 (1996).
pub(super) static EOS_CO2: Eos = Eos {
    gas_r: 8.31451, molar_mass: 0.0440098, t_red: 304.1282, rho_red: 467.6000012817,
    t_crit: 304.1282, p_crit: 7_377_298.4, rho_crit: 467.6, t_triple: 216.592, p_max: 800_000_000.0,
    power: &[(0.388568232032, 1.0, 0.0, 0), (2.93854759427, 1.0, 0.75, 0), (-5.5867188535, 1.0, 1.0, 0),
        (-0.767531995925, 1.0, 2.0, 0), (0.317290055804, 2.0, 0.75, 0), (0.548033158978, 2.0, 2.0, 0),
        (0.122794112203, 3.0, 0.75, 0), (2.16589615432, 1.0, 1.5, 1), (1.58417351097, 2.0, 1.5, 1), (-0.231327054055,
        4.0, 2.5, 1), (0.0581169164314, 5.0, 0.0, 1), (-0.553691372054, 5.0, 1.5, 1), (0.489466159094, 5.0, 2.0, 1),
        (-0.0242757398435, 6.0, 0.0, 1), (0.0624947905017, 6.0, 1.0, 1), (-0.121758602252, 6.0, 2.0, 1),
        (-0.370556852701, 1.0, 3.0, 2), (-0.0167758797004, 1.0, 6.0, 2), (-0.11960736638, 4.0, 3.0, 2),
        (-0.0456193625088, 4.0, 6.0, 2), (0.0356127892703, 4.0, 8.0, 2), (-0.00744277271321, 7.0, 6.0, 2),
        (-0.00173957049024, 8.0, 0.0, 2), (-0.0218101212895, 2.0, 7.0, 3), (0.0243321665592, 3.0, 12.0, 3),
        (-0.0374401334235, 3.0, 16.0, 3), (0.143387157569, 5.0, 22.0, 4), (-0.134919690833, 5.0, 24.0, 4),
        (-0.0231512250535, 6.0, 16.0, 4), (0.0123631254929, 7.0, 24.0, 4), (0.00210583219729, 8.0, 8.0, 4),
        (-0.000339585190264, 10.0, 2.0, 4), (0.00559936517716, 4.0, 28.0, 5), (-0.000303351180556, 8.0, 14.0, 6)],
    gauss: &[[-213.654886883, 2.0, 1.0, 25.0, 325.0, 1.16, 1.0], [26641.5691493, 2.0, 0.0, 25.0, 300.0, 1.19,
        1.0], [-24027.2122046, 2.0, 1.0, 25.0, 300.0, 1.19, 1.0], [-283.41603424, 3.0, 3.0, 15.0, 275.0, 1.25, 1.0],
        [212.472844002, 3.0, 3.0, 20.0, 275.0, 1.22, 1.0]],
    gao_b: &[],
    non_analytic: &[[-0.666422765408, 3.5, 0.875, 0.3, 0.7, 0.3, 10.0, 275.0], [0.726086323499, 3.5, 0.925, 0.3,
        0.7, 0.3, 10.0, 275.0], [0.0550686686128, 3.0, 0.875, 0.3, 0.7, 1.0, 12.5, 275.0]],
    ideal_lead: [8.37304456, -3.70454304], ideal_log_tau: 2.5,
    ideal_power: &[],
    planck_einstein: &[(1.99427042, 3.15163), (0.62105248, 6.1119), (0.41195293, 6.77708), (1.04028922, 11.32384),
        (0.08327678, 27.08792)],
    planck_einstein_general: &[],
    anc_p: [-7.04273212, 1.62541544, 0.341947567, -5.68132048, 6.84661787, -9.52392307, 5.98817087, -13.2476521],
    anc_rho_l: [2.03891946, -5.63680747, 43.468276, -128.434418, 149.431717, -120.408747, 203.307838, -469.465419],
    anc_rho_v: [-1.73792678, -1.60209974, -4.02910999, 2.54231206, -11.1152139, -0.229765514, -180.56219, 1716.06667],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-13.953539, 0.454821425, -0.0568826305, -0.0780957581, 0.0448098512, -0.00709343792], k_dilute:
        [-6.93109087, 0.877352004, -0.0625636322, -0.134230087, 0.0600908899, -0.00892946743],
    dilute_ln_tr: [-0.339396988, 1.77809262],
    mu_residual: [-0.0405440019, 0.115031056, 0.177357784, -0.0506177381, 0.0461213785, 0.00575712785],
        k_residual: [0.995796882, 0.150605445, 0.540100753, 0.30651624, -0.225109941, 0.368570441],
    }),
    k_critical: Some([2_500_000_000.0, 1.5e-10, 0.052, 1.02, 1.239, 456.19]),
};

/// Gao, Wu, Bell, Harvey & Lemmon, J. Phys. Chem. Ref. Data 52, 013102 (2023).
pub(super) static EOS_AMMONIA: Eos = Eos {
    gas_r: 8.3144598, molar_mass: 0.01703052, t_red: 405.56, rho_red: 233.25000192,
    t_crit: 405.56, p_crit: 11_363_391.2, rho_crit: 233.25, t_triple: 195.49, p_max: 1_000_000_000.0,
    power: &[(0.006132232, 4.0, 1.0, 0), (1.7395866, 1.0, 0.382, 0), (-2.2261792, 1.0, 1.0, 0), (-0.30127553, 2.0,
        1.0, 0), (0.08967023, 3.0, 0.677, 0), (-0.076387037, 3.0, 2.915, 2), (-0.84063963, 2.0, 3.51, 2),
        (-0.27026327, 3.0, 1.063, 1)],
    gauss: &[[6.212578, 1.0, 0.655, 0.42776, 1.708, 1.036, -0.0726], [-5.7844357, 1.0, 1.3, 0.6424, 1.4865,
        1.2777, -0.1274], [2.4817542, 1.0, 3.1, 0.8175, 2.0915, 1.083, 0.7527], [-2.3739168, 2.0, 1.4395, 0.7995,
        2.43, 1.2906, 0.57], [0.01493697, 2.0, 1.623, 0.91, 0.488, 0.928, 2.2], [-3.7749264, 1.0, 0.643, 0.3574, 1.1,
        0.934, -0.243], [0.0006254348, 3.0, 1.13, 1.21, 0.85, 0.919, 2.96], [-1.7359e-5, 3.0, 4.5, 4.14, 1.14, 1.852,
        3.02], [-0.13462033, 1.0, 1.0, 22.56, 945.64, 1.05897, 0.9574], [0.07749072839, 1.0, 4.0, 22.68, 993.85,
        1.05277, 0.9576]],
    gao_b: &[[-1.6909858, 1.0, 4.3315, -2.8452, 0.3696, 1.108, 0.4478, 1.244], [0.93739074, 1.0, 4.015, -2.8342,
        0.2962, 1.313, 0.44689, 0.6826]],
    non_analytic: &[],
    ideal_lead: [-6.59406093943886, 5.60101151987913], ideal_log_tau: 3.0,
    ideal_power: &[],
    planck_einstein: &[(2.224, 4.0585856593352405), (3.148, 9.776605187888352), (0.9579, 17.829667620080876)],
    planck_einstein_general: &[],
    anc_p: [-7.24176096, 1.11516314, 2.92299951, -11.2130724, 12.1575679, -9.76603731, 2.36656101, 1.14118308],
    anc_rho_l: [1.6931845, -0.214830113, 12.4804166, -36.3091772, 37.5199402, -19.5288657, 13.5915756, -9.23926858],
    anc_rho_v: [-1.62728301, -2.52722605, -3.58885888, 3.00487572, -11.1714982, -7.44972681, -48.4544141, 7.22911762],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.1697175, 0.597778664, -0.0282298217, -0.184983872, 0.0694199996, 2.84061263e-10], k_dilute:
        [-6.27154135, 0.946145741, 0.18787972, -0.131470745, 0.0476329207, -0.0203085648],
    dilute_ln_tr: [-0.729708449, 0.797125935],
    mu_residual: [-0.102111016, 0.158982366, 0.0774546389, -0.00526463608, 0.361725488, -0.0176334153],
        k_residual: [2.7238399, -1.47598238, -0.343550109, 1.44960574, -1.26615809, 2.57030648],
    }),
    k_critical: Some([2_500_000_000.0, 1.4e-10, 0.053, 1.02, 1.239, 608.34]),
};

/// Span, Lemmon, Jacobsen, Wagner & Yokozeki, J. Phys. Chem. Ref. Data 29, 1361 (2000).
pub(super) static EOS_NITROGEN: Eos = Eos {
    gas_r: 8.31451, molar_mass: 0.02801348, t_red: 126.192, rho_red: 313.299958972,
    t_crit: 126.192, p_crit: 3_395_800.0, rho_crit: 313.3, t_triple: 63.151, p_max: 2_200_000_000.0,
    power: &[(0.924803575275, 1.0, 0.25, 0), (-0.492448489428, 1.0, 0.875, 0), (0.661883336938, 2.0, 0.5, 0),
        (-1.92902649201, 2.0, 0.875, 0), (-0.0622469309629, 3.0, 0.375, 0), (0.349943957581, 3.0, 0.75, 0),
        (0.564857472498, 1.0, 0.5, 1), (-1.61720005987, 1.0, 0.75, 1), (-0.481395031883, 1.0, 2.0, 1),
        (0.421150636384, 3.0, 1.25, 1), (-0.0161962230825, 3.0, 3.5, 1), (0.172100994165, 4.0, 1.0, 1),
        (0.00735448924933, 6.0, 0.5, 1), (0.0168077305479, 6.0, 3.0, 1), (-0.00107626664179, 7.0, 0.0, 1),
        (-0.0137318088513, 7.0, 2.75, 1), (0.000635466899859, 8.0, 0.75, 1), (0.00304432279419, 8.0, 2.5, 1),
        (-0.0435762336045, 1.0, 4.0, 2), (-0.0723174889316, 2.0, 6.0, 2), (0.0389644315272, 3.0, 6.0, 2),
        (-0.021220136391, 4.0, 3.0, 2), (0.00408822981509, 5.0, 3.0, 2), (-5.51990017984e-5, 8.0, 6.0, 2),
        (-0.0462016716479, 4.0, 16.0, 3), (-0.00300311716011, 5.0, 11.0, 3), (0.0368825891208, 5.0, 15.0, 3),
        (-0.0025585684622, 8.0, 12.0, 3), (0.00896915264558, 3.0, 12.0, 4), (-0.0044151337035, 5.0, 7.0, 4),
        (0.00133722924858, 6.0, 4.0, 4), (0.000264832491957, 9.0, 16.0, 4)],
    gauss: &[[19.6688194015, 1.0, 0.0, 20.0, 325.0, 1.16, 1.0], [-20.911560073, 1.0, 1.0, 20.0, 325.0, 1.16, 1.0],
        [0.0167788306989, 3.0, 2.0, 15.0, 300.0, 1.13, 1.0], [2627.67566274, 2.0, 3.0, 25.0, 275.0, 1.25, 1.0]],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [-12.76952708, -0.00784163], ideal_log_tau: 2.5,
    ideal_power: &[(-0.0001934819, -1.0), (-1.247742e-5, -2.0), (6.678326e-8, -3.0)],
    planck_einstein: &[(1.012941, 26.657878470901483)],
    planck_einstein_general: &[],
    anc_p: [-6.11612961, 1.07281764, 1.37365682, -4.98137598, 5.1931901, -4.00287906, 0.371631843, -0.217362434],
    anc_rho_l: [1.30479942, 4.80023154, -24.0185031, 62.2736308, -62.2818842, 33.3065616, -25.0652084, 19.3664927],
    anc_rho_v: [-1.40704467, -3.7453921, 7.29717678, -15.3981653, 7.92591538, -24.9844179, 14.7045767, -110.756833],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.1017298, 0.450240729, -0.079876806, -0.0416034368, 0.0260193192, -0.00373722383], k_dilute:
        [-6.86463806, 0.511331785, -0.101759919, -0.046223475, 0.0473150429, -0.00905053104],
    dilute_ln_tr: [-0.691500256, 2.98624145],
    mu_residual: [-0.0157263649, 0.254668118, 0.119355934, -0.0495816709, -0.00561206626, -0.0284560626],
        k_residual: [1.41860393, -1.0815301, 2.03593111, -0.0846773179, -0.27089503, -0.0925288537],
    }),
    k_critical: Some([2_309_468_820.0, 1.63e-10, 0.058, 1.02, 1.239, 189.29]),
};

/// Leachman, Jacobsen, Penoncello & Lemmon, J. Phys. Chem. Ref. Data 38, 721 (2009), normal H₂.
pub(super) static EOS_HYDROGEN: Eos = Eos {
    gas_r: 8.314472, molar_mass: 0.00201588, t_red: 33.145, rho_red: 31.26226704,
    t_crit: 33.144333, p_crit: 1_296_357.6, rho_crit: 31.2499, t_triple: 13.957, p_max: 2_000_000_000.0,
    power: &[(-6.93643, 1.0, 0.6844, 0), (0.01, 4.0, 1.0, 0), (2.1101, 1.0, 0.989, 0), (4.52059, 1.0, 0.489, 0),
        (0.732564, 2.0, 0.803, 0), (-1.34086, 2.0, 1.1444, 0), (0.130985, 3.0, 1.409, 0), (-0.777414, 1.0, 1.754, 1),
        (0.351944, 3.0, 1.311, 1)],
    gauss: &[[-0.0211716, 2.0, 4.187, 1.685, 0.171, 0.7164, 1.506], [0.0226312, 1.0, 5.646, 0.489, 0.2245, 1.3444,
        0.156], [0.032187, 3.0, 0.791, 0.103, 0.1304, 1.4517, 1.736], [-0.0231752, 1.0, 7.249, 2.506, 0.2785, 0.7204,
        0.67], [0.0557346, 1.0, 2.986, 1.607, 0.3967, 1.5445, 1.662]],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [-1.4579856475, 1.888076782], ideal_log_tau: 1.5,
    ideal_power: &[],
    planck_einstein: &[(1.616, 16.020515914919294), (-0.4117, 22.658017800573237), (-0.792, 60.00905113893498),
        (0.758, 74.94343038165636), (1.217, 206.93920651682)],
    planck_einstein_general: &[],
    anc_p: [-4.88783763, 0.762930936, 1.78454259, -3.78195446, 4.7004879, -2.84137004, 1.47082621, -0.382717855],
    anc_rho_l: [0.336598988, 11.3084206, -43.6678837, 84.2348719, -67.3236242, 24.0784869, -11.8426442, 6.09435218],
    anc_rho_v: [-0.396239944, -9.71690407, 25.2662629, -33.2030185, 16.8556564, -19.2443969, 13.0521396, -42.6308789],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-15.0547775, 0.431278911, -0.135061763, 0.0325783518, -0.00276981004, 3.59490861e-12], k_dilute:
        [-5.4217984, 0.411176018, -0.0507477641, 0.0792606864, -0.038019266, 0.00515166009],
    dilute_ln_tr: [-0.861834546, 4.10001058],
    mu_residual: [-0.521116697, 2.54843935, -2.67330462, 1.10203362, 0.0738286269, -0.413703632], k_residual:
        [1.84220813, -0.45028309, 0.224350801, 0.440160032, -0.464752603, 0.0999403923],
    }),
    k_critical: Some([2_500_000_000.0, 1.5e-10, 0.052, 1.01, 1.2415, 49.7175]),
};

/// Setzmann & Wagner, J. Phys. Chem. Ref. Data 20, 1061 (1991).
pub(super) static EOS_METHANE: Eos = Eos {
    gas_r: 8.31451, molar_mass: 0.0160428, t_red: 190.564, rho_red: 162.6600026784,
    t_crit: 190.564003, p_crit: 4_599_200.5, rho_crit: 162.6602, t_triple: 90.6941, p_max: 1_000_000_000.0,
    power: &[(0.04367901028, 1.0, -0.5, 0), (0.6709236199, 1.0, 0.5, 0), (-1.765577859, 1.0, 1.0, 0),
        (0.8582330241, 2.0, 0.5, 0), (-1.206513052, 2.0, 1.0, 0), (0.512046722, 2.0, 1.5, 0), (-0.0004000010791, 2.0,
        4.5, 0), (-0.01247842423, 3.0, 0.0, 0), (0.03100269701, 4.0, 1.0, 0), (0.001754748522, 4.0, 3.0, 0),
        (-3.171921605e-6, 8.0, 1.0, 0), (-2.24034684e-6, 9.0, 3.0, 0), (2.947056156e-7, 10.0, 3.0, 0), (0.1830487909,
        1.0, 0.0, 1), (0.1511883679, 1.0, 1.0, 1), (-0.4289363877, 1.0, 2.0, 1), (0.06894002446, 2.0, 0.0, 1),
        (-0.01408313996, 4.0, 0.0, 1), (-0.0306305483, 5.0, 2.0, 1), (-0.02969906708, 6.0, 2.0, 1), (-0.01932040831,
        1.0, 5.0, 2), (-0.1105739959, 2.0, 5.0, 2), (0.09952548995, 3.0, 5.0, 2), (0.008548437825, 4.0, 2.0, 2),
        (-0.06150555662, 4.0, 4.0, 2), (-0.04291792423, 3.0, 12.0, 3), (-0.0181320729, 5.0, 8.0, 3), (0.0344590476,
        5.0, 10.0, 3), (-0.00238591945, 8.0, 10.0, 3), (-0.01159094939, 2.0, 10.0, 4), (0.06641693602, 3.0, 14.0, 4),
        (-0.0237154959, 4.0, 12.0, 4), (-0.03961624905, 4.0, 18.0, 4), (-0.01387292044, 4.0, 22.0, 4), (0.03389489599,
        5.0, 18.0, 4), (-0.002927378753, 6.0, 14.0, 4)],
    gauss: &[[9.324799946e-5, 2.0, 2.0, 20.0, 200.0, 1.07, 1.0], [-6.287171518, 0.0, 0.0, 40.0, 250.0, 1.11, 1.0],
        [12.71069467, 0.0, 1.0, 40.0, 250.0, 1.11, 1.0], [-6.423953466, 0.0, 2.0, 40.0, 250.0, 1.11, 1.0]],
    gao_b: &[],
    non_analytic: &[],
    ideal_lead: [9.91243972, -6.33270087], ideal_log_tau: 3.0016,
    ideal_power: &[],
    planck_einstein: &[(0.008449, 3.4004324006632944), (4.6942, 10.269515753237759), (3.4865, 20.439327470036314),
        (1.6572, 29.937448836086567), (1.4115, 79.1335194475347)],
    planck_einstein_general: &[],
    anc_p: [-6.02954823, 1.29309826, 0.0724018677, -1.053159, 0.619879557, -0.115510363, -1.77180219, 0.640525219],
    anc_rho_l: [1.41802027, 2.43324933, -9.21030761, 23.0151899, -22.4441207, 11.5140875, -8.10162521, 5.84066047],
    anc_rho_v: [-1.37829883, -3.74314066, 6.33649737, -12.7421311, 4.70894518, -18.9531788, 0.206480991, -63.9838628],
    transport: TransportModel::EntropyScaling(&EntropyScaling {
    mu_dilute: [-14.4502019, 0.467000838, -0.0815999474, -0.0520670846, 0.0349309753, -0.00578139485], k_dilute:
        [-6.51896658, 0.595513832, 0.0983609574, 0.158644674, -0.105074975, 0.0126018248],
    dilute_ln_tr: [-0.73912859, 2.06323229],
    mu_residual: [0.0158636936, 0.167521495, 0.143366014, -0.0397725069, 0.00756546907, -0.0141322647],
        k_residual: [1.41513465, -0.127645761, 0.350329708, 0.480116658, -0.517675594, 0.134730586],
    }),
    k_critical: Some([2_000_000_000.0, 1.5e-10, 0.052, 1.02, 1.239, 285.846]),
};
}
use tables::*;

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

    fn rel(a: f64, b: f64) -> f64 {
        (a / b - 1.0).abs()
    }

    /// IAPWS R6-95(2018), Table 6: reduced Helmholtz energy derivatives at 500 K, 838.025 kg/m³.
    #[test]
    fn iapws95_verification_table_6_derivatives() {
        let e = eos(FluidKind::Water);
        let (tau, delta) = (647.096 / 500.0, 838.025 / 322.0);
        let r = e.residual(tau, delta);
        let (a0, t0, tt0) = e.ideal(tau, delta);
        for (name, got, want) in [
            ("a0", a0, 2.047_977_33),
            ("a0_t", t0 / tau, 9.046_111_06),
            ("a0_tt", tt0 / (tau * tau), -1.932_491_85),
            ("ar", r.a, -3.426_932_06),
            ("ar_d", r.d / delta, -0.364_366_650),
            ("ar_dd", r.dd / (delta * delta), 0.856_063_701),
            ("ar_t", r.t / tau, -5.814_034_35),
            ("ar_tt", r.tt / (tau * tau), -2.234_407_37),
            ("ar_dt", r.dt / (tau * delta), -1.121_769_15),
        ] {
            assert!(rel(got, want) < 1e-8, "{name}: got {got}, IAPWS {want}");
        }
    }

    /// IAPWS R6-95(2018), Table 7: p, cv, w, s in the single-phase region.
    #[test]
    fn iapws95_verification_table_7_single_phase() {
        for (t, rho, p_mpa, cv, w, s) in [
            (
                300.0,
                996.556_0,
                0.099_241_835_2,
                4.130_181_12,
                1_501.519_14,
                0.393_062_643,
            ),
            (
                500.0,
                0.435,
                0.099_967_942_3,
                1.508_175_41,
                548.314_253,
                7.944_882_71,
            ),
            (
                647.0,
                358.0,
                22.038_475_6,
                6.183_157_28,
                252.145_078,
                4.320_923_07,
            ),
            (
                900.0,
                0.241,
                0.100_062_559,
                1.758_906_57,
                724.027_147,
                9.166_531_94,
            ),
        ] {
            let st = state_tv(FluidKind::Water, t, 1.0 / rho).unwrap();
            assert!(
                rel(st.p_pa, p_mpa * 1e6) < 1e-7,
                "p({t} K, {rho}) = {}",
                st.p_pa
            );
            assert!(rel(st.cv_j_kg_k, cv * 1e3) < 1e-7, "cv = {}", st.cv_j_kg_k);
            assert!(
                rel(st.sound_speed_m_s, w) < 1e-7,
                "w = {}",
                st.sound_speed_m_s
            );
            assert!(rel(st.s_j_kg_k, s * 1e3) < 1e-6, "s = {}", st.s_j_kg_k);
        }
    }

    /// IAPWS R6-95(2018), Table 8: phase equilibrium.
    #[test]
    fn iapws95_verification_table_8_saturation() {
        for (t, p_mpa, rho_l, rho_v, h_l, h_v, s_l, s_v) in [
            (
                450.0,
                0.932_203_564,
                890.341_250,
                4.812_003_60,
                749.161_585,
                2_774.410_78,
                2.108_658_45,
                6.609_212_21,
            ),
            (
                625.0,
                16.908_269_3,
                567.090_385,
                118.290_280,
                1_686.269_76,
                2_550.716_25,
                3.801_946_83,
                5.185_061_21,
            ),
        ] {
            let sat = saturation_at_t(FluidKind::Water, t).unwrap();
            assert!(rel(sat.p_sat_pa, p_mpa * 1e6) < 1e-7);
            assert!(rel(sat.liquid.rho_kg_m3, rho_l) < 1e-7);
            assert!(rel(sat.vapor.rho_kg_m3, rho_v) < 1e-7);
            assert!(
                (sat.liquid.h_j_kg - h_l * 1e3).abs() < 2.0,
                "{}",
                sat.liquid.h_j_kg
            );
            assert!(
                (sat.vapor.h_j_kg - h_v * 1e3).abs() < 2.0,
                "{}",
                sat.vapor.h_j_kg
            );
            assert!((sat.liquid.s_j_kg_k - s_l * 1e3).abs() < 0.01);
            assert!((sat.vapor.s_j_kg_k - s_v * 1e3).abs() < 0.01);
        }
    }

    /// Superheated / supercritical steam against the IAPWS-IF97 steam tables (h kJ/kg, s kJ/kgK).
    #[test]
    fn steam_table_enthalpy_and_entropy_at_power_plant_conditions() {
        for (p_mpa, t_c, h, s) in [
            (10.0, 500.0, 3375.1, 6.5993),
            (15.0, 600.0, 3583.3, 6.6797),
            (25.0, 550.0, 3339.3, 6.1816),
            (0.01, 50.0, 2592.0, 8.1741),
        ] {
            let st = state_pt(FluidKind::Water, p_mpa * 1e6, t_c + 273.15).unwrap();
            assert!(
                (st.h_j_kg * 1e-3 - h).abs() < 0.3,
                "h({p_mpa} MPa, {t_c} °C) = {:.1} kJ/kg, table {h}",
                st.h_j_kg * 1e-3
            );
            assert!(
                (st.s_j_kg_k * 1e-3 - s).abs() < 5e-4,
                "s({p_mpa} MPa, {t_c} °C) = {:.4}, table {s}",
                st.s_j_kg_k * 1e-3
            );
        }
    }

    /// Reference values (rho, cp, w, mu, k) evaluated with CoolProp 8.1 from the published equations.
    #[test]
    fn single_phase_properties_match_reference_equations() {
        use FluidKind::*;
        #[rustfmt::skip]
        let cases = [
            (R134a, 5.0e5, 303.15, 22.553_818, 949.382_79, 152.087_97, 1.193_039e-5, 0.014_014_02),
            (R410A, 2.0e6, 330.0, 66.432_616, 1_190.764_1, 179.057_36, 1.518_159e-5, 0.017_929_37),
            (R1234yf, 1.0e6, 330.0, 50.360_763, 1_099.603_8, 137.355_57, 1.300_145e-5, 0.016_825_56),
            (CO2, 1.0e7, 320.0, 448.277_20, 7_617.495_5, 219.144_02, 3.175_802e-5, 0.061_924_18),
            (Ammonia, 5.0e5, 300.0, 3.604_862_9, 2_503.192_8, 423.009_44, 1.005_527e-5, 0.026_402_25),
            (Nitrogen, 1.0e7, 300.0, 111.725_41, 1_194.934_3, 379.520_66, 1.997_144e-5, 0.031_289_97),
            (Hydrogen, 1.0e7, 300.0, 7.625_441_6, 14_547.927, 1_404.419_2, 9.057_605e-6, 0.195_623_4),
            (Methane, 1.0e7, 300.0, 75.175_486, 3_002.261_1, 444.530_41, 1.372_169e-5, 0.044_569_73),
            (Air, 1.0e6, 300.0, 11.645_465, 1_020.612_98, 348.405_94, 1.867_199e-5, 0.026_684_21),
            (Air, 1.0e5, 2000.0, 0.174_155_77, 1_250.150_3, 863.405_96, 6.806_826e-5, 0.114_486_2),
        ];
        for (f, p, t, rho, cp, w, mu, k) in cases {
            let st = state_pt(f, p, t).unwrap();
            assert!(rel(st.rho_kg_m3, rho) < 2e-6, "{f:?} rho {}", st.rho_kg_m3);
            assert!(rel(st.cp_j_kg_k, cp) < 2e-5, "{f:?} cp {}", st.cp_j_kg_k);
            assert!(
                rel(st.sound_speed_m_s, w) < 2e-5,
                "{f:?} w {}",
                st.sound_speed_m_s
            );
            assert!(rel(st.mu_pa_s, mu) < 0.07, "{f:?} mu {}", st.mu_pa_s);
            assert!(rel(st.k_w_m_k, k) < 0.05, "{f:?} k {}", st.k_w_m_k);
        }
    }

    /// IAPWS R12-08 Table 4 (µPa·s) and R15-11 Table 4 (mW/(m·K)), both without critical enhancement.
    #[test]
    fn water_transport_matches_iapws_tables() {
        for (t, rho, mu) in [
            (298.15, 998.0, 889.735_100),
            (298.15, 1200.0, 1_437.649_467),
            (373.15, 1000.0, 307.883_622),
            (433.15, 1.0, 14.538_324),
            (873.15, 1.0, 32.619_287),
            (873.15, 600.0, 77.430_195),
        ] {
            let got = iapws_water_transport(t, rho).0 * 1e6;
            assert!(rel(got, mu) < 1e-7, "mu({t}, {rho}) = {got}, IAPWS {mu}");
        }
        for (t, rho, k) in [
            (298.15, 998.0, 607.712_868),
            (298.15, 1200.0, 799.038_144),
            (873.15, 0.0, 79.103_465_9),
        ] {
            let got = iapws_water_transport(t, rho).1 * 1e3;
            assert!(rel(got, k) < 1e-7, "k({t}, {rho}) = {got}, IAPWS {k}");
        }
        // R15-11 Table 5 / R12-08 Table 5: critical enhancement along T = 647.35 K.
        for (rho, mu, k) in [
            (122.0, 25.520_677, 130.922_885),
            (222.0, 31.337_589, 367.787_459),
            (322.0, 42.961_579, 1_443.755_56),
            (422.0, 49.436_256, 448.883_487),
        ] {
            let st = state_tv(FluidKind::Water, 647.35, 1.0 / rho).unwrap();
            assert!(
                rel(st.mu_pa_s * 1e6, mu) < 1e-3,
                "mu({rho}) = {}",
                st.mu_pa_s
            );
            assert!(rel(st.k_w_m_k * 1e3, k) < 2e-3, "k({rho}) = {}", st.k_w_m_k);
        }
    }

    #[test]
    fn every_flash_pair_round_trips_on_a_grid_for_every_fluid() {
        for f in FluidKind::ALL {
            let sp = f.spec();
            for i in 0..12 {
                for j in 0..10 {
                    let t = sp.t_min_k + (sp.t_max_k - sp.t_min_k) * (i as f64 / 11.0).powi(2);
                    let p = 1.0e3 * 3.0e4_f64.powf(j as f64 / 9.0); // 1 kPa .. 30 MPa
                    let st = state_pt(f, p, t).unwrap();
                    assert!(st.cp_j_kg_k > st.cv_j_kg_k && st.cv_j_kg_k > 0.0, "{st:?}");
                    assert!(st.mu_pa_s > 0.0 && st.k_w_m_k > 0.0 && st.sound_speed_m_s > 0.0);
                    for back in [
                        state_ph(f, p, st.h_j_kg).unwrap(),
                        state_ps(f, p, st.s_j_kg_k).unwrap(),
                        state_vs(f, st.v_m3_kg, st.s_j_kg_k).unwrap(),
                        state_vu(f, st.v_m3_kg, st.u_j_kg).unwrap(),
                    ] {
                        assert!(
                            (back.t_k - t).abs() < 1e-4 && rel(back.p_pa, p) < 1e-4,
                            "{f:?} ({p:.4e} Pa, {t:.3} K) came back as ({:.6e}, {:.5})",
                            back.p_pa,
                            back.t_k
                        );
                    }
                }
            }
        }
    }

    /// `T ds = dh - v dp` and the Clapeyron relation, i.e. the 1st and 2nd law seen by a cycle.
    #[test]
    fn properties_are_thermodynamically_consistent() {
        for (f, p, t) in [
            (FluidKind::Water, 1.0e7, 800.0),
            (FluidKind::Water, 2.4e7, 660.0),
            (FluidKind::CO2, 8.0e6, 307.0),
            (FluidKind::R134a, 1.0e6, 330.0),
            (FluidKind::Hydrogen, 2.0e6, 40.0),
        ] {
            let a = state_pt(f, p * (1.0 - 1e-4), t * (1.0 - 1e-4)).unwrap();
            let b = state_pt(f, p * (1.0 + 1e-4), t * (1.0 + 1e-4)).unwrap();
            let m = state_pt(f, p, t).unwrap();
            let lhs = m.t_k * (b.s_j_kg_k - a.s_j_kg_k);
            let rhs = (b.h_j_kg - a.h_j_kg) - m.v_m3_kg * (b.p_pa - a.p_pa);
            assert!(
                rel(lhs, rhs) < 1e-3,
                "{f:?}: T ds = {lhs}, dh - v dp = {rhs}"
            );
        }
        for f in FluidKind::ALL {
            let sp = f.spec();
            for x in [0.05, 0.4, 0.8, 0.98] {
                let t = sp.t_min_k + x * (eos(f).t_crit - sp.t_min_k);
                let sat = saturation_at_t(f, t).unwrap();
                let hfg = sat.vapor.h_j_kg - sat.liquid.h_j_kg;
                let sfg = sat.vapor.s_j_kg_k - sat.liquid.s_j_kg_k;
                assert!(
                    rel(hfg, t * sfg) < 1e-6,
                    "{f:?} {t}: h_fg {hfg} vs T s_fg {}",
                    t * sfg
                );
                let dp = saturation_pressure(f, t * 1.0001).unwrap()
                    - saturation_pressure(f, t * 0.9999).unwrap();
                let clapeyron = hfg / (t * (sat.vapor.v_m3_kg - sat.liquid.v_m3_kg));
                assert!(rel(dp / (2e-4 * t), clapeyron) < 1e-4, "{f:?} {t}: dp/dT");
            }
        }
    }

    #[test]
    fn exergy_is_zero_at_the_dead_state_and_positive_elsewhere() {
        for f in FluidKind::ALL {
            let dead = state_pt(f, P0_DEAD_PA, T0_DEAD_K).unwrap();
            assert!(
                dead.exergy_j_kg.abs() < 1e-3,
                "{f:?} dead exergy {}",
                dead.exergy_j_kg
            );
            for (p, t) in [
                (P0_DEAD_PA, 250.0),
                (P0_DEAD_PA, 400.0),
                (2.0e6, 298.15),
                (2.0e6, 500.0),
            ] {
                if let Ok(st) = state_pt(f, p, f.spec().t_min_k.max(t)) {
                    assert!(st.exergy_j_kg > 0.0, "{f:?} ({p}, {t}): {}", st.exergy_j_kg);
                }
            }
        }
    }

    /// Crossing T_crit above p_crit must be continuous (it used to jump from liquid to gas).
    #[test]
    fn supercritical_isobar_is_continuous_and_monotonic() {
        for f in FluidKind::ALL {
            let e = eos(f);
            for pr in [1.02, 1.3, 3.0] {
                let p = pr * e.p_crit;
                let mut prev = state_pt(f, p, 0.9 * e.t_crit).unwrap();
                for i in 1..=600 {
                    let t = e.t_crit * (0.9 + 0.25 * i as f64 / 600.0);
                    let st = state_pt(f, p, t).unwrap();
                    let dt = t - prev.t_k;
                    let cp = prev.cp_j_kg_k.max(st.cp_j_kg_k);
                    let dh = st.h_j_kg - prev.h_j_kg;
                    assert!(
                        dh > 0.0 && dh < 1.5 * cp * dt,
                        "{f:?} p/pc {pr} T {t:.3}: dh = {dh:.1}, cp dT = {:.1}",
                        cp * dt
                    );
                    prev = st;
                }
            }
        }
    }

    #[test]
    fn unreachable_or_invalid_flash_inputs_are_errors_not_clamped_states() {
        use FluidKind::Water;
        assert!(matches!(
            state_ph(Water, 1.0e6, 2.0e7),
            Err(ThermoError::EnthalpyOutOfRange(_))
        ));
        assert!(matches!(
            state_ph(Water, 1.0e6, -5.0e5),
            Err(ThermoError::EnthalpyOutOfRange(_))
        ));
        assert!(matches!(
            state_ps(Water, 1.0e6, 2.0e4),
            Err(ThermoError::EntropyOutOfRange(_))
        ));
        for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
            assert!(state_pt(Water, bad, 300.0).is_err());
            assert!(state_pt(Water, 1e5, bad).is_err());
            assert!(state_px(Water, bad, 0.5).is_err());
            assert!(state_tx(Water, bad, 0.5).is_err());
            assert!(saturation_temperature(Water, bad).is_err());
            assert!(state_tv(Water, 300.0, bad).is_err());
        }
        assert!(state_px(Water, 1e5, f64::NAN).is_err());
        assert!(state_ph(Water, 1e5, f64::NAN).is_err());
        assert!(saturation_temperature(Water, 23.0e6).is_err());
        assert!(saturation_pressure(FluidKind::CO2, 304.2).is_err());
    }

    /// Acoustic velocity in a bubbly mixture is far below either phase (Wood 1930): for water at
    /// 1 atm and x = 1e-4 the homogeneous value is about 60 m/s, not ~1540 m/s.
    #[test]
    fn two_phase_sound_speed_follows_wood_equation() {
        let st = state_px(FluidKind::Water, 101_325.0, 1.0e-4).unwrap();
        let sat = saturation_at_p(FluidKind::Water, 101_325.0).unwrap();
        let void = 1.0e-4 * sat.vapor.v_m3_kg / st.v_m3_kg;
        let k = void / (sat.vapor.rho_kg_m3 * sat.vapor.sound_speed_m_s.powi(2))
            + (1.0 - void) / (sat.liquid.rho_kg_m3 * sat.liquid.sound_speed_m_s.powi(2));
        assert!(rel(st.sound_speed_m_s, (1.0 / (st.rho_kg_m3 * k)).sqrt()) < 1e-6);
        assert!(
            st.sound_speed_m_s < sat.vapor.sound_speed_m_s,
            "{}",
            st.sound_speed_m_s
        );
    }

    #[test]
    fn ice_and_supercooled_water_vapor_pressures() {
        // IAPWS R14-08(2011) check value: 230 K -> 8.94735 Pa. ASHRAE 2017 Ch.1 Table 3: -20 °C ice 103.24 Pa.
        assert!(rel(ice_sublimation_pressure(230.0), 8.947_35) < 1e-5);
        assert!(rel(ice_sublimation_pressure(253.15), 103.24) < 5e-4);
        // IAPWS SR1-86(1992) check values.
        assert!(rel(water_vapor_pressure(273.16), 611.657) < 1e-5);
        assert!(rel(water_vapor_pressure(373.1243), 101_325.0) < 1e-4);
        assert!(rel(water_vapor_pressure(647.096), 22.064e6) < 1e-9);
        for t in [280.0, 350.0, 500.0, 640.0] {
            let eos_p = saturation_pressure(FluidKind::Water, t).unwrap();
            assert!(rel(water_vapor_pressure(t), eos_p) < 3e-4);
        }
    }

    #[test]
    fn saturation_dome_closes_at_the_critical_point() {
        for f in FluidKind::ALL {
            let (liq, vap) = saturation_dome(f, 40);
            assert_eq!(liq.len(), vap.len());
            assert!(liq.len() >= 40);
            let (l, v) = (liq.last().unwrap(), vap.last().unwrap());
            assert_eq!(l.h_j_kg, v.h_j_kg);
            assert!(rel(l.rho_kg_m3, eos(f).rho_crit) < 1e-9);
            for (l, v) in liq.iter().zip(&vap) {
                assert!(l.cp_j_kg_k.is_finite() && v.cp_j_kg_k.is_finite());
                assert!(v.s_j_kg_k >= l.s_j_kg_k && v.v_m3_kg >= l.v_m3_kg);
            }
        }
    }

    #[test]
    fn convection_limits_match_textbook_correlations() {
        // Water at 300 K: β = 2.76e-4 1/K (Incropera Table A.6: 276.1e-6), not 1/T = 3.3e-3.
        let w = state_pt(FluidKind::Water, 101_325.0, 300.0).unwrap();
        assert!(rel(thermal_expansion_per_k(&w), 276.1e-6) < 0.02);
        let a = state_pt(FluidKind::Air, 101_325.0, 300.0).unwrap();
        assert!(rel(thermal_expansion_per_k(&a), 1.0 / 300.0) < 0.01);

        // Still water, 0.2 m plate, 290/310 K. Hand calculation with Incropera A.6 values at 300 K:
        // Ra = 9.81·276.1e-6·20·0.2³/(8.576e-7·1.470e-7) = 3.44e9 -> Churchill-Chu Nu = 222.
        let st = estimate_convection_h(FluidKind::Water, 101_325.0, 290.0, 310.0, 0.0, 0.2, false);
        assert!(rel(st.nusselt, 222.0) < 0.01, "Nu = {}", st.nusselt);

        // Fully developed laminar pipe flow, constant wall temperature: Nu = 3.66.
        let pipe =
            |v: f64| estimate_convection_h(FluidKind::Water, 1.0e6, 299.0, 301.0, v, 0.01, true);
        assert!(rel(pipe(0.05).nusselt, 3.66) < 1e-9);
        // Gnielinski at Re = 1e4, Pr = 5.83, f = 0.03148 -> Nu = 74.2 (Incropera Eq. 8.62).
        let v = 1.0e4 * pipe(1.0).reynolds.recip();
        assert!(
            rel(pipe(v).nusselt, 74.2) < 0.01,
            "Nu = {}",
            pipe(v).nusselt
        );
        // No jump anywhere between laminar and turbulent flow.
        let mut prev = pipe(0.05).nusselt;
        for i in 1..=2000 {
            let nu = pipe(0.05 + 1e-3 * i as f64).nusselt;
            assert!((nu - prev).abs() < 0.6, "jump {prev} -> {nu} at i = {i}");
            prev = nu;
        }
        // Non-finite input must not panic.
        let _ = estimate_convection_h(FluidKind::Air, f64::NAN, f64::NAN, 300.0, 1.0, 0.1, false);
    }
}
