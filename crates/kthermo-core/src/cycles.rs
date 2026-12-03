//! Expert thermodynamic cycle solver:
//! - Rankine Steam Power Cycle (Simple, Superheat, Reheat, Open FWH Regeneration)
//! - Brayton Gas Turbine Cycle (Simple & Recuperated)
//! - Vapor-Compression Refrigeration & Heat Pump (Subcritical & Transcritical CO2)
//! - Otto & Diesel Internal Combustion Engine Cycles (Real-gas variable `cp(T)`)
//! - Stirling Regenerative Cycle
//!
//! Includes 1st-Law performance, 2nd-Law Exergy Destruction per component, and continuous process trajectories.

use serde::{Deserialize, Serialize};

use crate::fluids::{
    saturation_at_p, saturation_dome, state_ph, state_ps, state_pt, state_px, FluidKind,
    FluidState, ThermoError, T0_DEAD_K,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CycleKind {
    Rankine,
    Brayton,
    Turbojet,
    VaporCompression,
    Otto,
    Diesel,
    Stirling,
    CombinedCycle,
    SupercriticalCo2,
    OrganicRankine,
}

impl CycleKind {
    pub const ALL: [CycleKind; 10] = [
        CycleKind::Rankine,
        CycleKind::Brayton,
        CycleKind::Turbojet,
        CycleKind::CombinedCycle,
        CycleKind::SupercriticalCo2,
        CycleKind::OrganicRankine,
        CycleKind::VaporCompression,
        CycleKind::Otto,
        CycleKind::Diesel,
        CycleKind::Stirling,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            CycleKind::Rankine => "랭킨 증기 발전 사이클 (Rankine)",
            CycleKind::Brayton => "브레이튼 가스터빈 사이클 (Brayton)",
            CycleKind::Turbojet => "제트엔진 터보제트 추진 사이클 (Jet Turbojet)",
            CycleKind::CombinedCycle => "복합발전 CCGT (Brayton + HRSG + Rankine)",
            CycleKind::SupercriticalCo2 => "초임계 CO₂ 재생 브레이튼 (sCO₂)",
            CycleKind::OrganicRankine => "유기 랭킨 폐열 발전 사이클 (ORC)",
            CycleKind::VaporCompression => "증기압축 냉동·히트펌프 (VCC / Heat Pump)",
            CycleKind::Otto => "오토 가솔린 엔진 사이클 (Otto)",
            CycleKind::Diesel => "디젤 압축착화 엔진 사이클 (Diesel)",
            CycleKind::Stirling => "스털링 재생 외연 사이클 (Stirling)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            CycleKind::Rankine => "Rankine Steam Power Cycle",
            CycleKind::Brayton => "Brayton Gas Turbine Cycle",
            CycleKind::Turbojet => "Jet Engine Turbojet Propulsion Cycle",
            CycleKind::CombinedCycle => "Combined-Cycle Gas Turbine (CCGT)",
            CycleKind::SupercriticalCo2 => "Supercritical CO2 Recuperated Brayton (sCO2)",
            CycleKind::OrganicRankine => "Organic Rankine Waste-Heat Cycle (ORC)",
            CycleKind::VaporCompression => "Vapor-Compression Refrigeration / Heat Pump",
            CycleKind::Otto => "Otto Spark-Ignition Cycle",
            CycleKind::Diesel => "Diesel Compression-Ignition Cycle",
            CycleKind::Stirling => "Stirling Regenerative Cycle",
        }
    }
}

fn default_flight_mach() -> f64 {
    0.85
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleConfig {
    pub kind: CycleKind,
    pub fluid: FluidKind,
    /// Mass flow rate [kg/s].
    pub mass_flow_kg_s: f64,
    /// High-side pressure [Pa] (Boiler / Discharge / Gas-Cooler pressure).
    pub p_high_pa: f64,
    /// Low-side pressure [Pa] (Condenser / Compressor inlet / Evaporator pressure).
    pub p_low_pa: f64,
    /// Peak / turbine-inlet / combustion temperature [K].
    pub t_high_k: f64,
    /// Low / ambient / compressor-inlet temperature [K].
    pub t_low_k: f64,
    /// Turbine / expander isentropic efficiency `0.1..=1.0`.
    pub eta_turbine: f64,
    /// Compressor / pump isentropic efficiency `0.1..=1.0`.
    pub eta_compressor: f64,
    /// Recuperator / regenerator effectiveness `0.0..=0.98`.
    pub regenerator_effectiveness: f64,
    /// Enable single-stage reheat (Rankine).
    pub enable_reheat: bool,
    /// Evaporator superheat [K] (Vapor-Compression).
    pub superheat_k: f64,
    /// Condenser subcooling [K] (Vapor-Compression / Rankine).
    pub subcooling_k: f64,
    /// Volumetric compression ratio `r_v` (Otto / Diesel / Stirling).
    pub compression_ratio: f64,
    /// Cutoff ratio `r_c` (Diesel, typically 1.5..3.0).
    pub cutoff_ratio: f64,
    /// Flight Mach number `M_0` (Turbojet propulsion, `0.0..=2.5`).
    #[serde(default = "default_flight_mach")]
    pub flight_mach: f64,
    /// Heat-source reservoir temperature [K] for 2nd-law exergy destruction.
    pub t_source_k: f64,
    /// Heat-sink reservoir temperature [K] for 2nd-law exergy destruction.
    pub t_sink_k: f64,
}

impl CycleConfig {
    pub fn preset(kind: CycleKind) -> Self {
        match kind {
            CycleKind::Rankine => Self {
                kind,
                fluid: FluidKind::Water,
                mass_flow_kg_s: 25.0,
                p_high_pa: 10_000_000.0, // 10 MPa
                p_low_pa: 10_000.0,      // 10 kPa condenser
                t_high_k: 813.15,        // 540 °C superheated steam
                t_low_k: 318.96,
                eta_turbine: 0.88,
                eta_compressor: 0.85,
                regenerator_effectiveness: 0.0,
                enable_reheat: true,
                superheat_k: 0.0,
                subcooling_k: 2.0,
                compression_ratio: 10.0,
                cutoff_ratio: 2.0,
                flight_mach: 0.0,
                t_source_k: 950.0,
                t_sink_k: 298.15,
            },
            CycleKind::Brayton => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 40.0,
                p_high_pa: 1_418_550.0, // PR = 14
                p_low_pa: 101_325.0,
                t_high_k: 1473.15, // 1200 °C TIT
                t_low_k: 298.15,   // 25 °C inlet
                eta_turbine: 0.90,
                eta_compressor: 0.86,
                regenerator_effectiveness: 0.78,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 14.0,
                cutoff_ratio: 2.0,
                flight_mach: 0.0,
                t_source_k: 1650.0,
                t_sink_k: 298.15,
            },
            CycleKind::VaporCompression => Self {
                kind,
                fluid: FluidKind::R134a,
                mass_flow_kg_s: 0.08,
                p_high_pa: 1_160_000.0, // ~45 °C condensing
                p_low_pa: 292_800.0,    // ~0 °C evaporating
                t_high_k: 318.15,
                t_low_k: 273.15,
                eta_turbine: 0.80,
                eta_compressor: 0.80,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 5.0,
                subcooling_k: 4.0,
                compression_ratio: 4.0,
                cutoff_ratio: 2.0,
                flight_mach: 0.0,
                t_source_k: 278.15,
                t_sink_k: 308.15,
            },
            CycleKind::Otto => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 0.09,
                p_high_pa: 3_500_000.0,
                p_low_pa: 101_325.0,
                t_high_k: 2350.0,
                t_low_k: 303.15,
                eta_turbine: 0.92,
                eta_compressor: 0.90,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 10.5,
                cutoff_ratio: 2.0,
                flight_mach: 0.0,
                t_source_k: 2500.0,
                t_sink_k: 303.15,
            },
            CycleKind::Diesel => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 0.14,
                p_high_pa: 6_000_000.0,
                p_low_pa: 101_325.0,
                t_high_k: 2150.0,
                t_low_k: 303.15,
                eta_turbine: 0.92,
                eta_compressor: 0.90,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 18.0,
                cutoff_ratio: 2.1,
                flight_mach: 0.0,
                t_source_k: 2300.0,
                t_sink_k: 303.15,
            },
            CycleKind::Stirling => Self {
                kind,
                fluid: FluidKind::Hydrogen,
                mass_flow_kg_s: 0.02,
                p_high_pa: 5_000_000.0,
                p_low_pa: 1_500_000.0,
                t_high_k: 973.15,
                t_low_k: 313.15,
                eta_turbine: 0.92,
                eta_compressor: 0.92,
                regenerator_effectiveness: 0.90,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 2.8,
                cutoff_ratio: 1.5,
                flight_mach: 0.0,
                t_source_k: 1050.0,
                t_sink_k: 298.15,
            },
            CycleKind::CombinedCycle => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 100.0,
                p_high_pa: 1_600_000.0, // 16 bar gas turbine pressure ratio
                p_low_pa: 101_325.0,
                t_high_k: 1523.15, // 1250 °C TIT
                t_low_k: 298.15,
                eta_turbine: 0.90,
                eta_compressor: 0.87,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 2.0,
                compression_ratio: 16.0,
                cutoff_ratio: 2.0,
                flight_mach: 0.0,
                t_source_k: 1650.0,
                t_sink_k: 298.15,
            },
            CycleKind::SupercriticalCo2 => Self {
                kind,
                fluid: FluidKind::CO2,
                mass_flow_kg_s: 50.0,
                p_high_pa: 20_000_000.0, // 20 MPa supercritical
                p_low_pa: 7_700_000.0,   // 7.7 MPa just above P_crit=7.38 MPa
                t_high_k: 823.15,        // 550 °C
                t_low_k: 306.15,         // 33 °C near dense critical point
                eta_turbine: 0.90,
                eta_compressor: 0.86,
                regenerator_effectiveness: 0.90,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 2.6,
                cutoff_ratio: 1.5,
                flight_mach: 0.0,
                t_source_k: 900.0,
                t_sink_k: 298.15,
            },
            CycleKind::OrganicRankine => Self {
                kind,
                fluid: FluidKind::R1234yf,
                mass_flow_kg_s: 12.0,
                p_high_pa: 2_600_000.0, // 26 bar subcritical organic evaporator
                p_low_pa: 780_000.0,    // ~30 °C condenser
                t_high_k: 413.15,       // 140 °C waste heat / geothermal
                t_low_k: 303.15,
                eta_turbine: 0.84,
                eta_compressor: 0.80,
                regenerator_effectiveness: 0.75,
                enable_reheat: false,
                superheat_k: 10.0,
                subcooling_k: 2.0,
                compression_ratio: 3.3,
                cutoff_ratio: 1.5,
                flight_mach: 0.0,
                t_source_k: 433.15,
                t_sink_k: 298.15,
            },
            CycleKind::Turbojet => Self {
                kind,
                fluid: FluidKind::Air,
                mass_flow_kg_s: 65.0,
                p_high_pa: 640_000.0, // ~6.4 bar compressor exit at 10 km cruise (OPR ≈ 24)
                p_low_pa: 26_500.0,   // 10 km ISA altitude static pressure
                t_high_k: 1523.15,    // 1250 °C Turbine Inlet Temperature (TIT)
                t_low_k: 223.15,      // -50 °C 10 km ISA ambient
                eta_turbine: 0.90,
                eta_compressor: 0.88,
                regenerator_effectiveness: 0.0,
                enable_reheat: false,
                superheat_k: 0.0,
                subcooling_k: 0.0,
                compression_ratio: 15.0,
                cutoff_ratio: 1.5,
                flight_mach: 0.85,
                t_source_k: 1850.0,
                t_sink_k: 223.15,
            },
        }
    }
}

/// Jet propulsion performance metrics populated for `CycleKind::Turbojet`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PropulsionMetrics {
    /// Flight Mach number `M_0`.
    pub flight_mach: f64,
    /// Flight airspeed `V_0` [m/s].
    pub flight_velocity_m_s: f64,
    /// Nozzle exhaust jet velocity `V_e` [m/s].
    pub exhaust_velocity_m_s: f64,
    /// Specific thrust `F / m_dot` [N·s/kg].
    pub specific_thrust_n_s_kg: f64,
    /// Net engine thrust `F` [kN].
    pub thrust_kn: f64,
    /// Thrust propulsive power `F · V_0` [MW].
    pub propulsive_power_mw: f64,
    /// Thrust Specific Fuel Consumption `TSFC` [g/(kN·s)] (Jet-A1 LHV = 43.15 MJ/kg).
    pub tsfc_g_kn_s: f64,
    /// Propulsive efficiency `eta_p = 2 V_0 / (V_e + V_0)` (`0..1`).
    pub propulsive_efficiency: f64,
    /// Overall propulsion efficiency `eta_o = eta_th · eta_p` (`0..1`).
    pub overall_efficiency: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleStatePoint {
    pub index: usize,
    pub name_ko: String,
    pub name_en: String,
    pub state: FluidState,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentBalance {
    pub name_ko: String,
    pub name_en: String,
    /// Heat transfer into fluid [W] (`+` = heat added, `-` = heat rejected).
    pub q_dot_w: f64,
    /// Shaft work produced by fluid [W] (`+` = turbine output, `-` = pump/compressor input).
    pub w_dot_w: f64,
    /// 2nd-law exergy destruction rate [W] (`>= 0`).
    pub exergy_destruction_w: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProcessLeg {
    pub label: String,
    pub points: Vec<FluidState>,
    pub ideal_points: Vec<FluidState>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleResult {
    pub config: CycleConfig,
    pub states: Vec<CycleStatePoint>,
    pub components: Vec<ComponentBalance>,
    pub legs: Vec<ProcessLeg>,
    pub dome_liquid: Vec<FluidState>,
    pub dome_vapor: Vec<FluidState>,
    /// Net power output [W] (for power cycles) or `-W_comp` for refrigeration.
    pub net_power_w: f64,
    /// Heat input [W] (Boiler / Combustor / Evaporator).
    pub q_in_w: f64,
    /// Heat rejected [W] (Condenser / Exhaust).
    pub q_out_w: f64,
    /// 1st-Law Thermal Efficiency `W_net / Q_in` (for power cycles, `0..1`).
    pub thermal_efficiency: f64,
    /// Carnot reference efficiency `1 - T_low / T_high`.
    pub carnot_efficiency: f64,
    /// Second-law exergetic efficiency.
    pub second_law_efficiency: f64,
    /// Cooling COP (`Q_evap / W_comp`) if refrigeration cycle.
    pub cop_cooling: Option<f64>,
    /// Heating COP (`Q_cond / W_comp`) if heat-pump cycle.
    pub cop_heating: Option<f64>,
    /// Back-work ratio `|W_in| / W_out`.
    pub back_work_ratio: f64,
    /// Total exergy destruction [W].
    pub total_exergy_destruction_w: f64,
    /// Optional jet propulsion metrics (`CycleKind::Turbojet`).
    #[serde(default)]
    pub propulsion: Option<PropulsionMetrics>,
    /// Plain-language engineering summary in Korean.
    pub summary_ko: String,
    /// Plain-language engineering summary in English.
    pub summary_en: String,
}

/// Solves the configured thermodynamic cycle and generates full diagram curves.
pub fn solve_cycle(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    match cfg.kind {
        CycleKind::Rankine => solve_rankine(cfg),
        CycleKind::Brayton => solve_brayton(cfg),
        CycleKind::Turbojet => solve_turbojet(cfg),
        CycleKind::CombinedCycle => solve_combined_cycle(cfg),
        CycleKind::SupercriticalCo2 => solve_sco2_brayton(cfg),
        CycleKind::OrganicRankine => solve_organic_rankine(cfg),
        CycleKind::VaporCompression => solve_vcc(cfg),
        CycleKind::Otto => solve_otto(cfg),
        CycleKind::Diesel => solve_diesel(cfg),
        CycleKind::Stirling => solve_stirling(cfg),
    }
}

fn sample_isobar_ph(
    fluid: FluidKind,
    p1: f64,
    h1: f64,
    p2: f64,
    h2: f64,
    n: usize,
) -> Vec<FluidState> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let p = p1 + f * (p2 - p1);
        let h = h1 + f * (h2 - h1);
        if let Ok(st) = state_ph(fluid, p, h) {
            pts.push(st);
        }
    }
    pts
}

fn sample_polytropic_ps(
    fluid: FluidKind,
    p1: f64,
    s1: f64,
    p2: f64,
    s2: f64,
    n: usize,
) -> Vec<FluidState> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        // Logarithmic pressure spacing produces smooth expansion/compression curves
        let p = (p1.ln() + f * (p2.ln() - p1.ln())).exp();
        let s = s1 + f * (s2 - s1);
        if let Ok(st) = state_ps(fluid, p, s) {
            pts.push(st);
        }
    }
    pts
}

fn solve_rankine(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-4);
    let p_low = cfg
        .p_low_pa
        .clamp(2_000.0, cfg.fluid.spec().p_crit_pa * 0.6);
    let p_high = cfg.p_high_pa.max(p_low * 2.5);
    let eta_p = cfg.eta_compressor.clamp(0.2, 1.0);
    let eta_t = cfg.eta_turbine.clamp(0.2, 1.0);

    // State 1: Condenser outlet (saturated or slightly subcooled liquid)
    let sat_low = saturation_at_p(f, p_low)?;
    let s1 = if cfg.subcooling_k > 0.05 {
        state_pt(
            f,
            p_low,
            (sat_low.t_sat_k - cfg.subcooling_k).max(f.spec().t_min_k),
        )?
    } else {
        state_px(f, p_low, 0.0)?
    };

    // State 2: Feedwater pump outlet
    let s2s = state_ps(f, p_high, s1.s_j_kg_k)?;
    let w_pump_s = (s2s.h_j_kg - s1.h_j_kg).max(p_high - p_low) * s1.v_m3_kg.min(1.0);
    let dh_pump = ((s2s.h_j_kg - s1.h_j_kg).max(s1.v_m3_kg * (p_high - p_low))) / eta_p;
    let _ = w_pump_s;
    let s2 = state_ph(f, p_high, s1.h_j_kg + dh_pump)?;

    // State 3: Boiler / Superheater outlet
    let t3 = if p_high < f.spec().p_crit_pa {
        let t_sat_hi = saturation_at_p(f, p_high)?.t_sat_k;
        cfg.t_high_k.max(t_sat_hi + 5.0)
    } else {
        cfg.t_high_k.max(f.spec().t_crit_k + 15.0)
    };
    let s3 = state_pt(f, p_high, t3)?;

    let mut states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 복수기 출구 (급수펌프 입구)".into(),
            name_en: "1: Condenser Outlet".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 급수펌프 출구 (보일러 입구)".into(),
            name_en: "2: Feedwater Pump Outlet".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 보일러/과열기 출구 (고압터빈 입구)".into(),
            name_en: "3: Boiler / Superheater Outlet".into(),
            state: s3.clone(),
        },
    ];

    let mut legs = Vec::new();
    legs.push(ProcessLeg {
        label: "1→2 Pump".into(),
        points: sample_polytropic_ps(f, p_low, s1.s_j_kg_k, p_high, s2.s_j_kg_k, 10),
        ideal_points: sample_polytropic_ps(f, p_low, s1.s_j_kg_k, p_high, s1.s_j_kg_k, 10),
    });
    legs.push(ProcessLeg {
        label: "2→3 Boiler".into(),
        points: sample_isobar_ph(f, p_high, s2.h_j_kg, p_high, s3.h_j_kg, 28),
        ideal_points: Vec::new(),
    });

    let (w_turb_spec, q_boiler_spec, s_turb_out, mut components) = if cfg.enable_reheat {
        let p_mid = (p_high * p_low).sqrt();
        // 3 -> 4: HP Turbine
        let s4s = state_ps(f, p_mid, s3.s_j_kg_k)?;
        let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
        let s4 = state_ph(f, p_mid, h4)?;
        // 4 -> 5: Reheater back to t3
        let s5 = state_pt(f, p_mid, t3)?;
        // 5 -> 6: LP Turbine to p_low
        let s6s = state_ps(f, p_low, s5.s_j_kg_k)?;
        let h6 = s5.h_j_kg - eta_t * (s5.h_j_kg - s6s.h_j_kg);
        let s6 = state_ph(f, p_low, h6)?;

        legs.push(ProcessLeg {
            label: "3→4 HP Turbine".into(),
            points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_mid, s4.s_j_kg_k, 16),
            ideal_points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_mid, s3.s_j_kg_k, 12),
        });
        legs.push(ProcessLeg {
            label: "4→5 Reheater".into(),
            points: sample_isobar_ph(f, p_mid, s4.h_j_kg, p_mid, s5.h_j_kg, 18),
            ideal_points: Vec::new(),
        });
        legs.push(ProcessLeg {
            label: "5→6 LP Turbine".into(),
            points: sample_polytropic_ps(f, p_mid, s5.s_j_kg_k, p_low, s6.s_j_kg_k, 18),
            ideal_points: sample_polytropic_ps(f, p_mid, s5.s_j_kg_k, p_low, s5.s_j_kg_k, 12),
        });
        legs.push(ProcessLeg {
            label: "6→1 Condenser".into(),
            points: sample_isobar_ph(f, p_low, s6.h_j_kg, p_low, s1.h_j_kg, 20),
            ideal_points: Vec::new(),
        });

        states.push(CycleStatePoint {
            index: 4,
            name_ko: "4: 고압터빈 출구 (재열기 입구)".into(),
            name_en: "4: HP Turbine Outlet".into(),
            state: s4.clone(),
        });
        states.push(CycleStatePoint {
            index: 5,
            name_ko: "5: 재열기 출구 (저압터빈 입구)".into(),
            name_en: "5: Reheater Outlet".into(),
            state: s5.clone(),
        });
        states.push(CycleStatePoint {
            index: 6,
            name_ko: "6: 저압터빈 출구 (복수기 입구)".into(),
            name_en: "6: LP Turbine Outlet".into(),
            state: s6.clone(),
        });

        let w_hp = s3.h_j_kg - s4.h_j_kg;
        let w_lp = s5.h_j_kg - s6.h_j_kg;
        let q_b = (s3.h_j_kg - s2.h_j_kg) + (s5.h_j_kg - s4.h_j_kg);
        let t_src = cfg.t_source_k.max(t3 + 30.0);
        let comps = vec![
            ComponentBalance {
                name_ko: "급수 펌프 (Pump)".into(),
                name_en: "Feedwater Pump".into(),
                q_dot_w: 0.0,
                w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
                exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
            },
            ComponentBalance {
                name_ko: "보일러 & 재열기 (Boiler + Reheater)".into(),
                name_en: "Boiler & Reheater".into(),
                q_dot_w: m * q_b,
                w_dot_w: 0.0,
                exergy_destruction_w: (m
                    * T0_DEAD_K
                    * ((s3.s_j_kg_k - s2.s_j_kg_k) + (s5.s_j_kg_k - s4.s_j_kg_k) - q_b / t_src))
                    .max(0.0),
            },
            ComponentBalance {
                name_ko: "고압 + 저압 증기터빈 (HP+LP Turbine)".into(),
                name_en: "HP + LP Steam Turbines".into(),
                q_dot_w: 0.0,
                w_dot_w: m * (w_hp + w_lp),
                exergy_destruction_w: (m
                    * T0_DEAD_K
                    * ((s4.s_j_kg_k - s3.s_j_kg_k) + (s6.s_j_kg_k - s5.s_j_kg_k)))
                    .max(0.0),
            },
        ];
        (w_hp + w_lp, q_b, s6, comps)
    } else {
        let s4s = state_ps(f, p_low, s3.s_j_kg_k)?;
        let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
        let s4 = state_ph(f, p_low, h4)?;
        legs.push(ProcessLeg {
            label: "3→4 Turbine".into(),
            points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_low, s4.s_j_kg_k, 22),
            ideal_points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_low, s3.s_j_kg_k, 16),
        });
        legs.push(ProcessLeg {
            label: "4→1 Condenser".into(),
            points: sample_isobar_ph(f, p_low, s4.h_j_kg, p_low, s1.h_j_kg, 20),
            ideal_points: Vec::new(),
        });
        states.push(CycleStatePoint {
            index: 4,
            name_ko: "4: 증기터빈 출구 (복수기 입구)".into(),
            name_en: "4: Turbine Outlet".into(),
            state: s4.clone(),
        });
        let w_t = s3.h_j_kg - s4.h_j_kg;
        let q_b = s3.h_j_kg - s2.h_j_kg;
        let t_src = cfg.t_source_k.max(t3 + 30.0);
        let comps = vec![
            ComponentBalance {
                name_ko: "급수 펌프 (Pump)".into(),
                name_en: "Feedwater Pump".into(),
                q_dot_w: 0.0,
                w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
                exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
            },
            ComponentBalance {
                name_ko: "보일러 (Boiler)".into(),
                name_en: "Steam Boiler".into(),
                q_dot_w: m * q_b,
                w_dot_w: 0.0,
                exergy_destruction_w: (m * T0_DEAD_K * ((s3.s_j_kg_k - s2.s_j_kg_k) - q_b / t_src))
                    .max(0.0),
            },
            ComponentBalance {
                name_ko: "증기 터빈 (Turbine)".into(),
                name_en: "Steam Turbine".into(),
                q_dot_w: 0.0,
                w_dot_w: m * w_t,
                exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
            },
        ];
        (w_t, q_b, s4, comps)
    };

    let q_cond_spec = (s_turb_out.h_j_kg - s1.h_j_kg).max(0.0);
    let t_snk = cfg.t_sink_k.min(s1.t_k - 2.0).max(250.0);
    components.push(ComponentBalance {
        name_ko: "복수기 (Condenser)".into(),
        name_en: "Condenser".into(),
        q_dot_w: -m * q_cond_spec,
        w_dot_w: 0.0,
        exergy_destruction_w: (m
            * T0_DEAD_K
            * ((s1.s_j_kg_k - s_turb_out.s_j_kg_k) + q_cond_spec / t_snk))
            .max(0.0),
    });

    let w_pump_spec = s2.h_j_kg - s1.h_j_kg;
    let w_net = m * (w_turb_spec - w_pump_spec);
    let q_in = m * q_boiler_spec;
    let q_out = m * q_cond_spec;
    let eta_th = (w_net / q_in.max(1.0)).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - s1.t_k / t3).clamp(0.01, 0.99);
    let eta_2nd = (eta_th / eta_carnot).clamp(0.0, 1.0);
    let bwr = (w_pump_spec / w_turb_spec.max(1.0)).clamp(0.0, 1.0);
    let x_out = s_turb_out.quality.unwrap_or(1.0);
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let (dome_l, dome_v) = saturation_dome(f, 70);

    let moisture_note_ko = if x_out < 0.88 {
        format!("주의: 터빈 출구 건도가 {:.1}%로 낮아 블레이드 침식 위험이 있습니다 (재열기 활성화 또는 과열 온도 상승 권장).", x_out * 100.0)
    } else {
        format!(
            "터빈 출구 건도 {:.1}%로 블레이드 수분 침식 안전 기준(88% 이상)을 만족합니다.",
            x_out * 100.0
        )
    };
    let summary_ko = format!(
        "순 출력 {:.2} MW | 열효율 {:.2}% (카르노 한계 {:.1}% 대비 제2법칙 효율 {:.1}%) | {}",
        w_net * 1e-6,
        eta_th * 100.0,
        eta_carnot * 100.0,
        eta_2nd * 100.0,
        moisture_note_ko
    );
    let summary_en = format!(
        "Net Power {:.2} MW | Thermal Eff {:.2}% (2nd-Law {:.1}% of Carnot {:.1}%) | Turbine Exit Quality {:.1}%",
        w_net * 1e-6,
        eta_th * 100.0,
        eta_2nd * 100.0,
        eta_carnot * 100.0,
        x_out * 100.0
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: dome_l,
        dome_vapor: dome_v,
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: bwr,
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko,
        summary_en,
    })
}

fn solve_brayton(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-4);
    let p1 = cfg.p_low_pa.max(20_000.0);
    let p2 = cfg.p_high_pa.max(p1 * 1.5);
    let t1 = cfg.t_low_k.max(200.0);
    let t3 = cfg.t_high_k.max(t1 + 250.0);
    let eta_c = cfg.eta_compressor.clamp(0.3, 1.0);
    let eta_t = cfg.eta_turbine.clamp(0.3, 1.0);
    let eps = cfg.regenerator_effectiveness.clamp(0.0, 0.96);

    let s1 = state_pt(f, p1, t1)?;
    let s2s = state_ps(f, p2, s1.s_j_kg_k)?;
    let h2 = s1.h_j_kg + (s2s.h_j_kg - s1.h_j_kg) / eta_c;
    let s2 = state_ph(f, p2, h2)?;

    let s3 = state_pt(f, p2, t3)?;
    let s4s = state_ps(f, p1, s3.s_j_kg_k)?;
    let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
    let s4 = state_ph(f, p1, h4)?;

    // Optional recuperator (states 2r & 4r) when T4 > T2 and eps > 0
    let can_regen = eps > 0.01 && s4.t_k > s2.t_k + 5.0;
    let (s_comb_in, s_exh_out, mut states, mut legs, mut components) = if can_regen {
        let s2_max = state_pt(f, p2, s4.t_k)?;
        let q_regen = eps * (s2_max.h_j_kg - s2.h_j_kg);
        let s2r = state_ph(f, p2, s2.h_j_kg + q_regen)?;
        let s4r = state_ph(f, p1, s4.h_j_kg - q_regen)?;

        let st = vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 압축기 입구".into(),
                name_en: "1: Compressor Inlet".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 압축기 출구".into(),
                name_en: "2: Compressor Outlet".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "2r: 재생기 고압 출구".into(),
                name_en: "2r: Recuperator Cold Outlet".into(),
                state: s2r.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "3: 연소기 출구 (터빈 입구)".into(),
                name_en: "3: Turbine Inlet (TIT)".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 5,
                name_ko: "4: 가스터빈 출구".into(),
                name_en: "4: Turbine Outlet".into(),
                state: s4.clone(),
            },
            CycleStatePoint {
                index: 6,
                name_ko: "4r: 재생기 배기 출구".into(),
                name_en: "4r: Recuperator Exhaust".into(),
                state: s4r.clone(),
            },
        ];
        let lg = vec![
            ProcessLeg {
                label: "1→2 Compressor".into(),
                points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s2.s_j_kg_k, 16),
                ideal_points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s1.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "2→2r Recuperator".into(),
                points: sample_isobar_ph(f, p2, s2.h_j_kg, p2, s2r.h_j_kg, 12),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "2r→3 Combustor".into(),
                points: sample_isobar_ph(f, p2, s2r.h_j_kg, p2, s3.h_j_kg, 16),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Turbine".into(),
                points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s4.s_j_kg_k, 16),
                ideal_points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s3.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "4→4r→1 Exhaust".into(),
                points: sample_isobar_ph(f, p1, s4.h_j_kg, p1, s1.h_j_kg, 20),
                ideal_points: Vec::new(),
            },
        ];
        let comps = vec![
            ComponentBalance {
                name_ko: "축류 압축기 (Compressor)".into(),
                name_en: "Compressor".into(),
                q_dot_w: 0.0,
                w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
                exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
            },
            ComponentBalance {
                name_ko: "재생 열교환기 (Recuperator)".into(),
                name_en: "Recuperator".into(),
                q_dot_w: 0.0,
                w_dot_w: 0.0,
                exergy_destruction_w: (m
                    * T0_DEAD_K
                    * ((s2r.s_j_kg_k - s2.s_j_kg_k) + (s4r.s_j_kg_k - s4.s_j_kg_k)))
                    .max(0.0),
            },
        ];
        (s2r, s4r, st, lg, comps)
    } else {
        let st = vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 압축기 입구".into(),
                name_en: "1: Compressor Inlet".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 압축기 출구".into(),
                name_en: "2: Compressor Outlet".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "3: 연소기 출구 (터빈 입구)".into(),
                name_en: "3: Turbine Inlet (TIT)".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "4: 가스터빈 출구".into(),
                name_en: "4: Turbine Outlet".into(),
                state: s4.clone(),
            },
        ];
        let lg = vec![
            ProcessLeg {
                label: "1→2 Compressor".into(),
                points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s2.s_j_kg_k, 18),
                ideal_points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s1.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "2→3 Combustor".into(),
                points: sample_isobar_ph(f, p2, s2.h_j_kg, p2, s3.h_j_kg, 20),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Turbine".into(),
                points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s4.s_j_kg_k, 18),
                ideal_points: sample_polytropic_ps(f, p2, s3.s_j_kg_k, p1, s3.s_j_kg_k, 12),
            },
            ProcessLeg {
                label: "4→1 Exhaust Heat Rejection".into(),
                points: sample_isobar_ph(f, p1, s4.h_j_kg, p1, s1.h_j_kg, 20),
                ideal_points: Vec::new(),
            },
        ];
        let comps = vec![ComponentBalance {
            name_ko: "축류 압축기 (Compressor)".into(),
            name_en: "Compressor".into(),
            q_dot_w: 0.0,
            w_dot_w: -m * (s2.h_j_kg - s1.h_j_kg),
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        }];
        (s2.clone(), s4.clone(), st, lg, comps)
    };

    let q_in_spec = (s3.h_j_kg - s_comb_in.h_j_kg).max(1.0);
    let q_out_spec = (s_exh_out.h_j_kg - s1.h_j_kg).max(0.0);
    let w_comp = m * (s2.h_j_kg - s1.h_j_kg);
    let w_turb = m * (s3.h_j_kg - s4.h_j_kg);
    let w_net = w_turb - w_comp;
    let q_in = m * q_in_spec;
    let q_out = m * q_out_spec;

    let t_src = cfg.t_source_k.max(t3 + 80.0);
    let t_snk = cfg.t_sink_k.min(t1).max(200.0);
    components.push(ComponentBalance {
        name_ko: "연소기 / 고온가열기 (Combustor)".into(),
        name_en: "Combustor".into(),
        q_dot_w: q_in,
        w_dot_w: 0.0,
        exergy_destruction_w: (m
            * T0_DEAD_K
            * ((s3.s_j_kg_k - s_comb_in.s_j_kg_k) - q_in_spec / t_src))
            .max(0.0),
    });
    components.push(ComponentBalance {
        name_ko: "가스터빈 (Gas Turbine)".into(),
        name_en: "Gas Turbine".into(),
        q_dot_w: 0.0,
        w_dot_w: w_turb,
        exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
    });
    components.push(ComponentBalance {
        name_ko: "배기 방열 (Exhaust Rejection)".into(),
        name_en: "Exhaust Heat Rejection".into(),
        q_dot_w: -q_out,
        w_dot_w: 0.0,
        exergy_destruction_w: (m
            * T0_DEAD_K
            * ((s1.s_j_kg_k - s_exh_out.s_j_kg_k) + q_out_spec / t_snk))
            .max(0.0),
    });

    let eta_th = (w_net / q_in.max(1.0)).clamp(-1.0, 0.99);
    let eta_carnot = (1.0 - t1 / t3).clamp(0.01, 0.99);
    let eta_2nd = (eta_th / eta_carnot).clamp(0.0, 1.0);
    let bwr = (w_comp / w_turb.max(1.0)).clamp(0.0, 2.0);
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let _ = (&mut states, &mut legs);

    let pr = p2 / p1;
    let summary_ko = format!(
        "압축비 {:.1}:1 | 순 출력 {:.2} MW | 열효율 {:.2}% | 배압비(BWR) {:.1}% (터빈 출력 중 압축기 소모 비율)",
        pr,
        w_net * 1e-6,
        eta_th * 100.0,
        bwr * 100.0
    );
    let summary_en = format!(
        "Pressure Ratio {:.1}:1 | Net Power {:.2} MW | Thermal Eff {:.2}% | Back-Work Ratio {:.1}%",
        pr,
        w_net * 1e-6,
        eta_th * 100.0,
        bwr * 100.0
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th.max(0.0),
        carnot_efficiency: eta_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: bwr,
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko,
        summary_en,
    })
}

fn solve_vcc(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let spec = f.spec();
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let p_evap = cfg.p_low_pa.clamp(30_000.0, spec.p_crit_pa * 0.85);
    let p_cond = cfg.p_high_pa.max(p_evap * 1.4);
    let eta_c = cfg.eta_compressor.clamp(0.3, 1.0);

    // State 1: Evaporator outlet (saturated vapor + superheat)
    let sat_evap = saturation_at_p(f, p_evap)?;
    let s1 = if cfg.superheat_k > 0.1 {
        state_pt(f, p_evap, sat_evap.t_sat_k + cfg.superheat_k)?
    } else {
        state_px(f, p_evap, 1.0)?
    };

    // State 2: Compressor discharge
    let s2s = state_ps(f, p_cond, s1.s_j_kg_k)?;
    let h2 = s1.h_j_kg + (s2s.h_j_kg - s1.h_j_kg) / eta_c;
    let s2 = state_ph(f, p_cond, h2)?;

    // State 3: Condenser (subcritical) OR Gas Cooler (transcritical CO2) outlet
    let s3 = if p_cond < spec.p_crit_pa * 0.99 {
        let sat_cond = saturation_at_p(f, p_cond)?;
        if cfg.subcooling_k > 0.1 {
            state_pt(
                f,
                p_cond,
                (sat_cond.t_sat_k - cfg.subcooling_k).max(spec.t_min_k),
            )?
        } else {
            state_px(f, p_cond, 0.0)?
        }
    } else {
        // Transcritical gas cooler outlet
        state_pt(f, p_cond, cfg.t_high_k.max(305.15))?
    };

    // State 4: Isenthalpic expansion valve outlet (h4 = h3 at p_evap)
    let s4 = state_ph(f, p_evap, s3.h_j_kg)?;

    let q_evap = m * (s1.h_j_kg - s4.h_j_kg).max(0.0);
    let w_comp = m * (s2.h_j_kg - s1.h_j_kg).max(1.0);
    let q_cond = m * (s2.h_j_kg - s3.h_j_kg).max(0.0);
    let cop_c = q_evap / w_comp;
    let cop_h = q_cond / w_comp;

    let t_cold_res = cfg.t_source_k.max(sat_evap.t_sat_k + 3.0);
    let t_hot_res = cfg.t_sink_k.min(s3.t_k - 2.0).max(t_cold_res + 5.0);
    let cop_carnot = t_cold_res / (t_hot_res - t_cold_res).max(1.0);
    let eta_2nd = (cop_c / cop_carnot.max(0.1)).clamp(0.0, 1.0);

    let components = vec![
        ComponentBalance {
            name_ko: "압축기 (Compressor)".into(),
            name_en: "Compressor".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_comp,
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "응축기 / 가스쿨러 (Condenser)".into(),
            name_en: "Condenser / Gas Cooler".into(),
            q_dot_w: -q_cond,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s3.s_j_kg_k - s2.s_j_kg_k) + (s2.h_j_kg - s3.h_j_kg) / t_hot_res))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "팽창밸브 (Throttle Valve)".into(),
            name_en: "Expansion Valve".into(),
            q_dot_w: 0.0,
            w_dot_w: 0.0,
            exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "증발기 (Evaporator)".into(),
            name_en: "Evaporator".into(),
            q_dot_w: q_evap,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s1.s_j_kg_k - s4.s_j_kg_k) - (s1.h_j_kg - s4.h_j_kg) / t_cold_res))
                .max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let (dome_l, dome_v) = saturation_dome(f, 70);

    let states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 증발기 출구 (과열증기)".into(),
            name_en: "1: Evaporator Outlet".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 압축기 토출구".into(),
            name_en: "2: Compressor Discharge".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 응축기 출구 (과냉액)".into(),
            name_en: "3: Condenser Outlet".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 팽창밸브 출구 (습증기)".into(),
            name_en: "4: Expansion Valve Outlet".into(),
            state: s4.clone(),
        },
    ];
    let legs = vec![
        ProcessLeg {
            label: "1→2 Compressor".into(),
            points: sample_polytropic_ps(f, p_evap, s1.s_j_kg_k, p_cond, s2.s_j_kg_k, 16),
            ideal_points: sample_polytropic_ps(f, p_evap, s1.s_j_kg_k, p_cond, s1.s_j_kg_k, 12),
        },
        ProcessLeg {
            label: "2→3 Condenser".into(),
            points: sample_isobar_ph(f, p_cond, s2.h_j_kg, p_cond, s3.h_j_kg, 24),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 Expansion Valve".into(),
            points: sample_isobar_ph(f, p_cond, s3.h_j_kg, p_evap, s4.h_j_kg, 14),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "4→1 Evaporator".into(),
            points: sample_isobar_ph(f, p_evap, s4.h_j_kg, p_evap, s1.h_j_kg, 20),
            ideal_points: Vec::new(),
        },
    ];

    let summary_ko = format!(
        "냉방 능력 {:.2} kW (COP_냉방 {:.2}) | 난방 방열 {:.2} kW (COP_난방 {:.2}) | 소비동력 {:.2} kW | 증발 {:.1}°C",
        q_evap * 1e-3,
        cop_c,
        q_cond * 1e-3,
        cop_h,
        w_comp * 1e-3,
        sat_evap.t_sat_k - 273.15
    );
    let summary_en = format!(
        "Cooling {:.2} kW (COP_c {:.2}) | Heating {:.2} kW (COP_h {:.2}) | Power {:.2} kW | Tevap {:.1}°C",
        q_evap * 1e-3,
        cop_c,
        q_cond * 1e-3,
        cop_h,
        w_comp * 1e-3,
        sat_evap.t_sat_k - 273.15
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: dome_l,
        dome_vapor: dome_v,
        net_power_w: -w_comp,
        q_in_w: q_evap,
        q_out_w: q_cond,
        thermal_efficiency: cop_c,
        carnot_efficiency: cop_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: Some(cop_c),
        cop_heating: Some(cop_h),
        back_work_ratio: 1.0,
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko,
        summary_en,
    })
}

/// Helper: finds pressure `P` at target `(v, T)` for gas cycles (`P ≈ Z*R*T/v`).
fn state_vt_gas(fluid: FluidKind, v_target: f64, t_k: f64) -> Result<FluidState, ThermoError> {
    let r = fluid.spec().r_specific();
    let mut p = (r * t_k / v_target.max(1e-6)).clamp(5_000.0, 200_000_000.0);
    for _ in 0..16 {
        let st = state_pt(fluid, p, t_k)?;
        let ratio = st.v_m3_kg / v_target.max(1e-7);
        if (ratio - 1.0).abs() < 1e-6 {
            return Ok(st);
        }
        p = (p * ratio).clamp(1_000.0, 250_000_000.0);
    }
    state_pt(fluid, p, t_k)
}

/// Helper: isentropic compression/expansion to target specific volume `v_target` at constant `s`.
fn state_vs_gas(
    fluid: FluidKind,
    v_target: f64,
    s_target: f64,
    t_guess: f64,
) -> Result<FluidState, ThermoError> {
    let spec = fluid.spec();
    let mut lo = spec.t_min_k.max(120.0);
    let mut hi = spec.t_max_k * 1.15;
    let _ = t_guess;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let st = state_vt_gas(fluid, v_target, mid)?;
        if (st.s_j_kg_k - s_target).abs() < 1e-4 || (hi - lo) < 1e-6 {
            return Ok(st);
        }
        if st.s_j_kg_k < s_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    state_vt_gas(fluid, v_target, 0.5 * (lo + hi))
}

fn sample_isochor(fluid: FluidKind, v: f64, t1: f64, t2: f64, n: usize) -> Vec<FluidState> {
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let t = t1 + f * (t2 - t1);
        if let Ok(st) = state_vt_gas(fluid, v, t) {
            pts.push(st);
        }
    }
    pts
}

fn solve_otto(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let rv = cfg.compression_ratio.clamp(4.0, 22.0);
    let p1 = cfg.p_low_pa.max(30_000.0);
    let t1 = cfg.t_low_k.max(250.0);
    let t3 = cfg.t_high_k.max(t1 * 2.5);

    let s1 = state_pt(f, p1, t1)?;
    let v2 = s1.v_m3_kg / rv;
    let s2s = state_vs_gas(f, v2, s1.s_j_kg_k, t1 * rv.powf(0.38))?;
    let u2 = s1.u_j_kg + (s2s.u_j_kg - s1.u_j_kg) / cfg.eta_compressor.clamp(0.5, 1.0);
    let t2 = t1 + (s2s.t_k - t1) / cfg.eta_compressor.clamp(0.5, 1.0);
    let _ = u2;
    let s2 = state_vt_gas(f, v2, t2)?;

    // 2 -> 3 Constant-volume combustion to T3
    let s3 = state_vt_gas(f, v2, t3)?;

    // 3 -> 4 Power stroke back to v1
    let s4s = state_vs_gas(f, s1.v_m3_kg, s3.s_j_kg_k, t3 / rv.powf(0.35))?;
    let t4 = t3 - cfg.eta_turbine.clamp(0.5, 1.0) * (t3 - s4s.t_k);
    let s4 = state_vt_gas(f, s1.v_m3_kg, t4)?;

    let q_in = m * (s3.u_j_kg - s2.u_j_kg).max(1.0);
    let q_out = m * (s4.u_j_kg - s1.u_j_kg).max(0.0);
    let w_comp = m * (s2.u_j_kg - s1.u_j_kg).max(1.0);
    let w_exp = m * (s3.u_j_kg - s4.u_j_kg).max(1.0);
    let w_net = w_exp - w_comp;
    let eta_th = (w_net / q_in).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t1 / t3).clamp(0.01, 0.99);
    let mep_kpa = ((w_net / m) / (s1.v_m3_kg - v2).max(1e-6)) * 1e-3;

    let components = vec![
        ComponentBalance {
            name_ko: "압축 행정 (1→2 Compression)".into(),
            name_en: "Compression Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_comp,
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "정적 연소 (2→3 Isochoric Combustion)".into(),
            name_en: "Isochoric Combustion".into(),
            q_dot_w: q_in,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s3.s_j_kg_k - s2.s_j_kg_k) - (s3.u_j_kg - s2.u_j_kg) / t3))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "팽창 동력 행정 (3→4 Expansion)".into(),
            name_en: "Power Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: w_exp,
            exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "배기 방열 (4→1 Blowdown)".into(),
            name_en: "Exhaust Blowdown".into(),
            q_dot_w: -q_out,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s1.s_j_kg_k - s4.s_j_kg_k) + (s4.u_j_kg - s1.u_j_kg) / t1))
                .max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    let states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 하사점 흡기 완료 (BDC)".into(),
            name_en: "1: Intake BDC".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 상사점 압축 완료 (TDC)".into(),
            name_en: "2: Compression TDC".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 점화 최고온도 (Peak)".into(),
            name_en: "3: Peak Combustion".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 팽창 말기 (Exhaust BDC)".into(),
            name_en: "4: Expansion BDC".into(),
            state: s4.clone(),
        },
    ];
    let legs = vec![
        ProcessLeg {
            label: "1→2 Compression".into(),
            points: sample_polytropic_ps(f, s1.p_pa, s1.s_j_kg_k, s2.p_pa, s2.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "2→3 Combustion".into(),
            points: sample_isochor(f, v2, s2.t_k, s3.t_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 Power Stroke".into(),
            points: sample_polytropic_ps(f, s3.p_pa, s3.s_j_kg_k, s4.p_pa, s4.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "4→1 Exhaust".into(),
            points: sample_isochor(f, s1.v_m3_kg, s4.t_k, s1.t_k, 16),
            ideal_points: Vec::new(),
        },
    ];

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp / w_exp).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko: format!(
            "압축비 {:.1}:1 | 제동 출력 {:.1} kW | 열효율 {:.1}% | 평균유효압력(MEP) {:.0} kPa | 최고압력 {:.2} MPa",
            rv, w_net * 1e-3, eta_th * 100.0, mep_kpa, s3.p_pa * 1e-6
        ),
        summary_en: format!(
            "CR {:.1}:1 | Power {:.1} kW | Thermal Eff {:.1}% | MEP {:.0} kPa | Pmax {:.2} MPa",
            rv, w_net * 1e-3, eta_th * 100.0, mep_kpa, s3.p_pa * 1e-6
        ),
    })
}

fn solve_diesel(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let rv = cfg.compression_ratio.clamp(10.0, 26.0);
    let p1 = cfg.p_low_pa.max(30_000.0);
    let t1 = cfg.t_low_k.max(250.0);

    let s1 = state_pt(f, p1, t1)?;
    let v2 = s1.v_m3_kg / rv;
    let s2s = state_vs_gas(f, v2, s1.s_j_kg_k, t1 * rv.powf(0.38))?;
    let t2 = t1 + (s2s.t_k - t1) / cfg.eta_compressor.clamp(0.5, 1.0);
    let s2 = state_vt_gas(f, v2, t2)?;

    // 2 -> 3 Isobaric fuel injection up to cutoff ratio rc = v3 / v2 (or t_high_k)
    let rc = cfg.cutoff_ratio.clamp(1.2, (rv * 0.6).max(1.5));
    let t3 = (s2.t_k * rc).max(cfg.t_high_k.min(2800.0));
    let s3 = state_pt(f, s2.p_pa, t3)?;

    // 3 -> 4 Expansion to v1
    let s4s = state_vs_gas(
        f,
        s1.v_m3_kg,
        s3.s_j_kg_k,
        t3 * (s3.v_m3_kg / s1.v_m3_kg).powf(0.35),
    )?;
    let t4 = t3 - cfg.eta_turbine.clamp(0.5, 1.0) * (t3 - s4s.t_k);
    let s4 = state_vt_gas(f, s1.v_m3_kg, t4)?;

    // Diesel 2->3 is constant pressure (q_in = h3 - h2), 4->1 is constant volume (q_out = u4 - u1)
    let q_in = m * (s3.h_j_kg - s2.h_j_kg).max(1.0);
    let q_out = m * (s4.u_j_kg - s1.u_j_kg).max(0.0);
    let w_net = (q_in - q_out).max(0.0);
    let w_comp = m * (s2.u_j_kg - s1.u_j_kg).max(1.0);
    let w_exp = w_net + w_comp;
    let eta_th = (w_net / q_in).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t1 / t3).clamp(0.01, 0.99);
    let mep_kpa = ((w_net / m) / (s1.v_m3_kg - v2).max(1e-6)) * 1e-3;

    let components = vec![
        ComponentBalance {
            name_ko: "고압축 행정 (1→2 Compression)".into(),
            name_en: "Compression Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_comp,
            exergy_destruction_w: (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "정압 분사 연소 (2→3 Isobaric Injection)".into(),
            name_en: "Isobaric Combustion".into(),
            q_dot_w: q_in,
            w_dot_w: m * s2.p_pa * (s3.v_m3_kg - s2.v_m3_kg),
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s3.s_j_kg_k - s2.s_j_kg_k) - (s3.h_j_kg - s2.h_j_kg) / t3))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "팽창 행정 (3→4 Expansion)".into(),
            name_en: "Expansion Stroke".into(),
            q_dot_w: 0.0,
            w_dot_w: m * (s3.u_j_kg - s4.u_j_kg),
            exergy_destruction_w: (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "배기 방열 (4→1 Exhaust)".into(),
            name_en: "Exhaust Blowdown".into(),
            q_dot_w: -q_out,
            w_dot_w: 0.0,
            exergy_destruction_w: (m
                * T0_DEAD_K
                * ((s1.s_j_kg_k - s4.s_j_kg_k) + (s4.u_j_kg - s1.u_j_kg) / t1))
                .max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    let states = vec![
        CycleStatePoint {
            index: 1,
            name_ko: "1: 흡기 하사점 (BDC)".into(),
            name_en: "1: Intake BDC".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 압축 상사점 (TDC)".into(),
            name_en: "2: Compression TDC".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 연료분사 종료점 (Cutoff)".into(),
            name_en: "3: Cutoff Point".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 팽창 하사점 (Exhaust BDC)".into(),
            name_en: "4: Expansion BDC".into(),
            state: s4.clone(),
        },
    ];
    let legs = vec![
        ProcessLeg {
            label: "1→2 Compression".into(),
            points: sample_polytropic_ps(f, s1.p_pa, s1.s_j_kg_k, s2.p_pa, s2.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "2→3 Isobaric Injection".into(),
            points: sample_isobar_ph(f, s2.p_pa, s2.h_j_kg, s3.p_pa, s3.h_j_kg, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 Expansion".into(),
            points: sample_polytropic_ps(f, s3.p_pa, s3.s_j_kg_k, s4.p_pa, s4.s_j_kg_k, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "4→1 Exhaust".into(),
            points: sample_isochor(f, s1.v_m3_kg, s4.t_k, s1.t_k, 16),
            ideal_points: Vec::new(),
        },
    ];

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp / w_exp.max(1.0)).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko: format!(
            "압축비 {:.1}:1 (단절비 {:.2}) | 출력 {:.1} kW | 열효율 {:.1}% | MEP {:.0} kPa",
            rv,
            s3.v_m3_kg / s2.v_m3_kg,
            w_net * 1e-3,
            eta_th * 100.0,
            mep_kpa
        ),
        summary_en: format!(
            "CR {:.1}:1 (Cutoff {:.2}) | Power {:.1} kW | Thermal Eff {:.1}% | MEP {:.0} kPa",
            rv,
            s3.v_m3_kg / s2.v_m3_kg,
            w_net * 1e-3,
            eta_th * 100.0,
            mep_kpa
        ),
    })
}

fn solve_stirling(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(1e-5);
    let rv = cfg.compression_ratio.clamp(1.5, 8.0);
    let t_low = cfg.t_low_k.max(240.0);
    let t_high = cfg.t_high_k.max(t_low + 120.0);
    let p1 = cfg.p_low_pa.max(100_000.0);
    let eps = cfg.regenerator_effectiveness.clamp(0.0, 0.99);

    // 1 -> 2 Isothermal compression at T_low from v1 to v2 = v1 / rv
    let s1 = state_pt(f, p1, t_low)?;
    let v2 = s1.v_m3_kg / rv;
    let s2 = state_vt_gas(f, v2, t_low)?;
    // 2 -> 3 Isochoric regeneration from T_low to T_high at v2
    let s3 = state_vt_gas(f, v2, t_high)?;
    // 3 -> 4 Isothermal expansion at T_high from v2 to v1
    let s4 = state_vt_gas(f, s1.v_m3_kg, t_high)?;

    let r = f.spec().r_specific();
    let w_comp = m * r * t_low * rv.ln() / cfg.eta_compressor.clamp(0.5, 1.0);
    let w_exp = m * r * t_high * rv.ln() * cfg.eta_turbine.clamp(0.5, 1.0);
    let q_regen_unrecovered = m * (1.0 - eps) * (s3.u_j_kg - s2.u_j_kg).max(0.0);
    let q_in = w_exp + q_regen_unrecovered;
    let q_out = w_comp + q_regen_unrecovered;
    let w_net = (w_exp - w_comp).max(0.0);
    let eta_th = (w_net / q_in.max(1.0)).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t_low / t_high).clamp(0.01, 0.99);

    let mut iso_comp = Vec::with_capacity(17);
    let mut iso_exp = Vec::with_capacity(17);
    for i in 0..=16 {
        let frac = i as f64 / 16.0;
        let v_c = s1.v_m3_kg * (v2 / s1.v_m3_kg).powf(frac);
        if let Ok(st) = state_vt_gas(f, v_c, t_low) {
            iso_comp.push(st);
        }
        let v_e = v2 * (s1.v_m3_kg / v2).powf(frac);
        if let Ok(st) = state_vt_gas(f, v_e, t_high) {
            iso_exp.push(st);
        }
    }

    let components = vec![
        ComponentBalance {
            name_ko: "저온부 등온압축 (Cooler)".into(),
            name_en: "Isothermal Compression".into(),
            q_dot_w: -w_comp,
            w_dot_w: -w_comp,
            exergy_destruction_w: (w_comp * (1.0 - cfg.eta_compressor)).max(0.0),
        },
        ComponentBalance {
            name_ko: "재생기 매트릭스 (Regenerator)".into(),
            name_en: "Regenerator Matrix".into(),
            q_dot_w: 0.0,
            w_dot_w: 0.0,
            exergy_destruction_w: (q_regen_unrecovered * T0_DEAD_K * (1.0 / t_low - 1.0 / t_high))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "고온부 등온팽창 (Heater)".into(),
            name_en: "Isothermal Expansion".into(),
            q_dot_w: q_in,
            w_dot_w: w_exp,
            exergy_destruction_w: (w_exp * (1.0 / cfg.eta_turbine.max(0.5) - 1.0)).max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    Ok(CycleResult {
        config: cfg.clone(),
        states: vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 저온 최대체적".into(),
                name_en: "1: Cold Max Volume".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 저온 압축완료".into(),
                name_en: "2: Cold Compressed".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "3: 고온 재생가열 완료".into(),
                name_en: "3: Hot Regenerated".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "4: 고온 팽창완료".into(),
                name_en: "4: Hot Expanded".into(),
                state: s4.clone(),
            },
        ],
        components,
        legs: vec![
            ProcessLeg {
                label: "1→2 Isothermal Comp".into(),
                points: iso_comp,
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "2→3 Regenerator Heat".into(),
                points: sample_isochor(f, v2, t_low, t_high, 14),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Isothermal Exp".into(),
                points: iso_exp,
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "4→1 Regenerator Cool".into(),
                points: sample_isochor(f, s1.v_m3_kg, t_high, t_low, 14),
                ideal_points: Vec::new(),
            },
        ],
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp / w_exp.max(1.0)).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko: format!(
            "재생효율 {:.0}% | 순 출력 {:.2} kW | 열효율 {:.1}% (카르노 한계 {:.1}%)",
            eps * 100.0,
            w_net * 1e-3,
            eta_th * 100.0,
            eta_carnot * 100.0
        ),
        summary_en: format!(
            "Regen {:.0}% | Net Power {:.2} kW | Thermal Eff {:.1}% (Carnot {:.1}%)",
            eps * 100.0,
            w_net * 1e-3,
            eta_th * 100.0,
            eta_carnot * 100.0
        ),
    })
}

/// Combined-Cycle Gas Turbine (CCGT): Topping Brayton Air Cycle + HRSG + Bottoming Steam Rankine Cycle.
fn solve_combined_cycle(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    // 1. Topping Brayton Gas Turbine (force regenerator=0 so hot exhaust drives HRSG)
    let mut gas_cfg = cfg.clone();
    gas_cfg.kind = CycleKind::Brayton;
    gas_cfg.fluid = FluidKind::Air;
    gas_cfg.regenerator_effectiveness = 0.0;
    let gas_res = solve_brayton(&gas_cfg)?;

    let m_gas = gas_cfg.mass_flow_kg_s.max(1e-3);
    // Exhaust state leaving gas turbine (last state in simple Brayton is state 4)
    let gas_exh = gas_res
        .states
        .last()
        .map(|sp| sp.state.clone())
        .ok_or_else(|| ThermoError::ConvergenceFailed("CCGT gas turbine exhaust missing".into()))?;
    // Stack exit temperature leaving HRSG (respecting acid dew-point >= 115 °C)
    let t_stack = (gas_cfg.t_low_k + 95.0).clamp(388.15, (gas_exh.t_k - 25.0).max(388.15));
    let gas_stack = state_pt(FluidKind::Air, gas_exh.p_pa, t_stack)?;
    let q_hrsg = (m_gas * (gas_exh.h_j_kg - gas_stack.h_j_kg)).max(0.0);

    // 2. Bottoming Steam Rankine Cycle matched to HRSG exhaust energy
    let t_steam_max = (gas_exh.t_k - 35.0).clamp(573.15, 833.15);
    let mut stm_cfg = CycleConfig::preset(CycleKind::Rankine);
    stm_cfg.fluid = FluidKind::Water;
    stm_cfg.mass_flow_kg_s = 1.0; // Solve per-unit mass flow first to size m_dot_steam
    stm_cfg.p_high_pa = 6_000_000.0;
    stm_cfg.p_low_pa = 10_000.0;
    stm_cfg.t_high_k = t_steam_max;
    stm_cfg.enable_reheat = false;
    stm_cfg.eta_turbine = cfg.eta_turbine.clamp(0.4, 0.98);
    stm_cfg.eta_compressor = cfg.eta_compressor.clamp(0.4, 0.98);
    let stm_unit = solve_rankine(&stm_cfg)?;

    let m_steam = if stm_unit.q_in_w > 1.0 && q_hrsg > 1.0 {
        q_hrsg / stm_unit.q_in_w
    } else {
        0.0
    };
    stm_cfg.mass_flow_kg_s = m_steam.max(1e-3);
    let stm_res = solve_rankine(&stm_cfg)?;

    let w_gas = gas_res.net_power_w;
    let w_stm = if m_steam > 1e-4 {
        stm_res.net_power_w
    } else {
        0.0
    };
    let w_net = w_gas + w_stm;
    let q_in = gas_res.q_in_w.max(1.0);
    let q_out = (m_gas * (gas_stack.h_j_kg - gas_res.states[0].state.h_j_kg)).max(0.0)
        + if m_steam > 1e-4 { stm_res.q_out_w } else { 0.0 };
    let eta_th = (w_net / q_in).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - cfg.t_low_k / cfg.t_high_k.max(cfg.t_low_k + 20.0)).clamp(0.05, 0.98);

    // HRSG 2nd-law exergy destruction: E_in(gas cooling) - E_out(steam heating)
    let ex_gas_drop = m_gas * (gas_exh.exergy_j_kg - gas_stack.exergy_j_kg);
    let stm_pump_out = &stm_res.states[1].state;
    let stm_turb_in = &stm_res.states[2].state;
    let ex_stm_gain = m_steam * (stm_turb_in.exergy_j_kg - stm_pump_out.exergy_j_kg);
    let ex_hrsg = (ex_gas_drop - ex_stm_gain).max(0.0);

    let mut components = Vec::new();
    for c in &gas_res.components {
        if !c.name_en.contains("Exhaust") && !c.name_en.contains("Cooler") {
            components.push(c.clone());
        }
    }
    components.push(ComponentBalance {
        name_ko: format!("폐열회수보일러 HRSG (증기 {:.1} kg/s)", m_steam),
        name_en: format!("HRSG Boiler (Steam {:.1} kg/s)", m_steam),
        q_dot_w: 0.0,
        w_dot_w: 0.0,
        exergy_destruction_w: ex_hrsg,
    });
    for c in &stm_res.components {
        if !c.name_en.contains("Boiler") {
            components.push(c.clone());
        }
    }
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    let mut states = gas_res.states.clone();
    states.push(CycleStatePoint {
        index: states.len() + 1,
        name_ko: "5: HRSG 배기가스 출구 (연돌)".into(),
        name_en: "5: HRSG Stack Exhaust".into(),
        state: gas_stack.clone(),
    });
    let mut legs = gas_res.legs.clone();
    legs.push(ProcessLeg {
        label: "4→5 HRSG Gas Cooling".into(),
        points: sample_isobar_ph(
            FluidKind::Air,
            gas_exh.p_pa,
            gas_exh.h_j_kg,
            gas_stack.p_pa,
            gas_stack.h_j_kg,
            14,
        ),
        ideal_points: Vec::new(),
    });

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: gas_res.back_work_ratio,
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko: format!(
            "CCGT 복합효율 {:.1}% (카르노 {:.1}%) | 총 출력 {:.1} MW (가스터빈 {:.1} + 증기터빈 {:.1} MW, 증기 {:.1} kg/s)",
            eta_th * 100.0,
            eta_carnot * 100.0,
            w_net * 1e-6,
            w_gas * 1e-6,
            w_stm * 1e-6,
            m_steam
        ),
        summary_en: format!(
            "CCGT Eff {:.1}% (Carnot {:.1}%) | Net {:.1} MW (GT {:.1} + ST {:.1} MW, Steam {:.1} kg/s)",
            eta_th * 100.0,
            eta_carnot * 100.0,
            w_net * 1e-6,
            w_gas * 1e-6,
            w_stm * 1e-6,
            m_steam
        ),
    })
}

/// Supercritical CO2 (sCO2) Recuperated Brayton Cycle operating near the CO2 critical point.
fn solve_sco2_brayton(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let mut c = cfg.clone();
    c.kind = CycleKind::Brayton;
    c.fluid = FluidKind::CO2;
    let p_crit = FluidKind::CO2.spec().p_crit_pa;
    let t_crit = FluidKind::CO2.spec().t_crit_k;
    // Keep low side safely above CO2 critical pressure & temperature
    c.p_low_pa = c.p_low_pa.max(p_crit * 1.03);
    c.p_high_pa = c.p_high_pa.max(c.p_low_pa * 1.5);
    c.t_low_k = c.t_low_k.max(t_crit + 1.5);
    c.t_high_k = c.t_high_k.max(c.t_low_k + 120.0);

    let mut res = solve_brayton(&c)?;
    res.config = cfg.clone();
    // Attach CO2 saturation dome so user sees supercritical compression right above the critical point!
    let (dl, dv) = saturation_dome(FluidKind::CO2, 32);
    res.dome_liquid = dl;
    res.dome_vapor = dv;
    res.summary_ko = format!(
        "sCO₂ 초임계 재생 브레이튼 | 열효율 {:.1}% (카르노 {:.1}%) | 순 출력 {:.1} kW | 배압비 {:.1}%",
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.net_power_w * 1e-3,
        res.back_work_ratio * 100.0
    );
    res.summary_en = format!(
        "sCO2 Recuperated Brayton | Thermal Eff {:.1}% (Carnot {:.1}%) | Net {:.1} kW | BWR {:.1}%",
        res.thermal_efficiency * 100.0,
        res.carnot_efficiency * 100.0,
        res.net_power_w * 1e-3,
        res.back_work_ratio * 100.0
    );
    Ok(res)
}

/// Organic Rankine Cycle (ORC) with optional Internal Heat Exchanger (IHX / Recuperator) for waste-heat recovery.
fn solve_organic_rankine(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let mut f = cfg.fluid;
    if matches!(
        f,
        FluidKind::Air | FluidKind::Nitrogen | FluidKind::Hydrogen | FluidKind::Methane
    ) {
        f = FluidKind::R1234yf;
    }
    let spec = f.spec();
    let m = cfg.mass_flow_kg_s.max(1e-4);
    let p_low = cfg
        .p_low_pa
        .clamp(spec.p_crit_pa * 0.05, spec.p_crit_pa * 0.55);
    let p_high = cfg.p_high_pa.clamp(p_low * 1.6, spec.p_crit_pa * 0.92);
    let eta_p = cfg.eta_compressor.clamp(0.25, 1.0);
    let eta_t = cfg.eta_turbine.clamp(0.25, 1.0);
    let eps = cfg.regenerator_effectiveness.clamp(0.0, 0.92);

    let sat_low = saturation_at_p(f, p_low)?;
    let sat_high = saturation_at_p(f, p_high)?;
    let s1 = state_pt(
        f,
        p_low,
        (sat_low.t_sat_k - cfg.subcooling_k.max(0.5)).max(spec.t_min_k + 2.0),
    )?;
    let s2s = state_ps(f, p_high, s1.s_j_kg_k)?;
    let h2 = s1.h_j_kg + (s2s.h_j_kg - s1.h_j_kg) / eta_p;
    let s2 = state_ph(f, p_high, h2)?;

    let t3 = cfg
        .t_high_k
        .max(sat_high.t_sat_k + cfg.superheat_k.max(5.0));
    let s3 = state_pt(f, p_high, t3)?;
    let s4s = state_ps(f, p_low, s3.s_j_kg_k)?;
    let h4 = s3.h_j_kg - eta_t * (s3.h_j_kg - s4s.h_j_kg);
    let s4 = state_ph(f, p_low, h4)?;

    // Optional Internal Heat Exchanger (IHX): dry organic vapor at s4 preheats pumped liquid s2 -> s2r
    let (s2r, s4r, q_ihx) = if eps > 0.02 && s4.t_k > s2.t_k + 8.0 {
        let s4_min = state_pt(f, p_low, (s2.t_k + 5.0).max(sat_low.t_sat_k + 1.0))?;
        let dh_max = (s4.h_j_kg - s4_min.h_j_kg).max(0.0);
        let dh_ihx = eps * dh_max;
        let s2r = state_ph(f, p_high, s2.h_j_kg + dh_ihx)?;
        let s4r = state_ph(f, p_low, s4.h_j_kg - dh_ihx)?;
        (s2r, s4r, m * dh_ihx)
    } else {
        (s2.clone(), s4.clone(), 0.0)
    };

    let w_pump = m * (s2.h_j_kg - s1.h_j_kg).max(0.0);
    let w_turb = m * (s3.h_j_kg - s4.h_j_kg).max(0.0);
    let w_net = w_turb - w_pump;
    let q_in = (m * (s3.h_j_kg - s2r.h_j_kg)).max(1.0);
    let q_out = (m * (s4r.h_j_kg - s1.h_j_kg)).max(0.0);
    let eta_th = (w_net / q_in).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - sat_low.t_sat_k / t3.max(sat_low.t_sat_k + 10.0)).clamp(0.03, 0.95);

    let ex_pump = (m * T0_DEAD_K * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0);
    let ex_turb = (m * T0_DEAD_K * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0);
    let ex_evap = (m * (s2r.exergy_j_kg - s3.exergy_j_kg)
        + q_in * (1.0 - T0_DEAD_K / cfg.t_source_k.max(t3 + 10.0)))
    .max(0.0);
    let ex_cond = (m * (s4r.exergy_j_kg - s1.exergy_j_kg)
        - q_out * (1.0 - T0_DEAD_K / cfg.t_sink_k.max(250.0)))
    .max(0.0);
    let ex_ihx =
        (m * ((s4.exergy_j_kg - s4r.exergy_j_kg) - (s2r.exergy_j_kg - s2.exergy_j_kg))).max(0.0);

    let components = vec![
        ComponentBalance {
            name_ko: "유기유체 순환펌프 (ORC Pump)".into(),
            name_en: "ORC Pump".into(),
            q_dot_w: 0.0,
            w_dot_w: -w_pump,
            exergy_destruction_w: ex_pump,
        },
        ComponentBalance {
            name_ko: format!("내부 열교환기 IHX (회수 {:.1} kW)", q_ihx * 1e-3),
            name_en: format!("Internal Heat Exchanger ({:.1} kW)", q_ihx * 1e-3),
            q_dot_w: 0.0,
            w_dot_w: 0.0,
            exergy_destruction_w: ex_ihx,
        },
        ComponentBalance {
            name_ko: "폐열 증발기 (Evaporator)".into(),
            name_en: "Waste-Heat Evaporator".into(),
            q_dot_w: q_in,
            w_dot_w: 0.0,
            exergy_destruction_w: ex_evap,
        },
        ComponentBalance {
            name_ko: "유기 팽창기/터빈 (ORC Expander)".into(),
            name_en: "ORC Expander".into(),
            q_dot_w: 0.0,
            w_dot_w: w_turb,
            exergy_destruction_w: ex_turb,
        },
        ComponentBalance {
            name_ko: "응축기 (Condenser)".into(),
            name_en: "Condenser".into(),
            q_dot_w: -q_out,
            w_dot_w: 0.0,
            exergy_destruction_w: ex_cond,
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();
    let (dl, dv) = saturation_dome(f, 36);

    Ok(CycleResult {
        config: cfg.clone(),
        states: vec![
            CycleStatePoint {
                index: 1,
                name_ko: "1: 응축기 출구 (펌프 입구)".into(),
                name_en: "1: Condenser Out".into(),
                state: s1.clone(),
            },
            CycleStatePoint {
                index: 2,
                name_ko: "2: 펌프 출구 (고압 액체)".into(),
                name_en: "2: Pump Out".into(),
                state: s2.clone(),
            },
            CycleStatePoint {
                index: 3,
                name_ko: "3: 증발기 출구 (팽창기 입구)".into(),
                name_en: "3: Evaporator Out".into(),
                state: s3.clone(),
            },
            CycleStatePoint {
                index: 4,
                name_ko: "4: 팽창기 출구".into(),
                name_en: "4: Expander Out".into(),
                state: s4.clone(),
            },
        ],
        components,
        legs: vec![
            ProcessLeg {
                label: "1→2 Pump".into(),
                points: vec![s1.clone(), s2.clone()],
                ideal_points: vec![s1.clone(), s2s],
            },
            ProcessLeg {
                label: "2→3 IHX + Evaporator".into(),
                points: sample_isobar_ph(f, p_high, s2.h_j_kg, p_high, s3.h_j_kg, 22),
                ideal_points: Vec::new(),
            },
            ProcessLeg {
                label: "3→4 Expander".into(),
                points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_low, s4.s_j_kg_k, 14),
                ideal_points: sample_polytropic_ps(f, p_high, s3.s_j_kg_k, p_low, s3.s_j_kg_k, 10),
            },
            ProcessLeg {
                label: "4→1 IHX + Condenser".into(),
                points: sample_isobar_ph(f, p_low, s4.h_j_kg, p_low, s1.h_j_kg, 22),
                ideal_points: Vec::new(),
            },
        ],
        dome_liquid: dl,
        dome_vapor: dv,
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: (eta_th / eta_carnot).clamp(0.0, 1.0),
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_pump / w_turb.max(1.0)).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        propulsion: None,
        summary_ko: format!(
            "ORC ({}) | 폐열 {:.1}°C | 열효율 {:.1}% (카르노 {:.1}%) | 순 출력 {:.1} kW",
            f.label_ko(),
            t3 - 273.15,
            eta_th * 100.0,
            eta_carnot * 100.0,
            w_net * 1e-3
        ),
        summary_en: format!(
            "ORC ({}) | Source {:.1}°C | Thermal Eff {:.1}% (Carnot {:.1}%) | Net {:.1} kW",
            f.label_en(),
            t3 - 273.15,
            eta_th * 100.0,
            eta_carnot * 100.0,
            w_net * 1e-3
        ),
    })
}

/// Real-gas Aircraft Jet Engine (Turbojet) Propulsion Cycle:
/// `0 (Ambient) -> 1 (Ram Diffuser) -> 2 (Axial Compressor) -> 3 (Combustor / TIT) -> 4 (Work-Matched HPT) -> 5 (Exhaust Nozzle)`.
fn solve_turbojet(cfg: &CycleConfig) -> Result<CycleResult, ThermoError> {
    let f = cfg.fluid;
    let m = cfg.mass_flow_kg_s.max(0.1);
    let p0 = cfg.p_low_pa.clamp(5_000.0, 200_000.0);
    let t0 = cfg.t_low_k.clamp(180.0, 340.0);
    let mach = cfg.flight_mach.clamp(0.0, 2.5);
    let eta_d = 0.92; // Ram diffuser isentropic recovery efficiency
    let eta_c = cfg.eta_compressor.clamp(0.4, 1.0);
    let eta_t = cfg.eta_turbine.clamp(0.4, 1.0);
    let eta_n = 0.95; // Exhaust nozzle isentropic efficiency

    // State 0: Ambient Freestream
    let s0 = state_pt(f, p0, t0)?;
    let gamma0 = (s0.cp_j_kg_k / s0.cv_j_kg_k.max(1.0)).clamp(1.25, 1.5);
    let r_gas = (s0.cp_j_kg_k - s0.cv_j_kg_k).max(150.0);
    let a0 = (gamma0 * r_gas * t0).sqrt();
    let v0 = mach * a0;

    // State 1: Ram Diffuser Exit (stagnation enthalpy h1 = h0 + V0^2 / 2)
    let ke0 = 0.5 * v0 * v0;
    let h1 = s0.h_j_kg + ke0;
    let p1 = if mach > 1e-4 {
        p0 * (1.0 + eta_d * 0.5 * (gamma0 - 1.0) * mach * mach).powf(gamma0 / (gamma0 - 1.0))
    } else {
        p0
    };
    let s1 = state_ph(f, p1, h1)?;

    // State 2: Axial Compressor Exit
    let p2 = cfg.p_high_pa.max(p1 * 2.2);
    let s2s = state_ps(f, p2, s1.s_j_kg_k)?;
    let h2 = s1.h_j_kg + (s2s.h_j_kg - s1.h_j_kg) / eta_c;
    let s2 = state_ph(f, p2, h2)?;
    let w_comp_spec = (s2.h_j_kg - s1.h_j_kg).max(1.0);

    // State 3: Annular Combustor Exit / HPT Inlet (4% realistic combustor total pressure drop)
    let p3 = (p2 * 0.96).max(p0 * 2.0);
    let t3 = cfg.t_high_k.max(s2.t_k + 250.0);
    let s3 = state_pt(f, p3, t3)?;
    let q_in_spec = (s3.h_j_kg - s2.h_j_kg).max(1.0);

    // State 4: HPT Turbine Exit — work-matched to Compressor (`w_turb = w_comp`)
    let h4 = (s3.h_j_kg - w_comp_spec).max(s0.h_j_kg + 10_000.0);
    let h4s_target = s3.h_j_kg - w_comp_spec / eta_t;

    // Bisect P4 in [p0 * 1.02, p3 * 0.99] so state_ps(f, P4, s3.s).h == h4s_target
    let mut p_lo = p0 * 1.02;
    let mut p_hi = (p3 * 0.99).max(p_lo * 1.05);
    for _ in 0..28 {
        let p_mid = (p_lo * p_hi).sqrt();
        if let Ok(st_mid) = state_ps(f, p_mid, s3.s_j_kg_k) {
            if st_mid.h_j_kg > h4s_target {
                p_hi = p_mid;
            } else {
                p_lo = p_mid;
            }
        } else {
            p_lo = p_mid;
        }
    }
    let p4 = (p_lo * p_hi).sqrt().max(p0 * 1.02);
    let s4 = state_ph(f, p4, h4)?;

    // State 5: Converging Exhaust Nozzle Exit (expanded to ambient P0)
    let s5s = state_ps(f, p0, s4.s_j_kg_k)?;
    let dh_noz = (eta_n * (s4.h_j_kg - s5s.h_j_kg)).max(0.0);
    let h5 = s4.h_j_kg - dh_noz;
    let s5 = state_ph(f, p0, h5)?;

    // Jet Propulsion KPIs (Jet-A1 LHV = 43.15 MJ/kg)
    let v_exit = (2.0 * dh_noz).sqrt();
    let spec_thrust = (v_exit - v0).max(0.0);
    let thrust_n = m * spec_thrust;
    let thrust_kn = thrust_n * 1e-3;
    let prop_power_mw = (thrust_n * v0) * 1e-6;
    let ke_net_spec = (0.5 * (v_exit * v_exit - v0 * v0)).max(0.0);
    let w_net = m * ke_net_spec;
    let q_in = m * q_in_spec;
    let q_out = (m * (s5.h_j_kg - s0.h_j_kg)).max(0.0);

    let eta_th = (ke_net_spec / q_in_spec).clamp(0.0, 0.99);
    let eta_carnot = (1.0 - t0 / t3).clamp(0.05, 0.99);
    let eta_2nd = (eta_th / eta_carnot).clamp(0.0, 1.0);
    let eta_p = if v0 > 1.0 && v_exit + v0 > 1.0 {
        (2.0 * v0 / (v_exit + v0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let eta_overall = eta_th * eta_p;

    let lhv_jet_a1 = 43.15e6;
    let fuel_air_ratio = q_in_spec / lhv_jet_a1;
    let tsfc_g_kn_s = if spec_thrust > 1.0 {
        (fuel_air_ratio / spec_thrust) * 1e6
    } else {
        0.0
    };

    let t_src = cfg.t_source_k.max(t3 + 80.0);
    let t_dead = t0.min(T0_DEAD_K);
    let components = vec![
        ComponentBalance {
            name_ko: "램 디퓨저 (Ram Diffuser)".into(),
            name_en: "Ram Diffuser".into(),
            q_dot_w: 0.0,
            w_dot_w: 0.0,
            exergy_destruction_w: (m * t_dead * (s1.s_j_kg_k - s0.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "축류 압축기 (Axial Compressor)".into(),
            name_en: "Axial Compressor".into(),
            q_dot_w: 0.0,
            w_dot_w: -m * w_comp_spec,
            exergy_destruction_w: (m * t_dead * (s2.s_j_kg_k - s1.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "환형 연소기 (Annular Combustor)".into(),
            name_en: "Annular Combustor".into(),
            q_dot_w: q_in,
            w_dot_w: 0.0,
            exergy_destruction_w: (m * t_dead * ((s3.s_j_kg_k - s2.s_j_kg_k) - q_in_spec / t_src))
                .max(0.0),
        },
        ComponentBalance {
            name_ko: "고압 터빈 (HPT Turbine)".into(),
            name_en: "High-Pressure Turbine".into(),
            q_dot_w: 0.0,
            w_dot_w: m * w_comp_spec,
            exergy_destruction_w: (m * t_dead * (s4.s_j_kg_k - s3.s_j_kg_k)).max(0.0),
        },
        ComponentBalance {
            name_ko: "배기 노즐 (Exhaust Nozzle)".into(),
            name_en: "Exhaust Nozzle".into(),
            q_dot_w: 0.0,
            w_dot_w: w_net,
            exergy_destruction_w: (m * t_dead * (s5.s_j_kg_k - s4.s_j_kg_k)).max(0.0),
        },
    ];
    let ex_dest: f64 = components.iter().map(|c| c.exergy_destruction_w).sum();

    let states = vec![
        CycleStatePoint {
            index: 0,
            name_ko: format!("0: 외기 유입 (M={mach:.2})"),
            name_en: format!("0: Freestream (M={mach:.2})"),
            state: s0.clone(),
        },
        CycleStatePoint {
            index: 1,
            name_ko: "1: 램 디퓨저 출구".into(),
            name_en: "1: Diffuser Exit".into(),
            state: s1.clone(),
        },
        CycleStatePoint {
            index: 2,
            name_ko: "2: 축류 압축기 출구".into(),
            name_en: "2: Compressor Exit".into(),
            state: s2.clone(),
        },
        CycleStatePoint {
            index: 3,
            name_ko: "3: 연소기 출구 (HPT 입구 TIT)".into(),
            name_en: "3: Combustor Exit (TIT)".into(),
            state: s3.clone(),
        },
        CycleStatePoint {
            index: 4,
            name_ko: "4: 고압 터빈 출구".into(),
            name_en: "4: Turbine Exit".into(),
            state: s4.clone(),
        },
        CycleStatePoint {
            index: 5,
            name_ko: format!("5: 노즐 배기 (Ve={v_exit:.0} m/s)"),
            name_en: format!("5: Nozzle Exit (Ve={v_exit:.0} m/s)"),
            state: s5.clone(),
        },
    ];

    let legs = vec![
        ProcessLeg {
            label: "0→1 Diffuser".into(),
            points: sample_polytropic_ps(f, p0, s0.s_j_kg_k, p1, s1.s_j_kg_k, 10),
            ideal_points: sample_polytropic_ps(f, p0, s0.s_j_kg_k, p1, s0.s_j_kg_k, 8),
        },
        ProcessLeg {
            label: "1→2 Compressor".into(),
            points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s2.s_j_kg_k, 16),
            ideal_points: sample_polytropic_ps(f, p1, s1.s_j_kg_k, p2, s1.s_j_kg_k, 12),
        },
        ProcessLeg {
            label: "2→3 Combustor".into(),
            points: sample_isobar_ph(f, p2, s2.h_j_kg, p3, s3.h_j_kg, 16),
            ideal_points: Vec::new(),
        },
        ProcessLeg {
            label: "3→4 HPT Turbine".into(),
            points: sample_polytropic_ps(f, p3, s3.s_j_kg_k, p4, s4.s_j_kg_k, 14),
            ideal_points: sample_polytropic_ps(f, p3, s3.s_j_kg_k, p4, s3.s_j_kg_k, 10),
        },
        ProcessLeg {
            label: "4→5 Nozzle".into(),
            points: sample_polytropic_ps(f, p4, s4.s_j_kg_k, p0, s5.s_j_kg_k, 14),
            ideal_points: sample_polytropic_ps(f, p4, s4.s_j_kg_k, p0, s4.s_j_kg_k, 10),
        },
        ProcessLeg {
            label: "5→0 Exhaust".into(),
            points: sample_isobar_ph(f, p0, s5.h_j_kg, p0, s0.h_j_kg, 16),
            ideal_points: Vec::new(),
        },
    ];

    let summary_ko = format!(
        "추력 {:.1} kN (비추력 {:.0} N·s/kg) | 배기속도 {:.0} m/s (비행 M={:.2}, {:.0} m/s) | TSFC {:.1} g/(kN·s) | 열효율 {:.1}% · 추진효율 {:.1}% · 종합효율 {:.1}%",
        thrust_kn,
        spec_thrust,
        v_exit,
        mach,
        v0,
        tsfc_g_kn_s,
        eta_th * 100.0,
        eta_p * 100.0,
        eta_overall * 100.0
    );
    let summary_en = format!(
        "Thrust {:.1} kN (Specific {:.0} N·s/kg) | Jet Ve={:.0} m/s (M={:.2}) | TSFC {:.1} g/(kN·s) | η_th {:.1}% · η_p {:.1}% · η_o {:.1}%",
        thrust_kn,
        spec_thrust,
        v_exit,
        mach,
        tsfc_g_kn_s,
        eta_th * 100.0,
        eta_p * 100.0,
        eta_overall * 100.0
    );

    Ok(CycleResult {
        config: cfg.clone(),
        states,
        components,
        legs,
        dome_liquid: Vec::new(),
        dome_vapor: Vec::new(),
        net_power_w: w_net,
        q_in_w: q_in,
        q_out_w: q_out,
        thermal_efficiency: eta_th,
        carnot_efficiency: eta_carnot,
        second_law_efficiency: eta_2nd,
        cop_cooling: None,
        cop_heating: None,
        back_work_ratio: (w_comp_spec / (w_comp_spec + dh_noz).max(1.0)).clamp(0.0, 1.0),
        total_exergy_destruction_w: ex_dest,
        propulsion: Some(PropulsionMetrics {
            flight_mach: mach,
            flight_velocity_m_s: v0,
            exhaust_velocity_m_s: v_exit,
            specific_thrust_n_s_kg: spec_thrust,
            thrust_kn,
            propulsive_power_mw: prop_power_mw,
            tsfc_g_kn_s,
            propulsive_efficiency: eta_p,
            overall_efficiency: eta_overall,
        }),
        summary_ko,
        summary_en,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CycleSweepParam {
    PressureRatio,
    PeakTemperature,
    TurbineEfficiency,
    RegeneratorEffectiveness,
}

impl CycleSweepParam {
    pub const ALL: [CycleSweepParam; 4] = [
        Self::PressureRatio,
        Self::PeakTemperature,
        Self::TurbineEfficiency,
        Self::RegeneratorEffectiveness,
    ];

    pub fn label_ko(self) -> &'static str {
        match self {
            Self::PressureRatio => "고압/압력비 (P_high / r_p)",
            Self::PeakTemperature => "최고 온도 T_high [°C]",
            Self::TurbineEfficiency => "터빈 등엔트로피 효율 η_t [%]",
            Self::RegeneratorEffectiveness => "재생기 효율 ε_regen [%]",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::PressureRatio => "Pressure Ratio (P_high / P_low)",
            Self::PeakTemperature => "Peak Temperature T_high [°C]",
            Self::TurbineEfficiency => "Turbine Efficiency η_t [%]",
            Self::RegeneratorEffectiveness => "Regenerator Effectiveness [%]",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::PressureRatio => "ratio",
            Self::PeakTemperature => "°C",
            Self::TurbineEfficiency | Self::RegeneratorEffectiveness => "%",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleSweepPoint {
    pub x_value: f64,
    pub thermal_eff_pct: f64,
    pub second_law_eff_pct: f64,
    pub net_power_kw: f64,
    pub cop_cooling: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CycleSweepResult {
    pub param: CycleSweepParam,
    pub param_label_ko: String,
    pub param_label_en: String,
    pub unit: String,
    pub points: Vec<CycleSweepPoint>,
}

/// Sweeps a design parameter across `n_steps` points around `base` and collects efficiency/COP/power sensitivity curves.
pub fn sweep_cycle_parameter(
    base: &CycleConfig,
    param: CycleSweepParam,
    n_steps: usize,
) -> CycleSweepResult {
    let n = n_steps.clamp(5, 31);
    let mut points = Vec::with_capacity(n);

    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        let mut cfg = base.clone();
        let x_val = match param {
            CycleSweepParam::PressureRatio => {
                if matches!(cfg.kind, CycleKind::Otto | CycleKind::Diesel) {
                    let r = 6.0 + frac * 16.0;
                    cfg.compression_ratio = r;
                    r
                } else {
                    let cur_pr = (base.p_high_pa / base.p_low_pa.max(100.0)).max(2.0);
                    let lo = (cur_pr * 0.45).max(1.8);
                    let hi = (cur_pr * 1.85).max(lo + 2.0);
                    let pr = lo + frac * (hi - lo);
                    cfg.p_high_pa = base.p_low_pa * pr;
                    pr
                }
            }
            CycleSweepParam::PeakTemperature => {
                let lo = (base.t_high_k - 120.0).max(base.t_low_k + 45.0);
                let hi = base.t_high_k + 160.0;
                let tk = lo + frac * (hi - lo);
                cfg.t_high_k = tk;
                tk - 273.15
            }
            CycleSweepParam::TurbineEfficiency => {
                let eta = 0.65 + frac * 0.31;
                cfg.eta_turbine = eta;
                eta * 100.0
            }
            CycleSweepParam::RegeneratorEffectiveness => {
                let eps = frac * 0.94;
                cfg.regenerator_effectiveness = eps;
                eps * 100.0
            }
        };

        if let Ok(res) = solve_cycle(&cfg) {
            points.push(CycleSweepPoint {
                x_value: x_val,
                thermal_eff_pct: res.thermal_efficiency * 100.0,
                second_law_eff_pct: res.second_law_efficiency * 100.0,
                net_power_kw: res.net_power_w * 1e-3,
                cop_cooling: res.cop_cooling,
            });
        }
    }

    CycleSweepResult {
        param,
        param_label_ko: param.label_ko().into(),
        param_label_en: param.label_en().into(),
        unit: param.unit().into(),
        points,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nine_preset_cycles_solve_and_obey_carnot_bound() {
        for kind in CycleKind::ALL {
            let cfg = CycleConfig::preset(kind);
            let res = solve_cycle(&cfg).expect("preset cycle solves");
            assert!(res.states.len() >= 4, "{kind:?}");
            assert!(!res.legs.is_empty(), "{kind:?}");
            if kind == CycleKind::VaporCompression {
                let cop = res.cop_cooling.unwrap();
                assert!(cop > 1.5 && cop < res.carnot_efficiency, "COP={cop}");
                assert!((res.cop_heating.unwrap() - (cop + 1.0)).abs() < 0.05);
            } else {
                let min_eta = if kind == CycleKind::OrganicRankine {
                    0.07
                } else {
                    0.15
                };
                assert!(
                    res.thermal_efficiency > min_eta
                        && res.thermal_efficiency < res.carnot_efficiency,
                    "{kind:?}: eta={} vs carnot={}",
                    res.thermal_efficiency,
                    res.carnot_efficiency
                );
            }
        }
    }

    #[test]
    fn ccgt_beats_simple_brayton_and_parametric_sweep_runs() {
        let br = solve_cycle(&CycleConfig::preset(CycleKind::Brayton)).unwrap();
        let ccgt = solve_cycle(&CycleConfig::preset(CycleKind::CombinedCycle)).unwrap();
        assert!(
            ccgt.thermal_efficiency > br.thermal_efficiency,
            "CCGT {:.3} should beat simple Brayton {:.3}",
            ccgt.thermal_efficiency,
            br.thermal_efficiency
        );
        let sw = sweep_cycle_parameter(
            &CycleConfig::preset(CycleKind::SupercriticalCo2),
            CycleSweepParam::PeakTemperature,
            9,
        );
        assert!(sw.points.len() >= 7);
        assert!(
            sw.points.last().unwrap().thermal_eff_pct > sw.points.first().unwrap().thermal_eff_pct
        );
    }

    #[test]
    fn turbojet_propulsion_computes_realistic_thrust_tsfc_and_efficiencies() {
        let cfg = CycleConfig::preset(CycleKind::Turbojet);
        let res = solve_cycle(&cfg).expect("turbojet solves");
        assert_eq!(res.states.len(), 6);
        assert_eq!(res.components.len(), 5);
        let p = res.propulsion.expect("propulsion metrics populated");
        assert!(
            p.exhaust_velocity_m_s > p.flight_velocity_m_s + 200.0,
            "Jet velocity {:.1} should exceed flight speed {:.1}",
            p.exhaust_velocity_m_s,
            p.flight_velocity_m_s
        );
        assert!(
            p.thrust_kn > 15.0 && p.thrust_kn < 120.0,
            "Realistic cruise thrust: {:.1} kN",
            p.thrust_kn
        );
        assert!(
            p.tsfc_g_kn_s > 15.0 && p.tsfc_g_kn_s < 65.0,
            "Realistic turbojet TSFC: {:.1} g/(kN*s)",
            p.tsfc_g_kn_s
        );
        assert!(p.propulsive_efficiency > 0.35 && p.propulsive_efficiency < 0.85);
        assert!(p.overall_efficiency > 0.15 && p.overall_efficiency < res.thermal_efficiency);
    }
}
